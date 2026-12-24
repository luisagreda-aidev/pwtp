"""Benchmark 11 · Escalado Ultra-Profundo (20 Capas SIN Normalización ni ResNet, κ=1000, 5 semillas).

Prueba extrema de estabilidad en profundidad pura: 20 capas densas con escalas alternadas (`0,72/1,38`)
y covarianza rotada mal condicionada (`κ = 1000`), SIN LayerNorm, SIN BatchNorm y SIN conexiones residuales!
Compara:
  - `Deep-PWTP` (0 backpropagation: Polar isométrico + compensación de ganancia `DepthBal` + Woodbury exacto)
  - `Muon-5NS` (oficial Backprop + 5-iter NS)
  - `AdamW-3e3` (PyTorch oficial)
  - `AdamW-1e3` (PyTorch oficial)
  - `SGD-Mom` (PyTorch oficial)
"""

from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from benchmarks.bench7_deep_refinement import WTPDepthBalanced
from wtp.baselines import TorchBackpropModel
from wtp.datasets import make_ill_conditioned_deep_dataset
from wtp.muon_baseline import OfficialMuonOptimizer
from wtp.wtp_core import make_shared_init


class TorchMuonRegMLP(nn.Module):
    """Muon oficial para regresión profunda (20 capas)."""

    def __init__(self, dims: list[int], seed: int, shared_init: tuple[list[torch.Tensor], list[torch.Tensor]], lr_muon: float = 0.015, lr_adam: float = 2e-3) -> None:
        super().__init__()
        Ws, bs = shared_init
        self.layers = nn.ModuleList()
        for W, b in zip(Ws, bs):
            lin = nn.Linear(W.shape[1], W.shape[0])
            with torch.no_grad():
                lin.weight.copy_(W)
                lin.bias.copy_(b)
            self.layers.append(lin)
        muon_p = [l.weight for l in self.layers[:-1]]
        adam_p = [l.bias for l in self.layers[:-1]] + [self.layers[-1].weight, self.layers[-1].bias]
        self.opt = OfficialMuonOptimizer(muon_p, adam_p, lr_muon=lr_muon, lr_adam=lr_adam, weight_decay=0.01, ns_iters=5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for i, l in enumerate(self.layers):
            h = l(h)
            if i < len(self.layers) - 1:
                h = F.leaky_relu(h, 0.2)
        return h

    def train_batch(self, x: torch.Tensor, y: torch.Tensor) -> float:
        self.opt.zero_grad()
        loss = F.mse_loss(self.forward(x), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 3.0)
        self.opt.step()
        return float(loss.item())


@torch.no_grad()
def eval_mse(model: Any, X: torch.Tensor, Y: torch.Tensor) -> float:
    pred = model.forward(X)
    mse = float(((pred - Y) ** 2).mean().item())
    return mse if math.isfinite(mse) else 1e6


def main() -> None:
    depth = 20
    dims = [64] + [96] * (depth - 1) + [16]
    ill_factors = [0.72 if (i % 2 == 0) else 1.38 for i in range(depth)]
    seeds = [100 + 23 * i for i in range(5)]
    n_epochs = 25
    comps = ["Deep-PWTP", "Muon-5NS", "AdamW-3e3", "AdamW-1e3", "SGD-Mom"]
    res_all: dict[str, list[dict[str, Any]]] = {c: [] for c in comps}

    print(f"\n=== BENCHMARK 11 · Red Ultra-Profunda {depth} Capas SIN Norm ni ResNet (κ=1000, {len(seeds)} semillas) ===")
    for sd in seeds:
        X_tr, Y_tr, X_te, Y_te = make_ill_conditioned_deep_dataset(sd, n_train=3072, n_test=1024, d_in=64, d_out=16, cond_number=1e3)
        sh = make_shared_init(dims, sd, init_scale=0.95, ill_cond_factors=ill_factors)
        models: dict[str, Any] = {
            "Deep-PWTP": WTPDepthBalanced(
                dims, sd, task="regression", activation="leaky_relu",
                lr=0.014, momentum=0.82, weight_decay=0.06, rank=24, lam_woodbury=0.035,
                sketch_every=12, feedback_mode="local_inv", inv_refresh=12,
                polar_step=True, polar_iters=2, polar_cubic=False, two_sided_woodbury=False,
                adaptive_step_decay=0.012, exact_cov_max_dim=104, grad_clip=2.5,
                balance_depth_gain=True, shared_init=sh,
            ),
            "Muon-5NS": TorchMuonRegMLP(dims, sd, sh, lr_muon=0.012, lr_adam=2e-3),
            "AdamW-3e3": TorchBackpropModel(dims, sd, optimizer_name="adamw", task="regression", activation="leaky_relu", lr=3e-3, shared_init=sh),
            "AdamW-1e3": TorchBackpropModel(dims, sd, optimizer_name="adamw", task="regression", activation="leaky_relu", lr=1e-3, shared_init=sh),
            "SGD-Mom": TorchBackpropModel(dims, sd, optimizer_name="sgd", task="regression", activation="leaky_relu", lr=0.02, momentum=0.9, shared_init=sh),
        }

        n_tr = X_tr.shape[0]
        for name, net in models.items():
            g = torch.Generator().manual_seed(sd + 500)
            t0 = time.perf_counter()
            mse_ep5 = 1e6
            for ep in range(1, n_epochs + 1):
                perm = torch.randperm(n_tr, generator=g)
                for i in range(0, n_tr, 128):
                    ix = perm[i : i + 128]
                    net.train_batch(X_tr[ix], Y_tr[ix])
                if ep == 5:
                    mse_ep5 = eval_mse(net, X_te, Y_te)
            wall_s = time.perf_counter() - t0
            final_mse = eval_mse(net, X_te, Y_te)
            res_all[name].append({"ep5": mse_ep5, "final": final_mse, "wall_s": wall_s})

    summary: dict[str, Any] = {"depth": depth, "dims": dims, "n_seeds": len(seeds), "models": {}}
    for name in comps:
        rows = res_all[name]
        s = {
            "ep5": round(statistics.mean(r["ep5"] for r in rows), 5),
            "final": round(statistics.mean(r["final"] for r in rows), 5),
            "final_std": round(statistics.stdev(r["final"] for r in rows), 5),
            "wall_s": round(statistics.mean(r["wall_s"] for r in rows), 2),
        }
        summary["models"][name] = s
        print(f"  {name:12s} | ep5={s['ep5']:.4f} | final={s['final']:.4f} ± {s['final_std']:.4f} | wall={s['wall_s']:.2f}s")

    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "bench11_ultradeep_20layers.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
