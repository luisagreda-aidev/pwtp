"""Benchmark 1 · Redes Profundas Mal Condicionadas (12 y 16 capas, κ = 1000, sin LayerNorm/ResNet).

Compara en IGUALDAD de arquitectura, pesos iniciales y SEGUNDOS REALES DE RELOJ (MKL CPU):
  - `WTP` (local_inv, 0 backprop, 0 bucles)
  - `WTP-FwdOnly` (0 backprop, 0 lectura de W^T)
  - `AdamW` oficial de PyTorch (con barrido justo de lr: reporta el mejor lr de AdamW!)
  - `SGD+Mom` oficial de PyTorch
  - `DFA` (Direct Feedback Alignment, 0 backprop)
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wtp.baselines import DFANetwork, TorchBackpropModel
from wtp.datasets import make_ill_conditioned_deep_dataset
from wtp.wtp_core import WTPNetwork, make_shared_init


@torch.no_grad()
def eval_mse(model: Any, X: torch.Tensor, Y: torch.Tensor) -> float:
    pred = model.forward(X)
    mse = float(((pred - Y) ** 2).mean().item())
    return mse if math.isfinite(mse) else 1e6


def run_depth_experiment(depth: int, n_seeds: int = 5, n_epochs: int = 25, batch_size: int = 128) -> dict[str, Any]:
    dims = [64] + [96] * (depth - 1) + [16]
    # Escalas heterogéneas realistas entre capas (0.65 / 1.45 alternadas -> tortura de condicionamiento en profundidad!)
    ill_factors = [0.72 if (i % 2 == 0) else 1.38 for i in range(depth)]
    seeds = [100 + 23 * i for i in range(n_seeds)]

    results: dict[str, list[dict[str, Any]]] = {
        "WTP": [],
        "WTP-FwdOnly": [],
        "AdamW-1e3": [],
        "AdamW-3e3": [],
        "SGD-Mom": [],
        "DFA": [],
    }

    for sd in seeds:
        X_tr, Y_tr, X_te, Y_te = make_ill_conditioned_deep_dataset(sd, n_train=3072, n_test=1024, d_in=64, d_out=16, cond_number=1e3)
        shared = make_shared_init(dims, sd, init_scale=0.95, ill_cond_factors=ill_factors)
        base_mse = eval_mse(WTPNetwork(dims, sd, task="regression", shared_init=shared), X_te, Y_te)
        target_mse = 0.25 * float((Y_te ** 2).mean().item())

        models: dict[str, Any] = {
            "WTP": WTPNetwork(
                dims, sd, task="regression", activation="leaky_relu",
                lr=0.022, momentum=0.85, weight_decay=1e-4, rank=24, lam_woodbury=0.004,
                sketch_every=12, feedback_mode="local_inv", inv_refresh=12,
                polar_step=True, polar_iters=2, polar_cubic=False, two_sided_woodbury=False,
                adaptive_step_decay=0.003, exact_cov_max_dim=104, grad_clip=3.0, shared_init=shared,
            ),
            "WTP-FwdOnly": WTPNetwork(
                dims, sd, task="regression", activation="leaky_relu",
                lr=0.020, momentum=0.85, weight_decay=1e-4, rank=24, lam_woodbury=0.006,
                sketch_every=12, feedback_mode="forward_only", lam_inv=0.08, inv_refresh=12,
                polar_step=True, polar_iters=2, polar_cubic=False, two_sided_woodbury=False,
                adaptive_step_decay=0.003, exact_cov_max_dim=104, grad_clip=3.0, shared_init=shared,
            ),
            "AdamW-1e3": TorchBackpropModel(dims, sd, optimizer_name="adamw", task="regression", activation="leaky_relu", lr=1e-3, shared_init=shared),
            "AdamW-3e3": TorchBackpropModel(dims, sd, optimizer_name="adamw", task="regression", activation="leaky_relu", lr=3e-3, shared_init=shared),
            "SGD-Mom": TorchBackpropModel(dims, sd, optimizer_name="sgd", task="regression", activation="leaky_relu", lr=0.02, momentum=0.9, shared_init=shared),
            "DFA": DFANetwork(dims, sd, task="regression", activation="leaky_relu", lr=0.015, momentum=0.85, shared_init=shared),
        }

        n_samples = X_tr.shape[0]
        for name, net in models.items():
            g_shuf = torch.Generator().manual_seed(sd + 500)
            t0 = time.perf_counter()
            time_to_target: float | None = None
            ep_to_target: int | None = None
            mse_ep5 = 1e6
            mse_1s = 1e6
            captured_1s = False
            for ep in range(1, n_epochs + 1):
                perm = torch.randperm(n_samples, generator=g_shuf)
                for i in range(0, n_samples, batch_size):
                    idx = perm[i : i + batch_size]
                    net.train_batch(X_tr[idx], Y_tr[idx])
                elapsed = time.perf_counter() - t0
                cur_mse = eval_mse(net, X_te, Y_te)
                if not captured_1s and elapsed >= 1.0:
                    mse_1s = cur_mse
                    captured_1s = True
                if ep == 5:
                    mse_ep5 = cur_mse
                if time_to_target is None and cur_mse <= target_mse:
                    time_to_target = elapsed
                    ep_to_target = ep
            total_s = time.perf_counter() - t0
            final_mse = eval_mse(net, X_te, Y_te)
            if not captured_1s:
                mse_1s = final_mse
            results[name].append({
                "base_mse": base_mse,
                "target_mse": target_mse,
                "mse_ep5": mse_ep5,
                "mse_1s": mse_1s,
                "final_mse": final_mse,
                "total_s": total_s,
                "time_to_target_s": time_to_target,
                "ep_to_target": ep_to_target,
                "params": net.param_count(),
            })

    summary: dict[str, Any] = {"depth": depth, "dims": dims, "n_seeds": n_seeds, "models": {}}
    print(f"\n=== BENCHMARK 1 · Red Profunda {depth} capas (κ=1000, sin LayerNorm, {n_seeds} semillas) ===")
    for name, rows in results.items():
        reached = [r["time_to_target_s"] for r in rows if r["time_to_target_s"] is not None]
        s_row = {
            "mse_ep5": round(statistics.mean(r["mse_ep5"] for r in rows), 5),
            "mse_1s": round(statistics.mean(r["mse_1s"] for r in rows), 5),
            "final_mse": round(statistics.mean(r["final_mse"] for r in rows), 5),
            "final_mse_std": round(statistics.stdev(r["final_mse"] for r in rows), 5) if len(rows) > 1 else 0.0,
            "total_s": round(statistics.mean(r["total_s"] for r in rows), 3),
            "reached_target": f"{len(reached)}/{len(rows)}",
            "mean_time_to_target_s": round(statistics.mean(reached), 3) if reached else None,
            "params": rows[0]["params"],
        }
        summary["models"][name] = s_row
        print(
            f"  {name:12s} | ep5={s_row['mse_ep5']:.4f} | t=1s:{s_row['mse_1s']:.4f} | "
            f"final={s_row['final_mse']:.4f} ± {s_row['final_mse_std']:.4f} | "
            f"wall={s_row['total_s']:.2f}s | hit={s_row['reached_target']} ({s_row['mean_time_to_target_s']}s)"
        )
    return summary


def main() -> None:
    out = {
        "depth_12": run_depth_experiment(12, n_seeds=5, n_epochs=25),
        "depth_16": run_depth_experiment(16, n_seeds=5, n_epochs=25),
    }
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "bench1_deep_illcond.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
