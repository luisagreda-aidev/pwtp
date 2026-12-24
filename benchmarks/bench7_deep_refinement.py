"""Benchmark 7 · Diagnóstico y Refinamiento Matemático de la Brecha Profunda (10–16 capas sin Norm).

Ataca directamente las dos brechas honestas reportadas en v0.1 (`REPORT_WTP.md`):
  7A. MNIST 10 capas SIN BatchNorm/LayerNorm/ResNet (8.0s reloj CPU, 3 semillas):
      Diagnóstico matemático: `G_l = Polar(W_l)^T` preserva σ=1, pero la compuerta `LeakyReLU(0.2)`
      atenúa la norma RMS de `dZ` por `sqrt(0.5*(1 + 0.2^2)) ≈ 0.721` por capa (`0.721^9 = 0.052`, 20x!).
      Remedio local (0 backprop): compensación local exacta de ganancia de activación en el pase polar
      (`dZ *= 1 / sqrt(mean(slope^2))`, acotado) + normalización por capa de la región de confianza!
  7B. Regresión profunda 12 y 16 capas mal condicionada (κ=1000, sin Norm, 5 semillas):
      Diagnóstico matemático: en v0.1, WTP era #1 en `ep5` pero sobreajustaba ruido en `ep25` por
      `lam_woodbury=0.004` y `weight_decay=1e-4` demasiado débiles en `n_train=3072`.
      Remedio local: regularización espectral adaptada (`weight_decay` + `lam_woodbury` + decaimiento).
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wtp.baselines import TorchBackpropModel
from wtp.datasets import load_mnist, make_ill_conditioned_deep_dataset
from wtp.wtp_core import WTPNetwork, make_shared_init, newton_schulz_polar


class WTPDepthBalanced(WTPNetwork):
    """Extensión de `WTPNetwork` (0 backprop) con compensación local de ganancia de activación en profundidad.

    En lugar de dejar que `L` compuertas `LeakyReLU` encojan `||dZ||` como `0.721^L`, cada capa
    mide su propia ganancia RMS local `g_act = sqrt(mean(slope^2))` y divide `dZ` por `g_act`
    (acotado a `[0.5, 1.5]`), manteniendo flujo isométrico de energía desde capa `L-1` hasta capa `0`!
    """

    def __init__(self, *args: Any, balance_depth_gain: bool = True, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.balance_depth_gain = balance_depth_gain

    @torch.no_grad()
    def train_batch(self, x: torch.Tensor, y: torch.Tensor) -> float:
        assert not torch.is_grad_enabled(), "WTPDepthBalanced jamás debe usar autograd!"
        self.step_count += 1
        B = x.shape[0]
        hs, zs = self.forward_with_cache(x)
        out = hs[-1]

        if self.task == "classification":
            probs = F.softmax(out, dim=-1)
            loss_val = float(F.cross_entropy(out, y).item())
            dZ = probs
            dZ[torch.arange(B), y] -= 1.0
            dZ.div_(float(B))
        else:
            diff = out - y
            loss_val = float((diff * diff).mean().item())
            dZ = (2.0 / float(B * out.shape[-1])) * diff

        if self.feedback_mode == "forward_only":
            self._update_forward_only_inverses(hs, zs)

        ones = torch.ones((B, 1), dtype=x.dtype)
        lr_eff = self.lr / (1.0 + self.adaptive_step_decay * self.step_count)

        for l_idx in range(self.n_layers - 1, -1, -1):
            H_aug = torch.cat([hs[l_idx], ones], dim=1)
            if self.step_count % self.sketch_every == 0 or self.step_count <= 2:
                self._update_woodbury_sketch(l_idx, H_aug)
            H_nat = self._apply_woodbury_and_orthogonal(l_idx, H_aug)
            dZ_for_grad = self._whiten_output_woodbury(l_idx, dZ) if self.two_sided_woodbury else dZ
            g_aug = dZ_for_grad.T @ H_nat
            gW = g_aug[:, :-1]
            gb = g_aug[:, -1]

            gnorm = float(torch.linalg.norm(gW).item())
            if gnorm > self.grad_clip:
                sc = self.grad_clip / (gnorm + 1e-8)
                gW.mul_(sc)
                gb.mul_(sc)

            self.vW[l_idx].mul_(self.momentum).add_(gW)
            self.vb[l_idx].mul_(self.momentum).add_(gb)

            Qc = self.Q_cons[l_idx]
            if self.polar_step and Qc is None and min(gW.shape) >= 2:
                V_nes = gW + self.momentum * self.vW[l_idx]
                v_nrm = float(torch.linalg.norm(V_nes).item()) + 1e-8
                if self._v_norm_ref[l_idx] == 0.0:
                    self._v_norm_ref[l_idx] = v_nrm
                else:
                    self._v_norm_ref[l_idx] = max(self._v_norm_ref[l_idx] * 0.996, v_nrm)
                res_gate = min(1.0, math.sqrt(v_nrm / (self._v_norm_ref[l_idx] + 1e-8)))
                step_W = newton_schulz_polar(V_nes, iters=self.polar_iters, cubic=self.polar_cubic)
                shape_scale = math.sqrt(max(1.0, float(gW.shape[0]) / max(1.0, float(gW.shape[1]))))
                if self.weight_decay > 0.0:
                    self.Ws[l_idx].mul_(1.0 - lr_eff * self.weight_decay)
                self.Ws[l_idx].sub_(step_W, alpha=lr_eff * shape_scale * 0.60 * res_gate)
                b_nes = gb + self.momentum * self.vb[l_idx]
                b_nrm = float(torch.linalg.norm(b_nes).item()) + 1e-6
                self.bs[l_idx].sub_(b_nes, alpha=lr_eff * min(1.0, 0.5 / b_nrm) * res_gate)
            else:
                if self.weight_decay > 0.0 and Qc is None:
                    self.Ws[l_idx].mul_(1.0 - lr_eff * self.weight_decay)
                self.Ws[l_idx].sub_(self.vW[l_idx], alpha=lr_eff)
                self.bs[l_idx].sub_(self.vb[l_idx], alpha=lr_eff)

            if l_idx > 0:
                G_cur = self.Gs[l_idx]
                dH_prev = dZ @ G_cur.T
                slope = self._act_slope_stabilized(zs[l_idx - 1])
                dZ = dH_prev * slope
                if self.balance_depth_gain:
                    # Compensación local exacta de ganancia de compuerta (evita atenuación 0.721^L!)
                    rms_slope = math.sqrt(float((slope * slope).mean().item()) + 1e-6)
                    comp = min(1.55, max(0.75, 1.0 / rms_slope))
                    dZ.mul_(comp)

        if self.feedback_mode == "local_inv" and (self.step_count % self.inv_refresh == 0):
            self._refresh_inverses_local()
        return loss_val


@torch.no_grad()
def eval_acc(model: Any, X: torch.Tensor, Y: torch.Tensor) -> float:
    return float((model.forward(X).argmax(dim=-1) == Y).float().mean().item())


@torch.no_grad()
def eval_mse(model: Any, X: torch.Tensor, Y: torch.Tensor) -> float:
    pred = model.forward(X)
    mse = float(((pred - Y) ** 2).mean().item())
    return mse if math.isfinite(mse) else 1e6


def run_7a_mnist_10layers() -> dict[str, Any]:
    X_tr, Y_tr, X_te, Y_te = load_mnist()
    dims = [784] + [192] * 9 + [10]
    seeds = [42, 77, 113]
    batch_size = 128
    wall_budget_s = 8.0
    comps = ["PWTP-DepthBal", "PWTP-v0.1", "AdamW-1e3", "SGD-Mom"]
    res_all: dict[str, list[dict[str, Any]]] = {c: [] for c in comps}

    print(f"\n=== BENCHMARK 7A · MNIST 10 capas SIN Norm ({wall_budget_s}s CPU, {len(seeds)} semillas) ===")
    for sd in seeds:
        shared = make_shared_init(dims, sd)
        models: dict[str, Any] = {
            "PWTP-DepthBal": WTPDepthBalanced(
                dims, sd, activation="leaky_relu", lr=0.022, momentum=0.88, weight_decay=2e-4,
                rank=24, lam_woodbury=0.22, sketch_every=16, feedback_mode="local_inv",
                inv_refresh=16, polar_step=False, two_sided_woodbury=True,
                adaptive_step_decay=0.0005, exact_cov_max_dim=0, grad_clip=3.0,
                balance_depth_gain=True, shared_init=shared,
            ),
            "PWTP-v0.1": WTPNetwork(
                dims, sd, activation="leaky_relu", lr=0.024, momentum=0.88, weight_decay=1e-4,
                rank=24, lam_woodbury=0.18, sketch_every=16, feedback_mode="local_inv",
                inv_refresh=16, polar_step=False, two_sided_woodbury=True,
                adaptive_step_decay=0.0005, exact_cov_max_dim=0, grad_clip=3.0, shared_init=shared,
            ),
            "AdamW-1e3": TorchBackpropModel(dims, sd, optimizer_name="adamw", activation="leaky_relu", lr=1e-3, shared_init=shared),
            "SGD-Mom": TorchBackpropModel(dims, sd, optimizer_name="sgd", activation="leaky_relu", lr=0.02, momentum=0.9, shared_init=shared),
        }
        n_tr = X_tr.shape[0]
        for name, net in models.items():
            g_shuf = torch.Generator().manual_seed(sd + 700)
            t0 = time.perf_counter()
            steps = 0
            while True:
                perm = torch.randperm(n_tr, generator=g_shuf)
                for i in range(0, n_tr - batch_size + 1, batch_size):
                    idx = perm[i : i + batch_size]
                    net.train_batch(X_tr[idx], Y_tr[idx])
                    steps += 1
                    if (time.perf_counter() - t0) >= wall_budget_s:
                        break
                if (time.perf_counter() - t0) >= wall_budget_s:
                    break
            train_s = time.perf_counter() - t0
            acc = eval_acc(net, X_te, Y_te)
            res_all[name].append({"acc": acc, "steps": steps, "ms_per_step": 1000.0 * train_s / max(1, steps)})

    summary: dict[str, Any] = {"dims": dims, "wall_budget_s": wall_budget_s, "models": {}}
    for name in comps:
        rows = res_all[name]
        s_row = {
            "acc": round(statistics.mean(r["acc"] for r in rows), 4),
            "acc_std": round(statistics.stdev(r["acc"] for r in rows), 4),
            "steps": round(statistics.mean(r["steps"] for r in rows), 1),
            "ms_per_step": round(statistics.mean(r["ms_per_step"] for r in rows), 2),
        }
        summary["models"][name] = s_row
        print(f"  {name:15s} | acc={s_row['acc']*100:.2f}% ± {s_row['acc_std']*100:.2f}% | {s_row['steps']:.0f} st ({s_row['ms_per_step']:.2f} ms/st)")
    return summary


def run_7b_deep_illcond_reg(depth: int) -> dict[str, Any]:
    dims = [64] + [96] * (depth - 1) + [16]
    ill_factors = [0.72 if (i % 2 == 0) else 1.38 for i in range(depth)]
    seeds = [100 + 23 * i for i in range(5)]
    comps = ["PWTP-RegBal", "PWTP-v0.1", "AdamW-1e3", "AdamW-3e3", "SGD-Mom"]
    res_all: dict[str, list[dict[str, Any]]] = {c: [] for c in comps}

    print(f"\n=== BENCHMARK 7B · Red Profunda {depth} capas mal condicionada (κ=1000, sin Norm, 5 semillas) ===")
    for sd in seeds:
        X_tr, Y_tr, X_te, Y_te = make_ill_conditioned_deep_dataset(sd, n_train=3072, n_test=1024, d_in=64, d_out=16, cond_number=1e3)
        shared = make_shared_init(dims, sd, init_scale=0.95, ill_cond_factors=ill_factors)
        models: dict[str, Any] = {
            "PWTP-RegBal": WTPDepthBalanced(
                dims, sd, task="regression", activation="leaky_relu",
                lr=0.016, momentum=0.82, weight_decay=0.06, rank=24, lam_woodbury=0.035,
                sketch_every=12, feedback_mode="local_inv", inv_refresh=12,
                polar_step=True, polar_iters=2, polar_cubic=False, two_sided_woodbury=False,
                adaptive_step_decay=0.012, exact_cov_max_dim=104, grad_clip=2.5,
                balance_depth_gain=True, shared_init=shared,
            ),
            "PWTP-v0.1": WTPNetwork(
                dims, sd, task="regression", activation="leaky_relu",
                lr=0.022, momentum=0.85, weight_decay=1e-4, rank=24, lam_woodbury=0.004,
                sketch_every=12, feedback_mode="local_inv", inv_refresh=12,
                polar_step=True, polar_iters=2, polar_cubic=False, two_sided_woodbury=False,
                adaptive_step_decay=0.003, exact_cov_max_dim=104, grad_clip=3.0, shared_init=shared,
            ),
            "AdamW-1e3": TorchBackpropModel(dims, sd, optimizer_name="adamw", task="regression", activation="leaky_relu", lr=1e-3, shared_init=shared),
            "AdamW-3e3": TorchBackpropModel(dims, sd, optimizer_name="adamw", task="regression", activation="leaky_relu", lr=3e-3, shared_init=shared),
            "SGD-Mom": TorchBackpropModel(dims, sd, optimizer_name="sgd", task="regression", activation="leaky_relu", lr=0.02, momentum=0.9, shared_init=shared),
        }
        n_tr = X_tr.shape[0]
        for name, net in models.items():
            g_shuf = torch.Generator().manual_seed(sd + 500)
            t0 = time.perf_counter()
            mse_ep5 = 1e6
            for ep in range(1, 26):
                perm = torch.randperm(n_tr, generator=g_shuf)
                for i in range(0, n_tr, 128):
                    idx = perm[i : i + 128]
                    net.train_batch(X_tr[idx], Y_tr[idx])
                if ep == 5:
                    mse_ep5 = eval_mse(net, X_te, Y_te)
            wall_s = time.perf_counter() - t0
            final_mse = eval_mse(net, X_te, Y_te)
            res_all[name].append({"ep5": mse_ep5, "final": final_mse, "wall_s": wall_s})

    summary: dict[str, Any] = {"depth": depth, "models": {}}
    for name in comps:
        rows = res_all[name]
        s_row = {
            "ep5": round(statistics.mean(r["ep5"] for r in rows), 5),
            "final": round(statistics.mean(r["final"] for r in rows), 5),
            "final_std": round(statistics.stdev(r["final"] for r in rows), 5),
            "wall_s": round(statistics.mean(r["wall_s"] for r in rows), 2),
        }
        summary["models"][name] = s_row
        print(f"  {name:15s} | ep5={s_row['ep5']:.4f} | final={s_row['final']:.4f} ± {s_row['final_std']:.4f} | wall={s_row['wall_s']:.2f}s")
    return summary


def main() -> None:
    out = {
        "bench7a_mnist_10layers": run_7a_mnist_10layers(),
        "bench7b_depth_12": run_7b_deep_illcond_reg(12),
        "bench7b_depth_16": run_7b_deep_illcond_reg(16),
    }
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "bench7_deep_refinement.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
