"""Benchmark 2 · MNIST Real (60.000 train / 10.000 test) en Tiempo Real de Reloj (MKL CPU).

Dos sub-experimentos sobre imágenes reales MNIST:
  2A. MLP Estándar `[784, 256, 256, 10]` (269.322 parámetros):
      Precisión en test a 1s, 2s, 4s, 8s reales de CPU y tras 5 épocas (`WTP`, `WTP-FwdOnly`,
      `AdamW-1e3`, `AdamW-3e3`, `SGD-Mom`, `DFA`, `Forward-Forward`).
  2B. Red Profunda de 10 capas `[784, 160×8, 10]` SIN BatchNorm ni LayerNorm ni residuales:
      comprueba si WTP supera a AdamW/SGD en profundidad real sobre píxeles reales.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wtp.baselines import DFANetwork, FFTorchNetwork, TorchBackpropModel
from wtp.datasets import load_fashion_mnist, load_mnist
from wtp.wtp_core import WTPNetwork, make_shared_init


@torch.no_grad()
def eval_acc(model: Any, X: torch.Tensor, Y: torch.Tensor, batch_size: int = 1000) -> float:
    hits = 0
    for i in range(0, X.shape[0], batch_size):
        pred = model.predict(X[i : i + batch_size])
        hits += int((pred == Y[i : i + batch_size]).sum().item())
    return hits / float(X.shape[0])


def run_mnist_suite(
    title: str,
    dims: list[int],
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    X_te: torch.Tensor,
    Y_te: torch.Tensor,
    *,
    n_seeds: int = 3,
    wall_budget_s: float = 6.0,
    batch_size: int = 128,
    include_ff: bool = True,
    ill_factors: list[float] | None = None,
) -> dict[str, Any]:
    seeds = [42 + 17 * i for i in range(n_seeds)]
    checkpoints = [1.0, 2.0, 4.0, wall_budget_s]
    comp_names = ["WTP", "WTP-FwdOnly", "AdamW-1e3", "AdamW-3e3", "SGD-Mom", "DFA"] + (["Forward-Forward"] if include_ff else [])
    per_model: dict[str, list[dict[str, Any]]] = {k: [] for k in comp_names}

    n_samples = X_tr.shape[0]
    for sd in seeds:
        shared = make_shared_init(dims, sd, init_scale=1.0, ill_cond_factors=ill_factors)
        models: dict[str, Any] = {
            "WTP": WTPNetwork(
                dims, sd, activation="leaky_relu", lr=0.028, momentum=0.88, weight_decay=1e-4,
                rank=20, lam_woodbury=0.15, sketch_every=20, feedback_mode="local_inv",
                inv_refresh=20, polar_step=False, two_sided_woodbury=True,
                adaptive_step_decay=0.0006, exact_cov_max_dim=0, grad_clip=4.0, shared_init=shared,
            ),
            "WTP-FwdOnly": WTPNetwork(
                dims, sd, activation="leaky_relu", lr=0.024, momentum=0.88, weight_decay=1e-4,
                rank=20, lam_woodbury=0.15, sketch_every=20, feedback_mode="forward_only",
                lam_inv=0.20, inv_refresh=20, polar_step=False, two_sided_woodbury=True,
                adaptive_step_decay=0.0006, exact_cov_max_dim=0, grad_clip=4.0, shared_init=shared,
            ),
            "AdamW-1e3": TorchBackpropModel(dims, sd, optimizer_name="adamw", activation="leaky_relu", lr=1e-3, shared_init=shared),
            "AdamW-3e3": TorchBackpropModel(dims, sd, optimizer_name="adamw", activation="leaky_relu", lr=3e-3, shared_init=shared),
            "SGD-Mom": TorchBackpropModel(dims, sd, optimizer_name="sgd", activation="leaky_relu", lr=0.02, momentum=0.9, shared_init=shared),
            "DFA": DFANetwork(dims, sd, activation="leaky_relu", lr=0.02, momentum=0.9, shared_init=shared),
        }
        if include_ff:
            models["Forward-Forward"] = FFTorchNetwork(dims, sd, lr=0.03, theta=2.0, label_scale=2.5)

        for name, net in models.items():
            g_shuf = torch.Generator().manual_seed(sd + 999)
            t_train = 0.0
            ck_acc: dict[str, float] = {}
            next_ck = 0
            steps = 0
            epochs_done = 0
            acc_ep1 = 0.0

            while t_train < wall_budget_s:
                perm = torch.randperm(n_samples, generator=g_shuf)
                for i in range(0, n_samples, batch_size):
                    idx = perm[i : i + batch_size]
                    xb, yb = X_tr[idx], Y_tr[idx]
                    ts = time.perf_counter()
                    net.train_batch(xb, yb)
                    t_train += time.perf_counter() - ts
                    steps += 1
                    while next_ck < len(checkpoints) and t_train >= checkpoints[next_ck]:
                        # Evaluar FUERA del cronómetro de entrenamiento para máxima justicia
                        ck_acc[f"t_{checkpoints[next_ck]:.0f}s"] = eval_acc(net, X_te, Y_te)
                        next_ck += 1
                    if t_train >= wall_budget_s:
                        break
                epochs_done += 1
                if epochs_done == 1:
                    acc_ep1 = eval_acc(net, X_te, Y_te)

            final_acc = eval_acc(net, X_te, Y_te)
            for ck in checkpoints:
                ck_acc.setdefault(f"t_{ck:.0f}s", final_acc)
            per_model[name].append({
                "checkpoints": ck_acc,
                "acc_ep1": acc_ep1,
                "final_acc": final_acc,
                "steps_in_budget": steps,
                "ms_per_step": round(t_train * 1000.0 / max(1, steps), 3),
                "params": net.param_count(),
            })

    summary: dict[str, Any] = {"title": title, "dims": dims, "wall_budget_s": wall_budget_s, "n_seeds": n_seeds, "models": {}}
    print(f"\n=== BENCHMARK 2 · {title} (budget={wall_budget_s}s CPU, {n_seeds} semillas) ===")
    for name, rows in per_model.items():
        cks = {
            f"t_{ck:.0f}s": round(statistics.mean(r["checkpoints"][f"t_{ck:.0f}s"] for r in rows), 4)
            for ck in checkpoints
        }
        s_row = {
            "checkpoints": cks,
            "acc_ep1": round(statistics.mean(r["acc_ep1"] for r in rows), 4),
            "final_acc": round(statistics.mean(r["final_acc"] for r in rows), 4),
            "final_std": round(statistics.stdev(r["final_acc"] for r in rows), 4) if len(rows) > 1 else 0.0,
            "steps_in_budget": round(statistics.mean(r["steps_in_budget"] for r in rows), 1),
            "ms_per_step": round(statistics.mean(r["ms_per_step"] for r in rows), 3),
            "params": rows[0]["params"],
        }
        summary["models"][name] = s_row
        ck_str = " | ".join(f"{k}={v:.4f}" for k, v in cks.items())
        print(
            f"  {name:15s} | {ck_str} | ep1={s_row['acc_ep1']:.4f} | "
            f"{s_row['ms_per_step']:5.2f} ms/step | steps={s_row['steps_in_budget']:.0f}"
        )
    return summary


def main() -> None:
    print("Descargando / cargando MNIST real (60.000 train / 10.000 test)...")
    X_tr, Y_tr, X_te, Y_te = load_mnist()
    print(f"MNIST listo: X_tr={tuple(X_tr.shape)}, X_te={tuple(X_te.shape)}")

    print("Descargando / cargando Fashion-MNIST real (60.000 train / 10.000 test)...")
    FX_tr, FY_tr, FX_te, FY_te = load_fashion_mnist()
    print(f"Fashion-MNIST listo: X_tr={tuple(FX_tr.shape)}, X_te={tuple(FX_te.shape)}")

    out = {
        "mnist_3layer_256": run_mnist_suite(
            "MNIST 3-capas [784,256,256,10]", [784, 256, 256, 10], X_tr, Y_tr, X_te, Y_te,
            n_seeds=3, wall_budget_s=6.0, include_ff=True,
        ),
        "fashion_mnist_3layer_256": run_mnist_suite(
            "Fashion-MNIST 3-capas [784,256,256,10]", [784, 256, 256, 10], FX_tr, FY_tr, FX_te, FY_te,
            n_seeds=3, wall_budget_s=6.0, include_ff=False,
        ),
        "mnist_10layer_deep_illcond": run_mnist_suite(
            "MNIST 10-capas Profunda sin Norm [784,160x8,10]",
            [784] + [160] * 8 + [10], X_tr, Y_tr, X_te, Y_te,
            n_seeds=3, wall_budget_s=8.0, include_ff=False,
            ill_factors=[0.70 if (i % 2 == 0) else 1.42 for i in range(9)],
        ),
    }
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "bench2_mnist.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
