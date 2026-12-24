"""Benchmark 3 · REAL Split-MNIST Class-Incremental (`{0,1} → {2,3} → {4,5} → {6,7} → {8,9}`, 0 Replay!).

El estándar de oro del aprendizaje continuo en visión real (60.000 train / 10.000 test MNIST reales):
  - 5 tareas secuenciales × 2 dígitos reales por tarea en UNA ÚNICA cabeza de 10 clases.
  - Al pasar a la tarea `t`, NINGÚN dígito de tareas anteriores `0..t-1` vuelve a verse (0 replay!).
  - Compara: `WTP` (0 backprop + consolidación ortogonal `Q_cons`), `AdamW`, `AdamW+EWC`, `SGD-Mom`,
    `DFA` y `Forward-Forward` sobre 5 semillas independientes con `LCB95` bootstrap pareado.
"""

from __future__ import annotations

import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wtp.baselines import DFANetwork, FFTorchNetwork, TorchAdamWEWC, TorchBackpropModel
from wtp.datasets import load_mnist
from wtp.wtp_core import WTPNetwork, make_shared_init


def paired_lcb95(diffs: list[float], n_boot: int = 2000, seed: int = 2026) -> dict[str, float]:
    n = len(diffs)
    mean_d = sum(diffs) / max(1, n)
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {
        "mean_diff": round(mean_d, 4),
        "lcb95": round(boots[int(0.05 * n_boot)], 4),
        "ucb95": round(boots[int(0.95 * n_boot)], 4),
    }


@torch.no_grad()
def eval_acc(model: Any, X: torch.Tensor, Y: torch.Tensor) -> float:
    pred = model.predict(X)
    return float((pred == Y).float().mean().item())


def main() -> None:
    X_tr, Y_tr, X_te, Y_te = load_mnist()
    # Particionar en 5 tareas disjuntas de 2 dígitos reales cada una
    tasks = []
    for t in range(5):
        c0, c1 = 2 * t, 2 * t + 1
        m_tr = (Y_tr == c0) | (Y_tr == c1)
        m_te = (Y_te == c0) | (Y_te == c1)
        # Usar 4000 muestras/tarea de entrenamiento (20k total real) y TODO el test real (~2000/tarea = 10k)
        tasks.append((X_tr[m_tr][:4000], Y_tr[m_tr][:4000], X_te[m_te], Y_te[m_te]))

    dims = [784, 384, 384, 10]
    seeds = [42, 59, 76, 93, 110]
    batch_size = 128
    epochs_per_task = 4
    comps = ["WTP", "AdamW+EWC", "AdamW", "SGD-Mom", "DFA", "Forward-Forward"]
    res_all: dict[str, list[dict[str, Any]]] = {c: [] for c in comps}

    print(f"=== BENCHMARK 3 · REAL Split-MNIST Class-Incremental (5 tareas x 2 dígitos, 0 replay, {len(seeds)} semillas) ===")
    for sd in seeds:
        shared = make_shared_init(dims, sd)
        models: dict[str, Any] = {
            "WTP": WTPNetwork(
                dims, sd, activation="leaky_relu", lr=0.045, momentum=0.82, weight_decay=0.0,
                rank=24, lam_woodbury=0.18, sketch_every=16, feedback_mode="local_inv",
                inv_refresh=16, polar_step=False, two_sided_woodbury=True,
                adaptive_step_decay=0.0, exact_cov_max_dim=0, grad_clip=3.0, shared_init=shared,
            ),
            "AdamW+EWC": TorchAdamWEWC(dims, sd, activation="leaky_relu", lr=1e-3, ewc_lambda=800.0, shared_init=shared),
            "AdamW": TorchBackpropModel(dims, sd, optimizer_name="adamw", activation="leaky_relu", lr=1e-3, shared_init=shared),
            "SGD-Mom": TorchBackpropModel(dims, sd, optimizer_name="sgd", activation="leaky_relu", lr=0.02, momentum=0.9, shared_init=shared),
            "DFA": DFANetwork(dims, sd, activation="leaky_relu", lr=0.02, momentum=0.9, shared_init=shared),
            "Forward-Forward": FFTorchNetwork(dims, sd, lr=0.03, theta=2.0, label_scale=2.5),
        }

        for name, net in models.items():
            t0 = time.perf_counter()
            just_after: list[float] = []
            g_shuf = torch.Generator().manual_seed(sd + 303)
            for t_idx, (Xt, Yt, Xv, Yv) in enumerate(tasks):
                n_t = Xt.shape[0]
                for _ in range(epochs_per_task):
                    perm = torch.randperm(n_t, generator=g_shuf)
                    for i in range(0, n_t, batch_size):
                        idx = perm[i : i + batch_size]
                        net.train_batch(Xt[idx], Yt[idx])
                just_after.append(eval_acc(net, Xv, Yv))
                # Consolidación sin replay (solo 512 ejemplos del fin de la tarea actual, luego descartados!)
                if name == "WTP":
                    net.consolidate(Xt[:512], energy_threshold=0.93, max_rank_frac=0.78)
                else:
                    net.consolidate(Xt[:512])
            wall_s = time.perf_counter() - t0
            finals = [eval_acc(net, Xv, Yv) for _, _, Xv, Yv in tasks]
            bwt = sum(finals[i] - just_after[i] for i in range(4)) / 4.0
            res_all[name].append({
                "acc_avg": sum(finals) / 5.0,
                "bwt": bwt,
                "t1_ret": finals[0],
                "t5_acc": finals[4],
                "per_task": [round(v, 4) for v in finals],
                "wall_s": wall_s,
            })

    summary: dict[str, Any] = {"n_seeds": len(seeds), "dims": dims, "models": {}, "paired_lcb95": {}}
    for name in comps:
        rows = res_all[name]
        s_row = {
            "acc_avg": round(statistics.mean(r["acc_avg"] for r in rows), 4),
            "acc_std": round(statistics.stdev(r["acc_avg"] for r in rows), 4) if len(rows) > 1 else 0.0,
            "bwt": round(statistics.mean(r["bwt"] for r in rows), 4),
            "t1_ret": round(statistics.mean(r["t1_ret"] for r in rows), 4),
            "t5_acc": round(statistics.mean(r["t5_acc"] for r in rows), 4),
            "wall_s": round(statistics.mean(r["wall_s"] for r in rows), 2),
        }
        summary["models"][name] = s_row
        print(
            f"  {name:15s} | ACC={s_row['acc_avg']:.4f} ± {s_row['acc_std']:.4f} | "
            f"BWT={s_row['bwt']:+.4f} | T1_ret={s_row['t1_ret']:.4f} | T5={s_row['t5_acc']:.4f} | wall={s_row['wall_s']:.2f}s"
        )

    for other in comps:
        if other == "WTP":
            continue
        diffs = [a["acc_avg"] - b["acc_avg"] for a, b in zip(res_all["WTP"], res_all[other])]
        summary["paired_lcb95"][f"WTP_minus_{other}"] = paired_lcb95(diffs)
    print("  Paired LCB95 (WTP - rival):", {k: (v["mean_diff"], v["lcb95"]) for k, v in summary["paired_lcb95"].items()})

    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "bench3_split_mnist.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
