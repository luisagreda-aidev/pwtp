"""Benchmark 6 · CNN 2D REAL en CIFAR-10 (50k/10k RGB 3x32x32) + Split-CIFAR-10 (0 Replay).

Compara en IGUALDAD exacta de arquitectura (`Conv 3->24->48->64 + FC 1024->128->10`, 171K parámetros),
pesos iniciales byte-idénticos y SEGUNDOS REALES DE RELOJ en CPU MKL:
  6A. CIFAR-10 real (50.000 entrenamiento / 10.000 test RGB, 20.0s reloj CPU, 3 semillas):
      `PWTP-CNN` (0 backprop) vs `AdamW-1e3` vs `AdamW-3e3` vs `SGD-Mom`.
  6B. REAL Split-CIFAR-10 Class-Incremental (5 tareas x 2 clases RGB reales, cabeza única de 10 clases,
      misma pérdida Cross-Entropy estándar de 10 clases para TODOS, 0 replay, 3 semillas):
      `PWTP-CNN` (consolidación ortogonal `Q_cons` en Conv2d y FC) vs `AdamW+EWC` vs `AdamW` vs `SGD-Mom`.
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

from wtp.datasets import load_cifar10
from wtp.wtp_cnn import PWTPConvNet, TorchConvNet, make_shared_cnn_init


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
def eval_acc(model: Any, X: torch.Tensor, Y: torch.Tensor, batch_size: int = 256) -> float:
    correct = 0
    total = 0
    for s in range(0, X.shape[0], batch_size):
        pred = model.forward(X[s : s + batch_size]).argmax(dim=-1)
        correct += int((pred == Y[s : s + batch_size]).sum().item())
        total += int(pred.numel())
    return correct / max(1, total)


def run_6a_cifar10_wallclock(X_tr: torch.Tensor, Y_tr: torch.Tensor, X_te: torch.Tensor, Y_te: torch.Tensor) -> dict[str, Any]:
    seeds = [42, 77, 113]
    batch_size = 64
    wall_budget_s = 20.0
    checkpoints = [5.0, 10.0, 15.0, 20.0]
    comps = ["PWTP-CNN", "AdamW-1e3", "AdamW-3e3", "SGD-Mom"]
    res_all: dict[str, list[dict[str, Any]]] = {c: [] for c in comps}

    print(f"\n=== BENCHMARK 6A · CNN 2D REAL en CIFAR-10 (50k/10k RGB 3x32x32, {wall_budget_s}s CPU, {len(seeds)} semillas) ===")
    for sd in seeds:
        shared = make_shared_cnn_init(3, (24, 48, 64), 128, 10, 32, seed=sd)
        models: dict[str, Any] = {
            "PWTP-CNN": PWTPConvNet(
                3, (24, 48, 64), 128, 10, 32, seed=sd,
                lr_conv=0.022, lr_fc=0.024, momentum=0.90, weight_decay=0.01,
                rank=24, lam_woodbury=0.22, sketch_every=16, inv_refresh=10,
                adaptive_step_decay=0.001, polar_step=True, shared_init=shared,
            ),
            "AdamW-1e3": TorchConvNet(3, (24, 48, 64), 128, 10, 32, seed=sd, optimizer_name="adamw", lr=1e-3, shared_init=shared),
            "AdamW-3e3": TorchConvNet(3, (24, 48, 64), 128, 10, 32, seed=sd, optimizer_name="adamw", lr=3e-3, shared_init=shared),
            "SGD-Mom": TorchConvNet(3, (24, 48, 64), 128, 10, 32, seed=sd, optimizer_name="sgd", lr=0.02, shared_init=shared),
        }

        n_tr = X_tr.shape[0]
        for name, net in models.items():
            g_shuf = torch.Generator().manual_seed(sd + 600)
            t0 = time.perf_counter()
            steps = 0
            eval_overhead = 0.0
            ck_acc: dict[str, float] = {}
            ck_idx = 0
            while True:
                perm = torch.randperm(n_tr, generator=g_shuf)
                for i in range(0, n_tr - batch_size + 1, batch_size):
                    idx = perm[i : i + batch_size]
                    net.train_batch(X_tr[idx], Y_tr[idx])
                    steps += 1
                    train_elapsed = time.perf_counter() - t0 - eval_overhead
                    if ck_idx < len(checkpoints) and train_elapsed >= checkpoints[ck_idx]:
                        te0 = time.perf_counter()
                        acc_c = eval_acc(net, X_te[:2500], Y_te[:2500])
                        eval_overhead += time.perf_counter() - te0
                        while ck_idx < len(checkpoints) and train_elapsed >= checkpoints[ck_idx]:
                            ck_acc[f"{int(checkpoints[ck_idx])}s"] = acc_c
                            ck_idx += 1
                    if train_elapsed >= wall_budget_s:
                        break
                if (time.perf_counter() - t0 - eval_overhead) >= wall_budget_s:
                    break
            train_s = time.perf_counter() - t0 - eval_overhead
            final_acc = eval_acc(net, X_te, Y_te)
            for c in checkpoints:
                ck_acc.setdefault(f"{int(c)}s", final_acc)
            res_all[name].append({
                "final_acc": final_acc,
                "ck_acc": ck_acc,
                "steps": steps,
                "ms_per_step": 1000.0 * train_s / max(1, steps),
                "params": net.param_count(),
            })

    summary: dict[str, Any] = {
        "arch": "Conv2d(3->24->48->64, 3x3) + FC(1024->128->10)",
        "wall_budget_s": wall_budget_s,
        "n_seeds": len(seeds),
        "models": {},
    }
    for name in comps:
        rows = res_all[name]
        s_row = {
            "final_acc": round(statistics.mean(r["final_acc"] for r in rows), 4),
            "final_acc_std": round(statistics.stdev(r["final_acc"] for r in rows), 4) if len(rows) > 1 else 0.0,
            "ck_acc": {k: round(statistics.mean(r["ck_acc"][k] for r in rows), 4) for k in rows[0]["ck_acc"]},
            "steps": round(statistics.mean(r["steps"] for r in rows), 1),
            "ms_per_step": round(statistics.mean(r["ms_per_step"] for r in rows), 2),
            "params": rows[0]["params"],
        }
        summary["models"][name] = s_row
        ck_str = " ".join(f"{k}:{v*100:.1f}%" for k, v in s_row["ck_acc"].items())
        print(
            f"  {name:12s} | {ck_str} | final={s_row['final_acc']*100:.2f}% ± {s_row['final_acc_std']*100:.2f}% "
            f"| {s_row['steps']:.0f} st ({s_row['ms_per_step']:.2f} ms/st)"
        )
    return summary


def run_6b_split_cifar10(X_tr: torch.Tensor, Y_tr: torch.Tensor, X_te: torch.Tensor, Y_te: torch.Tensor) -> dict[str, Any]:
    tasks = []
    for t in range(5):
        c0, c1 = 2 * t, 2 * t + 1
        m_tr = (Y_tr == c0) | (Y_tr == c1)
        m_te = (Y_te == c0) | (Y_te == c1)
        tasks.append((X_tr[m_tr][:2500], Y_tr[m_tr][:2500], X_te[m_te], Y_te[m_te]))

    seeds = [42, 77, 113]
    batch_size = 64
    epochs_per_task = 3
    comps = ["PWTP-CNN", "AdamW+EWC", "AdamW", "SGD-Mom"]
    res_all: dict[str, list[dict[str, Any]]] = {c: [] for c in comps}

    print(f"\n=== BENCHMARK 6B · REAL Split-CIFAR-10 Class-Incremental (5 tareas x 2 clases RGB, 0 replay, {len(seeds)} semillas) ===")
    for sd in seeds:
        shared = make_shared_cnn_init(3, (24, 48, 64), 128, 10, 32, seed=sd)
        models: dict[str, Any] = {
            "PWTP-CNN": PWTPConvNet(
                3, (24, 48, 64), 128, 10, 32, seed=sd,
                lr_conv=0.018, lr_fc=0.022, momentum=0.88, weight_decay=0.0,
                rank=24, lam_woodbury=0.22, sketch_every=16, inv_refresh=10,
                adaptive_step_decay=0.0, polar_step=True, shared_init=shared,
            ),
            "AdamW+EWC": TorchConvNet(3, (24, 48, 64), 128, 10, 32, seed=sd, optimizer_name="adamw", lr=1e-3, ewc_lambda=800.0, shared_init=shared),
            "AdamW": TorchConvNet(3, (24, 48, 64), 128, 10, 32, seed=sd, optimizer_name="adamw", lr=1e-3, shared_init=shared),
            "SGD-Mom": TorchConvNet(3, (24, 48, 64), 128, 10, 32, seed=sd, optimizer_name="sgd", lr=0.015, shared_init=shared),
        }

        for name, net in models.items():
            t0 = time.perf_counter()
            just_after: list[float] = []
            g_shuf = torch.Generator().manual_seed(sd + 303)
            for t_idx, (Xt, Yt, Xv, Yv) in enumerate(tasks):
                n_t = Xt.shape[0]
                for _ in range(epochs_per_task):
                    perm = torch.randperm(n_t, generator=g_shuf)
                    for i in range(0, n_t - batch_size + 1, batch_size):
                        idx = perm[i : i + batch_size]
                        net.train_batch(Xt[idx], Yt[idx])
                just_after.append(eval_acc(net, Xv, Yv))
                if name == "PWTP-CNN":
                    net.consolidate(Xt[:256], energy_threshold=0.92, max_rank_frac=0.75)
                elif name == "AdamW+EWC":
                    net.consolidate_ewc(Xt[:256], Yt[:256])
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

    summary: dict[str, Any] = {"n_seeds": len(seeds), "models": {}, "paired_lcb95": {}}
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
            f"  {name:12s} | ACC={s_row['acc_avg']*100:.2f}% ± {s_row['acc_std']*100:.2f}% | "
            f"BWT={s_row['bwt']*100:+.2f}pp | T1_ret={s_row['t1_ret']*100:.1f}% | T5={s_row['t5_acc']*100:.1f}% | wall={s_row['wall_s']:.1f}s"
        )

    for other in comps:
        if other == "PWTP-CNN":
            continue
        diffs = [a["acc_avg"] - b["acc_avg"] for a, b in zip(res_all["PWTP-CNN"], res_all[other])]
        summary["paired_lcb95"][f"PWTP_CNN_minus_{other}"] = paired_lcb95(diffs)
    print("  Paired LCB95:", {k: (v["mean_diff"], v["lcb95"]) for k, v in summary["paired_lcb95"].items()})
    return summary


def main() -> None:
    print("Cargando CIFAR-10 real (descarga ~170 MB si no está en caché local)...")
    X_tr, Y_tr, X_te, Y_te = load_cifar10()
    print(f"CIFAR-10 listo: train={tuple(X_tr.shape)}, test={tuple(X_te.shape)}")
    out = {
        "bench6a_cifar10_wallclock": run_6a_cifar10_wallclock(X_tr, Y_tr, X_te, Y_te),
        "bench6b_split_cifar10": run_6b_split_cifar10(X_tr, Y_tr, X_te, Y_te),
    }
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "bench6_cnn_cifar10.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
