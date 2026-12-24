"""Benchmark 4 · Modelado de Lenguaje Real en WikiText-2 (Perplejidad y Precisión vs Tiempo de Reloj CPU).

Predicción del siguiente carácter sobre texto real de WikiText-2 (`60.000` contextos de entrenamiento,
`12.000` contextos de validación, ventana 8 caracteres -> vocabulario 65, MLP `[520, 256, 256, 65]` = 215.873 params).
Compara `WTP` (0 backprop) vs `AdamW` oficial vs `SGD-Mom` oficial vs `DFA` con presupuesto
estricto de tiempo real de CPU (`10s`), reportando honestamente dónde gana WTP y dónde gana AdamW.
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

from wtp.baselines import DFANetwork, TorchBackpropModel
from wtp.datasets import load_wikitext2_chars
from wtp.wtp_core import WTPNetwork, make_shared_init


@torch.no_grad()
def eval_lm(model: Any, X: torch.Tensor, Y: torch.Tensor, batch_size: int = 1024) -> tuple[float, float, float]:
    tot_loss = 0.0
    hits = 0
    n = X.shape[0]
    for i in range(0, n, batch_size):
        xb = X[i : i + batch_size]
        yb = Y[i : i + batch_size]
        lg = model.forward(xb)
        tot_loss += float(F.cross_entropy(lg, yb, reduction="sum").item())
        hits += int((lg.argmax(dim=-1) == yb).sum().item())
    ce = tot_loss / float(n)
    ppl = math.exp(min(20.0, ce))
    return ce, ppl, hits / float(n)


def main() -> None:
    print("Cargando WikiText-2 real (60.000 contextos train / 12.000 val)...")
    X_tr, Y_tr, X_va, Y_va, V = load_wikitext2_chars(seq_len=8)
    dims = [X_tr.shape[1], 256, 256, V]
    print(f"WikiText-2 listo: dims={dims}, train={X_tr.shape[0]}, val={X_va.shape[0]}")

    seeds = [42, 77, 105]
    wall_budget_s = 10.0
    checkpoints = [2.0, 5.0, 10.0]
    batch_size = 256
    comps = ["WTP", "WTP-FwdOnly", "AdamW-1e3", "AdamW-3e3", "SGD-Mom", "DFA"]
    per_model: dict[str, list[dict[str, Any]]] = {c: [] for c in comps}

    n_samples = X_tr.shape[0]
    for sd in seeds:
        shared = make_shared_init(dims, sd)
        models: dict[str, Any] = {
            "WTP": WTPNetwork(
                dims, sd, activation="leaky_relu", lr=0.045, momentum=0.88, weight_decay=1e-4,
                rank=20, lam_woodbury=0.20, sketch_every=20, feedback_mode="local_inv",
                inv_refresh=20, polar_step=False, two_sided_woodbury=True,
                adaptive_step_decay=0.0004, exact_cov_max_dim=0, grad_clip=4.0, shared_init=shared,
            ),
            "WTP-FwdOnly": WTPNetwork(
                dims, sd, activation="leaky_relu", lr=0.040, momentum=0.88, weight_decay=1e-4,
                rank=20, lam_woodbury=0.20, sketch_every=20, feedback_mode="forward_only",
                lam_inv=0.22, inv_refresh=20, polar_step=False, two_sided_woodbury=True,
                adaptive_step_decay=0.0004, exact_cov_max_dim=0, grad_clip=4.0, shared_init=shared,
            ),
            "AdamW-1e3": TorchBackpropModel(dims, sd, optimizer_name="adamw", activation="leaky_relu", lr=1e-3, shared_init=shared),
            "AdamW-3e3": TorchBackpropModel(dims, sd, optimizer_name="adamw", activation="leaky_relu", lr=3e-3, shared_init=shared),
            "SGD-Mom": TorchBackpropModel(dims, sd, optimizer_name="sgd", activation="leaky_relu", lr=0.03, momentum=0.9, shared_init=shared),
            "DFA": DFANetwork(dims, sd, activation="leaky_relu", lr=0.03, momentum=0.9, shared_init=shared),
        }

        for name, net in models.items():
            g_shuf = torch.Generator().manual_seed(sd + 700)
            t_train = 0.0
            ck_ppl: dict[str, float] = {}
            next_ck = 0
            steps = 0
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
                        _, ppl_c, _ = eval_lm(net, X_va, Y_va)
                        ck_ppl[f"ppl_{checkpoints[next_ck]:.0f}s"] = ppl_c
                        next_ck += 1
                    if t_train >= wall_budget_s:
                        break
            ce_f, ppl_f, acc_f = eval_lm(net, X_va, Y_va)
            for ck in checkpoints:
                ck_ppl.setdefault(f"ppl_{ck:.0f}s", ppl_f)
            per_model[name].append({
                "checkpoints": ck_ppl,
                "val_ce": ce_f,
                "val_ppl": ppl_f,
                "val_acc": acc_f,
                "steps": steps,
                "ms_per_step": round(t_train * 1000.0 / max(1, steps), 3),
                "params": net.param_count(),
            })

    summary: dict[str, Any] = {"dims": dims, "wall_budget_s": wall_budget_s, "n_seeds": len(seeds), "models": {}}
    print(f"\n=== BENCHMARK 4 · WikiText-2 Language Modeling (budget={wall_budget_s}s CPU, {len(seeds)} semillas) ===")
    for name in comps:
        rows = per_model[name]
        cks = {f"ppl_{ck:.0f}s": round(statistics.mean(r["checkpoints"][f"ppl_{ck:.0f}s"] for r in rows), 3) for ck in checkpoints}
        s_row = {
            "checkpoints": cks,
            "val_ppl": round(statistics.mean(r["val_ppl"] for r in rows), 3),
            "val_ppl_std": round(statistics.stdev(r["val_ppl"] for r in rows), 3) if len(rows) > 1 else 0.0,
            "val_acc": round(statistics.mean(r["val_acc"] for r in rows), 4),
            "steps": round(statistics.mean(r["steps"] for r in rows), 1),
            "ms_per_step": round(statistics.mean(r["ms_per_step"] for r in rows), 3),
            "params": rows[0]["params"],
        }
        summary["models"][name] = s_row
        ck_s = " | ".join(f"{k}={v:.2f}" for k, v in cks.items())
        print(f"  {name:12s} | {ck_s} | acc={s_row['val_acc']:.4f} | {s_row['ms_per_step']:5.2f} ms/step | steps={s_row['steps']:.0f}")

    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "bench4_wikitext2_lm.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
