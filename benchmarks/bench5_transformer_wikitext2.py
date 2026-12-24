"""Benchmark 5 · Transformer Causal Multi-Cabeza REAL (WikiText-2 Wall-Clock + Continual LM 0 Replay).

Compara en IGUALDAD exacta de arquitectura (`2 capas, d_model=96, H=4, d_ff=256, seq_len=32`),
pesos iniciales byte-idénticos y SEGUNDOS REALES DE RELOJ en CPU MKL:
  5A. WikiText-2 real (perplejidad de validación y precisión vs segundos de reloj: 2s, 4s, 8s, 12s).
  5B. Aprendizaje Continuo de Dominios de Lenguaje (0 replay):
      Dominio A = Prosa real de Wikipedia (WikiText-2) -> Consolidación sin replay ->
      Dominio B = Código Python real (stdlib local).
      Mide retención en A (`ppl_A`), plasticidad en B (`ppl_B`) y media geométrica `sqrt(ppl_A * ppl_B)`.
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

from wtp.datasets import load_continual_lm_domains, load_wikitext2_sequences
from wtp.wtp_transformer import PWTPTransformer, TorchCausalTransformer, make_shared_transformer_init


@torch.no_grad()
def eval_lm(model: Any, X: torch.Tensor, Y: torch.Tensor, batch_size: int = 128) -> tuple[float, float]:
    total_loss = 0.0
    total_correct = 0
    total_toks = 0
    n = X.shape[0]
    for s in range(0, n, batch_size):
        xb = X[s : s + batch_size]
        yb = Y[s : s + batch_size]
        logits = model.forward(xb)
        V = logits.shape[-1]
        loss = float(F.cross_entropy(logits.reshape(-1, V), yb.reshape(-1), reduction="sum").item())
        total_loss += loss
        total_correct += int((logits.argmax(dim=-1) == yb).sum().item())
        total_toks += int(yb.numel())
    mean_loss = total_loss / max(1, total_toks)
    ppl = math.exp(min(20.0, mean_loss))
    acc = total_correct / max(1, total_toks)
    return ppl, acc


def run_5a_wikitext2_wallclock() -> dict[str, Any]:
    seq_len = 32
    X_tr, Y_tr, X_va, Y_va, V = load_wikitext2_sequences(seq_len=seq_len, max_train_seqs=14_000, max_val_seqs=1_024, stride=16)
    d_model, n_heads, d_ff, n_layers = 96, 4, 256, 2
    seeds = [42, 77, 113]
    batch_size = 64
    wall_budget_s = 12.0
    checkpoints = [2.0, 4.0, 8.0, 12.0]

    comps = ["PWTP-Transformer", "AdamW-1e3", "AdamW-3e3", "SGD-Mom"]
    res_all: dict[str, list[dict[str, Any]]] = {c: [] for c in comps}

    print(f"\n=== BENCHMARK 5A · Transformer Causal Multi-Cabeza REAL en WikiText-2 (T={seq_len}, V={V}, {wall_budget_s}s CPU, {len(seeds)} semillas) ===")
    for sd in seeds:
        shared = make_shared_transformer_init(V, seq_len, d_model, n_heads, d_ff, n_layers, sd)
        models: dict[str, Any] = {
            "PWTP-Transformer": PWTPTransformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd,
                lr=0.038, lr_emb=0.50, momentum=0.90, weight_decay=0.01,
                rank=16, lam_woodbury=0.25, sketch_every=16, inv_refresh=8,
                adaptive_step_decay=0.001, polar_step=True, polar_cubic=False, shared_init=shared,
            ),
            "AdamW-1e3": TorchCausalTransformer(V, seq_len, d_model, n_heads, d_ff, n_layers, sd, optimizer_name="adamw", lr=1e-3, shared_init=shared),
            "AdamW-3e3": TorchCausalTransformer(V, seq_len, d_model, n_heads, d_ff, n_layers, sd, optimizer_name="adamw", lr=3e-3, shared_init=shared),
            "SGD-Mom": TorchCausalTransformer(V, seq_len, d_model, n_heads, d_ff, n_layers, sd, optimizer_name="sgd", lr=0.18, shared_init=shared),
        }

        n_tr = X_tr.shape[0]
        for name, net in models.items():
            g_shuf = torch.Generator().manual_seed(sd + 900)
            t0 = time.perf_counter()
            steps = 0
            eval_overhead = 0.0
            ck_ppl: dict[str, float] = {}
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
                        ppl_c, _ = eval_lm(net, X_va, Y_va)
                        eval_overhead += time.perf_counter() - te0
                        while ck_idx < len(checkpoints) and train_elapsed >= checkpoints[ck_idx]:
                            ck_ppl[f"{int(checkpoints[ck_idx])}s"] = ppl_c
                            ck_idx += 1
                    if train_elapsed >= wall_budget_s:
                        break
                if (time.perf_counter() - t0 - eval_overhead) >= wall_budget_s:
                    break
            train_s = time.perf_counter() - t0 - eval_overhead
            final_ppl, final_acc = eval_lm(net, X_va, Y_va)
            for c in checkpoints:
                ck_ppl.setdefault(f"{int(c)}s", final_ppl)
            res_all[name].append({
                "final_ppl": final_ppl,
                "final_acc": final_acc,
                "ck_ppl": ck_ppl,
                "steps": steps,
                "ms_per_step": 1000.0 * train_s / max(1, steps),
                "params": net.param_count(),
            })

    summary: dict[str, Any] = {
        "arch": f"CausalTransformer({n_layers}L, d={d_model}, H={n_heads}, d_ff={d_ff}, T={seq_len}, V={V})",
        "wall_budget_s": wall_budget_s,
        "n_seeds": len(seeds),
        "models": {},
    }
    for name in comps:
        rows = res_all[name]
        s_row = {
            "final_ppl": round(statistics.mean(r["final_ppl"] for r in rows), 3),
            "final_ppl_std": round(statistics.stdev(r["final_ppl"] for r in rows), 3) if len(rows) > 1 else 0.0,
            "final_acc": round(statistics.mean(r["final_acc"] for r in rows), 4),
            "ck_ppl": {k: round(statistics.mean(r["ck_ppl"][k] for r in rows), 3) for k in rows[0]["ck_ppl"]},
            "steps": round(statistics.mean(r["steps"] for r in rows), 1),
            "ms_per_step": round(statistics.mean(r["ms_per_step"] for r in rows), 2),
            "params": rows[0]["params"],
        }
        summary["models"][name] = s_row
        ck_str = " ".join(f"{k}:{v:.2f}" for k, v in s_row["ck_ppl"].items())
        print(
            f"  {name:18s} | {ck_str} | final={s_row['final_ppl']:.3f} ± {s_row['final_ppl_std']:.3f} "
            f"| acc={s_row['final_acc']*100:.2f}% | {s_row['steps']:.0f} st ({s_row['ms_per_step']:.2f} ms/st)"
        )
    return summary


def run_5b_continual_lm() -> dict[str, Any]:
    seq_len = 32
    domA, domB, V = load_continual_lm_domains(seq_len=seq_len, max_train_seqs=5_000, max_val_seqs=768)
    d_model, n_heads, d_ff, n_layers = 96, 4, 256, 2
    seeds = [42, 77, 113]
    batch_size = 64
    steps_per_domain = 160

    comps = ["PWTP-Transformer", "AdamW+EWC", "AdamW", "SGD-Mom"]
    res_all: dict[str, list[dict[str, Any]]] = {c: [] for c in comps}

    print(f"\n=== BENCHMARK 5B · Continual Transformer LM (Dominio A: Wikipedia -> Dominio B: Código Python, 0 Replay, {len(seeds)} semillas) ===")
    for sd in seeds:
        shared = make_shared_transformer_init(V, seq_len, d_model, n_heads, d_ff, n_layers, sd)
        models: dict[str, Any] = {
            "PWTP-Transformer": PWTPTransformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd,
                lr=0.036, lr_emb=0.45, momentum=0.90, weight_decay=0.0,
                rank=16, lam_woodbury=0.25, sketch_every=16, inv_refresh=8,
                adaptive_step_decay=0.0, polar_step=True, polar_cubic=False, shared_init=shared,
            ),
            "AdamW+EWC": TorchCausalTransformer(V, seq_len, d_model, n_heads, d_ff, n_layers, sd, optimizer_name="adamw", lr=2e-3, shared_init=shared),
            "AdamW": TorchCausalTransformer(V, seq_len, d_model, n_heads, d_ff, n_layers, sd, optimizer_name="adamw", lr=2e-3, shared_init=shared),
            "SGD-Mom": TorchCausalTransformer(V, seq_len, d_model, n_heads, d_ff, n_layers, sd, optimizer_name="sgd", lr=0.18, shared_init=shared),
        }

        for name, net in models.items():
            g_shuf = torch.Generator().manual_seed(sd + 777)
            t0 = time.perf_counter()
            # Fase 1: Dominio A (Prosa Wikipedia)
            nA = domA["X_tr"].shape[0]
            s_cnt = 0
            while s_cnt < steps_per_domain:
                perm = torch.randperm(nA, generator=g_shuf)
                for i in range(0, nA - batch_size + 1, batch_size):
                    idx = perm[i : i + batch_size]
                    net.train_batch(domA["X_tr"][idx], domA["Y_tr"][idx])
                    s_cnt += 1
                    if s_cnt >= steps_per_domain:
                        break
            ppl_A_before, acc_A_before = eval_lm(net, domA["X_va"], domA["Y_va"])

            # Consolidación SIN REPLAY (solo 128 secuencias del fin del Dominio A, luego descartadas)
            if name == "PWTP-Transformer":
                net.consolidate(domA["X_tr"][:128], energy_threshold=0.88, max_rank_frac=0.60)
            elif name == "AdamW+EWC":
                net.consolidate_ewc(domA["X_tr"][:128], domA["Y_tr"][:128], ewc_lambda=400.0)

            # Fase 2: Dominio B (Código fuente Python, 0 replay de Wikipedia!)
            nB = domB["X_tr"].shape[0]
            s_cnt = 0
            while s_cnt < steps_per_domain:
                perm = torch.randperm(nB, generator=g_shuf)
                for i in range(0, nB - batch_size + 1, batch_size):
                    idx = perm[i : i + batch_size]
                    net.train_batch(domB["X_tr"][idx], domB["Y_tr"][idx])
                    s_cnt += 1
                    if s_cnt >= steps_per_domain:
                        break
            wall_s = time.perf_counter() - t0
            ppl_A_after, acc_A_after = eval_lm(net, domA["X_va"], domA["Y_va"])
            ppl_B_after, acc_B_after = eval_lm(net, domB["X_va"], domB["Y_va"])
            geo_ppl = math.sqrt(ppl_A_after * ppl_B_after)
            res_all[name].append({
                "ppl_A_before": ppl_A_before,
                "ppl_A_after": ppl_A_after,
                "forgetting_ratio_A": ppl_A_after / max(1e-6, ppl_A_before),
                "ppl_B_after": ppl_B_after,
                "geo_ppl": geo_ppl,
                "acc_A_after": acc_A_after,
                "acc_B_after": acc_B_after,
                "avg_acc": 0.5 * (acc_A_after + acc_B_after),
                "wall_s": wall_s,
            })

    summary: dict[str, Any] = {"steps_per_domain": steps_per_domain, "n_seeds": len(seeds), "models": {}}
    for name in comps:
        rows = res_all[name]
        s_row = {
            "ppl_A_before": round(statistics.mean(r["ppl_A_before"] for r in rows), 2),
            "ppl_A_after": round(statistics.mean(r["ppl_A_after"] for r in rows), 2),
            "forgetting_ratio_A": round(statistics.mean(r["forgetting_ratio_A"] for r in rows), 2),
            "ppl_B_after": round(statistics.mean(r["ppl_B_after"] for r in rows), 2),
            "geo_ppl": round(statistics.mean(r["geo_ppl"] for r in rows), 2),
            "avg_acc": round(statistics.mean(r["avg_acc"] for r in rows), 4),
            "wall_s": round(statistics.mean(r["wall_s"] for r in rows), 2),
        }
        summary["models"][name] = s_row
        print(
            f"  {name:18s} | A_pre={s_row['ppl_A_before']:5.2f} -> A_post={s_row['ppl_A_after']:6.2f} "
            f"(x{s_row['forgetting_ratio_A']:.2f}) | B_post={s_row['ppl_B_after']:5.2f} "
            f"| GeoPPL={s_row['geo_ppl']:5.2f} | AvgAcc={s_row['avg_acc']*100:.2f}% | {s_row['wall_s']:.1f}s"
        )
    return summary


def main() -> None:
    out = {
        "bench5a_wikitext2_wallclock": run_5a_wikitext2_wallclock(),
        "bench5b_continual_lm": run_5b_continual_lm(),
    }
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "bench5_transformer_wikitext2.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
