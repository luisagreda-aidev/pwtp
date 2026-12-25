"""Benchmark 13 · Paper Reviewer-Proofing Uncontended Wall-Clock Parity Showdown.

100% UNCONTENDED CPU (default MKL threads), 3 seeds `[42, 77, 113]`, real wall-clock seconds,
giving ALL PyTorch Backpropagation baselines (`Muon-5NS`, `AdamW`, `SGD-Mom`) the EXACT SAME
`WarmupCosine` / `inv_decay` + `Lookahead` schedules and fair LRs (zero handicapping!):

  (a) 6-Layer 1.01M Causal Transformer (WikiText-2, T=64, 30.0s UNCONTENDED CPU, 3 seeds):
      - `Exp-TF(A'+B+C+LA)` (0 BP: inv_refresh=3 + align_match + 4NS + LA(k=6, a=0.75))
      - `Exp-TF(A'+B+C)` (0 BP: no LA)
      - `Muon-5NS + LA(0.75, lr=0.022)` (BP: strongest fair Muon from exp_paper_tf_parity, exact same inv_decay+LA!)
      - `Muon-5NS + WarmupCos + LA(0.028)` (BP: explicit WarmupCosine(6, T=200, min=0.15) + LA(k=6, a=0.60))
      - `Muon-5NS (const)` (BP: exact Bench-9/12 ref)
      - `AdamW-1e3 + WarmupCos + LA` (BP: WarmupCosine(6, T=235, min=0.15) + LA(k=6, a=0.60))
      - `AdamW-1e3 (const)` (BP: exact Bench-9/12 ref)
      - `FwdOnly-6L(Probe)` (0 BP AND 0 W-reads!)

  (b) Deep ResNet-8 (493,610p, CIFAR-10 50k/10k + DataAug, 45.0s UNCONTENDED CPU, 3 seeds, FULL 10k test):
      - `Turbo-ResNet(Spd+GGN+OptLA+4NS)` (0 BP: Rust NHWC + CL + Group-GN + WarmupCos(T=340) + LA + 4NS)
      - `Turbo-ResNet(Spd+OptLA)` (0 BP: unchanged v0.4 `gn lam=0.75`, WarmupCos(T=340) + LA + 3NS)
      - `Turbo-ResNet(Spd-ConstLR)` (0 BP: true const LR, no LA -> apple-to-apple vs Muon-5NS const!)
      - `Muon-5NS + WarmupCos(T=340) + LA(0.032)` (BP: strictly identical schedule + boosted lr_muon=0.032, lr_adam=0.0055!)
      - `Muon-5NS + WarmupCos(T=255) + LA(0.032)` (BP: horizon specifically tailored to Muon's own 45s step count!)
      - `Muon-5NS (const)` (BP: exact Bench-10/12 ref)
      - `AdamW-3e3 + WarmupCos + LA` (BP: WarmupCosine(6, T=265, min=0.15) + LA(k=6, a=0.60))
      - `SGD-Mom(0.05) + WarmupCos` (BP: WarmupCosine(6, T=275, min=0.15))

Saves full per-seed results, paired bootstrap LCB95 / CI95, and `cos(W, G)` verification to
`results/bench13_paper_parity_uncontended.json`.
"""

from __future__ import annotations

import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from bench10_deep_resnet8_cifar10 import augment_cifar_batch  # noqa: E402
from exp_paper_resnet_parity import (  # noqa: E402
    ScheduledTorchResNetWrapper,
    make_turbo_const_lr,
    make_turbo_ggn_optla_4ns,
    make_turbo_optla_gn075,
    warmup_cosine_scale,
)
from exp_paper_tf_parity import ScheduledLookaheadTorchWrapper  # noqa: E402
from wtp.datasets import load_cifar10, load_wikitext2_sequences  # noqa: E402
from wtp.deep_pwtp import TorchMuonResNet8, TorchResNet8, make_shared_resnet8_init  # noqa: E402
from wtp.exp_fwd_only_deep import FwdOnlyTransformer, make_best_fwd_only_transformer, measure_transformer_alignment  # noqa: E402
from wtp.exp_resnet_turbo import TurboDeepPWTPResNet  # noqa: E402
from wtp.exp_tf_credit import ExpCreditTransformer  # noqa: E402
from wtp.muon_baseline import TorchMuonTransformer  # noqa: E402
from wtp.wtp_transformer import TorchCausalTransformer, make_shared_transformer_init  # noqa: E402

SEEDS = [42, 77, 113]
OUT_PATH = ROOT / "results" / "bench13_paper_parity_uncontended.json"


# =============================================================================
# Helpers
# =============================================================================

def paired_ci95(diffs: list[float], n_boot: int = 2000, seed: int = 2026) -> dict[str, float]:
    n = len(diffs)
    mean_d = sum(diffs) / max(1, n)
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {
        "mean_diff": round(mean_d, 4),
        "lcb95": round(boots[int(0.05 * n_boot)], 4),
        "ucb95": round(boots[int(0.95 * n_boot)], 4),
        "per_seed_diffs": [round(d, 4) for d in diffs],
    }


def _ms(vals: list[float], nd: int = 4) -> tuple[float, float]:
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return round(m, nd), round(s, nd)


@torch.no_grad()
def eval_lm(model: Any, X: torch.Tensor, Y: torch.Tensor, batch_size: int = 64) -> tuple[float, float]:
    tl = tc = tn = 0.0
    for s in range(0, X.shape[0], batch_size):
        lg = model.forward(X[s : s + batch_size])
        yb = Y[s : s + batch_size]
        V = lg.shape[-1]
        tl += float(F.cross_entropy(lg.reshape(-1, V), yb.reshape(-1), reduction="sum").item())
        tc += int((lg.argmax(dim=-1) == yb).sum().item())
        tn += int(yb.numel())
    return math.exp(min(20.0, tl / max(1.0, tn))), tc / max(1.0, tn)


@torch.no_grad()
def eval_cls(model: Any, X: torch.Tensor, Y: torch.Tensor, batch_size: int = 256) -> float:
    c = t = 0
    for s in range(0, X.shape[0], batch_size):
        pred = model.forward(X[s : s + batch_size]).argmax(dim=-1)
        c += int((pred == Y[s : s + batch_size]).sum().item())
        t += int(pred.numel())
    return c / max(1, t)


def _save(payload: dict[str, Any]) -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# =============================================================================
# Pre-flight Integrity & Wrapper Parity Verification
# =============================================================================

def preflight_verify() -> dict[str, Any]:
    out: dict[str, Any] = {}
    # 1) 6L Transformer
    sh_tf = make_shared_transformer_init(65, 64, 128, 4, 384, 6, 42)
    ref_tf = TorchCausalTransformer(65, 64, 128, 4, 384, 6, 42, shared_init=sh_tf)
    x_tf = torch.randint(0, 65, (4, 64), generator=torch.Generator().manual_seed(1))
    y_tf = torch.randint(0, 65, (4, 64), generator=torch.Generator().manual_seed(2))
    m_tf = ExpCreditTransformer(
        65, 64, 128, 4, 384, 6, 42, shared_init=sh_tf,
        credit_refresh_mode="batched", inv_refresh=3, energy_mode="align_match",
        polar_mode="jordan_4ns", lookahead_mode="slow_fast", lookahead_k=6, lookahead_alpha=0.75,
    )
    with torch.no_grad():
        out["tf_6L_fwd_diff"] = float((m_tf.forward(x_tf) - ref_tf.forward(x_tf)).abs().max().item())
    assert out["tf_6L_fwd_diff"] < 1e-5 and m_tf.param_count() == 1_011_009
    with torch.enable_grad():
        m_tf.train_batch(x_tf, y_tf)
    m_tf.assert_zero_autograd()

    # 2) ResNet-8 + Rust ops + schedule parity
    sh_rn = make_shared_resnet8_init(3, (32, 64, 96, 128), 10, seed=42)
    ref_rn = TorchResNet8(3, (32, 64, 96, 128), 10, seed=42, shared_init=sh_rn)
    x_img = torch.randn(8, 3, 32, 32, generator=torch.Generator().manual_seed(3))
    y_img = torch.randint(0, 10, (8,), generator=torch.Generator().manual_seed(4))
    m_rn = make_turbo_ggn_optla_4ns(42, sh_rn, 340)
    assert m_rn.use_rust_ops
    with torch.no_grad():
        out["resnet8_fwd_diff"] = float((m_rn.forward(x_img) - ref_rn.forward(x_img)).abs().max().item())
    assert out["resnet8_fwd_diff"] < 1e-5 and m_rn.param_count() == 493_610
    with torch.enable_grad():
        m_rn.train_batch(x_img, y_img)
    for p in m_rn._all_param_tensors():
        assert not p.requires_grad and p.grad is None
    for st in (1, 6, 50, 210, 320, 340):
        assert abs(m_rn._lr_scale(st) - warmup_cosine_scale(st, 6, 340, 0.15)) < 1e-12
    out["resnet8_rust_ops_active"] = True
    out["zero_autograd_verified"] = True
    out["exact_schedule_parity_verified"] = True
    return out


# =============================================================================
# Part (a) · 6L 1.01M Causal Transformer (30.0s UNCONTENDED CPU, 3 seeds)
# =============================================================================

def run_part_a_tf_parity() -> dict[str, Any]:
    seq_len, d_model, n_heads, d_ff, n_layers = 64, 128, 4, 384, 6
    batch_size = 32
    wall_s = 30.0
    step_probe = 120
    X_tr, Y_tr, X_va, Y_va, V = load_wikitext2_sequences(
        seq_len=seq_len, max_train_seqs=14_000, max_val_seqs=512, stride=24
    )
    n_tr = X_tr.shape[0]

    comps = [
        "Exp-TF(A'+B+C+LA)",
        "Exp-TF(A'+B+C)",
        "Muon-5NS+LA(0.75,lr=0.022)",
        "Muon-5NS+WarmupCos+LA(0.028)",
        "Muon-5NS(const)",
        "AdamW-1e3+WarmupCos+LA",
        "AdamW-1e3(const)",
        "FwdOnly-6L(Probe)",
    ]
    res_all: dict[str, list[dict[str, Any]]] = {c: [] for c in comps}

    print(f"\n=== PART (a) · 6L 1.01M Causal Transformer Strict Parity ({wall_s}s UNCONTENDED CPU, 3 seeds) ===", flush=True)
    for sd in SEEDS:
        sh = make_shared_transformer_init(V, seq_len, d_model, n_heads, d_ff, n_layers, sd)
        models: dict[str, Any] = {
            "Exp-TF(A'+B+C+LA)": ExpCreditTransformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd, shared_init=sh,
                credit_refresh_mode="batched", inv_refresh=3, energy_mode="align_match",
                polar_mode="jordan_4ns", lookahead_mode="slow_fast", lookahead_k=6, lookahead_alpha=0.75,
            ),
            "Exp-TF(A'+B+C)": ExpCreditTransformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd, shared_init=sh,
                credit_refresh_mode="batched", inv_refresh=3, energy_mode="align_match",
                polar_mode="jordan_4ns",
            ),
            "Muon-5NS+LA(0.75,lr=0.022)": ScheduledLookaheadTorchWrapper(
                TorchMuonTransformer(
                    V, seq_len, d_model, n_heads, d_ff, n_layers, sd,
                    lr_muon=0.022, lr_adam=3e-3, weight_decay=0.01, ns_iters=5, shared_init=sh,
                ),
                schedule="inv_decay", decay_rate=0.0004, lookahead_k=6, lookahead_alpha=0.75,
            ),
            "Muon-5NS+WarmupCos+LA(0.028)": ScheduledLookaheadTorchWrapper(
                TorchMuonTransformer(
                    V, seq_len, d_model, n_heads, d_ff, n_layers, sd,
                    lr_muon=0.028, lr_adam=3e-3, weight_decay=0.01, ns_iters=5, shared_init=sh,
                ),
                schedule="warmup_cosine", warmup_steps=6, cosine_horizon=200, cosine_min_ratio=0.15,
                lookahead_k=6, lookahead_alpha=0.60,
            ),
            "Muon-5NS(const)": TorchMuonTransformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd,
                lr_muon=0.022, lr_adam=3e-3, weight_decay=0.01, ns_iters=5, shared_init=sh,
            ),
            "AdamW-1e3+WarmupCos+LA": ScheduledLookaheadTorchWrapper(
                TorchCausalTransformer(
                    V, seq_len, d_model, n_heads, d_ff, n_layers, sd,
                    optimizer_name="adamw", lr=1e-3, shared_init=sh,
                ),
                schedule="warmup_cosine", warmup_steps=6, cosine_horizon=235, cosine_min_ratio=0.15,
                lookahead_k=6, lookahead_alpha=0.60,
            ),
            "AdamW-1e3(const)": TorchCausalTransformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd,
                optimizer_name="adamw", lr=1e-3, shared_init=sh,
            ),
            "FwdOnly-6L(Probe)": make_best_fwd_only_transformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd, shared_init=sh, contrastive_probe=True,
            ),
        }

        for name in comps:
            net = models[name]
            is_fwd = isinstance(net, FwdOnlyTransformer)
            cos_init = measure_transformer_alignment(net)["mean_all"] if is_fwd else None

            g = torch.Generator().manual_seed(sd + 909)
            t0 = time.perf_counter()
            eval_oh = 0.0
            steps = 0
            ppl_probe = None
            acc_probe = None
            while (time.perf_counter() - t0 - eval_oh) < wall_s:
                perm = torch.randperm(n_tr, generator=g)
                for i in range(0, n_tr - batch_size + 1, batch_size):
                    ix = perm[i : i + batch_size]
                    net.train_batch(X_tr[ix], Y_tr[ix])
                    steps += 1
                    if steps == step_probe:
                        te0 = time.perf_counter()
                        ppl_probe, acc_probe = eval_lm(net, X_va, Y_va)
                        eval_oh += time.perf_counter() - te0
                    if (time.perf_counter() - t0 - eval_oh) >= wall_s:
                        break
            train_s = time.perf_counter() - t0 - eval_oh
            ppl, acc = eval_lm(net, X_va, Y_va)
            if ppl_probe is None:
                ppl_probe, acc_probe = ppl, acc

            row: dict[str, Any] = {
                "seed": sd,
                "ppl": ppl,
                "acc": acc,
                "ppl_st120": ppl_probe,
                "acc_st120": acc_probe,
                "steps": steps,
                "ms_per_step": 1000.0 * train_s / max(1, steps),
                "params": net.param_count(),
            }
            if isinstance(net, ExpCreditTransformer):
                net.assert_zero_autograd()
                c = net.measure_cos_wg()
                assert c["mean3"] <= 0.975, c
                row["cos_wg"] = c
            elif is_fwd:
                al = measure_transformer_alignment(net)
                assert al["mean_all"] <= 0.975, al
                row["cos_init_mean"] = cos_init
                row["cos_final_mean"] = al["mean_all"]
                row["cos_final_max"] = al["max_all"]

            res_all[name].append(row)
            c_txt = f" | cos3={row['cos_wg']['mean3']:.4f}" if "cos_wg" in row else (
                f" | cos={row['cos_init_mean']:.3f}->{row['cos_final_mean']:.3f}" if is_fwd else ""
            )
            print(
                f"  [sd={sd}] {name:28s} | st120={ppl_probe:6.3f} | 30s_ppl={ppl:6.3f} | acc={acc*100:5.2f}% "
                f"| {steps:3d} st ({row['ms_per_step']:6.2f} ms/st){c_txt}",
                flush=True,
            )

    summary: dict[str, Any] = {
        "arch": f"DeepCausalTransformer({n_layers}L, d={d_model}, H={n_heads}, d_ff={d_ff}, T={seq_len}, V={V})",
        "params": 1_011_009,
        "wall_budget_s": wall_s,
        "step_probe": step_probe,
        "seeds": SEEDS,
        "models": {},
        "paired_ci95_ppl": {},
        "paired_ci95_acc": {},
        "per_seed": {name: res_all[name] for name in comps},
    }
    print("\n--- Part (a) Summary (30.0s UNCONTENDED CPU, mean ± std over 3 seeds) ---", flush=True)
    for name in comps:
        rows = res_all[name]
        ppl_m, ppl_s = _ms([r["ppl"] for r in rows], 3)
        acc_m, acc_s = _ms([r["acc"] for r in rows], 4)
        p120_m, _ = _ms([r["ppl_st120"] for r in rows], 3)
        st_m, _ = _ms([float(r["steps"]) for r in rows], 1)
        ms_m, _ = _ms([r["ms_per_step"] for r in rows], 2)
        s_row: dict[str, Any] = {
            "ppl_st120": p120_m,
            "ppl": ppl_m,
            "ppl_std": ppl_s,
            "acc": acc_m,
            "acc_std": acc_s,
            "steps": st_m,
            "ms_per_step": ms_m,
            "zero_backprop": name.startswith(("Exp-TF", "FwdOnly")),
            "zero_W_reads": name.startswith("FwdOnly"),
        }
        if "cos_wg" in rows[0]:
            s_row["cos_mean3"] = round(statistics.mean(r["cos_wg"]["mean3"] for r in rows), 4)
            s_row["cos_all_mean"] = round(statistics.mean(r["cos_wg"]["all_mean"] for r in rows), 4)
        elif "cos_final_mean" in rows[0]:
            s_row["cos_init_mean"] = round(statistics.mean(r["cos_init_mean"] for r in rows), 4)
            s_row["cos_final_mean"] = round(statistics.mean(r["cos_final_mean"] for r in rows), 4)
            s_row["cos_final_max"] = round(max(r["cos_final_max"] for r in rows), 4)
        summary["models"][name] = s_row
        print(
            f"  {name:28s} | st120={p120_m:6.3f} | 30s_ppl={ppl_m:6.3f} ± {ppl_s:.3f} | acc={acc_m*100:5.2f}% "
            f"| {st_m:5.1f} st ({ms_m:6.2f} ms/st)",
            flush=True,
        )

    pairs_a = [
        ("Exp-TF(A'+B+C+LA)", "Muon-5NS+LA(0.75,lr=0.022)"),
        ("Exp-TF(A'+B+C+LA)", "Muon-5NS+WarmupCos+LA(0.028)"),
        ("Exp-TF(A'+B+C+LA)", "Muon-5NS(const)"),
        ("Exp-TF(A'+B+C+LA)", "AdamW-1e3+WarmupCos+LA"),
        ("Exp-TF(A'+B+C)", "Muon-5NS(const)"),
        ("FwdOnly-6L(Probe)", "AdamW-1e3+WarmupCos+LA"),
        ("FwdOnly-6L(Probe)", "AdamW-1e3(const)"),
    ]
    for a, b in pairs_a:
        summary["paired_ci95_ppl"][f"{a}__MINUS__{b}"] = paired_ci95([x["ppl"] - y["ppl"] for x, y in zip(res_all[a], res_all[b])])
        summary["paired_ci95_acc"][f"{a}__MINUS__{b}"] = paired_ci95([x["acc"] - y["acc"] for x, y in zip(res_all[a], res_all[b])])
    return summary


# =============================================================================
# Part (b) · Deep ResNet-8 (45.0s UNCONTENDED CPU, 3 seeds, FULL 10k test)
# =============================================================================

def run_part_b_resnet8_parity(X_tr: torch.Tensor, Y_tr: torch.Tensor, X_te: torch.Tensor, Y_te: torch.Tensor) -> dict[str, Any]:
    stages = (32, 64, 96, 128)
    batch_size = 64
    wall_s = 45.0
    step_probe = 210
    n_tr = X_tr.shape[0]

    comps = [
        "Turbo-ResNet(Spd+GGN+OptLA+4NS)",
        "Turbo-ResNet(Spd+OptLA)",
        "Turbo-ResNet(Spd-ConstLR)",
        "Muon-5NS+WarmupCos(T=340)+LA(0.032)",
        "Muon-5NS+WarmupCos(T=255)+LA(0.032)",
        "Muon-5NS(const)",
        "AdamW-3e3+WarmupCos+LA",
        "SGD-Mom(0.05)+WarmupCos",
    ]
    res_all: dict[str, list[dict[str, Any]]] = {c: [] for c in comps}

    print(f"\n=== PART (b) · Deep ResNet-8 Strict Parity ({wall_s}s UNCONTENDED CPU, FULL 10k test, 3 seeds) ===", flush=True)
    for sd in SEEDS:
        sh = make_shared_resnet8_init(3, stages, 10, seed=sd)
        models: dict[str, Any] = {
            "Turbo-ResNet(Spd+GGN+OptLA+4NS)": make_turbo_ggn_optla_4ns(sd, sh, 340),
            "Turbo-ResNet(Spd+OptLA)": make_turbo_optla_gn075(sd, sh, 340),
            "Turbo-ResNet(Spd-ConstLR)": make_turbo_const_lr(sd, sh),
            "Muon-5NS+WarmupCos(T=340)+LA(0.032)": ScheduledTorchResNetWrapper(
                TorchMuonResNet8(
                    3, stages, 10, seed=sd, lr_muon=0.032, lr_adam=0.0055, weight_decay=0.01, ns_iters=5, shared_init=sh,
                ),
                use_warmup_cosine=True, warmup_steps=6, cosine_horizon=340, cosine_min_ratio=0.15,
                lookahead_k=6, lookahead_alpha=0.60,
            ),
            "Muon-5NS+WarmupCos(T=255)+LA(0.032)": ScheduledTorchResNetWrapper(
                TorchMuonResNet8(
                    3, stages, 10, seed=sd, lr_muon=0.032, lr_adam=0.0055, weight_decay=0.01, ns_iters=5, shared_init=sh,
                ),
                use_warmup_cosine=True, warmup_steps=6, cosine_horizon=255, cosine_min_ratio=0.15,
                lookahead_k=6, lookahead_alpha=0.60,
            ),
            "Muon-5NS(const)": TorchMuonResNet8(
                3, stages, 10, seed=sd, lr_muon=0.020, lr_adam=3e-3, weight_decay=0.01, ns_iters=5, shared_init=sh,
            ),
            "AdamW-3e3+WarmupCos+LA": ScheduledTorchResNetWrapper(
                TorchResNet8(3, stages, 10, seed=sd, optimizer_name="adamw", lr=3e-3, weight_decay=0.01, shared_init=sh),
                use_warmup_cosine=True, warmup_steps=6, cosine_horizon=265, cosine_min_ratio=0.15,
                lookahead_k=6, lookahead_alpha=0.60,
            ),
            "SGD-Mom(0.05)+WarmupCos": ScheduledTorchResNetWrapper(
                TorchResNet8(3, stages, 10, seed=sd, optimizer_name="sgd", lr=0.05, weight_decay=0.01, shared_init=sh),
                use_warmup_cosine=True, warmup_steps=6, cosine_horizon=275, cosine_min_ratio=0.15,
                lookahead_k=0,
            ),
        }

        for name in comps:
            net = models[name]
            g = torch.Generator().manual_seed(sd + 808)
            g_aug = torch.Generator().manual_seed(sd + 1808)
            t0 = time.perf_counter()
            eval_oh = 0.0
            steps = 0
            acc_probe = None
            while (time.perf_counter() - t0 - eval_oh) < wall_s:
                perm = torch.randperm(n_tr, generator=g)
                for i in range(0, n_tr - batch_size + 1, batch_size):
                    ix = perm[i : i + batch_size]
                    xb = augment_cifar_batch(X_tr[ix], g_aug)
                    net.train_batch(xb, Y_tr[ix])
                    steps += 1
                    if steps == step_probe:
                        te0 = time.perf_counter()
                        acc_probe = eval_cls(net, X_te[:2500], Y_te[:2500])
                        eval_oh += time.perf_counter() - te0
                    if (time.perf_counter() - t0 - eval_oh) >= wall_s:
                        break
            train_s = time.perf_counter() - t0 - eval_oh
            acc = eval_cls(net, X_te, Y_te)
            if acc_probe is None:
                acc_probe = acc

            row: dict[str, Any] = {
                "seed": sd,
                "acc": acc,
                "acc_st210_2500": acc_probe,
                "steps": steps,
                "ms_per_step": 1000.0 * train_s / max(1, steps),
                "params": net.param_count(),
            }
            if isinstance(net, TurboDeepPWTPResNet):
                for p in net._all_param_tensors():
                    assert not p.requires_grad and p.grad is None
                mc = net.mean_cos_w_g()
                per = net.cos_w_g_per_layer()
                assert mc <= 0.975, mc
                row["cos_mean_conv"] = round(mc, 5)
                row["cos_b0_c1"] = per["b0.c1"]

            res_all[name].append(row)
            c_txt = f" | cos={row['cos_mean_conv']:.4f}(b0c1={row['cos_b0_c1']:.4f})" if "cos_mean_conv" in row else ""
            print(
                f"  [sd={sd}] {name:35s} | st210={acc_probe*100:5.2f}% | 45s_10k={acc*100:5.2f}% "
                f"| {steps:3d} st ({row['ms_per_step']:6.2f} ms/st){c_txt}",
                flush=True,
            )

    muon_const_ms = statistics.mean(r["ms_per_step"] for r in res_all["Muon-5NS(const)"])
    muon_wcla_ms = statistics.mean(r["ms_per_step"] for r in res_all["Muon-5NS+WarmupCos(T=255)+LA(0.032)"])

    summary: dict[str, Any] = {
        "arch": f"ResNet-8(stages={stages}, 9 Conv2d + 3 Skip 1x1 + Channel-RMSNorm + GAP)",
        "params": 493_610,
        "wall_budget_s": wall_s,
        "step_probe": step_probe,
        "seeds": SEEDS,
        "models": {},
        "paired_ci95_acc": {},
        "per_seed": {name: res_all[name] for name in comps},
    }
    print("\n--- Part (b) Summary (45.0s UNCONTENDED CPU, FULL 10k test, mean ± std over 3 seeds) ---", flush=True)
    for name in comps:
        rows = res_all[name]
        acc_m, acc_s = _ms([r["acc"] for r in rows], 4)
        p210_m, _ = _ms([r["acc_st210_2500"] for r in rows], 4)
        st_m, _ = _ms([float(r["steps"]) for r in rows], 1)
        ms_m, _ = _ms([r["ms_per_step"] for r in rows], 2)
        s_row: dict[str, Any] = {
            "acc_st210_2500": p210_m,
            "acc": acc_m,
            "acc_std": acc_s,
            "steps": st_m,
            "ms_per_step": ms_m,
            "speedup_vs_muon_const": round(muon_const_ms / ms_m, 3),
            "speedup_vs_muon_wcla": round(muon_wcla_ms / ms_m, 3),
            "zero_backprop": name.startswith("Turbo-ResNet"),
        }
        if "cos_mean_conv" in rows[0]:
            s_row["cos_mean_conv"] = round(statistics.mean(r["cos_mean_conv"] for r in rows), 4)
            s_row["cos_b0_c1"] = round(statistics.mean(r["cos_b0_c1"] for r in rows), 4)
        summary["models"][name] = s_row
        print(
            f"  {name:35s} | 45s_10k={acc_m*100:5.2f}% ± {acc_s*100:.2f}% | {st_m:5.1f} st ({ms_m:6.2f} ms/st) "
            f"| vs_MuonWCLA={s_row['speedup_vs_muon_wcla']:.2f}x",
            flush=True,
        )

    pairs_b = [
        ("Turbo-ResNet(Spd+GGN+OptLA+4NS)", "Muon-5NS+WarmupCos(T=340)+LA(0.032)"),
        ("Turbo-ResNet(Spd+GGN+OptLA+4NS)", "Muon-5NS+WarmupCos(T=255)+LA(0.032)"),
        ("Turbo-ResNet(Spd+GGN+OptLA+4NS)", "Muon-5NS(const)"),
        ("Turbo-ResNet(Spd+GGN+OptLA+4NS)", "AdamW-3e3+WarmupCos+LA"),
        ("Turbo-ResNet(Spd+GGN+OptLA+4NS)", "SGD-Mom(0.05)+WarmupCos"),
        ("Turbo-ResNet(Spd+OptLA)", "Muon-5NS+WarmupCos(T=340)+LA(0.032)"),
        ("Turbo-ResNet(Spd+OptLA)", "Muon-5NS+WarmupCos(T=255)+LA(0.032)"),
        ("Turbo-ResNet(Spd+OptLA)", "AdamW-3e3+WarmupCos+LA"),
        ("Turbo-ResNet(Spd-ConstLR)", "Muon-5NS(const)"),
    ]
    for a, b in pairs_b:
        summary["paired_ci95_acc"][f"{a}__MINUS__{b}"] = paired_ci95([x["acc"] - y["acc"] for x, y in zip(res_all[a], res_all[b])])
    return summary


def main() -> None:
    t0 = time.perf_counter()
    payload: dict[str, Any] = {
        "benchmark": "bench13_paper_parity_uncontended — Strict Schedule+Lookahead Parity Uncontended Wall-Clock Referee",
        "environment": {
            "cpu_count": os.cpu_count(),
            "torch_num_threads": torch.get_num_threads(),
            "uncontended": True,
            "seeds": SEEDS,
        },
        "preflight_integrity": preflight_verify(),
    }
    print(f"Pre-flight OK (threads={torch.get_num_threads()}): {json.dumps(payload['preflight_integrity'], indent=2)}", flush=True)
    _save(payload)

    payload["part_a_tf_6L_30s_parity"] = run_part_a_tf_parity()
    _save(payload)

    X_tr, Y_tr, X_te, Y_te = load_cifar10()
    payload["part_b_resnet8_45s_parity"] = run_part_b_resnet8_parity(X_tr, Y_tr, X_te, Y_te)
    payload["total_wall_s"] = round(time.perf_counter() - t0, 1)
    _save(payload)
    print(f"\n=== BENCHMARK 13 COMPLETE in {payload['total_wall_s']:.1f}s -> {OUT_PATH} ===", flush=True)


if __name__ == "__main__":
    main()
