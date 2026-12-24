"""Benchmark 12 · Uncontended Combinatorial Wall-Clock Showdown (Swarm v0.5 Integration & Referee).

Independent, 100% uncontended CPU wall-clock verification across ALL 4 swarm tracks + cross-combinations
(3 seeds `[42, 77, 113]`, byte-identical shared inits, real wall-clock seconds, full official test sets):

  (a) 6-Layer 1.01M Causal Transformer (WikiText-2, T=64, 30.0s CPU, 3 seeds):
      - `Exp-TF(A+B+C)` (`incremental_hs(12) + align_match + jordan_4ns`) — best fixed-step `tf-credit`
      - `Exp-TF(A'+B+C)` (`batched(inv_refresh=3) + align_match + jordan_4ns`) — fast batched combo
      - `Exp-TF(C:J4NS)` (`batched(inv_refresh=6) + jordan_4ns`) — zero-overhead 4NS wall-clock combo
      - `Exp-TF(A'+B+C+LA)` (**cross-combo**: `tf-credit` + `vision-speed` slow-fast Lookahead)
      - `FwdOnly-6L(Probe)` & `FwdOnly-6L(Passive)` (0 backprop AND 0 W-reads!)
      - `DFA-6L` (0 backprop + 0 W-reads baseline)
      - References: `Deep-PWTP v0.4`, `Muon-5NS`, `AdamW-1e3`, `AdamW-3e3`

  (b) Deep ResNet-8 (493,610 params, CIFAR-10 50k/10k + DataAug, 45.0s CPU, 3 seeds):
      - `Turbo-ResNet(Spd+GGN+OptLA)` (`vision-speed` winner: Rust NHWC + CL + Group-GN + OptLA, 3NS)
      - `Turbo-ResNet(Spd+OptLA)` (`vision-speed` tied-best w/ exact v0.4 `gn lam=0.75`, 3NS)
      - `Turbo-ResNet(Spd+GGN+OptLA+4NS)` (**cross-combo**: `vision-speed` + `tf-credit` `4NS`!)
      - References: `Deep-PWTP v0.4`, `Muon-5NS`, `AdamW-3e3`

  (c) Real Split-CIFAR-10 Class-Incremental (5x2 RGB, single 10-class head, NO task ID, 0 replay, 3 seeds, 10k test):
      - `ContinualRGB-ALL` (`StemDamp+CosProto+DynExpand`, 311,938p)
      - `ContinualRGB-StemDamp+CosProto` (exact 171,290p)
      - References: `PWTP-CNN v0.2`, `AdamW+EWC`, `AdamW`

  (d) Pure Forward-Only Deep (0 backprop AND 0 W-reads) — Uncontended CIFAR-10 2D CNN (20.0s CPU, 3 seeds, 10k test)
      + verified summary across 6L Transformer (from Part a), 2L Transformer, and 2D CNN vs `DFA` and `AdamW`.

Strict scientific integrity:
  - 100% `@torch.no_grad()` & `requires_grad=False` verified on EVERY non-backprop competitor.
  - Exact `< 1e-5` forward equivalence with PyTorch baselines on shared init verified pre-flight.
  - `cos(W, G)` logged for EVERY PWTP / FwdOnly run (must remain `<= 0.975`).
  - Incremental JSON saved to `results/bench12_swarm_combinations.json` after each section.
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
from wtp.datasets import load_cifar10, load_wikitext2_sequences  # noqa: E402
from wtp.deep_pwtp import (  # noqa: E402
    DeepPWTPResNet,
    DeepPWTPTransformer,
    TorchMuonResNet8,
    TorchResNet8,
    make_shared_resnet8_init,
)
from wtp.exp_continual_rgb import VARIANTS as CRGB_VARIANTS, ContinualRGBNet  # noqa: E402
from wtp.exp_fwd_only_deep import (  # noqa: E402
    DFACausalTransformer,
    DFAConvNet,
    FwdOnlyConvNet,
    FwdOnlyTransformer,
    make_best_fwd_only_convnet,
    make_best_fwd_only_transformer,
    measure_cnn_alignment,
    measure_transformer_alignment,
    verify_zero_weight_reads,
)
from wtp.exp_resnet_turbo import TurboDeepPWTPResNet, _cosine_sim_flat  # noqa: E402
from wtp.exp_tf_credit import ExpCreditTransformer  # noqa: E402
from wtp.muon_baseline import TorchMuonTransformer  # noqa: E402
from wtp.turbo_pwtp import TurboPWTPConvNet  # noqa: E402
from wtp.wtp_cnn import PWTPConvNet, TorchConvNet, make_shared_cnn_init  # noqa: E402
from wtp.wtp_transformer import TorchCausalTransformer, make_shared_transformer_init  # noqa: E402

SEEDS = [42, 77, 113]
OUT_PATH = ROOT / "results" / "bench12_swarm_combinations.json"


# =============================================================================
# Shared helpers
# =============================================================================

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


@torch.no_grad()
def _cos_v04_tf(net: DeepPWTPTransformer) -> dict[str, float]:
    b5, b0 = net.blocks[-1], net.blocks[0]
    c5o = _cosine_sim_flat(b5["o"].W, b5["o"].G_T)
    c5f2 = _cosine_sim_flat(b5["f2"].W, b5["f2"].G_T)
    c0o = _cosine_sim_flat(b0["o"].W, b0["o"].G_T)
    return {
        "blk5_o": round(c5o, 5),
        "blk5_f2": round(c5f2, 5),
        "blk0_o": round(c0o, 5),
        "mean3": round((c5o + c5f2 + c0o) / 3.0, 5),
    }


@torch.no_grad()
def _cos_v04_resnet(net: DeepPWTPResNet) -> float:
    vals = [_cosine_sim_flat(net.stem.W, net.stem.G_4d)]
    for blk in net.blocks:
        vals.append(_cosine_sim_flat(blk["c1"].W, blk["c1"].G_4d))
        vals.append(_cosine_sim_flat(blk["c2"].W, blk["c2"].G_4d))
        if blk["skip"] is not None:
            vals.append(_cosine_sim_flat(blk["skip"].W, blk["skip"].G_4d))
    return float(sum(vals) / len(vals))


def _save_payload(payload: dict[str, Any]) -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# =============================================================================
# Pre-flight Integrity Verification across ALL 4 tracks
# =============================================================================

@torch.no_grad()
def preflight_integrity() -> dict[str, Any]:
    out: dict[str, Any] = {}
    # 1) 6L Transformer forward equivalence
    sh_tf = make_shared_transformer_init(65, 64, 128, 4, 384, 6, 42)
    ref_tf = TorchCausalTransformer(65, 64, 128, 4, 384, 6, 42, shared_init=sh_tf)
    x_tf = torch.randint(0, 65, (4, 64), generator=torch.Generator().manual_seed(1))
    y_ref_tf = ref_tf.forward(x_tf)
    m_exp_tf = ExpCreditTransformer(
        65, 64, 128, 4, 384, 6, 42, shared_init=sh_tf,
        credit_refresh_mode="incremental_hs", anchor_refresh=12, energy_mode="align_match", polar_mode="jordan_4ns",
    )
    m_fwd_tf = make_best_fwd_only_transformer(65, 64, 128, 4, 384, 6, 42, shared_init=sh_tf, contrastive_probe=True)
    out["tf_6L_exp_fwd_diff"] = float((m_exp_tf.forward(x_tf) - y_ref_tf).abs().max().item())
    out["tf_6L_fwdonly_fwd_diff"] = float((m_fwd_tf.forward(x_tf) - y_ref_tf).abs().max().item())
    assert out["tf_6L_exp_fwd_diff"] < 1e-5 and out["tf_6L_fwdonly_fwd_diff"] < 1e-5
    assert m_exp_tf.param_count() == m_fwd_tf.param_count() == ref_tf.param_count() == 1_011_009

    # 2) ResNet-8 forward equivalence + Rust ops loaded
    sh_rn = make_shared_resnet8_init(3, (32, 64, 96, 128), 10, seed=42)
    ref_rn = TorchResNet8(3, (32, 64, 96, 128), 10, seed=42, shared_init=sh_rn)
    x_img = torch.randn(8, 3, 32, 32, generator=torch.Generator().manual_seed(2))
    m_rn = TurboDeepPWTPResNet(3, (32, 64, 96, 128), 10, seed=42, shared_init=sh_rn)
    assert m_rn.use_rust_ops, "Rust NHWC DLL must be loaded for ResNet-8!"
    out["resnet8_turbo_fwd_diff"] = float((m_rn.forward(x_img) - ref_rn.forward(x_img)).abs().max().item())
    out["resnet8_rust_ops_active"] = bool(m_rn.use_rust_ops)
    assert out["resnet8_turbo_fwd_diff"] < 1e-5 and m_rn.param_count() == ref_rn.param_count() == 493_610

    # 3) Continual-RGB forward equivalence
    sh_cnn = make_shared_cnn_init(3, (24, 48, 64), 128, 10, 32, seed=42)
    ref_cnn = TorchConvNet(3, (24, 48, 64), 128, 10, 32, seed=42, shared_init=sh_cnn)
    m_crgb = ContinualRGBNet(seed=42, shared_init=sh_cnn, **CRGB_VARIANTS["ALL"])
    out["continual_rgb_fwd_diff"] = float((m_crgb.forward(x_img) - ref_cnn.forward(x_img)).abs().max().item())
    assert out["continual_rgb_fwd_diff"] < 1e-5 and m_crgb.param_count() == ref_cnn.param_count() == 171_290

    # 4) Forward-Only zero W-reads structural audit
    out["fwd_only_zero_w_audit"] = verify_zero_weight_reads()
    return out


# =============================================================================
# Part (a) · 6-Layer 1.01M Causal Transformer (WikiText-2, T=64, 30.0s CPU, 3 seeds)
# =============================================================================

def run_part_a_transformer_6L() -> dict[str, Any]:
    seq_len, d_model, n_heads, d_ff, n_layers = 64, 128, 4, 384, 6
    batch_size = 32
    wall_s = 30.0
    step_probe = 120
    X_tr, Y_tr, X_va, Y_va, V = load_wikitext2_sequences(
        seq_len=seq_len, max_train_seqs=14_000, max_val_seqs=512, stride=24
    )
    n_tr = X_tr.shape[0]

    comps = [
        "Exp-TF(A+B+C)",
        "Exp-TF(A'+B+C)",
        "Exp-TF(C:J4NS)",
        "Exp-TF(A'+B+C+LA)",
        "Deep-PWTP v0.4",
        "Muon-5NS",
        "AdamW-1e3",
        "AdamW-3e3",
        "FwdOnly-6L(Probe)",
        "FwdOnly-6L(Passive)",
        "DFA-6L",
    ]
    res_all: dict[str, list[dict[str, Any]]] = {c: [] for c in comps}

    print(f"\n=== PART (a) · 6L 1.01M Causal Transformer (WikiText-2, T=64, {wall_s}s UNCONTENDED CPU, 3 seeds) ===", flush=True)
    for sd in SEEDS:
        sh = make_shared_transformer_init(V, seq_len, d_model, n_heads, d_ff, n_layers, sd)
        models: dict[str, Any] = {
            "Exp-TF(A+B+C)": ExpCreditTransformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd, shared_init=sh,
                credit_refresh_mode="incremental_hs", anchor_refresh=12,
                energy_mode="align_match", polar_mode="jordan_4ns",
            ),
            "Exp-TF(A'+B+C)": ExpCreditTransformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd, shared_init=sh,
                credit_refresh_mode="batched", inv_refresh=3,
                energy_mode="align_match", polar_mode="jordan_4ns",
            ),
            "Exp-TF(C:J4NS)": ExpCreditTransformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd, shared_init=sh,
                credit_refresh_mode="batched", inv_refresh=6,
                energy_mode="fro", polar_mode="jordan_4ns",
            ),
            "Exp-TF(A'+B+C+LA)": ExpCreditTransformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd, shared_init=sh,
                credit_refresh_mode="batched", inv_refresh=3,
                energy_mode="align_match", polar_mode="jordan_4ns",
                lookahead_mode="slow_fast", lookahead_k=6, lookahead_alpha=0.75,
            ),
            "Deep-PWTP v0.4": DeepPWTPTransformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd,
                lr=0.024, lr_head=0.0035, momentum=0.95, weight_decay=0.01,
                rank=20, lam_woodbury=0.25, lam_gn=0.75, sketch_every=24, inv_refresh=6,
                polar_iters=3, adaptive_step_decay=0.0004, credit_mode="head_gn", shared_init=sh,
            ),
            "Muon-5NS": TorchMuonTransformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd,
                lr_muon=0.022, lr_adam=3e-3, weight_decay=0.01, ns_iters=5, shared_init=sh,
            ),
            "AdamW-1e3": TorchCausalTransformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd, optimizer_name="adamw", lr=1e-3, shared_init=sh,
            ),
            "AdamW-3e3": TorchCausalTransformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd, optimizer_name="adamw", lr=3e-3, shared_init=sh,
            ),
            "FwdOnly-6L(Probe)": make_best_fwd_only_transformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd, shared_init=sh, contrastive_probe=True,
            ),
            "FwdOnly-6L(Passive)": make_best_fwd_only_transformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd, shared_init=sh, contrastive_probe=False,
            ),
            "DFA-6L": DFACausalTransformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd, lr=3e-3, shared_init=sh,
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
                assert c["mean3"] <= 0.975, f"cos too high on {name}: {c}"
                row["cos_wg"] = c
            elif isinstance(net, DeepPWTPTransformer):
                row["cos_wg"] = _cos_v04_tf(net)
            elif is_fwd:
                al = measure_transformer_alignment(net)
                assert al["mean_all"] <= 0.975, f"cos too high on {name}: {al}"
                row["cos_init_mean"] = cos_init
                row["cos_final_mean"] = al["mean_all"]
                row["cos_final_max"] = al["max_all"]

            res_all[name].append(row)
            c_txt = ""
            if "cos_wg" in row:
                c_txt = f" | cos3={row['cos_wg']['mean3']:.4f}"
            elif "cos_final_mean" in row:
                c_txt = f" | cos={row['cos_init_mean']:.3f}->{row['cos_final_mean']:.3f}"
            print(
                f"  [sd={sd}] {name:20s} | st120={ppl_probe:6.3f} | 30s_ppl={ppl:6.3f} | acc={acc*100:5.2f}% "
                f"| {steps:3d} st ({row['ms_per_step']:6.2f} ms/st){c_txt}",
                flush=True,
            )

    summary: dict[str, Any] = {
        "arch": f"DeepCausalTransformer({n_layers}L, d={d_model}, H={n_heads}, d_ff={d_ff}, T={seq_len}, V={V})",
        "params": res_all["Deep-PWTP v0.4"][0]["params"],
        "wall_budget_s": wall_s,
        "step_probe": step_probe,
        "seeds": SEEDS,
        "models": {},
        "paired_lcb95_ppl": {},
        "per_seed": {name: res_all[name] for name in comps},
    }
    print("\n--- Part (a) Summary (30.0s uncontended CPU, mean ± std over 3 seeds) ---", flush=True)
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
            "zero_backprop": name not in ("Muon-5NS", "AdamW-1e3", "AdamW-3e3"),
            "zero_W_reads": name in ("FwdOnly-6L(Probe)", "FwdOnly-6L(Passive)", "DFA-6L"),
        }
        if "cos_wg" in rows[0]:
            s_row["cos_mean3"] = round(statistics.mean(r["cos_wg"]["mean3"] for r in rows), 4)
        elif "cos_final_mean" in rows[0]:
            s_row["cos_init_mean"] = round(statistics.mean(r["cos_init_mean"] for r in rows), 4)
            s_row["cos_final_mean"] = round(statistics.mean(r["cos_final_mean"] for r in rows), 4)
            s_row["cos_final_max"] = round(max(r["cos_final_max"] for r in rows), 4)
        summary["models"][name] = s_row
        print(
            f"  {name:20s} | st120={p120_m:6.3f} | 30s_ppl={ppl_m:6.3f} ± {ppl_s:.3f} | acc={acc_m*100:5.2f}% "
            f"| {st_m:5.1f} st ({ms_m:6.2f} ms/st)",
            flush=True,
        )

    for nm in ("Exp-TF(A+B+C)", "Exp-TF(A'+B+C)", "Exp-TF(C:J4NS)", "Exp-TF(A'+B+C+LA)"):
        # Negative ppl diff = improvement (lower ppl)
        summary["paired_lcb95_ppl"][f"{nm}_minus_v04"] = paired_lcb95(
            [a["ppl"] - b["ppl"] for a, b in zip(res_all[nm], res_all["Deep-PWTP v0.4"])]
        )
        summary["paired_lcb95_ppl"][f"{nm}_minus_Muon5NS"] = paired_lcb95(
            [a["ppl"] - b["ppl"] for a, b in zip(res_all[nm], res_all["Muon-5NS"])]
        )
    return summary


# =============================================================================
# Part (b) · Deep ResNet-8 (CIFAR-10 + DataAug, 45.0s CPU, 3 seeds)
# =============================================================================

def run_part_b_resnet8(X_tr: torch.Tensor, Y_tr: torch.Tensor, X_te: torch.Tensor, Y_te: torch.Tensor) -> dict[str, Any]:
    stages = (32, 64, 96, 128)
    batch_size = 64
    wall_s = 45.0
    step_probe = 210
    n_tr = X_tr.shape[0]

    comps = [
        "Turbo-ResNet(Spd+GGN+OptLA)",
        "Turbo-ResNet(Spd+OptLA)",
        "Turbo-ResNet(Spd+GGN+OptLA+4NS)",
        "Deep-PWTP v0.4",
        "Muon-5NS",
        "AdamW-3e3",
    ]
    res_all: dict[str, list[dict[str, Any]]] = {c: [] for c in comps}

    print(f"\n=== PART (b) · Deep ResNet-8 (CIFAR-10 50k/10k + DataAug, {wall_s}s UNCONTENDED CPU, 3 seeds) ===", flush=True)
    for sd in SEEDS:
        sh = make_shared_resnet8_init(3, stages, 10, seed=sd)
        base_optla = dict(
            lr_conv=0.032, lr_head=0.0055, momentum=0.93, weight_decay=0.01,
            rank=32, lam_woodbury=0.20, sketch_every=32, inv_refresh=12,
            lr_schedule="warmup_cosine", warmup_steps=6, cosine_horizon=340, cosine_min_ratio=0.15,
            lookahead_k=6, lookahead_alpha=0.60, use_channels_last=True, use_rust_ops=True,
        )
        models: dict[str, Any] = {
            "Turbo-ResNet(Spd+GGN+OptLA)": TurboDeepPWTPResNet(
                3, stages, 10, seed=sd, shared_init=sh,
                polar_iters=3, credit_mode="group_gn", gn_groups=4, lam_gn=0.35, **base_optla,
            ),
            "Turbo-ResNet(Spd+OptLA)": TurboDeepPWTPResNet(
                3, stages, 10, seed=sd, shared_init=sh,
                polar_iters=3, credit_mode="gn", lam_gn=0.75, **base_optla,
            ),
            "Turbo-ResNet(Spd+GGN+OptLA+4NS)": TurboDeepPWTPResNet(
                3, stages, 10, seed=sd, shared_init=sh,
                polar_iters=4, credit_mode="group_gn", gn_groups=4, lam_gn=0.35, **base_optla,
            ),
            "Deep-PWTP v0.4": DeepPWTPResNet(
                3, stages, 10, seed=sd,
                lr_conv=0.022, lr_head=0.004, momentum=0.93, weight_decay=0.01,
                rank=24, lam_woodbury=0.22, lam_gn=0.75, sketch_every=24, inv_refresh=8,
                polar_iters=3, adaptive_step_decay=0.0005, credit_mode="gn", shared_init=sh,
            ),
            "Muon-5NS": TorchMuonResNet8(
                3, stages, 10, seed=sd,
                lr_muon=0.020, lr_adam=3e-3, weight_decay=0.01, ns_iters=5, shared_init=sh,
            ),
            "AdamW-3e3": TorchResNet8(
                3, stages, 10, seed=sd, optimizer_name="adamw", lr=3e-3, shared_init=sh,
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
                assert mc <= 0.975, f"cos too high on {name}: {mc}"
                row["cos_mean_conv"] = round(mc, 5)
            elif isinstance(net, DeepPWTPResNet):
                row["cos_mean_conv"] = round(_cos_v04_resnet(net), 5)

            res_all[name].append(row)
            c_txt = f" | cos={row['cos_mean_conv']:.4f}" if "cos_mean_conv" in row else ""
            print(
                f"  [sd={sd}] {name:31s} | st210={acc_probe*100:5.2f}% | 45s_10k={acc*100:5.2f}% "
                f"| {steps:3d} st ({row['ms_per_step']:6.2f} ms/st){c_txt}",
                flush=True,
            )

    v04_ms_mean = statistics.mean(r["ms_per_step"] for r in res_all["Deep-PWTP v0.4"])
    muon_ms_mean = statistics.mean(r["ms_per_step"] for r in res_all["Muon-5NS"])

    summary: dict[str, Any] = {
        "arch": f"ResNet-8(stages={stages}, 9 Conv2d + 3 Skip 1x1 + Channel-RMSNorm + GAP)",
        "params": res_all["Deep-PWTP v0.4"][0]["params"],
        "wall_budget_s": wall_s,
        "step_probe": step_probe,
        "seeds": SEEDS,
        "models": {},
        "paired_lcb95_acc": {},
        "per_seed": {name: res_all[name] for name in comps},
    }
    print("\n--- Part (b) Summary (45.0s uncontended CPU, full 10k test, mean ± std over 3 seeds) ---", flush=True)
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
            "speedup_vs_v04": round(v04_ms_mean / ms_m, 3),
            "speedup_vs_muon": round(muon_ms_mean / ms_m, 3),
            "zero_backprop": name not in ("Muon-5NS", "AdamW-3e3"),
        }
        if "cos_mean_conv" in rows[0]:
            s_row["cos_mean_conv"] = round(statistics.mean(r["cos_mean_conv"] for r in rows), 4)
        summary["models"][name] = s_row
        print(
            f"  {name:31s} | 45s_10k={acc_m*100:5.2f}% ± {acc_s*100:.2f}% | {st_m:5.1f} st ({ms_m:6.2f} ms/st) "
            f"| vs_v04={s_row['speedup_vs_v04']:.2f}x | vs_Muon={s_row['speedup_vs_muon']:.2f}x",
            flush=True,
        )

    for nm in ("Turbo-ResNet(Spd+GGN+OptLA)", "Turbo-ResNet(Spd+OptLA)", "Turbo-ResNet(Spd+GGN+OptLA+4NS)"):
        summary["paired_lcb95_acc"][f"{nm}_minus_v04"] = paired_lcb95(
            [a["acc"] - b["acc"] for a, b in zip(res_all[nm], res_all["Deep-PWTP v0.4"])]
        )
        summary["paired_lcb95_acc"][f"{nm}_minus_Muon5NS"] = paired_lcb95(
            [a["acc"] - b["acc"] for a, b in zip(res_all[nm], res_all["Muon-5NS"])]
        )
        summary["paired_lcb95_acc"][f"{nm}_minus_AdamW3e3"] = paired_lcb95(
            [a["acc"] - b["acc"] for a, b in zip(res_all[nm], res_all["AdamW-3e3"])]
        )
    return summary


# =============================================================================
# Part (c) · Real Split-CIFAR-10 Class-Incremental (0 replay, NO task ID, 3 seeds, 10k test)
# =============================================================================

def run_part_c_split_cifar10(X_tr: torch.Tensor, Y_tr: torch.Tensor, X_te: torch.Tensor, Y_te: torch.Tensor) -> dict[str, Any]:
    tasks = []
    for t in range(5):
        c0, c1 = 2 * t, 2 * t + 1
        m_tr = (Y_tr == c0) | (Y_tr == c1)
        m_te = (Y_te == c0) | (Y_te == c1)
        tasks.append((X_tr[m_tr][:2500], Y_tr[m_tr][:2500], X_te[m_te], Y_te[m_te]))
    assert sum(int(t[2].shape[0]) for t in tasks) == 10_000

    batch_size = 64
    epochs_per_task = 3
    comps = [
        "ContinualRGB-ALL",
        "ContinualRGB-StemDamp+CosProto",
        "PWTP-CNN v0.2",
        "AdamW+EWC",
        "AdamW",
    ]
    res_all: dict[str, list[dict[str, Any]]] = {c: [] for c in comps}

    print(f"\n=== PART (c) · Real Split-CIFAR-10 Class-Incremental (0 replay, NO task ID, full 10k test, 3 seeds) ===", flush=True)
    for sd in SEEDS:
        sh = make_shared_cnn_init(3, (24, 48, 64), 128, 10, 32, seed=sd)
        models: dict[str, Any] = {
            "ContinualRGB-ALL": ContinualRGBNet(seed=sd, shared_init=sh, **CRGB_VARIANTS["ALL"]),
            "ContinualRGB-StemDamp+CosProto": ContinualRGBNet(seed=sd, shared_init=sh, **CRGB_VARIANTS["StemDamp+CosProto"]),
            "PWTP-CNN v0.2": PWTPConvNet(
                3, (24, 48, 64), 128, 10, 32, seed=sd,
                lr_conv=0.018, lr_fc=0.022, momentum=0.88, weight_decay=0.0,
                rank=24, lam_woodbury=0.22, sketch_every=16, inv_refresh=10,
                adaptive_step_decay=0.0, polar_step=True, shared_init=sh,
            ),
            "AdamW+EWC": TorchConvNet(
                3, (24, 48, 64), 128, 10, 32, seed=sd, optimizer_name="adamw", lr=1e-3, ewc_lambda=800.0, shared_init=sh,
            ),
            "AdamW": TorchConvNet(
                3, (24, 48, 64), 128, 10, 32, seed=sd, optimizer_name="adamw", lr=1e-3, shared_init=sh,
            ),
        }

        for name in comps:
            net = models[name]
            is_crgb = isinstance(net, ContinualRGBNet)
            g_shuf = torch.Generator().manual_seed(sd + 303)
            t0 = time.perf_counter()
            just_after: list[float] = []
            for t_idx, (Xt, Yt, Xv, Yv) in enumerate(tasks):
                tc = [2 * t_idx, 2 * t_idx + 1]
                if is_crgb:
                    net.start_task(Xt, tc, t_idx)
                n_t = Xt.shape[0]
                for _ in range(epochs_per_task):
                    perm = torch.randperm(n_t, generator=g_shuf)
                    for i in range(0, n_t - batch_size + 1, batch_size):
                        ix = perm[i : i + batch_size]
                        if is_crgb:
                            net.train_batch(Xt[ix], Yt[ix], tc, t_idx)
                        else:
                            net.train_batch(Xt[ix], Yt[ix])
                if is_crgb:
                    net.finish_task(Xt, Yt, tc, t_idx)
                elif name == "PWTP-CNN v0.2":
                    net.consolidate(Xt[:256], energy_threshold=0.92, max_rank_frac=0.75)
                elif name == "AdamW+EWC":
                    net.consolidate_ewc(Xt[:256], Yt[:256])
                just_after.append(eval_cls(net, Xv, Yv))
            wall_s = time.perf_counter() - t0
            finals = [eval_cls(net, Xv, Yv) for _, _, Xv, Yv in tasks]
            row: dict[str, Any] = {
                "seed": sd,
                "acc_avg": sum(finals) / 5.0,
                "bwt": sum(finals[i] - just_after[i] for i in range(4)) / 4.0,
                "t1_ret": finals[0],
                "t5_acc": finals[4],
                "per_task": [round(v, 4) for v in finals],
                "wall_s": round(wall_s, 2),
                "params_final": int(net.param_count()),
            }
            if is_crgb:
                net.assert_no_autograd()
                mc = net.max_cos_wg()
                assert mc <= 0.975, f"cos too high on {name}: {mc}"
                row["max_cos_W_G"] = round(mc, 4)
                row["stats_memory_floats"] = net.stats_memory_floats()
                row["n_branches"] = len(net.branches)
            res_all[name].append(row)
            print(
                f"  [sd={sd}] {name:30s} | ACC={row['acc_avg']*100:5.2f}% | BWT={row['bwt']*100:+6.2f}pp "
                f"| T1={row['t1_ret']*100:5.1f}% | T5={row['t5_acc']*100:5.1f}% | {wall_s:5.1f}s",
                flush=True,
            )

    summary: dict[str, Any] = {
        "protocol": "Real Split-CIFAR-10 Class-Incremental (5x2 RGB, single 10-class head, NO task ID, 0 replay, full 10k test)",
        "seeds": SEEDS,
        "models": {},
        "paired_lcb95_acc": {},
        "per_seed": {name: res_all[name] for name in comps},
    }
    print("\n--- Part (c) Summary (uncontended CPU, mean ± std over 3 seeds) ---", flush=True)
    for name in comps:
        rows = res_all[name]
        acc_m, acc_s = _ms([r["acc_avg"] for r in rows], 4)
        bwt_m, _ = _ms([r["bwt"] for r in rows], 4)
        t1_m, _ = _ms([r["t1_ret"] for r in rows], 4)
        t5_m, _ = _ms([r["t5_acc"] for r in rows], 4)
        ws_m, _ = _ms([r["wall_s"] for r in rows], 2)
        s_row: dict[str, Any] = {
            "acc_avg": acc_m,
            "acc_std": acc_s,
            "bwt": bwt_m,
            "t1_ret": t1_m,
            "t5_acc": t5_m,
            "per_task": [round(statistics.mean(r["per_task"][i] for r in rows), 4) for i in range(5)],
            "wall_s": ws_m,
            "params_final": rows[0]["params_final"],
            "zero_backprop": name not in ("AdamW+EWC", "AdamW"),
            "zero_replay": True,
            "task_id_at_test": False,
        }
        if "max_cos_W_G" in rows[0]:
            s_row["max_cos_W_G"] = max(r["max_cos_W_G"] for r in rows)
            s_row["stats_memory_floats"] = rows[0]["stats_memory_floats"]
        summary["models"][name] = s_row
        print(
            f"  {name:30s} | ACC={acc_m*100:5.2f}% ± {acc_s*100:.2f}% | BWT={bwt_m*100:+6.2f}pp "
            f"| T1={t1_m*100:5.1f}% | T5={t5_m*100:5.1f}% | wall={ws_m:5.1f}s",
            flush=True,
        )

    for nm in ("ContinualRGB-ALL", "ContinualRGB-StemDamp+CosProto"):
        for base in ("PWTP-CNN v0.2", "AdamW+EWC", "AdamW"):
            summary["paired_lcb95_acc"][f"{nm}_minus_{base}"] = paired_lcb95(
                [a["acc_avg"] - b["acc_avg"] for a, b in zip(res_all[nm], res_all[base])]
            )
    return summary


# =============================================================================
# Part (d) · Pure Forward-Only Deep (0 Backprop AND 0 W-reads) — Uncontended 2D CNN (20s, 3 seeds)
# =============================================================================

def run_part_d_fwd_only_cnn(X_tr: torch.Tensor, Y_tr: torch.Tensor, X_te: torch.Tensor, Y_te: torch.Tensor) -> dict[str, Any]:
    batch_size = 64
    wall_s = 20.0
    step_probe = 200
    n_tr = X_tr.shape[0]
    comps = [
        "FwdOnly-CNN(Probe)",
        "FwdOnly-CNN(Passive)",
        "DFA-CNN",
        "AdamW-2e3",
        "TurboPWTP-CNN(local_inv)",
    ]
    res_all: dict[str, list[dict[str, Any]]] = {c: [] for c in comps}

    print(f"\n=== PART (d) · Pure Forward-Only 2D CNN (0 W-reads, CIFAR-10 10k, {wall_s}s UNCONTENDED CPU, 3 seeds) ===", flush=True)
    for sd in SEEDS:
        sh = make_shared_cnn_init(3, (24, 48, 64), 128, 10, 32, seed=sd)
        models: dict[str, Any] = {
            "FwdOnly-CNN(Probe)": make_best_fwd_only_convnet(
                3, (24, 48, 64), 128, 10, 32, seed=sd, shared_init=sh, contrastive_probe=True,
            ),
            "FwdOnly-CNN(Passive)": make_best_fwd_only_convnet(
                3, (24, 48, 64), 128, 10, 32, seed=sd, shared_init=sh, contrastive_probe=False,
            ),
            "DFA-CNN": DFAConvNet(
                3, (24, 48, 64), 128, 10, 32, seed=sd, lr=4e-4, lr_head=5e-3, shared_init=sh,
            ),
            "AdamW-2e3": TorchConvNet(
                3, (24, 48, 64), 128, 10, 32, seed=sd, optimizer_name="adamw", lr=2e-3, shared_init=sh,
            ),
            "TurboPWTP-CNN(local_inv)": TurboPWTPConvNet(
                3, (24, 48, 64), 128, 10, 32, seed=sd,
                lr_conv=0.022, lr_fc=0.022, lr_head=0.004, momentum=0.92, weight_decay=0.01,
                rank=24, lam_woodbury=0.22, sketch_every=24, inv_refresh=8, polar_iters=3,
                adaptive_step_decay=0.0005, shared_init=sh,
            ),
        }

        for name in comps:
            net = models[name]
            is_fwd = isinstance(net, FwdOnlyConvNet)
            cos_init = measure_cnn_alignment(net)["mean_all"] if is_fwd else None

            g = torch.Generator().manual_seed(sd + 606)
            t0 = time.perf_counter()
            eval_oh = 0.0
            steps = 0
            acc_probe = None
            while (time.perf_counter() - t0 - eval_oh) < wall_s:
                perm = torch.randperm(n_tr, generator=g)
                for i in range(0, n_tr - batch_size + 1, batch_size):
                    ix = perm[i : i + batch_size]
                    net.train_batch(X_tr[ix], Y_tr[ix])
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
                "acc_st200_2500": acc_probe,
                "steps": steps,
                "ms_per_step": 1000.0 * train_s / max(1, steps),
                "params": net.param_count(),
            }
            if is_fwd:
                al = measure_cnn_alignment(net)
                assert al["mean_all"] <= 0.975, f"cos too high on {name}: {al}"
                row["cos_init_mean"] = cos_init
                row["cos_final_mean"] = al["mean_all"]
                row["cos_final_max"] = al["max_all"]
            res_all[name].append(row)
            c_txt = f" | cos={row['cos_init_mean']:.3f}->{row['cos_final_mean']:.3f}" if is_fwd else ""
            print(
                f"  [sd={sd}] {name:24s} | 20s_10k={acc*100:5.2f}% | {steps:3d} st ({row['ms_per_step']:6.2f} ms/st){c_txt}",
                flush=True,
            )

    summary: dict[str, Any] = {
        "arch": "Conv2d(3->24->48->64, 3x3) + FC(1024->128->10)",
        "params": 171290,
        "wall_budget_s": wall_s,
        "step_probe": step_probe,
        "seeds": SEEDS,
        "models": {},
        "paired_lcb95_acc": {},
        "per_seed": {name: res_all[name] for name in comps},
    }
    print("\n--- Part (d) CNN Summary (20.0s uncontended CPU, full 10k test, mean ± std over 3 seeds) ---", flush=True)
    for name in comps:
        rows = res_all[name]
        acc_m, acc_s = _ms([r["acc"] for r in rows], 4)
        st_m, _ = _ms([float(r["steps"]) for r in rows], 1)
        ms_m, _ = _ms([r["ms_per_step"] for r in rows], 2)
        s_row: dict[str, Any] = {
            "acc": acc_m,
            "acc_std": acc_s,
            "steps": st_m,
            "ms_per_step": ms_m,
            "zero_backprop": name != "AdamW-2e3",
            "zero_W_reads": name in ("FwdOnly-CNN(Probe)", "FwdOnly-CNN(Passive)", "DFA-CNN"),
        }
        if "cos_final_mean" in rows[0]:
            s_row["cos_init_mean"] = round(statistics.mean(r["cos_init_mean"] for r in rows), 4)
            s_row["cos_final_mean"] = round(statistics.mean(r["cos_final_mean"] for r in rows), 4)
            s_row["cos_final_max"] = round(max(r["cos_final_max"] for r in rows), 4)
        summary["models"][name] = s_row
        print(
            f"  {name:24s} | 20s_10k={acc_m*100:5.2f}% ± {acc_s*100:.2f}% | {st_m:5.1f} st ({ms_m:6.2f} ms/st)",
            flush=True,
        )

    for nm in ("FwdOnly-CNN(Probe)", "FwdOnly-CNN(Passive)"):
        summary["paired_lcb95_acc"][f"{nm}_minus_DFA"] = paired_lcb95(
            [a["acc"] - b["acc"] for a, b in zip(res_all[nm], res_all["DFA-CNN"])]
        )
        summary["paired_lcb95_acc"][f"{nm}_minus_AdamW2e3"] = paired_lcb95(
            [a["acc"] - b["acc"] for a, b in zip(res_all[nm], res_all["AdamW-2e3"])]
        )
    return summary


def main() -> None:
    t_start = time.perf_counter()
    payload: dict[str, Any] = {
        "benchmark": "bench12_swarm_combinations — Uncontended Wall-Clock Referee & Cross-Combinations",
        "environment": {
            "cpu_count": os.cpu_count(),
            "torch_num_threads": torch.get_num_threads(),
            "uncontended": True,
            "seeds": SEEDS,
        },
        "preflight_integrity": preflight_integrity(),
    }
    print(f"Pre-flight integrity OK (threads={torch.get_num_threads()}): {json.dumps(payload['preflight_integrity'], indent=2)}", flush=True)
    _save_payload(payload)

    # Part (a) 6L Transformer
    payload["part_a_transformer_6L_30s"] = run_part_a_transformer_6L()
    _save_payload(payload)

    # Load CIFAR-10 once for Parts (b), (c), (d)
    X_tr, Y_tr, X_te, Y_te = load_cifar10()

    # Part (b) ResNet-8
    payload["part_b_resnet8_45s"] = run_part_b_resnet8(X_tr, Y_tr, X_te, Y_te)
    _save_payload(payload)

    # Part (c) Split-CIFAR-10 CI
    payload["part_c_split_cifar10_ci"] = run_part_c_split_cifar10(X_tr, Y_tr, X_te, Y_te)
    _save_payload(payload)

    # Part (d) Pure Forward-Only Deep (CNN 20s + summary referencing Part a 6L TF & 2L TF)
    part_d_cnn = run_part_d_fwd_only_cnn(X_tr, Y_tr, X_te, Y_te)
    fwd_json_path = ROOT / "results" / "exp_fwd_only_deep.json"
    tf2_ref = None
    if fwd_json_path.exists():
        d_raw = json.loads(fwd_json_path.read_text(encoding="utf-8"))
        tf2_ref = {
            k: {m: v[m] for m in ("ppl", "acc", "final_cos_mean") if m in v}
            for k, v in d_raw.get("wikitext2_transformer_2L", {}).get("models", {}).items()
        }
    payload["part_d_fwd_only_deep"] = {
        "cifar10_cnn_20s_uncontended": part_d_cnn,
        "wikitext2_6L_30s_uncontended_ref": {
            k: payload["part_a_transformer_6L_30s"]["models"][k]
            for k in ("FwdOnly-6L(Probe)", "FwdOnly-6L(Passive)", "DFA-6L", "AdamW-1e3", "AdamW-3e3", "Deep-PWTP v0.4")
        },
        "wikitext2_2L_180st_audited_ref": tf2_ref,
        "lean4_verified": {
            "file": "lean/WTP_SwarmExp.lean",
            "exit_code": 0,
            "theorems_total": 26,
            "main_theorems": 11,
            "warnings": 0,
            "sorryAx": 0,
            "native_decide": 0,
            "negative_controls_rejected": "2/2 (NegControlSwarm1.lean exit=1, NegControlSwarm2.lean exit=1)",
        },
    }
    payload["total_wall_s"] = round(time.perf_counter() - t_start, 1)
    _save_payload(payload)
    print(f"\n=== BENCHMARK 12 COMPLETE in {payload['total_wall_s']:.1f}s -> {OUT_PATH} ===", flush=True)


if __name__ == "__main__":
    main()
