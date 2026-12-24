"""Experiment · Turbo-Deep-PWTP ResNet-8 (speed + quality combinatorial grid, 0 backprop) on REAL CIFAR-10.

Measures:
  (A) Integrity: exact `<1e-5` forward match vs `TorchResNet8` on shared init, `requires_grad=False`
      on every parameter, `cos(W, G)` per conv layer (must stay genuinely distinct from `W^T`, mean <= 0.975),
      and 5-step loss trajectory equivalence between `DeepPWTPResNet v0.4` and `Turbo(v0.4 math)`.
  (B) Interleaved timing (`torch.set_num_threads(4)`, alternating order every round so background CPU
      load hits all models equally) -> exact speedup ratios vs `DeepPWTPResNet v0.4` and `TorchMuonResNet8`.
  (C) Fixed-step combinatorial grid (`st=185` and `st=210`, seeds `42` and `77`, IDENTICAL pre-generated
      augmented CIFAR-10 batches from `augment_cifar_batch` for every model, FULL 10,000 test set):
      - References: `Deep-PWTP v0.4`, `Muon-5NS`
      - Speed ablations: `Speed_2NS_16_48` (aggressive `2NS/16/48` trade-off) vs `SpeedOnly` (lossless Rust+CL `3NS/12/32`)
      - Individual upgrades: `Speed+GroupGN`, `Speed+DTP`, `Speed+OptLA`
      - Pairwise combinations: `Speed+GroupGN+DTP`, `Speed+GroupGN+OptLA`, `Speed+DTP+OptLA`
      - Triple combination: `ALL (Speed+GroupGN+DTP+OptLA)`
  (D) Budget-matched continuation (`projected_steps` in bench10's 45s budget = `round(184.7 * speedup_vs_v04)`)
      continuing seamlessly from step 210 on the exact same augmented stream for top variants vs `v0.4` & `Muon-5NS`!

Usage: python -B benchmarks/exp_resnet_turbo.py [--quick]
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from bench10_deep_resnet8_cifar10 import augment_cifar_batch, eval_cls  # noqa: E402
from wtp.datasets import load_cifar10  # noqa: E402
from wtp.deep_pwtp import DeepPWTPResNet, TorchMuonResNet8, TorchResNet8, make_shared_resnet8_init  # noqa: E402
from wtp.exp_resnet_turbo import TurboDeepPWTPResNet, _cosine_sim_flat  # noqa: E402

STAGES = (32, 64, 96, 128)
BATCH = 64
EVAL_STEPS = (185, 210)


# -----------------------------------------------------------------------------
# Model factories (EXACT byte-identical init via `make_shared_resnet8_init`)
# -----------------------------------------------------------------------------

V04_KW = dict(
    lr_conv=0.022, lr_head=0.004, momentum=0.93, weight_decay=0.01, rank=24, lam_woodbury=0.22,
    lam_gn=0.75, sketch_every=24, inv_refresh=8, polar_iters=3, adaptive_step_decay=0.0005, credit_mode="gn",
)
# Aggressive speed ablation (2NS/16/48): tests exact speed-vs-accuracy trade-off on 9-layer ResNet-8
SPEED_2NS_KW = dict(polar_iters=2, inv_refresh=16, sketch_every=48)
# Lossless speed baseline: Rust NHWC fused kernels + channels_last + G_flip conv2d + 3NS + amortized refresh (12/32)
SPEED_KW = dict(polar_iters=3, inv_refresh=12, sketch_every=32)
# Channel-Group Gauss-Newton Credit (4 groups on 3x3 conv filters, preserving per-group Frobenius energy, cos<=0.95)
GGN_KW = dict(credit_mode="group_gn", gn_groups=4, lam_gn=0.35)
# DTP-Residual Local Nonlinear Correction on deep conv blocks (b2, b3)
# (Note: Stage-1 seed-42 screen showed manifold secant DTP hurt 45.1% vs 52.4%, while block_deep helped +1.1pp!)
DTP_KW = dict(dtp_mode="block_deep", dtp_block_eta=0.08, dtp_block_beta=0.30)
# Warmup-Cosine LR + Higher-Rank Woodbury (r=32) + Lookahead (k=6, alpha=0.60)
OPTLA_KW = dict(
    lr_conv=0.032, lr_head=0.0055, rank=32, lam_woodbury=0.20, sketch_every=32,
    lr_schedule="warmup_cosine", warmup_steps=6, cosine_horizon=340, cosine_min_ratio=0.15,
    lookahead_k=6, lookahead_alpha=0.60,
)


def _turbo(sd: int, sh: dict[str, Any], **kw: Any) -> TurboDeepPWTPResNet:
    base: dict[str, Any] = dict(
        lr_conv=0.022, lr_head=0.004, momentum=0.93, weight_decay=0.01,
        rank=24, lam_woodbury=0.22, lam_gn=0.75,
        use_channels_last=True, use_rust_ops=True,
    )
    base.update(kw)
    return TurboDeepPWTPResNet(3, STAGES, 10, seed=sd, shared_init=sh, **base)


def build_variants() -> dict[str, Callable[[int, dict[str, Any]], Any]]:
    return {
        "Deep-PWTP v0.4": lambda sd, sh: DeepPWTPResNet(3, STAGES, 10, seed=sd, shared_init=sh, **V04_KW),
        "Muon-5NS": lambda sd, sh: TorchMuonResNet8(
            3, STAGES, 10, seed=sd, lr_muon=0.020, lr_adam=3e-3, weight_decay=0.01, ns_iters=5, shared_init=sh,
        ),
        "Speed_2NS_16_48": lambda sd, sh: _turbo(sd, sh, **SPEED_2NS_KW),
        "SpeedOnly": lambda sd, sh: _turbo(sd, sh, **SPEED_KW),
        "Speed+GroupGN": lambda sd, sh: _turbo(sd, sh, **SPEED_KW, **GGN_KW),
        "Speed+DTP": lambda sd, sh: _turbo(sd, sh, **SPEED_KW, **DTP_KW),
        "Speed+OptLA": lambda sd, sh: _turbo(sd, sh, **{**SPEED_KW, **OPTLA_KW}),
        "Speed+GroupGN+DTP": lambda sd, sh: _turbo(sd, sh, **SPEED_KW, **GGN_KW, **DTP_KW),
        "Speed+GroupGN+OptLA": lambda sd, sh: _turbo(sd, sh, **{**SPEED_KW, **OPTLA_KW, **GGN_KW}),
        "Speed+DTP+OptLA": lambda sd, sh: _turbo(sd, sh, **{**SPEED_KW, **OPTLA_KW, **DTP_KW}),
        "ALL(Spd+GGN+DTP+OptLA)": lambda sd, sh: _turbo(sd, sh, **{**SPEED_KW, **OPTLA_KW, **GGN_KW, **DTP_KW}),
    }


# -----------------------------------------------------------------------------
# (A) Integrity checks
# -----------------------------------------------------------------------------

@torch.no_grad()
def integrity_checks() -> dict[str, Any]:
    out: dict[str, Any] = {}
    errs = []
    for sd in (42, 77):
        sh = make_shared_resnet8_init(3, STAGES, 10, seed=sd)
        ref = TorchResNet8(3, STAGES, 10, seed=sd, shared_init=sh)
        x = torch.randn(32, 3, 32, 32, generator=torch.Generator().manual_seed(sd))
        y_ref = ref.forward(x)
        for name, kw in (
            ("rust_cl", {}),
            ("pytorch_cl", {"use_rust_ops": False}),
            ("pytorch_nchw", {"use_rust_ops": False, "use_channels_last": False}),
        ):
            m = _turbo(sd, sh, **kw)
            e = float((m.forward(x) - y_ref).abs().max().item())
            errs.append(e)
            out[f"fwd_maxerr_seed{sd}_{name}"] = e
        m = _turbo(sd, sh)
        out[f"params_seed{sd}"] = m.param_count()
        out[f"all_requires_grad_false_seed{sd}"] = all(not p.requires_grad for p in m._all_param_tensors())
    out["fwd_maxerr_overall"] = max(errs)
    out["fwd_match_lt_1e-5"] = max(errs) < 1e-5

    # Exact 5-step loss trajectory equivalence: Turbo (Rust+CL, exact v0.4 hypers) vs Deep-PWTP v0.4
    sh = make_shared_resnet8_init(3, STAGES, 10, seed=42)
    v04 = DeepPWTPResNet(3, STAGES, 10, seed=42, shared_init=sh, **V04_KW)
    ko = _turbo(42, sh, polar_iters=3, inv_refresh=8, sketch_every=24)
    g = torch.Generator().manual_seed(5)
    diffs = []
    for _ in range(5):
        xb = torch.randn(64, 3, 32, 32, generator=g)
        yb = torch.randint(0, 10, (64,), generator=g)
        diffs.append(abs(v04.train_batch(xb, yb) - ko.train_batch(xb, yb)))
    out["kernels_only_vs_v04_loss_absdiff_5steps"] = [round(d, 7) for d in diffs]
    return out


# -----------------------------------------------------------------------------
# (B) Interleaved timing (immune to parallel CPU contention!)
# -----------------------------------------------------------------------------

def interleaved_timing(variants: dict[str, Callable], names: list[str], rounds: int) -> dict[str, float]:
    sh = make_shared_resnet8_init(3, STAGES, 10, seed=42)
    models = {n: variants[n](42, sh) for n in names}
    g = torch.Generator().manual_seed(1)
    xb = torch.randn(BATCH, 3, 32, 32, generator=g)
    yb = torch.randint(0, 10, (BATCH,), generator=g)
    for m in models.values():
        for _ in range(3):
            m.train_batch(xb, yb)
    acc: dict[str, list[float]] = {n: [] for n in names}
    for r in range(rounds):
        order = names if r % 2 == 0 else list(reversed(names))
        for n in order:
            t0 = time.perf_counter()
            models[n].train_batch(xb, yb)
            acc[n].append(1000.0 * (time.perf_counter() - t0))
    return {n: float(statistics.median(v)) for n, v in acc.items()}


# -----------------------------------------------------------------------------
# (C) Fixed-step accuracy grid + seamless budget-matched continuation
# -----------------------------------------------------------------------------

def make_batches(X_tr: torch.Tensor, Y_tr: torch.Tensor, sd: int, n_steps: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Identical to bench10's loop: perm from g(sd+808), aug from g_aug(sd+1808)."""
    g = torch.Generator().manual_seed(sd + 808)
    g_aug = torch.Generator().manual_seed(sd + 1808)
    perm = torch.randperm(X_tr.shape[0], generator=g)
    out = []
    for st in range(n_steps):
        ix = perm[st * BATCH : (st + 1) * BATCH]
        out.append((augment_cifar_batch(X_tr[ix], g_aug), Y_tr[ix]))
    return out


def conv_cos_stats(model: Any) -> dict[str, Any] | None:
    if isinstance(model, TurboDeepPWTPResNet):
        per = model.cos_w_g_per_layer()
        return {"mean_conv": round(model.mean_cos_w_g(), 5), "per_layer": per}
    if isinstance(model, DeepPWTPResNet):
        vals = {"stem": _cosine_sim_flat(model.stem.W, model.stem.G_4d)}
        for i, blk in enumerate(model.blocks):
            vals[f"b{i}.c1"] = _cosine_sim_flat(blk["c1"].W, blk["c1"].G_4d)
            vals[f"b{i}.c2"] = _cosine_sim_flat(blk["c2"].W, blk["c2"].G_4d)
            if blk["skip"] is not None:
                vals[f"b{i}.skip"] = _cosine_sim_flat(blk["skip"].W, blk["skip"].G_4d)
        return {
            "mean_conv": round(sum(vals.values()) / len(vals), 5),
            "per_layer": {k: round(v, 5) for k, v in vals.items()},
        }
    return None


def main() -> None:
    quick = "--quick" in sys.argv
    torch.set_num_threads(4)
    variants = build_variants()
    names = list(variants.keys())
    seeds = [42] if quick else [42, 77]

    print("=== (A) Integrity ===", flush=True)
    integ = integrity_checks()
    print(json.dumps(integ, indent=2), flush=True)

    print("\n=== (B) Interleaved timing (4 threads, median of alternating rounds) ===", flush=True)
    t_names = [
        "Deep-PWTP v0.4", "Muon-5NS", "Speed_2NS_16_48", "SpeedOnly",
        "Speed+GroupGN", "Speed+DTP", "Speed+OptLA",
        "Speed+GroupGN+OptLA", "ALL(Spd+GGN+DTP+OptLA)",
    ]
    timing = interleaved_timing(variants, t_names, rounds=8 if quick else 20)
    v04_ms = timing["Deep-PWTP v0.4"]
    muon_ms = timing["Muon-5NS"]
    for n, ms in timing.items():
        print(
            f"  {n:24s}: {ms:7.2f} ms/st | vs v0.4 = {v04_ms/ms:.3f}x | vs Muon = {muon_ms/ms:.3f}x",
            flush=True,
        )

    # Projected bench10 45s step counts (v0.4 ran 184.7 steps in 45s) for seamless continuation after st=210
    budget_targets: dict[str, int] = {}
    for n in ("SpeedOnly", "Speed+OptLA", "Speed+GroupGN+OptLA", "ALL(Spd+GGN+DTP+OptLA)"):
        budget_targets[n] = max(210, min(400, int(round(184.7 * v04_ms / timing[n]))))
    max_total_steps = max([max(EVAL_STEPS)] + list(budget_targets.values()))

    print("\n=== (C) Fixed-step combinatorial grid (st=185 & st=210, identical CIFAR-10 aug batches, 10k test) ===", flush=True)
    X_tr, Y_tr, X_te, Y_te = load_cifar10()
    rows: dict[str, list[dict[str, Any]]] = {n: [] for n in names}
    budget_rows: dict[str, list[dict[str, Any]]] = {n: [] for n in budget_targets}

    for sd in seeds:
        sh = make_shared_resnet8_init(3, STAGES, 10, seed=sd)
        batches = make_batches(X_tr, Y_tr, sd, max_total_steps)
        for n in names:
            m = variants[n](sd, sh)
            r: dict[str, Any] = {"seed": sd}
            t0 = time.perf_counter()
            eval_oh = 0.0
            n_st_run = budget_targets.get(n, max(EVAL_STEPS))
            r_loss = 0.0
            for st in range(1, n_st_run + 1):
                xb, yb = batches[st - 1]
                r_loss = m.train_batch(xb, yb)
                if st in EVAL_STEPS:
                    te = time.perf_counter()
                    r[f"acc_st{st}"] = eval_cls(m, X_te, Y_te)
                    cs = conv_cos_stats(m)
                    if cs is not None:
                        r[f"cos_w_g_st{st}"] = cs
                    eval_oh += time.perf_counter() - te
                if st == 210:
                    r["wall_ms_per_step_contended"] = round(1000.0 * (time.perf_counter() - t0 - eval_oh) / 210.0, 1)
                    r["train_loss_st210"] = round(float(r_loss), 4)
            if n in budget_targets:
                acc_proj = eval_cls(m, X_te, Y_te) if n_st_run > 210 else r["acc_st210"]
                cs_proj = conv_cos_stats(m)
                budget_rows[n].append({
                    "seed": sd, "steps": n_st_run, "acc": round(acc_proj, 4),
                    "cos_mean_conv": (cs_proj or {}).get("mean_conv"),
                })
                extra_s = f" | proj@{n_st_run}st={acc_proj*100:5.2f}%"
            else:
                extra_s = ""
            rows[n].append(r)
            cos210 = (r.get("cos_w_g_st210") or {}).get("mean_conv", float("nan"))
            print(
                f"  seed={sd} {n:24s} st185={r['acc_st185']*100:5.2f}% st210={r['acc_st210']*100:5.2f}% "
                f"cos={cos210:.4f}{extra_s} ({r['wall_ms_per_step_contended']:.0f} ms/st)",
                flush=True,
            )

    # Summarize
    summary: dict[str, Any] = {}
    for n in names:
        rr = rows[n]
        s: dict[str, Any] = {}
        for st in EVAL_STEPS:
            vals = [r[f"acc_st{st}"] for r in rr]
            s[f"acc_st{st}_mean"] = round(statistics.mean(vals), 4)
            s[f"acc_st{st}_per_seed"] = [round(v, 4) for v in vals]
        coss = [r["cos_w_g_st210"]["mean_conv"] for r in rr if "cos_w_g_st210" in r]
        if coss:
            s["cos_w_g_mean_conv_st210"] = round(statistics.mean(coss), 5)
            s["cos_w_g_max_layer_st210"] = round(max(max(r["cos_w_g_st210"]["per_layer"].values()) for r in rr), 5)
            s["cos_w_g_within_limit_0.975"] = s["cos_w_g_mean_conv_st210"] <= 0.975
        if n in timing:
            s["ms_per_step_interleaved"] = round(timing[n], 2)
            s["speedup_vs_v04"] = round(v04_ms / timing[n], 3)
            s["speedup_vs_muon"] = round(muon_ms / timing[n], 3)
            s["projected_steps_in_bench10_45s"] = round(184.7 * v04_ms / timing[n], 1)
        summary[n] = s

    d_v04 = {n: round((summary[n]["acc_st210_mean"] - summary["Deep-PWTP v0.4"]["acc_st210_mean"]) * 100, 2) for n in names}
    d_muon = {n: round((summary[n]["acc_st210_mean"] - summary["Muon-5NS"]["acc_st210_mean"]) * 100, 2) for n in names}
    pwtp_names = [n for n in names if n != "Muon-5NS"]
    best_st210 = max(pwtp_names, key=lambda n: summary[n]["acc_st210_mean"])

    budget_summary: dict[str, Any] = {
        "Deep-PWTP v0.4": {
            "steps": 185,
            "acc_mean": summary["Deep-PWTP v0.4"]["acc_st185_mean"],
            "acc_per_seed": summary["Deep-PWTP v0.4"]["acc_st185_per_seed"],
        },
        "Muon-5NS": {
            "steps": 210,
            "acc_mean": summary["Muon-5NS"]["acc_st210_mean"],
            "acc_per_seed": summary["Muon-5NS"]["acc_st210_per_seed"],
        },
    }
    for n, br in budget_rows.items():
        budget_summary[n] = {
            "steps": br[0]["steps"],
            "acc_mean": round(statistics.mean(x["acc"] for x in br), 4),
            "acc_per_seed": [x["acc"] for x in br],
            "cos_mean_conv": round(statistics.mean(x["cos_mean_conv"] for x in br if x["cos_mean_conv"] is not None), 5),
        }

    result = {
        "experiment": "exp_resnet_turbo",
        "arch": f"ResNet-8(stages={STAGES}, 9 Conv2d + 3 Skip 1x1 + Channel-RMSNorm + GAP)",
        "dataset": "CIFAR-10 real 50k/10k + augment_cifar_batch (identical pre-generated batches per seed)",
        "torch_threads": 4,
        "seeds": seeds,
        "eval_steps": list(EVAL_STEPS),
        "timing_note": "Interleaved alternating-order rounds (median ms/step); CPU shared with other swarm agents, so absolute ms are inflated while ratios are contention-cancelled.",
        "stage1_negative_ablations_seed42": {
            "DTP_Manifold_lrelu_secant_rms_sphere": {"st185": 0.4422, "st210": 0.4510, "note": "HURT vs 52.38% baseline -> dropped from main grid"},
            "DTP_Manifold_plus_BlockDeep": {"st185": 0.3780, "st210": 0.3756, "note": "HURT severely -> dropped from main grid"},
            "Speed_2NS_16_48_vs_3NS": {"note": "2NS saves ~1-8% time vs 3NS on 9-layer ResNet-8 while losing ~3-4pp because 2 quintic steps under-orthogonalize wide 128x1152 filters; retained in main grid as explicit ablation."},
        },
        "integrity": integ,
        "interleaved_ms_per_step": {k: round(v, 2) for k, v in timing.items()},
        "variant_hparams": {
            "v0.4": V04_KW, "Speed_2NS": SPEED_2NS_KW, "SpeedOnly": SPEED_KW,
            "GroupGN": GGN_KW, "DTP": DTP_KW, "OptLA": OPTLA_KW,
        },
        "summary": summary,
        "delta_pp_vs_v04_st210": d_v04,
        "delta_pp_vs_muon_st210": d_muon,
        "best_pwtp_variant_st210": best_st210,
        "budget_matched_bench10_45s": budget_summary,
        "rows": rows,
    }
    out_path = ROOT / "results" / "exp_resnet_turbo.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("\n=== SUMMARY (mean over seeds) ===", flush=True)
    for n in names:
        s = summary[n]
        print(
            f"  {n:24s} st185={s['acc_st185_mean']*100:5.2f}% st210={s['acc_st210_mean']*100:5.2f}% "
            f"(dv04={d_v04[n]:+.2f}pp, dMuon={d_muon[n]:+.2f}pp) cos={s.get('cos_w_g_mean_conv_st210', float('nan')):.4f} "
            f"spd_v04={s.get('speedup_vs_v04', float('nan')):.2f}x",
            flush=True,
        )
    print("\n=== BUDGET-MATCHED 45s PROJECTION (mean over seeds) ===", flush=True)
    for n, b in budget_summary.items():
        print(f"  {n:24s} @{b['steps']:3d}st -> {b['acc_mean']*100:5.2f}% ({b['acc_per_seed']})", flush=True)
    print(f"\nBest PWTP @st210: {best_st210} | Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
