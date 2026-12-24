"""Benchmark · Pure Forward-Only Deep Learning (`0` Backprop AND `0` Weight Transport).

Evaluates all Forward-Only Cross-Covariance Gauss-Newton combinations across three real architectures:
  1. **2-Layer Multi-Head Causal Transformer on WikiText-2** (`2L, d=96, H=4, d_ff=256, T=32`, 188K params)
  2. **6-Layer Deep Multi-Head Causal Transformer on WikiText-2** (`6L, d=128, H=4, d_ff=384, T=64`, 1.01M params, exact Bench 9 arch!)
  3. **2D CNN on Real CIFAR-10 RGB** (`Conv 3->24->48->64 + FC 1024->128->10`, 171K params, full 10K test set!)

Forward-Only Ablations & Combinations (ALL strictly `0` backprop AND `0` reads of forward weights `W`!):
  - `RawCov`: Single-batch centered cross-covariance `G_l = Cov(H,Z)(Cov(Z,Z) + lam I)^{-1}` + LocalRMS
  - `PerHeadCov` (or `PerGroupCov` on CNN): Per-head / per-group covariance estimation on `Q, K, V, O` / Conv2d
  - `BiasCorrEMA`: Bias-corrected EMA covariance across steps (`C_hat = C_ema / (1 - rho^t)`)
  - `PerHead+EMA+Polar` (`PerHeadCov+BiasCorrEMA+PolarStep`): **100% passive forward-only** + Woodbury `addmm` + 3-Step Polar Express
  - `Full+Probe+Polar` (`PerHeadCov+BiasCorrEMA+ContrastiveProbe+PolarStep`): adds Active Contrastive Forward Perturbation Probing

Strict Fair Baselines (byte-identical shared init & identical batch sequence per seed):
  - `DFA` (Direct Feedback Alignment: standard weight-transport-free baseline, 0 backprop, 0 W-reads)
  - `AdamW` (PyTorch official backprop)
  - `Deep-PWTP (local_inv)` / `TurboPWTP (local_inv)` (0 backprop, reads local `W` for damped GN / Polar credit)

Also tracks `cos(W, G_fwd_only)` trajectories from step 0 (`cos ≈ 0.00`) through training to prove
spontaneous alignment WITHOUT ever reading `W`, while verifying `mean_cos <= 0.975`.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wtp.datasets import load_cifar10, load_wikitext2_sequences
from wtp.deep_pwtp import DeepPWTPTransformer
from wtp.exp_fwd_only_deep import (
    DFACausalTransformer,
    DFAConvNet,
    FwdOnlyConvNet,
    FwdOnlyTransformer,
    measure_cnn_alignment,
    measure_transformer_alignment,
    verify_zero_weight_reads,
)
from wtp.turbo_pwtp import TurboPWTPConvNet
from wtp.wtp_cnn import TorchConvNet, make_shared_cnn_init
from wtp.wtp_transformer import TorchCausalTransformer, make_shared_transformer_init


@torch.no_grad()
def eval_lm(model: Any, X: torch.Tensor, Y: torch.Tensor, batch_size: int = 64) -> tuple[float, float]:
    tl = 0.0
    tc = 0
    tn = 0
    for s in range(0, X.shape[0], batch_size):
        lg = model.forward(X[s : s + batch_size])
        yb = Y[s : s + batch_size]
        V = lg.shape[-1]
        tl += float(F.cross_entropy(lg.reshape(-1, V), yb.reshape(-1), reduction="sum").item())
        tc += int((lg.argmax(dim=-1) == yb).sum().item())
        tn += int(yb.numel())
    return math.exp(min(20.0, tl / max(1, tn))), tc / max(1, tn)


@torch.no_grad()
def eval_cls(model: Any, X: torch.Tensor, Y: torch.Tensor, batch_size: int = 256) -> float:
    c = 0
    t = 0
    for s in range(0, X.shape[0], batch_size):
        pred = model.forward(X[s : s + batch_size]).argmax(dim=-1)
        c += int((pred == Y[s : s + batch_size]).sum().item())
        t += int(pred.numel())
    return c / max(1, t)


def _mean_std(vals: list[float], nd: int = 4) -> tuple[float, float]:
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return round(m, nd), round(s, nd)


def run_transformer_suite(
    *,
    tag: str,
    n_layers: int,
    d_model: int,
    n_heads: int,
    d_ff: int,
    seq_len: int,
    stride: int,
    batch_size: int,
    steps: int,
    seeds: list[int],
    max_val_seqs: int,
) -> dict[str, Any]:
    X_tr, Y_tr, X_va, Y_va, V = load_wikitext2_sequences(
        seq_len=seq_len, max_train_seqs=14_000, max_val_seqs=max_val_seqs, stride=stride
    )
    probe_steps = sorted(set([0, 1, 5, 15, 40, min(100, steps), steps]))

    model_order = [
        "RawCov",
        "PerHeadCov",
        "BiasCorrEMA",
        "PerHeadCov+BiasCorrEMA+PolarStep",
        "PerHeadCov+BiasCorrEMA+Probe+PolarStep",
        "DFA",
        "AdamW-3e3",
        "AdamW-1e3",
        "Deep-PWTP (local_inv)",
    ]
    res_all: dict[str, list[dict[str, Any]]] = {m: [] for m in model_order}
    fwd_diff_max = 0.0

    print(
        f"\n=== {tag}: CausalTransformer({n_layers}L, d={d_model}, H={n_heads}, d_ff={d_ff}, T={seq_len}, V={V}) "
        f"| steps={steps}, B={batch_size}, seeds={seeds} ===",
        flush=True,
    )

    n_tr = X_tr.shape[0]
    for sd in seeds:
        sh = make_shared_transformer_init(V, seq_len, d_model, n_heads, d_ff, n_layers, sd)
        models: dict[str, Any] = {
            "RawCov": FwdOnlyTransformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd,
                per_head_cov=False, bias_corr_ema=False, contrastive_probe=False, polar_step=False,
                lam_gn=0.12, lr_rms=0.0035, lr_head=0.0035, inv_refresh=6, shared_init=sh,
            ),
            "PerHeadCov": FwdOnlyTransformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd,
                per_head_cov=True, bias_corr_ema=False, contrastive_probe=False, polar_step=False,
                lam_gn=0.12, lr_rms=0.0035, lr_head=0.0035, inv_refresh=6, shared_init=sh,
            ),
            "BiasCorrEMA": FwdOnlyTransformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd,
                per_head_cov=False, bias_corr_ema=True, contrastive_probe=False, polar_step=False,
                lam_gn=0.12, lr_rms=0.0035, lr_head=0.0035, inv_refresh=6, shared_init=sh,
            ),
            "PerHeadCov+BiasCorrEMA+PolarStep": FwdOnlyTransformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd,
                per_head_cov=True, bias_corr_ema=True, contrastive_probe=False, polar_step=True,
                lam_gn=0.12, lr=0.024, lr_head=0.0035, inv_refresh=6, polar_iters=3, shared_init=sh,
            ),
            "PerHeadCov+BiasCorrEMA+Probe+PolarStep": FwdOnlyTransformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd,
                per_head_cov=True, bias_corr_ema=True, contrastive_probe=True, polar_step=True,
                lam_gn=0.55, probe_n=64, probe_blend=0.85, probe_ema_rho=0.88,
                lr=0.024, lr_head=0.0035, inv_refresh=6, polar_iters=3, shared_init=sh,
            ),
            "DFA": DFACausalTransformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd, lr=3e-3, shared_init=sh,
            ),
            "AdamW-3e3": TorchCausalTransformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd, optimizer_name="adamw", lr=3e-3, shared_init=sh,
            ),
            "AdamW-1e3": TorchCausalTransformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd, optimizer_name="adamw", lr=1e-3, shared_init=sh,
            ),
            "Deep-PWTP (local_inv)": DeepPWTPTransformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd,
                lr=0.024, lr_head=0.0035, momentum=0.95, weight_decay=0.01,
                rank=20, lam_woodbury=0.25, lam_gn=0.75, sketch_every=24, inv_refresh=6,
                polar_iters=3, adaptive_step_decay=0.0004, credit_mode="head_gn", shared_init=sh,
            ),
        }

        # Verify exact < 1e-5 forward match on this exact architecture & seed
        with torch.no_grad():
            ref_out = models["AdamW-3e3"].forward(X_va[:4])
            for nm in ("PerHeadCov+BiasCorrEMA+Probe+PolarStep", "DFA"):
                d = float((ref_out - models[nm].forward(X_va[:4])).abs().max().item())
                fwd_diff_max = max(fwd_diff_max, d)
                assert d < 1e-5, f"Forward mismatch on {tag}/{nm}: {d}"

        # Deterministic shared minibatch schedule across ALL models for this seed
        g_sched = torch.Generator().manual_seed(sd + 909)
        batches: list[torch.Tensor] = []
        while len(batches) < steps:
            perm = torch.randperm(n_tr, generator=g_sched)
            for i in range(0, n_tr - batch_size + 1, batch_size):
                batches.append(perm[i : i + batch_size])
                if len(batches) >= steps:
                    break

        for name in model_order:
            net = models[name]
            is_fwd = isinstance(net, FwdOnlyTransformer)
            align_traj: dict[str, dict[str, float]] = {}
            if is_fwd:
                align_traj["0"] = measure_transformer_alignment(net)

            t0 = time.perf_counter()
            diag_oh = 0.0
            for st_idx, ix in enumerate(batches, start=1):
                net.train_batch(X_tr[ix], Y_tr[ix])
                if is_fwd and st_idx in probe_steps:
                    td0 = time.perf_counter()
                    align_traj[str(st_idx)] = measure_transformer_alignment(net)
                    diag_oh += time.perf_counter() - td0
            train_s = time.perf_counter() - t0 - diag_oh
            ppl, acc = eval_lm(net, X_va, Y_va)

            row: dict[str, Any] = {
                "seed": sd,
                "ppl": ppl,
                "acc": acc,
                "ms_per_step": 1000.0 * train_s / max(1, steps),
                "params": net.param_count(),
            }
            if is_fwd:
                final_al = align_traj[str(steps)]
                assert final_al["mean_all"] <= 0.975, f"cos(W, G) too high on {tag}/{name}: {final_al}"
                row["cos_trajectory"] = align_traj
                row["final_cos_mean"] = final_al["mean_all"]
                row["final_cos_max"] = final_al["max_all"]
            res_all[name].append(row)
            cos_str = f" | cos0->{steps}: {align_traj['0']['mean_all']:.3f}->{align_traj[str(steps)]['mean_all']:.3f}" if is_fwd else ""
            print(
                f"  [sd={sd}] {name:38s} | ppl={ppl:6.3f} | acc={acc*100:5.2f}% | {row['ms_per_step']:6.1f} ms/st{cos_str}",
                flush=True,
            )

    summary: dict[str, Any] = {
        "arch": f"CausalTransformer({n_layers}L, d={d_model}, H={n_heads}, d_ff={d_ff}, T={seq_len}, V={V})",
        "params": res_all["RawCov"][0]["params"],
        "steps": steps,
        "batch_size": batch_size,
        "seeds": seeds,
        "fwd_equivalence_max_diff": fwd_diff_max,
        "timing_note": "Measured during parallel swarm execution; fixed-step ppl/acc are hardware/contention invariant.",
        "models": {},
    }
    print(f"--- Summary {tag} ({summary['params']:,} params, {steps} steps, {len(seeds)} seeds) ---", flush=True)
    for name in model_order:
        rows = res_all[name]
        ppl_m, ppl_s = _mean_std([r["ppl"] for r in rows], 3)
        acc_m, acc_s = _mean_std([r["acc"] for r in rows], 4)
        ms_m, _ = _mean_std([r["ms_per_step"] for r in rows], 2)
        entry: dict[str, Any] = {
            "ppl": ppl_m,
            "ppl_std": ppl_s,
            "acc": acc_m,
            "acc_std": acc_s,
            "ms_per_step": ms_m,
            "weight_transport_free": name not in ("AdamW-3e3", "AdamW-1e3", "Deep-PWTP (local_inv)"),
            "zero_backprop": name not in ("AdamW-3e3", "AdamW-1e3"),
        }
        if "cos_trajectory" in rows[0]:
            # Average trajectory across seeds
            traj_avg: dict[str, dict[str, float]] = {}
            for st_k in rows[0]["cos_trajectory"].keys():
                keys_l = rows[0]["cos_trajectory"][st_k].keys()
                traj_avg[st_k] = {
                    kl: round(statistics.mean(r["cos_trajectory"][st_k][kl] for r in rows), 4)
                    for kl in keys_l
                }
            entry["cos_W_G_trajectory"] = traj_avg
            entry["final_cos_mean"] = traj_avg[str(steps)]["mean_all"]
            entry["final_cos_max"] = traj_avg[str(steps)]["max_all"]
        summary["models"][name] = entry
        c_info = f" | cos={entry['final_cos_mean']:.3f} (max={entry['final_cos_max']:.3f})" if "final_cos_mean" in entry else ""
        print(
            f"  {name:38s} | ppl={ppl_m:6.3f} ± {ppl_s:.3f} | acc={acc_m*100:5.2f}% | {ms_m:6.1f} ms/st{c_info}",
            flush=True,
        )
    return summary


def run_cnn_cifar10_suite(
    *,
    steps: int = 200,
    batch_size: int = 64,
    seeds: list[int] = [42, 77],
) -> dict[str, Any]:
    X_tr, Y_tr, X_te, Y_te = load_cifar10()
    probe_steps = sorted(set([0, 1, 5, 15, 40, min(100, steps), steps]))
    model_order = [
        "RawCov",
        "PerHeadCov",
        "BiasCorrEMA",
        "PerHeadCov+BiasCorrEMA+PolarStep",
        "PerHeadCov+BiasCorrEMA+Probe+PolarStep",
        "DFA",
        "AdamW-2e3",
        "Deep-PWTP (local_inv)",
    ]
    res_all: dict[str, list[dict[str, Any]]] = {m: [] for m in model_order}
    fwd_diff_max = 0.0

    print(
        f"\n=== CIFAR-10 2D CNN: Conv(3->24->48->64)+FC(1024->128->10) | steps={steps}, B={batch_size}, seeds={seeds} ===",
        flush=True,
    )
    n_tr = X_tr.shape[0]
    for sd in seeds:
        sh = make_shared_cnn_init(3, (24, 48, 64), 128, 10, 32, seed=sd)
        models: dict[str, Any] = {
            "RawCov": FwdOnlyConvNet(
                3, (24, 48, 64), 128, 10, 32, seed=sd,
                per_group_cov=False, bias_corr_ema=False, contrastive_probe=False, polar_step=False,
                lam_gn=0.08, lr_rms=0.0025, lr_head=0.004, inv_refresh=8, shared_init=sh,
            ),
            "PerHeadCov": FwdOnlyConvNet(
                3, (24, 48, 64), 128, 10, 32, seed=sd,
                per_group_cov=True, conv_groups=4, bias_corr_ema=False, contrastive_probe=False, polar_step=False,
                lam_gn=0.08, lr_rms=0.0025, lr_head=0.004, inv_refresh=8, shared_init=sh,
            ),
            "BiasCorrEMA": FwdOnlyConvNet(
                3, (24, 48, 64), 128, 10, 32, seed=sd,
                per_group_cov=False, bias_corr_ema=True, contrastive_probe=False, polar_step=False,
                lam_gn=0.08, lr_rms=0.0025, lr_head=0.004, inv_refresh=8, shared_init=sh,
            ),
            "PerHeadCov+BiasCorrEMA+PolarStep": FwdOnlyConvNet(
                3, (24, 48, 64), 128, 10, 32, seed=sd,
                per_group_cov=True, conv_groups=4, bias_corr_ema=True, contrastive_probe=False, polar_step=True,
                lam_gn=0.08, lr_conv=0.022, lr_fc=0.022, lr_head=0.004, inv_refresh=8, polar_iters=3, shared_init=sh,
            ),
            "PerHeadCov+BiasCorrEMA+Probe+PolarStep": FwdOnlyConvNet(
                3, (24, 48, 64), 128, 10, 32, seed=sd,
                per_group_cov=True, conv_groups=4, bias_corr_ema=True, contrastive_probe=True, polar_step=True,
                lam_gn=0.60, probe_n=64, probe_imgs=10, probe_blend=0.85, probe_ema_rho=0.90,
                lr_conv=0.022, lr_fc=0.022, lr_head=0.004, inv_refresh=8, polar_iters=3, shared_init=sh,
            ),
            "DFA": DFAConvNet(
                3, (24, 48, 64), 128, 10, 32, seed=sd, lr=4e-4, lr_head=5e-3, shared_init=sh,
            ),
            "AdamW-2e3": TorchConvNet(
                3, (24, 48, 64), 128, 10, 32, seed=sd, optimizer_name="adamw", lr=2e-3, shared_init=sh,
            ),
            "Deep-PWTP (local_inv)": TurboPWTPConvNet(
                3, (24, 48, 64), 128, 10, 32, seed=sd,
                lr_conv=0.022, lr_fc=0.022, lr_head=0.004, momentum=0.92, weight_decay=0.01,
                rank=24, lam_woodbury=0.22, sketch_every=24, inv_refresh=8, polar_iters=3,
                adaptive_step_decay=0.0005, shared_init=sh,
            ),
        }

        with torch.no_grad():
            ref_out = models["AdamW-2e3"].forward(X_te[:4])
            for nm in ("PerHeadCov+BiasCorrEMA+Probe+PolarStep", "DFA"):
                d = float((ref_out - models[nm].forward(X_te[:4])).abs().max().item())
                fwd_diff_max = max(fwd_diff_max, d)
                assert d < 1e-5, f"CNN forward mismatch on {nm}: {d}"

        g_sched = torch.Generator().manual_seed(sd + 606)
        batches: list[torch.Tensor] = []
        while len(batches) < steps:
            perm = torch.randperm(n_tr, generator=g_sched)
            for i in range(0, n_tr - batch_size + 1, batch_size):
                batches.append(perm[i : i + batch_size])
                if len(batches) >= steps:
                    break

        for name in model_order:
            net = models[name]
            is_fwd = isinstance(net, FwdOnlyConvNet)
            align_traj: dict[str, dict[str, float]] = {}
            if is_fwd:
                align_traj["0"] = measure_cnn_alignment(net)

            t0 = time.perf_counter()
            diag_oh = 0.0
            for st_idx, ix in enumerate(batches, start=1):
                net.train_batch(X_tr[ix], Y_tr[ix])
                if is_fwd and st_idx in probe_steps:
                    td0 = time.perf_counter()
                    align_traj[str(st_idx)] = measure_cnn_alignment(net)
                    diag_oh += time.perf_counter() - td0
            train_s = time.perf_counter() - t0 - diag_oh
            acc = eval_cls(net, X_te, Y_te)

            row: dict[str, Any] = {
                "seed": sd,
                "acc": acc,
                "ms_per_step": 1000.0 * train_s / max(1, steps),
                "params": net.param_count(),
            }
            if is_fwd:
                final_al = align_traj[str(steps)]
                assert final_al["mean_all"] <= 0.975, f"cos(W, G) too high on CNN/{name}: {final_al}"
                row["cos_trajectory"] = align_traj
                row["final_cos_mean"] = final_al["mean_all"]
                row["final_cos_max"] = final_al["max_all"]
            res_all[name].append(row)
            cos_str = f" | cos0->{steps}: {align_traj['0']['mean_all']:.3f}->{align_traj[str(steps)]['mean_all']:.3f}" if is_fwd else ""
            print(
                f"  [sd={sd}] {name:38s} | acc_10k={acc*100:5.2f}% | {row['ms_per_step']:6.1f} ms/st{cos_str}",
                flush=True,
            )

    summary: dict[str, Any] = {
        "arch": "Conv2d(3->24->48->64, 3x3) + FC(1024->128->10)",
        "note_per_head_cnn": "PerHeadCov on 2D CNN maps to 4-group channel-group covariance on Conv2d and FC1.",
        "params": res_all["RawCov"][0]["params"],
        "steps": steps,
        "batch_size": batch_size,
        "test_set_size": int(X_te.shape[0]),
        "seeds": seeds,
        "fwd_equivalence_max_diff": fwd_diff_max,
        "models": {},
    }
    print(f"--- Summary CIFAR-10 CNN ({summary['params']:,} params, {steps} steps, 10K test) ---", flush=True)
    for name in model_order:
        rows = res_all[name]
        acc_m, acc_s = _mean_std([r["acc"] for r in rows], 4)
        ms_m, _ = _mean_std([r["ms_per_step"] for r in rows], 2)
        entry: dict[str, Any] = {
            "acc": acc_m,
            "acc_std": acc_s,
            "ms_per_step": ms_m,
            "weight_transport_free": name not in ("AdamW-2e3", "Deep-PWTP (local_inv)"),
            "zero_backprop": name != "AdamW-2e3",
        }
        if "cos_trajectory" in rows[0]:
            traj_avg: dict[str, dict[str, float]] = {}
            for st_k in rows[0]["cos_trajectory"].keys():
                keys_l = rows[0]["cos_trajectory"][st_k].keys()
                traj_avg[st_k] = {
                    kl: round(statistics.mean(r["cos_trajectory"][st_k][kl] for r in rows), 4)
                    for kl in keys_l
                }
            entry["cos_W_G_trajectory"] = traj_avg
            entry["final_cos_mean"] = traj_avg[str(steps)]["mean_all"]
            entry["final_cos_max"] = traj_avg[str(steps)]["max_all"]
        summary["models"][name] = entry
        c_info = f" | cos={entry['final_cos_mean']:.3f} (max={entry['final_cos_max']:.3f})" if "final_cos_mean" in entry else ""
        print(
            f"  {name:38s} | acc_10k={acc_m*100:5.2f}% ± {acc_s*100:.2f}% | {ms_m:6.1f} ms/st{c_info}",
            flush=True,
        )
    return summary


def main() -> None:
    n_thr = min(4, max(1, (os.cpu_count() or 4) // 2))
    torch.set_num_threads(n_thr)
    out_path = ROOT / "results" / "exp_fwd_only_deep.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    audit = verify_zero_weight_reads()
    print(f"Structural audit passed: {audit}", flush=True)

    payload: dict[str, Any] = {
        "experiment": "Pure Forward-Only Deep Learning (0 Backprop AND 0 Weight Transport)",
        "torch_num_threads": n_thr,
        "structural_audit": audit,
    }

    # 1. 2-Layer Causal Transformer on WikiText-2
    payload["wikitext2_transformer_2L"] = run_transformer_suite(
        tag="WikiText-2 Transformer 2L",
        n_layers=2, d_model=96, n_heads=4, d_ff=256, seq_len=32, stride=16,
        batch_size=64, steps=180, seeds=[42, 77], max_val_seqs=512,
    )
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 2. 2D CNN on Real CIFAR-10 RGB
    payload["cifar10_cnn_2d"] = run_cnn_cifar10_suite(
        steps=200, batch_size=64, seeds=[42, 77],
    )
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 3. 6-Layer Deep Causal Transformer on WikiText-2 (1.01M params, exact Bench 9 arch & st=120 probe!)
    payload["wikitext2_transformer_6L"] = run_transformer_suite(
        tag="WikiText-2 Transformer 6L (1.01M)",
        n_layers=6, d_model=128, n_heads=4, d_ff=384, seq_len=64, stride=24,
        batch_size=32, steps=120, seeds=[42, 77], max_val_seqs=512,
    )
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved complete results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
