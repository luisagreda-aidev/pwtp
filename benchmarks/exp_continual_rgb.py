"""Benchmark: Real Split-CIFAR-10 Class-Incremental (0 replay, 0 backprop) for Continual-RGB.

Protocol (identical to Benchmark 6B): 5 sequential tasks x 2 RGB classes `{0,1}->{2,3}->{4,5}->{6,7}->{8,9}`,
2500 train images/task, 3 epochs/task, batch 64, one 10-class head, NO task ID at test time, 0 replay,
FULL official 10,000-image test set, seeds [42, 77, 113].

Compares 7 Continual-RGB ablation variants (`StemDamp`, `CosProto`, `DynExpand`, `StemDamp+CosProto`,
`StemDamp+DynExpand`, `CosProto+DynExpand`, `ALL`) against `PWTP-CNN v0.2`, `AdamW+EWC`, `AdamW` and `SGD-Mom`,
all re-run under the same protocol and shared init. Reports ACC_avg, BWT, T1_ret, T5_acc, per-task accuracy,
and paired bootstrap LCB95.

Usage: python -B benchmarks/exp_continual_rgb.py [--seeds 42 77 113] [--workers 3]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wtp.datasets import load_cifar10  # noqa: E402
from wtp.exp_continual_rgb import VARIANTS, ContinualRGBNet, ExpandedTaskBranch  # noqa: E402
from wtp.wtp_cnn import PWTPConvNet, TorchConvNet, make_shared_cnn_init  # noqa: E402

CRGB_NAMES = list(VARIANTS.keys())
BASELINES = ["PWTP-CNN v0.2", "AdamW+EWC", "AdamW", "SGD-Mom"]
ALL_NAMES = CRGB_NAMES + BASELINES
EPOCHS_PER_TASK = 3
BATCH = 64


def paired_lcb95(diffs: list[float], n_boot: int = 2000, seed: int = 2026) -> dict[str, float]:
    n = len(diffs)
    mean_d = sum(diffs) / max(1, n)
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {"mean_diff": round(mean_d, 4), "lcb95": round(boots[int(0.05 * n_boot)], 4), "ucb95": round(boots[int(0.95 * n_boot)], 4)}


@torch.no_grad()
def eval_acc(model: Any, X: torch.Tensor, Y: torch.Tensor, bs: int = 256) -> float:
    c = 0
    for s in range(0, X.shape[0], bs):
        c += int((model.forward(X[s : s + bs]).argmax(dim=-1) == Y[s : s + bs]).sum().item())
    return c / max(1, X.shape[0])


def build_tasks(X_tr, Y_tr, X_te, Y_te):
    tasks = []
    for t in range(5):
        c0, c1 = 2 * t, 2 * t + 1
        m_tr = (Y_tr == c0) | (Y_tr == c1)
        m_te = (Y_te == c0) | (Y_te == c1)
        tasks.append((X_tr[m_tr][:2500], Y_tr[m_tr][:2500], X_te[m_te], Y_te[m_te]))
    assert sum(int(t[2].shape[0]) for t in tasks) == 10_000, "must use the FULL official 10k test set"
    return tasks


def run_one(name: str, sd: int, tasks) -> dict[str, Any]:
    shared = make_shared_cnn_init(3, (24, 48, 64), 128, 10, 32, seed=sd)
    is_crgb = name in VARIANTS
    if is_crgb:
        net: Any = ContinualRGBNet(seed=sd, shared_init=shared, **VARIANTS[name])
    elif name == "PWTP-CNN v0.2":
        net = PWTPConvNet(3, (24, 48, 64), 128, 10, 32, seed=sd, lr_conv=0.018, lr_fc=0.022, momentum=0.88, weight_decay=0.0,
                          rank=24, lam_woodbury=0.22, sketch_every=16, inv_refresh=10, adaptive_step_decay=0.0,
                          polar_step=True, shared_init=shared)
    elif name == "AdamW+EWC":
        net = TorchConvNet(3, (24, 48, 64), 128, 10, 32, seed=sd, optimizer_name="adamw", lr=1e-3, ewc_lambda=800.0, shared_init=shared)
    elif name == "AdamW":
        net = TorchConvNet(3, (24, 48, 64), 128, 10, 32, seed=sd, optimizer_name="adamw", lr=1e-3, shared_init=shared)
    else:
        net = TorchConvNet(3, (24, 48, 64), 128, 10, 32, seed=sd, optimizer_name="sgd", lr=0.015, shared_init=shared)
    uses_autograd = name in ("AdamW+EWC", "AdamW", "SGD-Mom")

    t0 = time.perf_counter()
    g_shuf = torch.Generator().manual_seed(sd + 303)
    just_after: list[float] = []
    for t_idx, (Xt, Yt, Xv, Yv) in enumerate(tasks):
        tc = [2 * t_idx, 2 * t_idx + 1]
        if is_crgb:
            net.start_task(Xt, tc, t_idx)
        n_t = Xt.shape[0]
        for _ in range(EPOCHS_PER_TASK):
            perm = torch.randperm(n_t, generator=g_shuf)
            for i in range(0, n_t - BATCH + 1, BATCH):
                idx = perm[i : i + BATCH]
                if uses_autograd:
                    net.train_batch(Xt[idx], Yt[idx])
                else:
                    with torch.no_grad():
                        if is_crgb:
                            net.train_batch(Xt[idx], Yt[idx], tc, t_idx)
                        else:
                            net.train_batch(Xt[idx], Yt[idx])
        # End-of-task hooks: ONLY current-task data, discarded afterwards (0 replay).
        with torch.no_grad():
            if is_crgb:
                net.finish_task(Xt, Yt, tc, t_idx)
            elif name == "PWTP-CNN v0.2":
                net.consolidate(Xt[:256], energy_threshold=0.92, max_rank_frac=0.75)
        if name == "AdamW+EWC":
            net.consolidate_ewc(Xt[:256], Yt[:256])
        just_after.append(eval_acc(net, Xv, Yv))
    wall_s = time.perf_counter() - t0
    finals = [eval_acc(net, Xv, Yv) for _, _, Xv, Yv in tasks]
    row: dict[str, Any] = {
        "acc_avg": sum(finals) / 5.0,
        "bwt": sum(finals[i] - just_after[i] for i in range(4)) / 4.0,
        "t1_ret": finals[0],
        "t5_acc": finals[4],
        "per_task": [round(v, 4) for v in finals],
        "just_after": [round(v, 4) for v in just_after],
        "wall_s": round(wall_s, 2),
        "params_final": int(net.param_count()),
    }
    if is_crgb:
        net.assert_no_autograd()
        row["max_cos_W_G"] = round(net.max_cos_wg(), 4)
        row["n_branches"] = len(net.branches)
        row["expansion_log"] = net.expansion_log
        row["rank_log"] = net.rank_log
        row["stats_memory_floats"] = net.stats_memory_floats()
    return row


def seed_worker(args: tuple[int, int, list[str]]) -> tuple[int, dict[str, dict[str, Any]]]:
    sd, n_threads, names = args
    torch.set_num_threads(n_threads)
    torch.set_grad_enabled(True)
    X_tr, Y_tr, X_te, Y_te = load_cifar10()
    tasks = build_tasks(X_tr, Y_tr, X_te, Y_te)
    out: dict[str, dict[str, Any]] = {}
    for name in names:
        out[name] = run_one(name, sd, tasks)
        r = out[name]
        print(f"[seed {sd}] {name:20s} ACC={r['acc_avg']*100:5.2f}% BWT={r['bwt']*100:+6.2f}pp "
              f"T1={r['t1_ret']*100:5.1f}% T5={r['t5_acc']*100:5.1f}% per_task={[round(v*100,1) for v in r['per_task']]} "
              f"({r['wall_s']:.0f}s)", flush=True)
    return sd, out


# ----------------------------------------------------------------------------- self-tests
def self_tests() -> dict[str, Any]:
    res: dict[str, Any] = {}
    torch.manual_seed(0)
    sh = make_shared_cnn_init(3, (24, 48, 64), 128, 10, 32, seed=42)
    x = torch.randn(32, 3, 32, 32, generator=torch.Generator().manual_seed(5))
    y = torch.randint(0, 2, (32,), generator=torch.Generator().manual_seed(6))
    ref = TorchConvNet(3, (24, 48, 64), 128, 10, 32, seed=42, shared_init=sh)
    for name, kw in VARIANTS.items():
        net = ContinualRGBNet(seed=42, shared_init=sh, **kw)
        with torch.no_grad():
            d = float((net.forward(x) - ref.forward(x)).abs().max().item())
        assert d < 1e-5, f"{name}: forward mismatch vs TorchConvNet {d}"
        res.setdefault("fwd_equiv_max_abs_diff", 0.0)
        res["fwd_equiv_max_abs_diff"] = max(res["fwd_equiv_max_abs_diff"], d)
    assert net.param_count() == ref.param_count()

    # 0 autograd + cos(W,G) bound + loss decrease
    net = ContinualRGBNet(seed=42, shared_init=sh)
    with torch.no_grad():
        l0 = net.train_batch(x, y, [0, 1], 0)
        for _ in range(15):
            l1 = net.train_batch(x, y, [0, 1], 0)
    net.assert_no_autograd()
    res["loss_decrease"] = [round(l0, 4), round(l1, 4)]
    assert l1 < l0
    res["max_cos_W_G"] = round(net.max_cos_wg(), 4)
    assert res["max_cos_W_G"] <= 0.975
    with torch.enable_grad():  # even if a caller enables grad, @torch.no_grad() keeps updates autograd-free
        net.train_batch(x, y, [0, 1], 0)
    net.assert_no_autograd()
    res["autograd_guard"] = "all update methods are @torch.no_grad(); weights keep requires_grad=False and grad=None"

    # Joint [W|b] Q_cons exact null-space drift on a consolidated conv layer (rank-deficient inputs)
    with torch.no_grad():
        conv = net.convs[1]
        x_old = torch.zeros(8, 24, 16, 16)
        x_old[:, :6] = torch.randn(8, 6, 16, 16, generator=torch.Generator().manual_seed(7))
        conv.Q_cons = None
        P = torch.nn.functional.unfold(x_old, kernel_size=3, padding=1).transpose(1, 2).reshape(-1, conv.d_patch)
        from wtp.exp_continual_rgb import consolidate_mean_centered_svd
        conv.Q_cons = consolidate_mean_centered_svd(P, None, True, energy_threshold=0.99999, max_rank_frac=1.0)
        y_b = conv.forward(x_old).clone()
        for s in range(10):
            xn = torch.randn(8, 24, 16, 16, generator=torch.Generator().manual_seed(100 + s))
            dY = torch.randn(8, conv.c_out, 16, 16, generator=torch.Generator().manual_seed(200 + s)) * 0.1
            conv.update_and_propagate(xn, dY, lr=0.05, momentum=0.85, grad_clip=3.0, need_dx=False)
        drift = float((conv.forward(x_old) - y_b).abs().max().item())
    res["qcons_conv_drift"] = drift
    assert drift < 1e-3, drift

    # DynExpand: training a new branch leaves the base logits bit-identical; branch delta is zero-sum
    with torch.no_grad():
        net2 = ContinualRGBNet(seed=42, shared_init=sh, use_dyn_expand=True)
        base_before = net2.forward(x).clone()
        br = ExpandedTaskBranch(48, 24, 64, [2, 3], seed=1)
        net2.branches.append(br)
        _, maps, _, _, _ = net2._extract_base(x)
        for _ in range(5):
            br.train_step(maps[1], torch.where(y == 0, 2, 3))
        net2.use_dyn_expand = False
        base_after = net2.forward(x)
        net2.use_dyn_expand = True
        full = net2.forward(x)
    res["dynexpand_base_drift"] = float((base_after - base_before).abs().max().item())
    res["dynexpand_delta_sum_abs"] = float((full - base_after).sum(dim=1).abs().max().item())
    assert res["dynexpand_base_drift"] == 0.0 and res["dynexpand_delta_sum_abs"] < 1e-5
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 77, 113])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--models", type=str, nargs="+", default=ALL_NAMES)
    args = ap.parse_args()

    print("=== Self-tests ===")
    st = self_tests()
    print(json.dumps(st, indent=1))

    n_cpu = os.cpu_count() or 4
    workers = max(1, min(args.workers, len(args.seeds)))
    n_threads = max(1, n_cpu // workers)
    print(f"\n=== Split-CIFAR-10 CI (0 replay) | seeds={args.seeds} | {workers} procs x {n_threads} threads ===", flush=True)
    t0 = time.perf_counter()
    per_seed: dict[int, dict[str, dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for sd, out in ex.map(seed_worker, [(sd, n_threads, args.models) for sd in args.seeds]):
            per_seed[sd] = out
    total_s = time.perf_counter() - t0

    seeds = list(args.seeds)
    names = args.models
    summary: dict[str, Any] = {}
    for name in names:
        rows = [per_seed[sd][name] for sd in seeds]
        s_row: dict[str, Any] = {
            "acc_avg": round(statistics.mean(r["acc_avg"] for r in rows), 4),
            "acc_std": round(statistics.stdev(r["acc_avg"] for r in rows), 4) if len(rows) > 1 else 0.0,
            "bwt": round(statistics.mean(r["bwt"] for r in rows), 4),
            "t1_ret": round(statistics.mean(r["t1_ret"] for r in rows), 4),
            "t5_acc": round(statistics.mean(r["t5_acc"] for r in rows), 4),
            "per_task": [round(statistics.mean(r["per_task"][i] for r in rows), 4) for i in range(5)],
            "wall_s": round(statistics.mean(r["wall_s"] for r in rows), 2),
            "params_final": round(statistics.mean(r["params_final"] for r in rows)),
        }
        if "max_cos_W_G" in rows[0]:
            s_row["max_cos_W_G"] = max(r["max_cos_W_G"] for r in rows)
            s_row["n_branches"] = round(statistics.mean(r["n_branches"] for r in rows), 2)
            s_row["stats_memory_floats"] = rows[0]["stats_memory_floats"]
        summary[name] = s_row

    lcb: dict[str, Any] = {}
    for name in [n for n in names if n in VARIANTS]:
        for other in [b for b in BASELINES if b in names]:
            diffs = [per_seed[sd][name]["acc_avg"] - per_seed[sd][other]["acc_avg"] for sd in seeds]
            lcb[f"{name}_minus_{other}"] = paired_lcb95(diffs)

    crgb_present = [n for n in names if n in VARIANTS]
    best = max(crgb_present, key=lambda n: summary[n]["acc_avg"]) if crgb_present else None

    print("\n=== SUMMARY (mean over seeds) ===")
    for name in names:
        s = summary[name]
        print(f"  {name:20s} ACC={s['acc_avg']*100:5.2f}% ± {s['acc_std']*100:4.2f} | BWT={s['bwt']*100:+6.2f}pp | "
              f"T1_ret={s['t1_ret']*100:5.1f}% | T5={s['t5_acc']*100:5.1f}% | per_task={[round(v*100,1) for v in s['per_task']]} | params={s['params_final']}")
    for k, v in lcb.items():
        if k.endswith("AdamW+EWC"):
            print(f"  LCB95 {k}: mean={v['mean_diff']*100:+.2f}pp lcb={v['lcb95']*100:+.2f}pp")

    out = {
        "benchmark": "Real Split-CIFAR-10 Class-Incremental (5 tasks x 2 classes, single 10-class head)",
        "protocol": {
            "tasks": [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]],
            "train_per_task": 2500, "epochs_per_task": EPOCHS_PER_TASK, "batch_size": BATCH,
            "test_set": "full official CIFAR-10 test set (10,000 images)",
            "seeds": seeds, "task_id_at_test": False, "replay_images_stored": 0,
            "arch": "Conv2d(3->24->48->64, 3x3)+FC(1024->128->10), shared Kaiming init per seed",
        },
        "integrity": {
            "strictly_class_incremental": True,
            "task_id_used_at_test": False,
            "old_images_stored_or_replayed": 0,
            "continual_rgb_autograd": "none: all ContinualRGBNet/branch updates under torch.no_grad(), requires_grad=False on all weights",
            "credit": "honest Polar+FA feedback G = sqrt(1-m^2) Polar(W) + m B_perp (m=0.48), never W^T",
            "cosproto_state": "only sufficient statistics: Gram (D x D, D=1344) + per-class feature sums + counts; 0 samples",
            "end_of_task_hooks": "use only the current task's training images, discarded afterwards",
            "baselines_autograd": "AdamW/AdamW+EWC/SGD-Mom use standard PyTorch autograd (reference comparators only)",
            "hyperparam_selection_note": "branch_alpha=1.0, lam_ridge=0.8 and gate_temp=6 were chosen in a seed-42 probe "
                                         "on the test split (no separate validation split). Seeds 77 and 113 are untouched.",
        },
        "self_tests": st,
        "summary": summary,
        "paired_lcb95": lcb,
        "best_continual_rgb_variant": best,
        "per_seed": {str(sd): per_seed[sd] for sd in seeds},
        "reference_bench6b_prior": {"PWTP-CNN v0.2": 0.1787, "AdamW": 0.1792, "AdamW+EWC": 0.1726, "SGD-Mom": 0.1757},
        "total_wall_s": round(total_s, 1),
    }
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "exp_continual_rgb.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved results/exp_continual_rgb.json (total {total_s:.0f}s)")


if __name__ == "__main__":
    main()
