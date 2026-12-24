"""Experiment tf-credit: 0-backprop credit/optimizer upgrades on the 6L 1.01M-param Causal Transformer.

Architecture is EXACTLY Benchmark 9: `make_shared_transformer_init(V, 64, 128, 4, 384, 6, seed)`
(d=128, H=4, d_ff=384, T=64, 6 layers, 1,011,009 params, WikiText-2 chars, batch 32).

Protocol (fixed-step, immune to parallel CPU wall-clock noise):
  * Stage 1 (screen): 24 single-upgrade variants across the 4 families, seed 42, st=160
    (produced by the same `ExpCreditTransformer` code; embedded from the screen JSON if present,
    or re-run with `--rerun-screen`).
  * Stage 2 (combinatorial grid): A, B, C, A+B, A+C, B+C, A+B+C (+ extra combos) on seeds 42 & 77,
    evaluated at st=160 AND st=200 on the SAME batches, plus exact references:
      - `Deep-PWTP v0.4` (the original `DeepPWTPTransformer` class, Bench-9 hyper-parameters),
      - `Muon-5NS` (`TorchMuonTransformer`, Bench-9 hyper-parameters, real backprop).
  * Stage 3 (interleaved timing): v0.4 vs Muon-5NS vs winner, round-robin in ONE process so all
    three see identical CPU contention (ratio is meaningful even on a shared machine).

Integrity:
  * every `ExpCreditTransformer` runs under `torch.no_grad()` with `requires_grad=False` on all
    params (`assert not torch.is_grad_enabled()` inside `train_batch`, plus `assert_zero_autograd()`);
  * `< 1e-5` forward match vs `TorchCausalTransformer` on shared init for every variant;
  * `cos(W, G)` on blk5.o, blk5.f2, blk0.o logged at st=160 and st=200; any variant with mean
    `cos > 0.975` is flagged `rejected_too_close_to_WT` and excluded from winner selection.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wtp.datasets import load_wikitext2_sequences  # noqa: E402
from wtp.deep_pwtp import DeepPWTPTransformer  # noqa: E402
from wtp.exp_tf_credit import ExpCreditTransformer  # noqa: E402
from wtp.muon_baseline import TorchMuonTransformer  # noqa: E402
from wtp.wtp_transformer import TorchCausalTransformer, make_shared_transformer_init  # noqa: E402

SEQ_LEN, D_MODEL, N_HEADS, D_FF, N_LAYERS = 64, 128, 4, 384, 6
BATCH = 32
COS_REJECT = 0.975
SCREEN_JSON = Path(r"C:\Users\luisa\.gemini\antigravity\brain\a4d57053-a869-4f79-9352-3e730df5d204\scratch\stage1_screen.json")

# ---------------------------------------------------------------------------
# Upgrade building blocks (kwargs of ExpCreditTransformer). Chosen from Stage-1 screen.
# ---------------------------------------------------------------------------
UPG_A = dict(credit_refresh_mode="incremental_hs", anchor_refresh=12)  # per-step Hotelling-Schultz Head-GN
# B: best of DTP / energy / depth / lookahead in Stage 1. All DTP variants HURT (8.95-11.1 vs 8.34),
# so B = alignment-matched head energy (D1, 8.180 vs 8.340; scalar rescale -> cos(W,G) unchanged).
UPG_B = dict(energy_mode="align_match")
UPG_A_CHEAP = dict(credit_refresh_mode="batched", inv_refresh=3)  # A': exact batched Cholesky every 3 steps
UPG_C = dict(polar_mode="jordan_4ns")  # 4-step Polar Express

GRID: list[tuple[str, dict[str, Any]]] = [
    ("Exp-Base(=v0.4 reimpl)", {}),
    ("A", dict(UPG_A)),
    ("B", dict(UPG_B)),
    ("C", dict(UPG_C)),
    ("A+B", {**UPG_A, **UPG_B}),
    ("A+C", {**UPG_A, **UPG_C}),
    ("B+C", {**UPG_B, **UPG_C}),
    ("A+B+C", {**UPG_A, **UPG_B, **UPG_C}),
    ("A'+B+C", {**UPG_A_CHEAP, **UPG_B, **UPG_C}),
]

V04_KW = dict(
    lr=0.024, lr_head=0.0035, momentum=0.95, weight_decay=0.01, rank=20, lam_woodbury=0.25,
    lam_gn=0.75, sketch_every=24, inv_refresh=6, polar_iters=3, adaptive_step_decay=0.0004, credit_mode="head_gn",
)
MUON_KW = dict(lr_muon=0.022, lr_adam=3e-3, weight_decay=0.01, ns_iters=5)


def _load_data():
    return load_wikitext2_sequences(seq_len=SEQ_LEN, max_train_seqs=14_000, max_val_seqs=512, stride=24)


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


def _cos(W: torch.Tensor, G: torch.Tensor) -> float:
    return float((W * G).sum().item() / (float(torch.linalg.norm(W).item()) * float(torch.linalg.norm(G).item()) + 1e-12))


def _cos_v04(net: DeepPWTPTransformer) -> dict[str, float]:
    b5, b0 = net.blocks[-1], net.blocks[0]
    c5o, c5f2, c0o = _cos(b5["o"].W, b5["o"].G_T), _cos(b5["f2"].W, b5["f2"].G_T), _cos(b0["o"].W, b0["o"].G_T)
    return {"blk5_o": round(c5o, 5), "blk5_f2": round(c5f2, 5), "blk0_o": round(c0o, 5), "mean3": round((c5o + c5f2 + c0o) / 3, 5),
            "lm_head": round(_cos(net.lm_head.W, net.lm_head.G_T), 5)}


def build_model(kind: str, kw: dict[str, Any], V: int, seed: int) -> Any:
    sh = make_shared_transformer_init(V, SEQ_LEN, D_MODEL, N_HEADS, D_FF, N_LAYERS, seed)
    if kind == "v04":
        return DeepPWTPTransformer(V, SEQ_LEN, D_MODEL, N_HEADS, D_FF, N_LAYERS, seed, shared_init=sh, **V04_KW)
    if kind == "muon":
        return TorchMuonTransformer(V, SEQ_LEN, D_MODEL, N_HEADS, D_FF, N_LAYERS, seed, shared_init=sh, **MUON_KW)
    return ExpCreditTransformer(V, SEQ_LEN, D_MODEL, N_HEADS, D_FF, N_LAYERS, seed, shared_init=sh, **kw)


def run_fixed_steps(job: tuple[str, str, dict[str, Any], int, tuple[int, ...]]) -> dict[str, Any]:
    """Train one model on the exact Bench-9 batch stream (seed+909 permutation), eval at probe steps."""
    name, kind, kw, seed, probes = job
    torch.set_num_threads(4)
    X_tr, Y_tr, X_va, Y_va, V = _load_data()
    net = build_model(kind, kw, V, seed)
    g = torch.Generator().manual_seed(seed + 909)
    n_tr = X_tr.shape[0]
    perm = torch.randperm(n_tr, generator=g)
    max_st = max(probes)
    out: dict[str, Any] = {"name": name, "kind": kind, "seed": seed, "kwargs": kw, "probes": {}}
    t0 = time.perf_counter()
    eval_oh = 0.0
    for st in range(1, max_st + 1):
        i = ((st - 1) * BATCH) % (n_tr - BATCH)
        ix = perm[i : i + BATCH]
        if kind == "muon":
            net.train_batch(X_tr[ix], Y_tr[ix])
        else:
            with torch.no_grad():
                net.train_batch(X_tr[ix], Y_tr[ix])
        if st in probes:
            te0 = time.perf_counter()
            ppl, acc = eval_lm(net, X_va, Y_va)
            rec: dict[str, Any] = {"ppl": round(ppl, 4), "acc": round(acc, 4)}
            if kind == "exp":
                rec["cos_wg"] = net.measure_cos_wg()
            elif kind == "v04":
                rec["cos_wg"] = _cos_v04(net)
            out["probes"][str(st)] = rec
            eval_oh += time.perf_counter() - te0
    train_s = time.perf_counter() - t0 - eval_oh
    out["ms_per_step_parallel_contended"] = round(1000.0 * train_s / max_st, 2)
    if kind == "exp":
        net.assert_zero_autograd()
        out["zero_autograd_ok"] = True
    return out


def self_tests(variants: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    """Forward equivalence (<1e-5) vs TorchCausalTransformer + zero-autograd + v0.4 loss parity."""
    V = 65
    sh = make_shared_transformer_init(V, SEQ_LEN, D_MODEL, N_HEADS, D_FF, N_LAYERS, 42)
    ref = TorchCausalTransformer(V, SEQ_LEN, D_MODEL, N_HEADS, D_FF, N_LAYERS, 42, shared_init=sh)
    g = torch.Generator().manual_seed(7)
    idx = torch.randint(0, V, (8, SEQ_LEN), generator=g)
    tgt = torch.randint(0, V, (8, SEQ_LEN), generator=g)
    with torch.no_grad():
        ref_out = ref.forward(idx)
    res: dict[str, Any] = {"fwd_max_abs_diff_vs_torch": {}, "params": ref.param_count()}
    for name, kw in variants:
        m = ExpCreditTransformer(V, SEQ_LEN, D_MODEL, N_HEADS, D_FF, N_LAYERS, 42, shared_init=sh, **kw)
        assert m.param_count() == ref.param_count() == 1_011_009
        with torch.no_grad():
            d = float((m.forward(idx) - ref_out).abs().max().item())
            assert d < 1e-5, f"{name}: forward diff {d}"
            l0 = m.train_batch(idx, tgt)
            l1 = m.train_batch(idx, tgt)
        assert l1 < l0, f"{name}: loss did not decrease"
        m.assert_zero_autograd()
        res["fwd_max_abs_diff_vs_torch"][name] = d
    # `train_batch` is decorated @torch.no_grad(): even if the CALLER enables autograd, the update
    # must still build zero graph (no grad_fn on outputs, no .grad on params, requires_grad False).
    m = ExpCreditTransformer(V, SEQ_LEN, D_MODEL, N_HEADS, D_FF, N_LAYERS, 42, shared_init=sh)
    with torch.enable_grad():
        m.train_batch(idx, tgt)
        lg = m.forward(idx)
    assert lg.grad_fn is None and not lg.requires_grad, "forward built an autograd graph"
    m.assert_zero_autograd()
    res["no_graph_even_under_enable_grad"] = True
    # Exp-Base reproduces v0.4 update rule (1-step loss parity; tiny float drift from batched Cholesky vs solve)
    v04 = DeepPWTPTransformer(V, SEQ_LEN, D_MODEL, N_HEADS, D_FF, N_LAYERS, 42, shared_init=sh, **V04_KW)
    eb = ExpCreditTransformer(V, SEQ_LEN, D_MODEL, N_HEADS, D_FF, N_LAYERS, 42, shared_init=sh)
    with torch.no_grad():
        v04.train_batch(idx, tgt)
        eb.train_batch(idx, tgt)
        d1 = float((v04.forward(idx) - eb.forward(idx)).abs().max().item())
    res["exp_base_vs_v04_logit_diff_after_1_step"] = d1
    assert d1 < 1e-3, f"Exp-Base diverges from v0.4 after 1 step: {d1}"
    print(f"[self-test] OK: {len(variants)} variants fwd<1e-5 (max {max(res['fwd_max_abs_diff_vs_torch'].values()):.2e}), "
          f"0-autograd, no graph under enable_grad, v0.4 parity {d1:.2e}", flush=True)
    return res


def interleaved_timing(winner_kw: dict[str, Any], n_steps: int = 24, warm: int = 4) -> dict[str, Any]:
    """Round-robin timing (same process, same contention) of v0.4 / Muon-5NS / winner."""
    torch.set_num_threads(4)
    X_tr, Y_tr, _, _, V = _load_data()
    models = {"Deep-PWTP v0.4": build_model("v04", {}, V, 42), "Muon-5NS": build_model("muon", {}, V, 42),
              "tf-credit winner": build_model("exp", winner_kw, V, 42)}
    times: dict[str, list[float]] = {k: [] for k in models}
    for st in range(warm + n_steps):
        ix = torch.arange(st * BATCH, (st + 1) * BATCH)
        for k, m in models.items():
            t0 = time.perf_counter()
            if k == "Muon-5NS":
                m.train_batch(X_tr[ix], Y_tr[ix])
            else:
                with torch.no_grad():
                    m.train_batch(X_tr[ix], Y_tr[ix])
            if st >= warm:
                times[k].append(1000.0 * (time.perf_counter() - t0))
    med = {k: round(statistics.median(v), 2) for k, v in times.items()}
    return {"median_ms_per_step": med, "n_steps": n_steps, "threads": 4,
            "ratio_winner_vs_v04": round(med["tf-credit winner"] / med["Deep-PWTP v0.4"], 3),
            "ratio_winner_vs_muon": round(med["tf-credit winner"] / med["Muon-5NS"], 3),
            "note": "round-robin in one process: identical contention for all 3; absolute ms inflated by parallel swarm load"}


def summarize(runs: list[dict[str, Any]], probes: tuple[int, ...]) -> dict[str, Any]:
    by_name: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_name.setdefault(r["name"], []).append(r)
    summ: dict[str, Any] = {}
    for name, rows in by_name.items():
        s: dict[str, Any] = {"kind": rows[0]["kind"], "kwargs": rows[0]["kwargs"], "seeds": sorted(r["seed"] for r in rows)}
        rejected = False
        for p in probes:
            ps = str(p)
            s[f"ppl_st{p}"] = round(statistics.mean(r["probes"][ps]["ppl"] for r in rows), 4)
            s[f"acc_st{p}"] = round(statistics.mean(r["probes"][ps]["acc"] for r in rows), 4)
            s[f"ppl_st{p}_per_seed"] = {str(r["seed"]): r["probes"][ps]["ppl"] for r in rows}
            if "cos_wg" in rows[0]["probes"][ps]:
                m3 = statistics.mean(r["probes"][ps]["cos_wg"]["mean3"] for r in rows)
                s[f"cos_mean3_st{p}"] = round(m3, 5)
                s[f"cos_wg_st{p}_per_seed"] = {str(r["seed"]): r["probes"][ps]["cos_wg"] for r in rows}
                if max(r["probes"][ps]["cos_wg"]["mean3"] for r in rows) > COS_REJECT:
                    rejected = True
        s["ms_per_step_parallel_contended"] = round(statistics.mean(r["ms_per_step_parallel_contended"] for r in rows), 2)
        s["rejected_too_close_to_WT"] = rejected
        summ[name] = s
    return summ


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 77])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--rerun-screen", action="store_true")
    ap.add_argument("--skip-timing", action="store_true")
    args = ap.parse_args()
    probes = (160, 200)

    st_res = self_tests(GRID)

    # Stage 1 (screen)
    screen: list[dict[str, Any]] | None = None
    if SCREEN_JSON.exists() and not args.rerun_screen:
        screen = json.loads(SCREEN_JSON.read_text(encoding="utf-8"))
    else:
        print("[screen] stage-1 screen JSON not found; run scratch/stage1.py (same ExpCreditTransformer) to regenerate", flush=True)

    # Stage 2 (grid + references)
    jobs: list[tuple[str, str, dict[str, Any], int, tuple[int, ...]]] = []
    for sd in args.seeds:
        jobs.append(("Deep-PWTP v0.4 (orig class)", "v04", {}, sd, probes))
        jobs.append(("Muon-5NS (backprop)", "muon", {}, sd, probes))
        for name, kw in GRID:
            jobs.append((name, "exp", kw, sd, probes))
    runs: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_fixed_steps, j) for j in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            runs.append(r)
            p = r["probes"]
            cs = f" cos3={p['200']['cos_wg']['mean3']:.4f}" if "cos_wg" in p["200"] else ""
            print(f"  [{r['seed']}] {r['name']:28s} st160={p['160']['ppl']:.3f} st200={p['200']['ppl']:.3f} "
                  f"acc200={p['200']['acc']*100:.2f}%{cs} ({r['ms_per_step_parallel_contended']:.0f} ms/st contended)", flush=True)

    summ = summarize(runs, probes)
    ref_v04 = summ["Deep-PWTP v0.4 (orig class)"]
    ref_mu = summ["Muon-5NS (backprop)"]
    cands = [(n, s) for n, s in summ.items() if s["kind"] == "exp" and not s["rejected_too_close_to_WT"]]
    win_name, win = min(cands, key=lambda t: t[1]["ppl_st200"] + t[1]["ppl_st160"])
    for n, s in summ.items():
        for p in probes:
            s[f"delta_vs_v04_st{p}"] = round(s[f"ppl_st{p}"] - ref_v04[f"ppl_st{p}"], 4)
            s[f"delta_vs_muon_st{p}"] = round(s[f"ppl_st{p}"] - ref_mu[f"ppl_st{p}"], 4)

    timing = None if args.skip_timing else interleaved_timing(dict(win["kwargs"]))

    result = {
        "experiment": "tf-credit: 0-backprop credit/optimizer upgrades on 6L Causal Transformer",
        "arch": f"DeepCausalTransformer({N_LAYERS}L, d={D_MODEL}, H={N_HEADS}, d_ff={D_FF}, T={SEQ_LEN}, V=65)",
        "params": 1_011_009,
        "protocol": {"fixed_steps": list(probes), "seeds": args.seeds, "batch": BATCH,
                     "batch_stream": "Bench-9 randperm(seed+909), first epoch", "val": "512 WikiText-2 valid seqs",
                     "parallel_caveat": f"{args.workers} worker processes x 4 threads while 4 other swarm agents also ran; "
                                        "ms_per_step_parallel_contended is NOT a clean wall-clock number, see interleaved_timing"},
        "integrity": {**st_res, "cos_reject_threshold": COS_REJECT, "all_exp_runs_zero_autograd": all(r.get("zero_autograd_ok", True) for r in runs)},
        "upgrade_blocks": {"A": UPG_A, "A'": UPG_A_CHEAP, "B": UPG_B, "C": UPG_C,
                           "note": "B was meant to be DTP, but all 4 DTP variants lost to v0.4 in Stage 1; B = best D-family upgrade"},
        "stage1_screen_seed42_st160": screen,
        "stage2_grid_summary": summ,
        "stage2_runs": runs,
        "winner": {"name": win_name, "config": {**win["kwargs"]}, "ppl_st160": win["ppl_st160"], "ppl_st200": win["ppl_st200"],
                   "acc_st200": win["acc_st200"], "cos_mean3_st200": win.get("cos_mean3_st200"),
                   "delta_vs_v04_st200": win["delta_vs_v04_st200"], "delta_vs_muon_st200": win["delta_vs_muon_st200"]},
        "interleaved_timing": timing,
    }
    out = ROOT / "results" / "exp_tf_credit.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("\n=== STAGE 2 SUMMARY (mean over seeds) ===")
    for n, s in sorted(summ.items(), key=lambda t: t[1]["ppl_st200"]):
        c = s.get("cos_mean3_st200")
        print(f"  {n:28s} st160={s['ppl_st160']:.3f} st200={s['ppl_st200']:.3f} acc200={s['acc_st200']*100:.2f}% "
              f"dv04={s['delta_vs_v04_st200']:+.3f} dMuon={s['delta_vs_muon_st200']:+.3f} "
              f"cos3={'-' if c is None else f'{c:.4f}'}{' REJECTED' if s['rejected_too_close_to_WT'] else ''}")
    print(f"\nWINNER: {win_name} {win['kwargs']}")
    if timing:
        print(f"Interleaved timing: {timing['median_ms_per_step']}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
