"""Paper Reviewer-Proofing Benchmark (`exp_paper_tf_parity.py`) on 6L 1.01M Causal Transformer.

Exact Benchmark 9 / Benchmark 12 architecture:
  `make_shared_transformer_init(V=65, seq_len=64, d_model=128, n_heads=4, d_ff=384, n_layers=6, seed)`
  1,011,009 parameters, WikiText-2 char sequences (14,000 train / 512 valid, stride=24, batch=32).

Three reviewer-proofing experiments (all fixed-step, 100% immune to parallel CPU contention, seeds [42, 77]):
  1. **Strict Schedule + Lookahead Parity (`st=120, 200`):**
     Gives `Muon-5NS` and `AdamW-1e3 / AdamW-3e3` the EXACT SAME `Lookahead(k=6, alpha=0.60/0.75)` and
     `inv_decay` / `WarmupCosine(warmup=6, T=200, min=0.15)` wrappers as `Exp-TF(A'+B+C+LA)` (including
     both `lr_muon=0.022` and `lr_muon=0.028` so `Muon+LA` is NEVER handicapped!).
  2. **Reviewer Refutation Sweep — `lam_gn` vs `cos(W, G)` vs Quality (`st=120, 200`):**
     Sweeps `lam_gn in {0.05, 0.15, 0.35, 0.75, 1.50}` + `PurePolar (credit_mode="polar")` +
     `Exp-TF(A'+B+C, wb=OFF)` + `FwdOnly-6L(Probe)` (0 W-reads!), logging exact `ppl`, `acc`, and
     `cos(W, G)` (`blk5.o`, `blk5.f2`, `blk0.o`, `mean3`, `lm_head`, `all_mean`) at init, st=120, st=200.
  3. **Long-Convergence Curve (`st = 120, 200, 250, 500, 750, 1000` steps, ~2.05M tokens, 2.29 epochs):**
     Runs `Exp-TF(A'+B+C+LA)` (0 BP), `Exp-TF(A'+B+C)` (0 BP), `FwdOnly-6L(Probe)` (0 BP, 0 W-reads),
     best fair `Muon-5NS + LA` (with `horizon=1000` if WarmupCosine), `Muon-5NS (const)`, and
     `AdamW-1e3 + WarmupCosine(T=1000) + LA(k=6, a=0.60)` to 1,000 steps!

Strict scientific integrity:
  - ZERO existing core files modified.
  - 100% `@torch.no_grad()` & `requires_grad=False` verified on all 0-BP models (even under `enable_grad`).
  - Exact `< 1e-5` forward equivalence vs `TorchCausalTransformer` verified pre-flight.
  - Identical multi-epoch `randperm(seed+909)` batch stream across every model.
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
from typing import Any, Iterator

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wtp.datasets import load_wikitext2_sequences  # noqa: E402
from wtp.deep_pwtp import DeepPWTPTransformer  # noqa: E402
from wtp.exp_fwd_only_deep import FwdOnlyTransformer, make_best_fwd_only_transformer  # noqa: E402
from wtp.exp_tf_credit import ExpCreditTransformer  # noqa: E402
from wtp.muon_baseline import TorchMuonTransformer  # noqa: E402
from wtp.wtp_transformer import TorchCausalTransformer, make_shared_transformer_init  # noqa: E402

SEQ_LEN, D_MODEL, N_HEADS, D_FF, N_LAYERS = 64, 128, 4, 384, 6
BATCH = 32
COS_REJECT = 0.975
OUT_PATH = ROOT / "results" / "exp_paper_tf_parity.json"


# =============================================================================
# Fair Schedule + Lookahead Wrapper for PyTorch Backprop Baselines (0 core edits!)
# =============================================================================

class ScheduledLookaheadTorchWrapper:
    """Wraps `TorchMuonTransformer` or `TorchCausalTransformer` with exact LR schedules + Slow-Fast Lookahead.

    Lookahead matches `ExpCreditTransformer._apply_slow_fast_lookahead()` exactly:
    every `lookahead_k` steps, `p_slow.lerp_(p.data, alpha); p.data.copy_(p_slow)` on ALL parameters.
    """

    def __init__(
        self,
        model: TorchCausalTransformer,
        *,
        schedule: str = "const",  # "const" | "inv_decay" | "warmup_cosine"
        decay_rate: float = 0.0004,
        warmup_steps: int = 6,
        cosine_horizon: int = 200,
        cosine_min_ratio: float = 0.15,
        lookahead_k: int = 0,
        lookahead_alpha: float = 0.60,
    ) -> None:
        self.model = model
        self.schedule = schedule
        self.decay_rate = decay_rate
        self.warmup_steps = max(1, warmup_steps)
        self.cosine_horizon = max(self.warmup_steps + 1, cosine_horizon)
        self.cosine_min_ratio = cosine_min_ratio
        self.lookahead_k = lookahead_k
        self.lookahead_alpha = lookahead_alpha
        self.step_count = 0

        self.is_muon = isinstance(model, TorchMuonTransformer)
        if self.is_muon:
            assert isinstance(model, TorchMuonTransformer)
            self.base_lr_muon = float(model.muon_opt.lr_muon)
            self.base_lr_adam = (
                [float(pg["lr"]) for pg in model.muon_opt.adam.param_groups]
                if model.muon_opt.adam is not None
                else []
            )
        else:
            self.base_lr_muon = 0.0
            self.base_lr_adam = [float(pg["lr"]) for pg in model.opt.param_groups]

        self.slow_params: list[torch.Tensor] | None = (
            [p.detach().clone() for p in model.parameters()] if lookahead_k >= 2 else None
        )

    def param_count(self) -> int:
        return self.model.param_count()

    def _lr_mult(self, step: int) -> float:
        if self.schedule == "const":
            return 1.0
        if self.schedule == "inv_decay":
            return 1.0 / (1.0 + self.decay_rate * step)
        if self.schedule == "warmup_cosine":
            if step <= self.warmup_steps:
                return float(step) / float(self.warmup_steps)
            prog = min(1.0, float(step - self.warmup_steps) / float(self.cosine_horizon - self.warmup_steps))
            return self.cosine_min_ratio + 0.5 * (1.0 - self.cosine_min_ratio) * (1.0 + math.cos(math.pi * prog))
        raise ValueError(f"Unknown schedule: {self.schedule}")

    def _apply_lr(self, mult: float) -> None:
        if self.is_muon:
            assert isinstance(self.model, TorchMuonTransformer)
            self.model.muon_opt.lr_muon = self.base_lr_muon * mult
            if self.model.muon_opt.adam is not None:
                for pg, base in zip(self.model.muon_opt.adam.param_groups, self.base_lr_adam):
                    pg["lr"] = base * mult
        else:
            for pg, base in zip(self.model.opt.param_groups, self.base_lr_adam):
                pg["lr"] = base * mult

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.model.forward(idx)

    def train_batch(self, idx: torch.Tensor, targets: torch.Tensor) -> float:
        self.step_count += 1
        self._apply_lr(self._lr_mult(self.step_count))
        loss = self.model.train_batch(idx, targets)
        if self.slow_params is not None and (self.step_count % self.lookahead_k == 0):
            with torch.no_grad():
                for p, ps in zip(self.model.parameters(), self.slow_params):
                    ps.lerp_(p.data, self.lookahead_alpha)
                    p.data.copy_(ps)
        return loss


# =============================================================================
# Helpers: data, exact multi-epoch batch stream, eval, cos(W, G)
# =============================================================================

def _load_data() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    return load_wikitext2_sequences(seq_len=SEQ_LEN, max_train_seqs=14_000, max_val_seqs=512, stride=24)


def iter_bench9_batches(n_tr: int, batch_size: int, seed: int, max_steps: int) -> Iterator[torch.Tensor]:
    """Exact multi-epoch Bench-9 / Bench-12 `randperm(seed+909)` batch stream."""
    g = torch.Generator().manual_seed(seed + 909)
    step = 0
    while step < max_steps:
        perm = torch.randperm(n_tr, generator=g)
        for i in range(0, n_tr - batch_size + 1, batch_size):
            yield perm[i : i + batch_size]
            step += 1
            if step >= max_steps:
                return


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
def measure_cos_any(net: Any) -> dict[str, float] | None:
    """Unified `cos(W, G)` measurement for `ExpCreditTransformer`, `DeepPWTPTransformer`, `FwdOnlyTransformer`."""
    if isinstance(net, ScheduledLookaheadTorchWrapper) or isinstance(net, TorchCausalTransformer):
        return None

    def _cos(W: torch.Tensor, G: torch.Tensor) -> float:
        return float((W * G).sum().item() / (float(torch.linalg.norm(W).item()) * float(torch.linalg.norm(G).item()) + 1e-12))

    b_top = net.blocks[net.n_layers - 1]
    b_bot = net.blocks[0]
    c5o = _cos(b_top["o"].W, b_top["o"].G_T)
    c5f2 = _cos(b_top["f2"].W, b_top["f2"].G_T)
    c0o = _cos(b_bot["o"].W, b_bot["o"].G_T)
    clm = _cos(net.lm_head.W, net.lm_head.G_T)
    all_c = [clm]
    for blk in net.blocks:
        for k in ("q", "k", "v", "o", "f1", "f2"):
            all_c.append(_cos(blk[k].W, blk[k].G_T))
    return {
        "blk5_o": round(c5o, 5),
        "blk5_f2": round(c5f2, 5),
        "blk0_o": round(c0o, 5),
        "mean3": round((c5o + c5f2 + c0o) / 3.0, 5),
        "lm_head": round(clm, 5),
        "all_mean": round(sum(all_c) / len(all_c), 5),
    }


def assert_zero_autograd_any(net: Any) -> bool:
    if isinstance(net, ExpCreditTransformer):
        net.assert_zero_autograd()
        return True
    if isinstance(net, (DeepPWTPTransformer, FwdOnlyTransformer)):
        for p in (net.tok_emb, net.pos_emb, net.lm_head.W, net.lm_head.b):
            assert p is not None and not p.requires_grad and p.grad is None
        for blk in net.blocks:
            for k in ("q", "k", "v", "o", "f1", "f2"):
                lin = blk[k]
                assert not lin.W.requires_grad and lin.W.grad is None
                if lin.b is not None:
                    assert not lin.b.requires_grad and lin.b.grad is None
        return True
    return False


# =============================================================================
# Model Factory (all variants cleanly specified as pure-JSON dicts for multiprocessing)
# =============================================================================

def build_model(spec: dict[str, Any], V: int, seed: int) -> Any:
    sh = make_shared_transformer_init(V, SEQ_LEN, D_MODEL, N_HEADS, D_FF, N_LAYERS, seed)
    kind = spec["kind"]
    kw = spec.get("kwargs", {})
    if kind == "exp":
        return ExpCreditTransformer(V, SEQ_LEN, D_MODEL, N_HEADS, D_FF, N_LAYERS, seed, shared_init=sh, **kw)
    if kind == "deep_polar":
        return DeepPWTPTransformer(
            V, SEQ_LEN, D_MODEL, N_HEADS, D_FF, N_LAYERS, seed,
            lr=0.024, lr_head=0.0035, momentum=0.95, weight_decay=0.01,
            rank=20, lam_woodbury=0.25, lam_gn=0.75, sketch_every=24, inv_refresh=6,
            polar_iters=3, adaptive_step_decay=0.0004, credit_mode="polar", shared_init=sh,
        )
    if kind == "fwd_only_probe":
        return make_best_fwd_only_transformer(
            V, SEQ_LEN, D_MODEL, N_HEADS, D_FF, N_LAYERS, seed, shared_init=sh, contrastive_probe=True,
        )
    if kind == "muon":
        base = TorchMuonTransformer(
            V, SEQ_LEN, D_MODEL, N_HEADS, D_FF, N_LAYERS, seed,
            lr_muon=kw.get("lr_muon", 0.022), lr_adam=kw.get("lr_adam", 3e-3),
            weight_decay=kw.get("weight_decay", 0.01), ns_iters=5, shared_init=sh,
        )
        return ScheduledLookaheadTorchWrapper(base, **spec.get("wrap", {}))
    if kind == "adamw":
        base = TorchCausalTransformer(
            V, SEQ_LEN, D_MODEL, N_HEADS, D_FF, N_LAYERS, seed,
            optimizer_name="adamw", lr=kw.get("lr", 1e-3),
            weight_decay=kw.get("weight_decay", 1e-4), shared_init=sh,
        )
        return ScheduledLookaheadTorchWrapper(base, **spec.get("wrap", {}))
    raise ValueError(f"Unknown model kind: {kind}")


def run_job(job: tuple[str, dict[str, Any], int, tuple[int, ...], int]) -> dict[str, Any]:
    name, spec, seed, probes, threads = job
    torch.set_num_threads(threads)
    X_tr, Y_tr, X_va, Y_va, V = _load_data()
    net = build_model(spec, V, seed)
    is_bp = spec["kind"] in ("muon", "adamw")

    cos_init = measure_cos_any(net)
    max_st = max(probes)
    probe_set = set(probes)
    out: dict[str, Any] = {
        "name": name,
        "spec": spec,
        "seed": seed,
        "is_backprop": is_bp,
        "params": net.param_count(),
        "cos_init": cos_init,
        "probes": {},
    }

    t0 = time.perf_counter()
    eval_oh = 0.0
    for st, ix in enumerate(iter_bench9_batches(X_tr.shape[0], BATCH, seed, max_st), start=1):
        if is_bp:
            net.train_batch(X_tr[ix], Y_tr[ix])
        else:
            with torch.no_grad():
                net.train_batch(X_tr[ix], Y_tr[ix])
        if st in probe_set:
            te0 = time.perf_counter()
            ppl, acc = eval_lm(net, X_va, Y_va)
            rec: dict[str, Any] = {"ppl": round(ppl, 4), "acc": round(acc, 4)}
            c = measure_cos_any(net)
            if c is not None:
                rec["cos_wg"] = c
            out["probes"][str(st)] = rec
            eval_oh += time.perf_counter() - te0

    train_s = time.perf_counter() - t0 - eval_oh
    out["ms_per_step_parallel_contended"] = round(1000.0 * train_s / max_st, 2)
    out["total_train_s_contended"] = round(train_s, 1)
    if not is_bp:
        out["zero_autograd_ok"] = assert_zero_autograd_any(net)
    return out


# =============================================================================
# Pre-flight Integrity Self-Tests
# =============================================================================

def preflight_tests() -> dict[str, Any]:
    V = 65
    sh = make_shared_transformer_init(V, SEQ_LEN, D_MODEL, N_HEADS, D_FF, N_LAYERS, 42)
    ref = TorchCausalTransformer(V, SEQ_LEN, D_MODEL, N_HEADS, D_FF, N_LAYERS, 42, shared_init=sh)
    g = torch.Generator().manual_seed(7)
    idx = torch.randint(0, V, (4, SEQ_LEN), generator=g)
    tgt = torch.randint(0, V, (4, SEQ_LEN), generator=g)
    with torch.no_grad():
        ref_out = ref.forward(idx)

    checks: dict[str, Any] = {"params": ref.param_count(), "fwd_diff_vs_torch": {}}
    test_specs = {
        "Exp-TF(A'+B+C+LA)": {"kind": "exp", "kwargs": dict(
            credit_refresh_mode="batched", inv_refresh=3, energy_mode="align_match",
            polar_mode="jordan_4ns", lookahead_mode="slow_fast", lookahead_k=6, lookahead_alpha=0.75,
        )},
        "PurePolar": {"kind": "deep_polar"},
        "FwdOnly-6L(Probe)": {"kind": "fwd_only_probe"},
        "Muon-5NS+WC+LA": {"kind": "muon", "kwargs": {"lr_muon": 0.028}, "wrap": dict(
            schedule="warmup_cosine", warmup_steps=6, cosine_horizon=200, cosine_min_ratio=0.15,
            lookahead_k=6, lookahead_alpha=0.60,
        )},
        "AdamW-1e3+WC+LA": {"kind": "adamw", "kwargs": {"lr": 1e-3}, "wrap": dict(
            schedule="warmup_cosine", warmup_steps=6, cosine_horizon=200, cosine_min_ratio=0.15,
            lookahead_k=6, lookahead_alpha=0.60,
        )},
    }
    for name, sp in test_specs.items():
        m = build_model(sp, V, 42)
        assert m.param_count() == 1_011_009
        with torch.no_grad():
            d = float((m.forward(idx) - ref_out).abs().max().item())
        checks["fwd_diff_vs_torch"][name] = d
        assert d < 1e-5, f"{name} fwd diff too high: {d}"
        if sp["kind"] not in ("muon", "adamw"):
            with torch.enable_grad():
                m.train_batch(idx, tgt)
                lg = m.forward(idx)
            assert lg.grad_fn is None and not lg.requires_grad
            assert assert_zero_autograd_any(m)

    # Verify ScheduledLookaheadTorchWrapper genuinely updates LR schedule & syncs slow weights at step k!
    mu_w = build_model(test_specs["Muon-5NS+WC+LA"], V, 42)
    assert isinstance(mu_w, ScheduledLookaheadTorchWrapper)
    lrs: list[float] = []
    for s in range(1, 7):
        mu_w.train_batch(idx, tgt)
        lrs.append(round(mu_w.model.muon_opt.lr_muon, 6))
    # Warmup linearly ramps 1/6 .. 6/6 of 0.028
    assert lrs[0] < lrs[2] < lrs[5] and abs(lrs[5] - 0.028) < 1e-5, f"Warmup schedule failed: {lrs}"
    # At step 6, slow_params must equal model params exactly (Lookahead synced!)
    assert mu_w.slow_params is not None
    max_sync_diff = max(float((p.data - ps).abs().max().item()) for p, ps in zip(mu_w.model.parameters(), mu_w.slow_params))
    assert max_sync_diff == 0.0, f"Lookahead sync failed: {max_sync_diff}"
    checks["wrapper_warmup_lrs_steps_1_to_6"] = lrs
    checks["wrapper_lookahead_sync_verified"] = True
    checks["all_0bp_no_graph_under_enable_grad"] = True
    print(f"[preflight] OK: all 5 model families fwd<1e-5 (max {max(checks['fwd_diff_vs_torch'].values()):.2e}), "
          f"0-autograd verified, Muon/AdamW WarmupCosine+LA wrapper verified (lrs[0]={lrs[0]}, lrs[5]={lrs[5]})", flush=True)
    return checks


# =============================================================================
# Experiment Definitions
# =============================================================================

BASE_ABC_KW = dict(
    credit_refresh_mode="batched", inv_refresh=3, energy_mode="align_match", polar_mode="jordan_4ns",
)

# Shared T-independent models run ONCE to 1000 steps (probes 120, 200, 250, 500, 750, 1000) ->
# bit-for-bit identical at st=120, 200 for Parts 1 & 2, AND full 1000-step curve for Part 3!
SHARED_LONG_SPECS: dict[str, dict[str, Any]] = {
    "Exp-TF(A'+B+C+LA_0.75)": {
        "kind": "exp",
        "kwargs": {**BASE_ABC_KW, "lookahead_mode": "slow_fast", "lookahead_k": 6, "lookahead_alpha": 0.75},
    },
    "Exp-TF(A'+B+C)": {
        "kind": "exp",
        "kwargs": {**BASE_ABC_KW},
    },
    "FwdOnly-6L(Probe)": {
        "kind": "fwd_only_probe",
    },
    "Muon-5NS (const, lr=0.022)": {
        "kind": "muon",
        "kwargs": {"lr_muon": 0.022, "lr_adam": 3e-3},
        "wrap": {"schedule": "const", "lookahead_k": 0},
    },
}

# Part 1 additional 200-step models (strict Schedule + Lookahead parity)
PART1_200_SPECS: dict[str, dict[str, Any]] = {
    "Exp-TF(A'+B+C+LA_0.60)": {
        "kind": "exp",
        "kwargs": {**BASE_ABC_KW, "lookahead_mode": "slow_fast", "lookahead_k": 6, "lookahead_alpha": 0.60},
    },
    "Muon-5NS + LA(k=6,a=0.60, lr=0.022)": {
        "kind": "muon",
        "kwargs": {"lr_muon": 0.022, "lr_adam": 3e-3},
        "wrap": {"schedule": "inv_decay", "decay_rate": 0.0004, "lookahead_k": 6, "lookahead_alpha": 0.60},
    },
    "Muon-5NS + LA(k=6,a=0.75, lr=0.022)": {
        "kind": "muon",
        "kwargs": {"lr_muon": 0.022, "lr_adam": 3e-3},
        "wrap": {"schedule": "inv_decay", "decay_rate": 0.0004, "lookahead_k": 6, "lookahead_alpha": 0.75},
    },
    "Muon-5NS + LA(k=6,a=0.60, lr=0.028)": {
        "kind": "muon",
        "kwargs": {"lr_muon": 0.028, "lr_adam": 3e-3},
        "wrap": {"schedule": "inv_decay", "decay_rate": 0.0004, "lookahead_k": 6, "lookahead_alpha": 0.60},
    },
    "Muon-5NS + WarmupCosine + LA(k=6,a=0.60, lr=0.022)": {
        "kind": "muon",
        "kwargs": {"lr_muon": 0.022, "lr_adam": 3e-3},
        "wrap": {"schedule": "warmup_cosine", "warmup_steps": 6, "cosine_horizon": 200, "cosine_min_ratio": 0.15, "lookahead_k": 6, "lookahead_alpha": 0.60},
    },
    "Muon-5NS + WarmupCosine + LA(k=6,a=0.60, lr=0.028)": {
        "kind": "muon",
        "kwargs": {"lr_muon": 0.028, "lr_adam": 3e-3},
        "wrap": {"schedule": "warmup_cosine", "warmup_steps": 6, "cosine_horizon": 200, "cosine_min_ratio": 0.15, "lookahead_k": 6, "lookahead_alpha": 0.60},
    },
    "AdamW-1e3 (const)": {
        "kind": "adamw",
        "kwargs": {"lr": 1e-3},
        "wrap": {"schedule": "const", "lookahead_k": 0},
    },
    "AdamW-1e3 + WarmupCosine + LA(k=6,a=0.60)": {
        "kind": "adamw",
        "kwargs": {"lr": 1e-3},
        "wrap": {"schedule": "warmup_cosine", "warmup_steps": 6, "cosine_horizon": 200, "cosine_min_ratio": 0.15, "lookahead_k": 6, "lookahead_alpha": 0.60},
    },
    "AdamW-3e3 + WarmupCosine + LA(k=6,a=0.60)": {
        "kind": "adamw",
        "kwargs": {"lr": 3e-3},
        "wrap": {"schedule": "warmup_cosine", "warmup_steps": 6, "cosine_horizon": 200, "cosine_min_ratio": 0.15, "lookahead_k": 6, "lookahead_alpha": 0.60},
    },
}

# Part 2 additional 200-step models (lam_gn vs cos(W, G) vs quality sweep; lam=0.75 & FwdOnly reused from SHARED_LONG)
PART2_200_SPECS: dict[str, dict[str, Any]] = {
    "Sweep_lam_0.05": {"kind": "exp", "kwargs": {**BASE_ABC_KW, "lam_gn": 0.05}},
    "Sweep_lam_0.15": {"kind": "exp", "kwargs": {**BASE_ABC_KW, "lam_gn": 0.15}},
    "Sweep_lam_0.35": {"kind": "exp", "kwargs": {**BASE_ABC_KW, "lam_gn": 0.35}},
    "Sweep_lam_1.50": {"kind": "exp", "kwargs": {**BASE_ABC_KW, "lam_gn": 1.50}},
    "Sweep_PurePolar": {"kind": "deep_polar"},
    "Sweep_A'BC_wbOFF": {"kind": "exp", "kwargs": {**BASE_ABC_KW, "wb_mode": "off", "wb_lm_head": False}},
}


# =============================================================================
# Aggregation & Incremental Save
# =============================================================================

def aggregate_group(runs: list[dict[str, Any]], names: list[str], probes: tuple[int, ...]) -> dict[str, Any]:
    by_name: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        if r["name"] in names:
            by_name.setdefault(r["name"], []).append(r)

    out: dict[str, Any] = {}
    for name in names:
        rows = sorted(by_name.get(name, []), key=lambda x: x["seed"])
        if not rows:
            continue
        s: dict[str, Any] = {
            "is_backprop": rows[0]["is_backprop"],
            "spec": rows[0]["spec"],
            "seeds": [r["seed"] for r in rows],
            "probes": {},
            "ms_per_step_parallel_contended": round(statistics.mean(r["ms_per_step_parallel_contended"] for r in rows), 2),
        }
        if rows[0].get("cos_init") is not None:
            s["cos_init_mean3"] = round(statistics.mean(r["cos_init"]["mean3"] for r in rows), 5)
            s["cos_init_all_mean"] = round(statistics.mean(r["cos_init"]["all_mean"] for r in rows), 5)

        above_thresh = False
        for p in probes:
            ps = str(p)
            if not all(ps in r["probes"] for r in rows):
                continue
            ppls = [r["probes"][ps]["ppl"] for r in rows]
            accs = [r["probes"][ps]["acc"] for r in rows]
            pr: dict[str, Any] = {
                "ppl_mean": round(statistics.mean(ppls), 4),
                "ppl_std": round(statistics.stdev(ppls), 4) if len(ppls) > 1 else 0.0,
                "ppl_per_seed": {str(r["seed"]): r["probes"][ps]["ppl"] for r in rows},
                "acc_mean": round(statistics.mean(accs), 4),
                "acc_per_seed": {str(r["seed"]): r["probes"][ps]["acc"] for r in rows},
            }
            if "cos_wg" in rows[0]["probes"][ps]:
                c_keys = ("blk5_o", "blk5_f2", "blk0_o", "mean3", "lm_head", "all_mean")
                pr["cos_wg"] = {
                    k: round(statistics.mean(r["probes"][ps]["cos_wg"][k] for r in rows), 5)
                    for k in c_keys
                }
                if max(r["probes"][ps]["cos_wg"]["mean3"] for r in rows) > COS_REJECT:
                    above_thresh = True
            s["probes"][ps] = pr
        s["above_0975_threshold"] = above_thresh
        out[name] = s
    return out


def save_checkpoint(payload: dict[str, Any]) -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 77])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    t_start = time.perf_counter()
    checks = preflight_tests()

    probes_200 = (120, 200)
    probes_1000 = (120, 200, 250, 500, 750, 1000)

    all_runs: list[dict[str, Any]] = []
    payload: dict[str, Any] = {
        "experiment": "exp_paper_tf_parity: Paper Reviewer-Proofing (Schedule+LA Parity, lam_gn Sweep, 1000-Step Convergence)",
        "arch": f"DeepCausalTransformer({N_LAYERS}L, d={D_MODEL}, H={N_HEADS}, d_ff={D_FF}, T={SEQ_LEN}, V=65)",
        "params": 1_011_009,
        "protocol": {
            "seeds": args.seeds,
            "batch_size": BATCH,
            "batch_stream": "Exact multi-epoch Bench-9/12 randperm(seed+909) over 14,000 train seqs (437 st/epoch)",
            "val": "512 WikiText-2 valid seqs (32,768 tokens)",
            "part1_probes": list(probes_200),
            "part2_probes": list(probes_200),
            "part3_probes": list(probes_1000),
            "part3_tokens_seen": 1000 * BATCH * SEQ_LEN,
            "cos_reject_threshold": COS_REJECT,
            "parallel_caveat": (
                f"{args.workers} worker processes x {args.threads} threads while peer agents ran in parallel; "
                "all quality metrics are fixed-step (100% immune to CPU contention); uncontended wall-clock is measured by @verifier in bench13."
            ),
        },
        "integrity": checks,
        "part1_schedule_parity": {},
        "part2_lam_gn_sweep": {},
        "part3_long_convergence_1000st": {},
        "best_fair_muon_la_selected_for_part3": None,
        "raw_runs": all_runs,
    }

    # -------------------------------------------------------------------------
    # Stage A: Run all Part-1 & Part-2 200-step models + SHARED_LONG (1000 st)
    # Wait: run Part-1 & Part-2 200-step models FIRST so we see Part-1 parity
    # quickly (~12 min), select the best fair Muon+LA immediately, and then run
    # ALL 6 long-convergence (1000-step) models cleanly!
    # -------------------------------------------------------------------------
    print("\n=== STAGE A: Part 1 (200-st parity) + Part 2 (200-st lam_gn sweep) ===", flush=True)
    jobs_a: list[tuple[str, dict[str, Any], int, tuple[int, ...], int]] = []
    # For the 4 shared models, run them straight to 1000 steps in Stage B OR run them now?
    # Better: run the 15 purely 200-step specs now, PLUS run the 4 shared specs to 1000 steps right after
    # (Wait: we need Muon-5NS(const) and Exp-TF(A'+B+C+LA_0.75) in Part 1 to pick best Muon+LA?
    #  No! Choosing best Muon+LA only compares the 5 Muon+LA variants in PART1_200_SPECS!)
    for sd in args.seeds:
        for name, sp in PART1_200_SPECS.items():
            jobs_a.append((name, sp, sd, probes_200, args.threads))
        for name, sp in PART2_200_SPECS.items():
            jobs_a.append((name, sp, sd, probes_200, args.threads))

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_job, j) for j in jobs_a]
        for fut in as_completed(futs):
            r = fut.result()
            all_runs.append(r)
            p200 = r["probes"]["200"]
            cs = f" cos3={p200['cos_wg']['mean3']:.4f}" if "cos_wg" in p200 else ""
            print(
                f"  [A sd={r['seed']}] {r['name']:50s} st120={r['probes']['120']['ppl']:.3f} "
                f"st200={p200['ppl']:.3f} ({p200['acc']*100:.2f}%){cs} ({r['ms_per_step_parallel_contended']:.0f}ms/st)",
                flush=True,
            )
            save_checkpoint(payload)

    # Pick the BEST fair Muon-5NS + LA variant from Part 1 (by lowest mean st=200 ppl across seeds!)
    muon_la_names = [n for n in PART1_200_SPECS if n.startswith("Muon-5NS +")]
    muon_la_agg = aggregate_group(all_runs, muon_la_names, probes_200)
    best_muon_la_name = min(muon_la_names, key=lambda n: muon_la_agg[n]["probes"]["200"]["ppl_mean"])
    best_muon_la_spec_200 = PART1_200_SPECS[best_muon_la_name]

    # Build the fair 1000-step spec for the winning Muon+LA (if WarmupCosine, scale cosine_horizon=1000!)
    best_muon_la_spec_1000 = json.loads(json.dumps(best_muon_la_spec_200))
    if best_muon_la_spec_1000["wrap"].get("schedule") == "warmup_cosine":
        best_muon_la_spec_1000["wrap"]["cosine_horizon"] = 1000
    best_muon_la_long_name = f"Muon-5NS + LA (best: {best_muon_la_name.replace('Muon-5NS + ', '')}, T=1000)"

    payload["best_fair_muon_la_selected_for_part3"] = {
        "part1_name": best_muon_la_name,
        "part1_st200_ppl_mean": muon_la_agg[best_muon_la_name]["probes"]["200"]["ppl_mean"],
        "part3_name": best_muon_la_long_name,
        "part3_spec": best_muon_la_spec_1000,
    }
    print(f"\n[selection] Best fair Muon-5NS + LA from Part 1: {best_muon_la_name} "
          f"(st200={muon_la_agg[best_muon_la_name]['probes']['200']['ppl_mean']:.3f}) -> scaling cleanly to 1000 steps!", flush=True)

    # -------------------------------------------------------------------------
    # Stage B: All 6 Long-Convergence (1000-step) Models x 2 Seeds
    # -------------------------------------------------------------------------
    print("\n=== STAGE B: Part 3 Long-Convergence Curves (1,000 steps, ~2.05M tokens, 2 seeds) ===", flush=True)
    part3_specs: dict[str, dict[str, Any]] = {
        **SHARED_LONG_SPECS,
        best_muon_la_long_name: best_muon_la_spec_1000,
        "AdamW-1e3 + WarmupCosine(T=1000) + LA(k=6,a=0.60)": {
            "kind": "adamw",
            "kwargs": {"lr": 1e-3},
            "wrap": {
                "schedule": "warmup_cosine", "warmup_steps": 6, "cosine_horizon": 1000,
                "cosine_min_ratio": 0.15, "lookahead_k": 6, "lookahead_alpha": 0.60,
            },
        },
    }

    jobs_b: list[tuple[str, dict[str, Any], int, tuple[int, ...], int]] = []
    for sd in args.seeds:
        for name, sp in part3_specs.items():
            jobs_b.append((name, sp, sd, probes_1000, args.threads))

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_job, j) for j in jobs_b]
        for fut in as_completed(futs):
            r = fut.result()
            all_runs.append(r)
            pr = r["probes"]
            cs = f" cos3={pr['1000']['cos_wg']['mean3']:.4f}" if "cos_wg" in pr["1000"] else ""
            print(
                f"  [B sd={r['seed']}] {r['name']:50s} "
                f"120={pr['120']['ppl']:.2f} 250={pr['250']['ppl']:.2f} 500={pr['500']['ppl']:.2f} "
                f"750={pr['750']['ppl']:.2f} 1000={pr['1000']['ppl']:.3f} ({pr['1000']['acc']*100:.2f}%){cs}",
                flush=True,
            )
            save_checkpoint(payload)

    # -------------------------------------------------------------------------
    # Final Summaries across all 3 parts (reusing bit-for-bit st=120,200 from SHARED_LONG!)
    # -------------------------------------------------------------------------
    part1_names = [
        "Exp-TF(A'+B+C+LA_0.75)",
        "Exp-TF(A'+B+C+LA_0.60)",
        "Exp-TF(A'+B+C)",
        "Muon-5NS (const, lr=0.022)",
        *muon_la_names,
        "AdamW-1e3 (const)",
        "AdamW-1e3 + WarmupCosine + LA(k=6,a=0.60)",
        "AdamW-3e3 + WarmupCosine + LA(k=6,a=0.60)",
    ]
    part2_names = [
        "Sweep_lam_0.05",
        "Sweep_lam_0.15",
        "Sweep_lam_0.35",
        "Exp-TF(A'+B+C)",  # lam_gn=0.75 exact point
        "Sweep_lam_1.50",
        "Sweep_PurePolar",
        "Sweep_A'BC_wbOFF",
        "FwdOnly-6L(Probe)",
    ]
    part3_names = list(part3_specs.keys())

    payload["part1_schedule_parity"] = aggregate_group(all_runs, part1_names, probes_200)
    payload["part2_lam_gn_sweep"] = aggregate_group(all_runs, part2_names, probes_200)
    payload["part3_long_convergence_1000st"] = aggregate_group(all_runs, part3_names, probes_1000)
    payload["elapsed_wall_s"] = round(time.perf_counter() - t_start, 1)
    save_checkpoint(payload)

    print("\n=== PART 1 SUMMARY: STRICT SCHEDULE + LOOKAHEAD PARITY (st=120, 200; mean of seeds) ===", flush=True)
    for n, s in sorted(payload["part1_schedule_parity"].items(), key=lambda kv: kv[1]["probes"]["200"]["ppl_mean"]):
        p120, p200 = s["probes"]["120"], s["probes"]["200"]
        c = p200.get("cos_wg", {}).get("mean3")
        print(f"  {n:52s} | st120={p120['ppl_mean']:.3f} | st200={p200['ppl_mean']:.3f} ± {p200['ppl_std']:.3f} "
              f"| acc={p200['acc_mean']*100:.2f}% | cos3={'-' if c is None else f'{c:.4f}'}", flush=True)

    print("\n=== PART 2 SUMMARY: lam_gn vs cos(W, G) vs QUALITY (st=200; mean of seeds) ===", flush=True)
    for n in part2_names:
        s = payload["part2_lam_gn_sweep"][n]
        p200 = s["probes"]["200"]
        c = p200["cos_wg"]
        flag = " [>0.975]" if s["above_0975_threshold"] else ""
        print(f"  {n:24s} | st200={p200['ppl_mean']:.3f} ({p200['acc_mean']*100:.2f}%) | "
              f"cos3={c['mean3']:.4f} (5o={c['blk5_o']:.3f}, 5f2={c['blk5_f2']:.3f}, 0o={c['blk0_o']:.3f}, all={c['all_mean']:.3f}){flag}", flush=True)

    print("\n=== PART 3 SUMMARY: 1,000-STEP LONG CONVERGENCE (~2.05M tokens; mean of seeds) ===", flush=True)
    for n in part3_names:
        s = payload["part3_long_convergence_1000st"][n]
        pr = s["probes"]
        c = pr["1000"].get("cos_wg", {}).get("mean3")
        print(f"  {n:52s} | 120={pr['120']['ppl_mean']:.2f} | 250={pr['250']['ppl_mean']:.2f} | "
              f"500={pr['500']['ppl_mean']:.2f} | 750={pr['750']['ppl_mean']:.2f} | "
              f"1000={pr['1000']['ppl_mean']:.3f} ({pr['1000']['acc_mean']*100:.2f}%) | cos3={'-' if c is None else f'{c:.4f}'}", flush=True)

    print(f"\nSaved {OUT_PATH} in {payload['elapsed_wall_s']}s.", flush=True)


if __name__ == "__main__":
    main()
