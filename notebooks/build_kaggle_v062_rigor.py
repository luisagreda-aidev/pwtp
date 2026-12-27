"""Generate hardened standalone Kaggle 2x T4 rigor notebook `notebooks/pwtp_v062_kaggle_2xt4.ipynb`.

Closes ALL 3 empirical gaps identified after PWTP-LLM v0.6.1 for peer-review & Zenodo v2 release:
  - Gap 1 (Exp 1): 3-Seed statistics ([42, 77, 113]) + paired bootstrap CI95/LCB95 at equal steps
    (st=100,200,350,500) AND equal GPU wall-clock (120s) on 33.5M Modern LLM + GPU lam_gn sweep.
  - Gap 2 (Exp 3): Confounder-free 5-arm zero-replay continual LLM adaptation (TinyStories -> WikiText-2)
    across ALL 3 seeds:
      (1) BP-AdamW (std lr=8e-4 const),
      (2) BP-AdamW (matched damped 0.35x + WC + 0.35x emb, NO Q_cons),
      (3) BP-AdamW + Q_cons (identical null-space projector + identical damped schedule),
      (4) 0-BP PWTP (NO Q_cons, identical damped schedule),
      (5) 0-BP PWTP + Q_cons (identical projector + identical damped schedule).
  - Gap 3 (Exp 2): Fair head-to-head 64.28M 12-Layer Modern LLM showdown on 2x NVIDIA T4
    (1,000 steps = 8.19M BPE tokens, B_global=32, byte-identical init):
      0-BP PWTP-LLM v0.6.2 (aspect-balanced Group-GN enforcing cos_max <= 0.975 + Batched FP16 3NS)
      vs. Backprop AdamW+WC+LA (2x T4) vs. Backprop Muon-5NS+WC+LA (2x T4).
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_LLM = ROOT / "src" / "wtp" / "pwtp_llm_gpu.py"
SRC_CREDIT = ROOT / "src" / "wtp" / "exp_tf_credit.py"
OUT_NB = ROOT / "notebooks" / "pwtp_v062_kaggle_2xt4.ipynb"


def _md(text: str, cid: str = "md") -> dict:
    return {
        "id": cid,
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def _code(text: str, cid: str = "code") -> dict:
    return {
        "id": cid,
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def extract_polar_express_block() -> str:
    txt = SRC_CREDIT.read_text(encoding="utf-8")
    start = txt.index("_POLAR_COEFFS:")
    end = txt.index("@torch.no_grad()\ndef _rescale_gn_batch")
    return txt[start:end].strip()


def extract_pwtp_llm_standalone() -> str:
    txt = SRC_LLM.read_text(encoding="utf-8")
    target = "from .exp_tf_credit import polar_express_optimal"
    assert target in txt
    polar_code = extract_polar_express_block()
    return txt.replace(target, "# --- Embedded Polar Express (from exp_tf_credit.py) ---\n" + polar_code)


def build_notebook() -> None:
    pwtp_code = extract_pwtp_llm_standalone()

    cells = [
        _md(
            """# PWTP-LLM v0.6.2 · Peer-Review Rigor Suite on 2× NVIDIA T4

**Author:** Luis Eduardo Agreda Gonzalez (Independent Researcher, Caracas, Venezuela · ORCID: `0009-0005-0761-9337`)
**Preprint Lineage:** Polar-Woodbury Target Propagation (`Concept DOI: 10.5281/zenodo.25641480`)

### Four Peer-Review Gaps Closed in `v0.6.2`
1. **3-Seed Statistical Rigor (Exp 1, `33.5M` Modern LLM on `cuda:0` uncontended):** Seeds `[42, 77, 113]` with `mean ± std` and paired bootstrap `CI95`/`LCB95` at equal steps (`100/200/350/500`) and equal wall-clock (`120 s`), plus GPU `lam_gn` non-BP separation sweep.
2. **Confounder-Free 5-Arm Zero-Replay Continual Adaptation (Exp 3, `TinyStories -> WikiText-2`, ALL 3 Seeds):** Isolates LR damping vs. orthogonal null-space projector `Q_cons` vs. 0-BP PWTP across `BP-AdamW (std)`, `BP-AdamW (damped)`, `BP-AdamW + Q_cons (damped)`, `0-BP PWTP (no Q_cons, damped)`, and `0-BP PWTP + Q_cons (damped)`.
3. **Fair `64.28M` 12-Layer Head-to-Head on `2× T4` + Strict `cos_max <= 0.975` Cap (Exp 2):** Full 1,000-step (`8.19M` BPE tokens) duel between `0-BP PWTP-LLM v0.6.2` (aspect-balanced `Group-GN` + batched FP16 `3NS`), `Backprop AdamW+WC+LA (2× T4)`, and `Backprop Muon-5NS+WC+LA (2× T4)` from byte-identical initialization.
4. **Formal Verification (companion repo `lean/WTP_GPU.lean`):** 43 additional standalone Lean 4.36.0 theorems (107 total across 5 files, 0 Mathlib, `0 sorryAx`, `0 native_decide`, 16/16 negative controls rejected).

> **Kaggle Settings Required:** `Accelerator = GPU T4 x2`, `Internet = ON`. Outputs saved to `/kaggle/working/`."""
        ),
        _code(
            """# Cell 1: Hardware Audit & Dependencies
import copy, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

print("Python:", sys.version.split()[0], "| PyTorch:", torch.__version__, "| CUDA:", torch.version.cuda)
n_gpus = torch.cuda.device_count()
print("Detected GPUs:", n_gpus)
gpu_info = []
for i in range(n_gpus):
    p = torch.cuda.get_device_properties(i)
    info = {"id": i, "name": p.name, "vram_gb": round(p.total_memory / 1e9, 2), "cc": f"sm_{p.major}{p.minor}"}
    gpu_info.append(info)
    print(f"  GPU {i}: {p.name} | {p.total_memory/1e9:.2f} GB VRAM | sm_{p.major}{p.minor}")

assert n_gpus >= 1, "Please enable Accelerator: GPU T4 x2 in Kaggle Session options!"
torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")

for pkg in ["tiktoken", "datasets"]:
    try:
        __import__(pkg)
        print(f"  Package `{pkg}`: already installed")
    except ImportError:
        print(f"  Installing `{pkg}`...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
print("Environment ready!")"""
        ),
        _code(
            "# Cell 2: Self-Contained PWTP-LLM v0.6.2 Engine (0-BP + Aspect-Balanced Group-GN + Batched 3NS + 2xT4 DP)\n"
            + pwtp_code
        ),
        _code(
            """# Cell 3: Official GPU Muon-5NS, Lookahead, Paired Bootstrap CI95, & GPU Preflight Audit

class OfficialGPUMuon(torch.optim.Optimizer):
    \"\"\"Official Muon-5NS (Jordan et al., 2024) for 2D hidden weights + decoupled AdamW for 1D/embeddings.\"\"\"

    def __init__(
        self,
        muon_params,
        adam_params,
        lr_muon: float = 0.015,
        lr_adam: float = 0.002,
        momentum: float = 0.95,
        betas=(0.9, 0.95),
        weight_decay: float = 0.01,
        ns_steps: int = 5,
    ):
        param_groups = [
            {"params": list(muon_params), "kind": "muon", "base_lr": lr_muon, "lr": lr_muon,
             "momentum": momentum, "weight_decay": weight_decay, "ns_steps": ns_steps},
            {"params": list(adam_params), "kind": "adamw", "base_lr": lr_adam, "lr": lr_adam,
             "betas": betas, "eps": 1e-8, "weight_decay": weight_decay},
        ]
        super().__init__(param_groups, {})

    def set_lr_scale(self, lr_scale: float) -> None:
        for group in self.param_groups:
            group["lr"] = group["base_lr"] * lr_scale

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        a, b, c = 3.4445, -4.7750, 2.0315
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            if group["kind"] == "adamw":
                b1, b2 = group["betas"]
                eps = group["eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.float()
                    st = self.state[p]
                    if "step" not in st:
                        st["step"] = 0
                        st["m"] = torch.zeros_like(g)
                        st["v"] = torch.zeros_like(g)
                    st["step"] += 1
                    st["m"].mul_(b1).add_(g, alpha=1.0 - b1)
                    st["v"].mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    bc1 = 1.0 - b1 ** st["step"]
                    bc2 = 1.0 - b2 ** st["step"]
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(st["m"], (st["v"] / bc2).sqrt().add_(eps), value=-(lr / bc1))
            else:
                beta = group["momentum"]
                ns_steps = group["ns_steps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.float()
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(g)
                    buf = st["buf"]
                    buf.mul_(beta).add_(g)
                    upd = g.add(buf, alpha=beta)
                    nrm = upd.norm()
                    if nrm > 1e-7:
                        trans = upd.shape[0] > upd.shape[1]
                        X = (upd.T if trans else upd) / (nrm + 1e-7)
                        X_h = X.to(dtype=torch.float16) if X.is_cuda else X
                        for _ in range(ns_steps):
                            A = X_h @ X_h.T
                            B = torch.addmm(A, A, A, beta=b, alpha=c)
                            X_h = torch.addmm(X_h, B, X_h, beta=a, alpha=1.0)
                        orth = (X_h.T if trans else X_h).float()
                        if not torch.isfinite(orth).all():
                            orth = polar_express_optimal(upd, mode="jordan_4ns")
                        aspect = math.sqrt(max(1.0, p.shape[0] / float(p.shape[1])))
                        if wd > 0.0:
                            p.mul_(1.0 - lr * wd)
                        p.add_(orth, alpha=-(lr * aspect))
        return loss


class TorchLookahead:
    \"\"\"Exact Lookahead wrapper (k=6, alpha=0.5) matching PWTP schedule parity.\"\"\"

    def __init__(self, model: nn.Module, k: int = 6, alpha: float = 0.5):
        self.k = k
        self.alpha = alpha
        self.step_count = 0
        seen = set()
        self.params = []
        for p in model.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                self.params.append(p)
        self.slow = [p.detach().clone() for p in self.params]

    @torch.no_grad()
    def maybe_sync(self):
        self.step_count += 1
        if self.k > 0 and (self.step_count % self.k == 0):
            for p, s in zip(self.params, self.slow):
                s.lerp_(p, self.alpha)
                p.copy_(s)


def paired_bootstrap_stats(diffs, n_boot: int = 10000, seed: int = 2026):
    arr = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    return {
        "n": int(n),
        "mean": round(float(arr.mean()), 5),
        "std": round(float(arr.std(ddof=1) if n > 1 else 0.0), 5),
        "ci95": [round(float(np.percentile(means, 2.5)), 5), round(float(np.percentile(means, 97.5)), 5)],
        "lcb95": round(float(np.percentile(means, 5.0)), 5),
        "ucb95": round(float(np.percentile(means, 95.0)), 5),
    }


def paired_ppl_bootstrap(loss_a_blocks, loss_b_blocks, n_boot: int = 10000, seed: int = 2026):
    \"\"\"Paired bootstrap on delta_PPL = exp(mean(loss_a)) - exp(mean(loss_b)) (negative favors A).\"\"\"
    a = np.asarray(loss_a_blocks, dtype=np.float64)
    b = np.asarray(loss_b_blocks, dtype=np.float64)
    assert len(a) == len(b)
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    d_ppl = np.exp(a[idx].mean(axis=1)) - np.exp(b[idx].mean(axis=1))
    d_loss = (a - b)[idx].mean(axis=1)
    obs_dppl = float(math.exp(a.mean()) - math.exp(b.mean()))
    return {
        "n_blocks": int(n),
        "delta_ppl": round(obs_dppl, 4),
        "delta_ppl_ci95": [round(float(np.percentile(d_ppl, 2.5)), 4), round(float(np.percentile(d_ppl, 97.5)), 4)],
        "delta_ppl_ucb95": round(float(np.percentile(d_ppl, 95.0)), 4),
        "delta_loss": round(float((a - b).mean()), 5),
        "delta_loss_ci95": [round(float(np.percentile(d_loss, 2.5)), 5), round(float(np.percentile(d_loss, 97.5)), 5)],
    }


# --- Preflight Mathematical, Batched-3NS, Cos-Cap & 0-Autograd Audit on GPU ---
dev0 = torch.device("cuda:0")
_audit_cfg = ModernLLMConfig(vocab_size=256, seq_len=32, d_model=128, n_heads=4, n_kv_heads=2, d_ff=256, n_layers=2, group_size=64)
_sh = make_shared_modern_llm_init(_audit_cfg, seed=42)
_pt = TorchModernLLM(_audit_cfg, seed=42, shared_init=_sh).to(dev0)
_pw = PWTPModernLLM(_audit_cfg, seed=42, device=dev0, use_fp16=False, shared_init=_sh)
_idx = torch.randint(0, 256, (4, 32), device=dev0)
_tgt = torch.randint(0, 256, (4, 32), device=dev0)

with torch.no_grad():
    _fwd_diff = float((_pt(_idx) - _pw.forward(_idx)).abs().max().item())

with torch.enable_grad():
    _l_pw = _pw.train_batch(_idx, _tgt, lr_scale=1.0)
_any_grad = any(t.requires_grad or t.grad is not None for t in [_pw.tok_emb, _pw.norm_f, _pw.blocks[0]["q"].W, _pw.blocks[0]["d"].W])

# Verify batched Polar Express == single Polar Express on GPU FP16
_M_test = torch.randn(4, 128, 128, device=dev0) * 0.05
_bp = polar_express_gpu_batched(_M_test, iters=3, use_fp16=True)
_sp = torch.stack([polar_express_gpu_fast(_M_test[i], iters=3, use_fp16=True) for i in range(4)], dim=0)
_bpol_diff = float((_bp - _sp).abs().max().item())

# Verify 64.3M block cosine cap at init
_c64_check = ModernLLMConfig(vocab_size=256, seq_len=16, d_model=512, n_heads=8, n_kv_heads=8, d_ff=1408, n_layers=1, group_size=128)
_m64_chk = PWTPModernLLM(_c64_check, seed=7, device=dev0, lam_gn=0.30, lam_gn_lm=0.35)
_cos64_init = _m64_chk.mean_credit_cosine()

print(f"[PREFLIGHT PASS] fwd_diff={_fwd_diff:.2e} (<1e-5) | 0-autograd={not _any_grad} | batched_3ns_diff={_bpol_diff:.2e} | 64M_init blocks_max={_cos64_init['blocks_max']:.4f} (<0.960)")
assert _fwd_diff < 1e-5 and not _any_grad and _bpol_diff < 5e-3 and _cos64_init["blocks_max"] < 0.960
del _pt, _pw, _sh, _m64_chk, _M_test
torch.cuda.empty_cache()"""
        ),
        _code(
            """# Cell 4: Real GPT-2 BPE Tokenization & Dataset Loader (Domain A: TinyStories, Domain B: WikiText-2)
import tiktoken
from datasets import load_dataset

enc = tiktoken.get_encoding("gpt2")
VOCAB_SIZE = enc.n_vocab  # 50,257 real GPT-2 BPE tokens
print(f"GPT-2 BPE tokenizer ready | vocab_size={VOCAB_SIZE}")

def tokenize_texts(texts, max_tokens: int) -> torch.Tensor:
    ids = []
    eot = enc.eot_token
    for t in texts:
        if not t or not t.strip():
            continue
        ids.extend(enc.encode_ordinary(t))
        ids.append(eot)
        if len(ids) >= max_tokens:
            break
    return torch.tensor(ids[:max_tokens], dtype=torch.long)

print("Loading Domain A (TinyStories real English narratives)...")
t0 = time.perf_counter()
ds_a_tr = load_dataset("roneneldan/TinyStories", split="train[:28000]")
ds_a_va = load_dataset("roneneldan/TinyStories", split="validation[:1500]")
train_A = tokenize_texts(ds_a_tr["text"], max_tokens=6_000_000)
val_A = tokenize_texts(ds_a_va["text"], max_tokens=300_000)
print(f"Domain A ready in {time.perf_counter()-t0:.1f}s | train={len(train_A):,} tok | val={len(val_A):,} tok")

print("Loading Domain B (WikiText-2 encyclopedic English for Continual Adaptation)...")
t1 = time.perf_counter()
ds_b_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
ds_b_va = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
train_B = tokenize_texts(ds_b_tr["text"], max_tokens=2_000_000)
val_B = tokenize_texts(ds_b_va["text"], max_tokens=200_000)
print(f"Domain B ready in {time.perf_counter()-t1:.1f}s | train={len(train_B):,} tok | val={len(val_B):,} tok")


def sample_batch(stream: torch.Tensor, batch_size: int, seq_len: int, rng: torch.Generator, device: torch.device):
    max_start = len(stream) - seq_len - 1
    starts = torch.randint(0, max_start, (batch_size,), generator=rng)
    offsets = torch.arange(seq_len + 1).unsqueeze(0)
    chunk = stream[starts.unsqueeze(1) + offsets].to(device, non_blocking=True)
    return chunk[:, :-1].contiguous(), chunk[:, 1:].contiguous()


@torch.no_grad()
def eval_fixed_val(model, val_stream: torch.Tensor, batch_size: int, seq_len: int, n_batches: int, device: torch.device, is_pwtp: bool, return_blocks: bool = False):
    rng = torch.Generator().manual_seed(9999)
    losses = []
    accs = []
    for _ in range(n_batches):
        x, y = sample_batch(val_stream, batch_size, seq_len, rng, device)
        if is_pwtp:
            l, a = model.eval_loss(x, y)
        else:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(x)
            lf = logits.float().view(-1, logits.shape[-1])
            yf = y.view(-1)
            l = float(F.cross_entropy(lf, yf).item())
            a = float((lf.argmax(dim=-1) == yf).float().mean().item())
        losses.append(l)
        accs.append(a * 100.0)
    mean_l = sum(losses) / n_batches
    out = {
        "loss": round(mean_l, 5),
        "ppl": round(math.exp(min(20.0, mean_l)), 3),
        "acc": round(sum(accs) / n_batches, 2),
    }
    if return_blocks:
        out["block_losses"] = [round(v, 5) for v in losses]
        out["block_accs"] = [round(v, 3) for v in accs]
    return out"""
        ),
        _code(
            """# Cell 5: EXPERIMENT 1 (3-Seed 33.5M GPU Parity + lam_gn Sweep) & EXPERIMENT 3 (3-Seed 5-Arm Confounder-Free Continual LLM)

cfg_exp1 = ModernLLMConfig(
    vocab_size=VOCAB_SIZE,
    seq_len=256,
    d_model=384,
    n_heads=6,
    n_kv_heads=6,
    d_ff=1024,
    n_layers=8,
    tie_embeddings=True,
    group_size=128,
)
SEEDS_E1 = [42, 77, 113]
B_EXP1 = 16
WALL_SEC = 120.0
TOTAL_EST_STEPS = 800
CHECKPOINT_STEPS = {100, 200, 350, 500}
ADAPT_STEPS = 150


def snapshot_pwtp_cpu(m: PWTPModernLLM) -> dict:
    snap = {
        "tok_emb": m.tok_emb.detach().cpu().clone(),
        "norm_f": m.norm_f.detach().cpu().clone(),
        "lm_head": None if m.cfg.tie_embeddings else m.lm_head_W.detach().cpu().clone(),
        "blocks": [],
    }
    for blk in m.blocks:
        snap["blocks"].append({
            "norm1": blk["norm1"].detach().cpu().clone(),
            "norm2": blk["norm2"].detach().cpu().clone(),
            "Wq": blk["q"].W.detach().cpu().clone(),
            "Wk": blk["k"].W.detach().cpu().clone(),
            "Wv": blk["v"].W.detach().cpu().clone(),
            "Wo": blk["o"].W.detach().cpu().clone(),
            "Wg": blk["g"].W.detach().cpu().clone(),
            "Wu": blk["u"].W.detach().cpu().clone(),
            "Wd": blk["d"].W.detach().cpu().clone(),
        })
    return snap


@torch.no_grad()
def build_domain_a_projectors_pwtp(m: PWTPModernLLM, rank_o: int = 96, rank_d: int = 192):
    rng_p = torch.Generator().manual_seed(777)
    cov_o = [torch.zeros((m.cfg.d_model, m.cfg.d_model), device=dev0, dtype=torch.float32) for _ in range(m.cfg.n_layers)]
    cov_d = [torch.zeros((m.cfg.d_ff, m.cfg.d_ff), device=dev0, dtype=torch.float32) for _ in range(m.cfg.n_layers)]
    for _ in range(8):
        xa, _ = sample_batch(train_A, 8, m.cfg.seq_len, rng_p, dev0)
        _, caches, _, _, _ = m._forward_with_cache(xa)
        for li, c in enumerate(caches):
            u2 = c["U"].reshape(-1, m.cfg.d_model)[::4].float()
            h2 = c["h_ff"].reshape(-1, m.cfg.d_ff)[::4].float()
            cov_o[li].addmm_(u2.T, u2)
            cov_d[li].addmm_(h2.T, h2)
    projs = []
    for li in range(m.cfg.n_layers):
        _, Vo = torch.linalg.eigh(cov_o[li].cpu())
        Uo = Vo[:, -rank_o:].to(dev0).contiguous()
        _, Vd = torch.linalg.eigh(cov_d[li].cpu())
        Ud = Vd[:, -rank_d:].to(dev0).contiguous()
        projs.append((Uo, Ud))
    return projs


@torch.no_grad()
def build_domain_a_projectors_torch(m: TorchModernLLM, rank_o: int = 96, rank_d: int = 192):
    \"\"\"Identical Domain-A null-space projectors Q_cons computed on TorchModernLLM's own activations.\"\"\"
    cov_o = [torch.zeros((m.cfg.d_model, m.cfg.d_model), device=dev0, dtype=torch.float32) for _ in range(m.cfg.n_layers)]
    cov_d = [torch.zeros((m.cfg.d_ff, m.cfg.d_ff), device=dev0, dtype=torch.float32) for _ in range(m.cfg.n_layers)]
    hooks = []
    for li, blk in enumerate(m.blocks):
        def _mk_hook(cov_list, idx_l, dim):
            def _h(_mod, inp, _out):
                x2 = inp[0].reshape(-1, dim)[::4].float()
                cov_list[idx_l].addmm_(x2.T, x2)
            return _h
        hooks.append(blk.o.register_forward_hook(_mk_hook(cov_o, li, m.cfg.d_model)))
        hooks.append(blk.d.register_forward_hook(_mk_hook(cov_d, li, m.cfg.d_ff)))
    rng_p = torch.Generator().manual_seed(777)
    for _ in range(8):
        xa, _ = sample_batch(train_A, 8, m.cfg.seq_len, rng_p, dev0)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            _ = m(xa)
    for h in hooks:
        h.remove()
    projs = []
    for li in range(m.cfg.n_layers):
        _, Vo = torch.linalg.eigh(cov_o[li].cpu())
        Uo = Vo[:, -rank_o:].to(dev0).contiguous()
        _, Vd = torch.linalg.eigh(cov_d[li].cpu())
        Ud = Vd[:, -rank_d:].to(dev0).contiguous()
        projs.append((Uo, Ud))
    return projs


def run_torch_e1_seed(opt_kind: str, seed: int, shared_init: dict):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev0)
    # 2-step cuBLAS warmup on throwaway instance
    mw = TorchModernLLM(cfg_exp1, seed=seed, shared_init=shared_init).to(dev0)
    if opt_kind == "adamw":
        ow = torch.optim.AdamW(mw.parameters(), lr=1.5e-3, betas=(0.9, 0.95), weight_decay=0.01)
    else:
        mp = [p for n, p in mw.named_parameters() if p.ndim == 2 and "tok_emb" not in n and "lm_head" not in n]
        mids = {id(p) for p in mp}
        ap = [p for p in mw.parameters() if id(p) not in mids]
        ow = OfficialGPUMuon(mp, ap, lr_muon=0.015, lr_adam=0.002, momentum=0.95, weight_decay=0.01, ns_steps=5)
    sw = torch.amp.GradScaler("cuda")
    rw = torch.Generator().manual_seed(1000 + seed)
    for _ in range(2):
        xw, yw = sample_batch(train_A, B_EXP1, cfg_exp1.seq_len, rw, dev0)
        ow.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lw = F.cross_entropy(mw(xw).view(-1, VOCAB_SIZE), yw.view(-1))
        sw.scale(lw).backward()
        sw.step(ow)
        sw.update()
    torch.cuda.synchronize(dev0)
    del mw, ow, sw
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev0)

    model = TorchModernLLM(cfg_exp1, seed=seed, shared_init=shared_init).to(dev0)
    if opt_kind == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, betas=(0.9, 0.95), weight_decay=0.01)
    else:
        mp = [p for n, p in model.named_parameters() if p.ndim == 2 and "tok_emb" not in n and "lm_head" not in n]
        mids = {id(p) for p in mp}
        ap = [p for p in model.parameters() if id(p) not in mids]
        opt = OfficialGPUMuon(mp, ap, lr_muon=0.015, lr_adam=0.002, momentum=0.95, weight_decay=0.01, ns_steps=5)
    la = TorchLookahead(model, k=6, alpha=0.5)
    scaler = torch.amp.GradScaler("cuda")
    rng = torch.Generator().manual_seed(1000 + seed)

    ckpts = {}
    train_time = 0.0
    step = 0
    while train_time < WALL_SEC:
        step += 1
        sc = warmup_cosine_scale(step, TOTAL_EST_STEPS, warmup_steps=40)
        x, y = sample_batch(train_A, B_EXP1, cfg_exp1.seq_len, rng, dev0)
        torch.cuda.synchronize(dev0)
        ts = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = F.cross_entropy(model(x).view(-1, VOCAB_SIZE), y.view(-1))
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if opt_kind == "adamw":
            for pg in opt.param_groups:
                pg["lr"] = 1.5e-3 * sc
        else:
            opt.set_lr_scale(sc)
        scaler.step(opt)
        scaler.update()
        la.maybe_sync()
        torch.cuda.synchronize(dev0)
        train_time += time.perf_counter() - ts

        if step in CHECKPOINT_STEPS:
            val_m = eval_fixed_val(model, val_A, B_EXP1, cfg_exp1.seq_len, 32 if step == 500 else 16, dev0, is_pwtp=False, return_blocks=(step == 500))
            ckpts[str(step)] = {**val_m, "wall_s": round(train_time, 2)}

    final_val = eval_fixed_val(model, val_A, B_EXP1, cfg_exp1.seq_len, 32, dev0, is_pwtp=False, return_blocks=True)
    peak_mb = torch.cuda.max_memory_allocated(dev0) / (1024 ** 2)
    res = {
        "seed": seed,
        "arm": f"Backprop-{opt_kind.upper()}+WC+LA",
        "params": model.param_count(),
        "steps": step,
        "wall_s": round(train_time, 2),
        "ms_per_step": round(1000.0 * train_time / max(1, step), 2),
        "tok_per_sec": round((step * B_EXP1 * cfg_exp1.seq_len) / max(1e-6, train_time), 1),
        "peak_vram_mb": round(peak_mb, 1),
        "final_val": final_val,
        "checkpoints": ckpts,
    }
    print(f"  [seed={seed} | {opt_kind.upper():5s}] st={step} | {res['ms_per_step']} ms/st | VRAM={res['peak_vram_mb']:.0f}MB | st500={ckpts['500']['ppl']} | 120s={final_val['ppl']} ({final_val['acc']}%)")
    return res, model


def run_pwtp_e1_seed(seed: int, shared_init: dict):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev0)
    mw = PWTPModernLLM(
        cfg_exp1, seed=seed, device=dev0, use_fp16=True,
        lr=0.015, lr_embed=0.002, momentum=0.95, weight_decay=0.01,
        rank=32, lam_woodbury=1.0, lam_gn=0.30, lam_gn_lm=0.35, polar_mode="jordan_3ns",
        use_woodbury=True, sketch_every=24, inv_refresh=8, chol_refresh=32,
        lookahead_k=6, lookahead_alpha=0.5, ce_chunk_tokens=1024, shared_init=shared_init,
    )
    rw = torch.Generator().manual_seed(1000 + seed)
    for _ in range(2):
        xw, yw = sample_batch(train_A, B_EXP1, cfg_exp1.seq_len, rw, dev0)
        mw.train_batch(xw, yw, lr_scale=0.05)
    torch.cuda.synchronize(dev0)
    del mw
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev0)

    model = PWTPModernLLM(
        cfg_exp1, seed=seed, device=dev0, use_fp16=True,
        lr=0.015, lr_embed=0.002, momentum=0.95, weight_decay=0.01,
        rank=32, lam_woodbury=1.0, lam_gn=0.30, lam_gn_lm=0.35, polar_mode="jordan_3ns",
        use_woodbury=True, sketch_every=24, inv_refresh=8, chol_refresh=32,
        lookahead_k=6, lookahead_alpha=0.5, ce_chunk_tokens=1024, shared_init=shared_init,
    )
    rng = torch.Generator().manual_seed(1000 + seed)
    ckpts = {}
    train_time = 0.0
    step = 0
    max_cos_seen = 0.0
    while train_time < WALL_SEC:
        step += 1
        sc = warmup_cosine_scale(step, TOTAL_EST_STEPS, warmup_steps=40)
        x, y = sample_batch(train_A, B_EXP1, cfg_exp1.seq_len, rng, dev0)
        torch.cuda.synchronize(dev0)
        ts = time.perf_counter()
        model.train_batch(x, y, lr_scale=sc)
        torch.cuda.synchronize(dev0)
        train_time += time.perf_counter() - ts

        if step in CHECKPOINT_STEPS:
            val_m = eval_fixed_val(model, val_A, B_EXP1, cfg_exp1.seq_len, 32 if step == 500 else 16, dev0, is_pwtp=True, return_blocks=(step == 500))
            ci = model.mean_credit_cosine()
            max_cos_seen = max(max_cos_seen, ci["blocks_max"])
            ckpts[str(step)] = {
                **val_m, "wall_s": round(train_time, 2),
                "cos_mean": round(ci["blocks_mean"], 4), "cos_max": round(ci["blocks_max"], 4),
                "cos_lm": round(ci["lm_head"], 4),
            }

    final_val = eval_fixed_val(model, val_A, B_EXP1, cfg_exp1.seq_len, 32, dev0, is_pwtp=True, return_blocks=True)
    ci_end = model.mean_credit_cosine()
    max_cos_seen = max(max_cos_seen, ci_end["blocks_max"])
    peak_mb = torch.cuda.max_memory_allocated(dev0) / (1024 ** 2)
    res = {
        "seed": seed,
        "arm": "0-BP PWTP-LLM v0.6.2",
        "params": model.param_count(),
        "steps": step,
        "wall_s": round(train_time, 2),
        "ms_per_step": round(1000.0 * train_time / max(1, step), 2),
        "tok_per_sec": round((step * B_EXP1 * cfg_exp1.seq_len) / max(1e-6, train_time), 1),
        "peak_vram_mb": round(peak_mb, 1),
        "final_val": final_val,
        "credit_cosine": {k: round(v, 4) for k, v in ci_end.items()},
        "max_blocks_cos_observed": round(max_cos_seen, 4),
        "checkpoints": ckpts,
    }
    print(f"  [seed={seed} | PWTP ] st={step} | {res['ms_per_step']} ms/st | VRAM={res['peak_vram_mb']:.0f}MB | st500={ckpts['500']['ppl']} | 120s={final_val['ppl']} ({final_val['acc']}%) | cos_mean={ci_end['blocks_mean']:.4f} cos_max={max_cos_seen:.4f}")
    return res, model


def run_exp3_5arms_for_seed(seed: int, adam_sd_cpu: dict, pwtp_snap_cpu: dict):
    \"\"\"Confounder-free 5-arm zero-replay continual adaptation (TinyStories -> WikiText-2, 150 steps).\"\"\"
    out = {"seed": seed, "arms": {}}

    # Pre-adapt evaluations & Domain-A null-space projectors (computed once per base model)
    m_adam_base = TorchModernLLM(cfg_exp1, seed=seed).to(dev0)
    m_adam_base.load_state_dict({k: v.to(dev0) for k, v in adam_sd_cpu.items()})
    pre_adam_A = eval_fixed_val(m_adam_base, val_A, B_EXP1, cfg_exp1.seq_len, 24, dev0, is_pwtp=False)
    pre_adam_B = eval_fixed_val(m_adam_base, val_B, B_EXP1, cfg_exp1.seq_len, 24, dev0, is_pwtp=False)
    projs_adam = build_domain_a_projectors_torch(m_adam_base, rank_o=96, rank_d=192)
    del m_adam_base; torch.cuda.empty_cache()

    m_pwtp_base = PWTPModernLLM(
        cfg_exp1, seed=seed, device=dev0, use_fp16=True,
        lr=0.015, lr_embed=0.002, momentum=0.95, weight_decay=0.01,
        rank=32, lam_woodbury=1.0, lam_gn=0.30, lam_gn_lm=0.35, polar_mode="jordan_3ns",
        use_woodbury=True, sketch_every=24, inv_refresh=8, chol_refresh=32,
        lookahead_k=6, lookahead_alpha=0.5, ce_chunk_tokens=1024, shared_init=pwtp_snap_cpu,
    )
    pre_pwtp_A = eval_fixed_val(m_pwtp_base, val_A, B_EXP1, cfg_exp1.seq_len, 24, dev0, is_pwtp=True)
    pre_pwtp_B = eval_fixed_val(m_pwtp_base, val_B, B_EXP1, cfg_exp1.seq_len, 24, dev0, is_pwtp=True)
    projs_pwtp = build_domain_a_projectors_pwtp(m_pwtp_base, rank_o=96, rank_d=192)
    del m_pwtp_base; torch.cuda.empty_cache()

    # --- 3 Backprop AdamW Continual Arms ---
    bp_specs = [
        ("bp_adamw_std", False, False),
        ("bp_adamw_damped", True, False),
        ("bp_adamw_damped_qcons", True, True),
    ]
    for arm_name, use_damped, use_qcons in bp_specs:
        m = TorchModernLLM(cfg_exp1, seed=seed).to(dev0)
        m.load_state_dict({k: v.to(dev0) for k, v in adam_sd_cpu.items()})
        base_lr = 1.5e-3 if use_damped else 8e-4
        opt = torch.optim.AdamW(m.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda")
        rng_b = torch.Generator().manual_seed(2026 + seed)
        for st in range(1, ADAPT_STEPS + 1):
            xb, yb = sample_batch(train_B, B_EXP1, cfg_exp1.seq_len, rng_b, dev0)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lb = F.cross_entropy(m(xb).view(-1, VOCAB_SIZE), yb.view(-1))
            scaler.scale(lb).backward()
            scaler.unscale_(opt)
            if use_qcons:
                with torch.no_grad():
                    for li, (Uo, Ud) in enumerate(projs_adam):
                        go = m.blocks[li].o.weight.grad
                        go.sub_((go @ Uo) @ Uo.T)
                        gd = m.blocks[li].d.weight.grad
                        gd.sub_((gd @ Ud) @ Ud.T)
            if use_damped:
                with torch.no_grad():
                    m.tok_emb.weight.grad.mul_(0.35)
                sc_lr = 0.35 * warmup_cosine_scale(st, ADAPT_STEPS, warmup_steps=15)
                for pg in opt.param_groups:
                    pg["lr"] = base_lr * sc_lr
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        post_A = eval_fixed_val(m, val_A, B_EXP1, cfg_exp1.seq_len, 24, dev0, is_pwtp=False)
        post_B = eval_fixed_val(m, val_B, B_EXP1, cfg_exp1.seq_len, 24, dev0, is_pwtp=False)
        out["arms"][arm_name] = {
            "pre_A": pre_adam_A, "post_A": post_A, "pre_B": pre_adam_B, "post_B": post_B,
            "forgetting_delta_ppl_A": round(post_A["ppl"] - pre_adam_A["ppl"], 3),
            "retention_acc_A": post_A["acc"],
            "post_ppl_B": post_B["ppl"],
            "post_acc_B": post_B["acc"],
        }
        del m, opt, scaler; torch.cuda.empty_cache()

    # --- 2 0-BP PWTP Continual Arms ---
    for arm_name, use_qcons in [("pwtp_damped_no_qcons", False), ("pwtp_damped_qcons", True)]:
        m = PWTPModernLLM(
            cfg_exp1, seed=seed, device=dev0, use_fp16=True,
            lr=0.015, lr_embed=0.002, momentum=0.95, weight_decay=0.01,
            rank=32, lam_woodbury=1.0, lam_gn=0.30, lam_gn_lm=0.35, polar_mode="jordan_3ns",
            use_woodbury=True, sketch_every=24, inv_refresh=8, chol_refresh=32,
            lookahead_k=6, lookahead_alpha=0.5, ce_chunk_tokens=1024, shared_init=pwtp_snap_cpu,
        )
        rng_b = torch.Generator().manual_seed(2026 + seed)
        for st in range(1, ADAPT_STEPS + 1):
            xb, yb = sample_batch(train_B, B_EXP1, cfg_exp1.seq_len, rng_b, dev0)
            _, upd = m.compute_local_updates(xb, yb)
            if use_qcons:
                for li, (Uo, Ud) in enumerate(projs_pwtp):
                    g_o, x_o, dy_o = upd["blocks"][li]["o"]
                    upd["blocks"][li]["o"] = (g_o - (g_o @ Uo) @ Uo.T, x_o, dy_o)
                    g_d, x_d, dy_d = upd["blocks"][li]["d"]
                    upd["blocks"][li]["d"] = (g_d - (g_d @ Ud) @ Ud.T, x_d, dy_d)
            upd["g_tok"].mul_(0.35)
            m.apply_updates(upd, lr_scale=0.35 * warmup_cosine_scale(st, ADAPT_STEPS, warmup_steps=15))
        post_A = eval_fixed_val(m, val_A, B_EXP1, cfg_exp1.seq_len, 24, dev0, is_pwtp=True)
        post_B = eval_fixed_val(m, val_B, B_EXP1, cfg_exp1.seq_len, 24, dev0, is_pwtp=True)
        out["arms"][arm_name] = {
            "pre_A": pre_pwtp_A, "post_A": post_A, "pre_B": pre_pwtp_B, "post_B": post_B,
            "forgetting_delta_ppl_A": round(post_A["ppl"] - pre_pwtp_A["ppl"], 3),
            "retention_acc_A": post_A["acc"],
            "post_ppl_B": post_B["ppl"],
            "post_acc_B": post_B["acc"],
        }
        del m; torch.cuda.empty_cache()

    del projs_adam, projs_pwtp; torch.cuda.empty_cache()
    print(f"  [EXP 3 seed={seed}] Forg(+PPL_A) / DomB_PPL:")
    for k_arm, v_arm in out["arms"].items():
        print(f"    {k_arm:24s} | DomA: {v_arm['pre_A']['ppl']:5.2f} -> {v_arm['post_A']['ppl']:7.2f} ({v_arm['forgetting_delta_ppl_A']:+8.2f}, acc={v_arm['retention_acc_A']:5.2f}%) | DomB: {v_arm['post_ppl_B']:6.2f} ({v_arm['post_acc_B']:5.2f}%)")
    return out


print(f"=== EXP 1 (3-SEED 33.5M GPU PARITY, {WALL_SEC}s/arm) + EXP 3 (3-SEED 5-ARM CONTINUAL LLM) ===")
exp1_per_seed = {"pwtp": [], "muon": [], "adamw": []}
exp3_per_seed = []

for s in SEEDS_E1:
    print(f"\\n--- SEED {s} ---")
    sh_s = make_shared_modern_llm_init(cfg_exp1, seed=s)
    r_ad, m_ad = run_torch_e1_seed("adamw", s, sh_s)
    adam_sd_cpu = {k: v.detach().cpu().clone() for k, v in m_ad.state_dict().items()}
    del m_ad; torch.cuda.empty_cache()

    r_mu, m_mu = run_torch_e1_seed("muon", s, sh_s)
    del m_mu; torch.cuda.empty_cache()

    r_pw, m_pw = run_pwtp_e1_seed(s, sh_s)
    pwtp_snap_cpu = snapshot_pwtp_cpu(m_pw)
    del m_pw, sh_s; torch.cuda.empty_cache()

    exp1_per_seed["adamw"].append(r_ad)
    exp1_per_seed["muon"].append(r_mu)
    exp1_per_seed["pwtp"].append(r_pw)

    e3_s = run_exp3_5arms_for_seed(s, adam_sd_cpu, pwtp_snap_cpu)
    exp3_per_seed.append(e3_s)
    del adam_sd_cpu, pwtp_snap_cpu; torch.cuda.empty_cache()

# Compact GPU lam_gn separation sweep on seed 42 (200 steps each, < 1.5 min total)
print("\\n--- COMPACT GPU lam_gn NON-BP SEPARATION SWEEP (33.5M, 200 steps, seed=42) ---")
sh_sw = make_shared_modern_llm_init(cfg_exp1, seed=42)
lam_sweep = []
for lam_v in [0.15, 0.30, 0.50]:
    torch.cuda.empty_cache()
    ms = PWTPModernLLM(
        cfg_exp1, seed=42, device=dev0, use_fp16=True,
        lr=0.015, lr_embed=0.002, momentum=0.95, weight_decay=0.01,
        rank=32, lam_woodbury=1.0, lam_gn=lam_v, lam_gn_lm=0.35, polar_mode="jordan_3ns",
        use_woodbury=True, sketch_every=24, inv_refresh=8, chol_refresh=32,
        lookahead_k=6, lookahead_alpha=0.5, ce_chunk_tokens=1024, shared_init=sh_sw,
    )
    rng_sw = torch.Generator().manual_seed(1042)
    for st in range(1, 201):
        xs, ys = sample_batch(train_A, B_EXP1, cfg_exp1.seq_len, rng_sw, dev0)
        ms.train_batch(xs, ys, lr_scale=warmup_cosine_scale(st, TOTAL_EST_STEPS, warmup_steps=40))
    vm = eval_fixed_val(ms, val_A, B_EXP1, cfg_exp1.seq_len, 24, dev0, is_pwtp=True)
    ci = ms.mean_credit_cosine()
    row_sw = {"lam_gn": lam_v, **vm, "cos_mean": round(ci["blocks_mean"], 4), "cos_max": round(ci["blocks_max"], 4), "cos_lm": round(ci["lm_head"], 4)}
    lam_sweep.append(row_sw)
    print(f"  lam_gn={lam_v:.2f} | st=200 val_ppl={vm['ppl']:6.2f} | acc={vm['acc']:5.2f}% | cos_mean={ci['blocks_mean']:.4f} | cos_max={ci['blocks_max']:.4f}")
    del ms; torch.cuda.empty_cache()
del sh_sw

# Aggregate 3-seed Exp 1 statistics + Paired Bootstrap CI95/LCB95
def agg_arm(rows):
    def _ms(vals):
        a = np.asarray(vals, dtype=np.float64)
        return {"mean": round(float(a.mean()), 3), "std": round(float(a.std(ddof=1)), 3)}
    agg = {
        "arm": rows[0]["arm"],
        "params": rows[0]["params"],
        "steps": _ms([r["steps"] for r in rows]),
        "ms_per_step": _ms([r["ms_per_step"] for r in rows]),
        "tok_per_sec": _ms([r["tok_per_sec"] for r in rows]),
        "peak_vram_mb": _ms([r["peak_vram_mb"] for r in rows]),
        "final_ppl": _ms([r["final_val"]["ppl"] for r in rows]),
        "final_acc": _ms([r["final_val"]["acc"] for r in rows]),
        "st500_ppl": _ms([r["checkpoints"]["500"]["ppl"] for r in rows]),
        "st500_acc": _ms([r["checkpoints"]["500"]["acc"] for r in rows]),
        "per_seed_final_ppl": [r["final_val"]["ppl"] for r in rows],
        "per_seed_st500_ppl": [r["checkpoints"]["500"]["ppl"] for r in rows],
    }
    if "max_blocks_cos_observed" in rows[0]:
        agg["cos_mean_end"] = _ms([r["credit_cosine"]["blocks_mean"] for r in rows])
        agg["cos_max_all_seeds"] = round(max(r["max_blocks_cos_observed"] for r in rows), 4)
        agg["cos_lm_end"] = _ms([r["credit_cosine"]["lm_head"] for r in rows])
    return agg

exp1_agg = {k: agg_arm(v) for k, v in exp1_per_seed.items()}

# Paired bootstrap over 3 seeds x 32 fixed val blocks = 96 paired blocks + seed-level diffs
def collect_blocks(rows, where: str):
    out_l, out_a = [], []
    for r in rows:
        src = r["final_val"] if where == "final" else r["checkpoints"]["500"]
        out_l.extend(src["block_losses"])
        out_a.extend(src["block_accs"])
    return out_l, out_a

pw_fl, pw_fa = collect_blocks(exp1_per_seed["pwtp"], "final")
ad_fl, ad_fa = collect_blocks(exp1_per_seed["adamw"], "final")
mu_fl, mu_fa = collect_blocks(exp1_per_seed["muon"], "final")
pw_5l, pw_5a = collect_blocks(exp1_per_seed["pwtp"], "500")
ad_5l, ad_5a = collect_blocks(exp1_per_seed["adamw"], "500")
mu_5l, mu_5a = collect_blocks(exp1_per_seed["muon"], "500")

exp1_paired = {
    "pwtp_vs_adamw_120s": {
        "seed_diffs_ppl": [round(a["final_val"]["ppl"] - b["final_val"]["ppl"], 3) for a, b in zip(exp1_per_seed["pwtp"], exp1_per_seed["adamw"])],
        "pwtp_wins_seeds": sum(a["final_val"]["ppl"] < b["final_val"]["ppl"] for a, b in zip(exp1_per_seed["pwtp"], exp1_per_seed["adamw"])),
        "block_bootstrap_ppl": paired_ppl_bootstrap(pw_fl, ad_fl),
        "block_bootstrap_acc_pp": paired_bootstrap_stats([a - b for a, b in zip(pw_fa, ad_fa)]),
    },
    "pwtp_vs_adamw_st500": {
        "seed_diffs_ppl": [round(a["checkpoints"]["500"]["ppl"] - b["checkpoints"]["500"]["ppl"], 3) for a, b in zip(exp1_per_seed["pwtp"], exp1_per_seed["adamw"])],
        "pwtp_wins_seeds": sum(a["checkpoints"]["500"]["ppl"] < b["checkpoints"]["500"]["ppl"] for a, b in zip(exp1_per_seed["pwtp"], exp1_per_seed["adamw"])),
        "block_bootstrap_ppl": paired_ppl_bootstrap(pw_5l, ad_5l),
        "block_bootstrap_acc_pp": paired_bootstrap_stats([a - b for a, b in zip(pw_5a, ad_5a)]),
    },
    "pwtp_vs_muon_120s": {
        "seed_diffs_ppl": [round(a["final_val"]["ppl"] - b["final_val"]["ppl"], 3) for a, b in zip(exp1_per_seed["pwtp"], exp1_per_seed["muon"])],
        "pwtp_wins_seeds": sum(a["final_val"]["ppl"] < b["final_val"]["ppl"] for a, b in zip(exp1_per_seed["pwtp"], exp1_per_seed["muon"])),
        "block_bootstrap_ppl": paired_ppl_bootstrap(pw_fl, mu_fl),
        "block_bootstrap_acc_pp": paired_bootstrap_stats([a - b for a, b in zip(pw_fa, mu_fa)]),
    },
    "pwtp_vs_muon_st500": {
        "seed_diffs_ppl": [round(a["checkpoints"]["500"]["ppl"] - b["checkpoints"]["500"]["ppl"], 3) for a, b in zip(exp1_per_seed["pwtp"], exp1_per_seed["muon"])],
        "pwtp_wins_seeds": sum(a["checkpoints"]["500"]["ppl"] < b["checkpoints"]["500"]["ppl"] for a, b in zip(exp1_per_seed["pwtp"], exp1_per_seed["muon"])),
        "block_bootstrap_ppl": paired_ppl_bootstrap(pw_5l, mu_5l),
        "block_bootstrap_acc_pp": paired_bootstrap_stats([a - b for a, b in zip(pw_5a, mu_5a)]),
    },
}

# Aggregate 3-seed Exp 3 5-Arm Continual Adaptation
exp3_arm_names = ["bp_adamw_std", "bp_adamw_damped", "bp_adamw_damped_qcons", "pwtp_damped_no_qcons", "pwtp_damped_qcons"]
exp3_agg = {}
for an in exp3_arm_names:
    f_vals = [e["arms"][an]["forgetting_delta_ppl_A"] for e in exp3_per_seed]
    a_post = [e["arms"][an]["post_A"]["ppl"] for e in exp3_per_seed]
    a_acc = [e["arms"][an]["retention_acc_A"] for e in exp3_per_seed]
    b_ppl = [e["arms"][an]["post_ppl_B"] for e in exp3_per_seed]
    b_acc = [e["arms"][an]["post_acc_B"] for e in exp3_per_seed]
    exp3_agg[an] = {
        "forgetting_delta_ppl_A": {"mean": round(float(np.mean(f_vals)), 2), "std": round(float(np.std(f_vals, ddof=1)), 2), "per_seed": f_vals},
        "post_A_ppl": {"mean": round(float(np.mean(a_post)), 2), "std": round(float(np.std(a_post, ddof=1)), 2)},
        "retention_acc_A": {"mean": round(float(np.mean(a_acc)), 2), "std": round(float(np.std(a_acc, ddof=1)), 2)},
        "post_B_ppl": {"mean": round(float(np.mean(b_ppl)), 2), "std": round(float(np.std(b_ppl, ddof=1)), 2)},
        "post_B_acc": {"mean": round(float(np.mean(b_acc)), 2), "std": round(float(np.std(b_acc, ddof=1)), 2)},
    }

exp1_summary = {
    "config": vars(cfg_exp1),
    "seeds": SEEDS_E1,
    "wall_sec": WALL_SEC,
    "aggregate": exp1_agg,
    "paired_stats": exp1_paired,
    "lam_gn_gpu_sweep": lam_sweep,
    "per_seed": {
        k: [{kk: vv for kk, vv in r.items() if kk != "final_val"} | {"final_val": {fk: fv for fk, fv in r["final_val"].items() if not fk.startswith("block_")}} for r in v]
        for k, v in exp1_per_seed.items()
    },
}
exp3_summary = {"adapt_steps": ADAPT_STEPS, "seeds": SEEDS_E1, "aggregate": exp3_agg, "per_seed": exp3_per_seed}

# Incremental checkpoint save immediately after Exp 1 + Exp 3
Path("/kaggle/working/pwtp_v062_ckpt_exp1_exp3.json").write_text(
    json.dumps({"exp1": exp1_summary, "exp3": exp3_summary}, indent=2), encoding="utf-8"
)
print("\\n=== EXP 1 (3-SEED) & EXP 3 (3-SEED 5-ARM) CHECKPOINT SAVED ===")
for k in ["pwtp", "muon", "adamw"]:
    a = exp1_agg[k]
    print(f"  {a['arm']:26s} | st500={a['st500_ppl']['mean']:6.2f}+-{a['st500_ppl']['std']:.2f} | 120s={a['final_ppl']['mean']:6.2f}+-{a['final_ppl']['std']:.2f} ({a['final_acc']['mean']:.2f}%) | {a['ms_per_step']['mean']:5.1f}ms/st | VRAM={a['peak_vram_mb']['mean']:.0f}MB")
print("  Exp 1 Paired PWTP vs AdamW (120s):", exp1_paired["pwtp_vs_adamw_120s"]["block_bootstrap_ppl"])
print("  Exp 1 Paired PWTP vs AdamW (st500):", exp1_paired["pwtp_vs_adamw_st500"]["block_bootstrap_ppl"])
print("  Exp 1 Paired PWTP vs Muon  (120s):", exp1_paired["pwtp_vs_muon_120s"]["block_bootstrap_ppl"])
print("\\n--- EXP 3 (3-SEED 5-ARM SUMMARY) ---")
for an in exp3_arm_names:
    d = exp3_agg[an]
    print(f"  {an:24s} | Forg +PPL_A={d['forgetting_delta_ppl_A']['mean']:7.2f}+-{d['forgetting_delta_ppl_A']['std']:6.2f} (Acc_A={d['retention_acc_A']['mean']:5.2f}%) | DomB PPL={d['post_B_ppl']['mean']:6.2f}+-{d['post_B_ppl']['std']:5.2f} (Acc_B={d['post_B_acc']['mean']:5.2f}%)")"""
        ),
        _code(
            """# Cell 6: EXPERIMENT 2 — Fair Head-to-Head 64.28M 12-Layer Modern LLM Showdown on 2x NVIDIA T4!
# ALL 3 ARMS (0-BP PWTP v0.6.2, Backprop AdamW+WC+LA, Backprop Muon-5NS+WC+LA) share:
#   - Byte-identical 64,279,552-param initialization (seed=2026)
#   - Exact same 2x T4 lock-free Data Parallelism (B_GLOBAL=32 = 16/GPU = 8,192 BPE tok/step)
#   - Exact same 1,000-step batch stream (8.19M real BPE tokens) & WarmupCosine(wu=60)+Lookahead(6,0.5)

cfg_64m = ModernLLMConfig(
    vocab_size=VOCAB_SIZE,
    seq_len=256,
    d_model=512,
    n_heads=8,
    n_kv_heads=8,
    d_ff=1408,
    n_layers=12,
    tie_embeddings=True,
    group_size=128,
)
shared_64m = make_shared_modern_llm_init(cfg_64m, seed=2026)
use_2gpu = torch.cuda.device_count() >= 2
B_GLOBAL_64 = 32 if use_2gpu else 16
N_STEPS_64M = 1000
CKPT_64 = {100, 250, 500, 750, 1000}

PROMPTS_64 = [
    "Once upon a time, a little girl named Lily found a",
    "One sunny morning, the small dog ran to the park and",
    "Tim wanted to build a big castle with his blocks, so he",
    "The brave little bird looked up at the blue sky and",
]


@torch.no_grad()
def generate_torch(model: TorchModernLLM, prompt_ids: torch.Tensor, max_new_tokens: int = 80, temperature: float = 0.75, top_k: int = 40):
    idx = prompt_ids.to(dev0).unsqueeze(0)
    for _ in range(max_new_tokens):
        ctx = idx[:, -model.cfg.seq_len :]
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(ctx)[:, -1, :].float()
        logits = logits / temperature
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[:, [-1]]] = float("-inf")
        nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
        idx = torch.cat([idx, nxt], dim=1)
    return idx


def reset_all_gpu_peaks():
    for i in range(torch.cuda.device_count()):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(i)


def read_all_gpu_peaks():
    return {f"gpu{i}_mb": round(torch.cuda.max_memory_allocated(i) / (1024 ** 2), 1) for i in range(torch.cuda.device_count())}


def run_64m_pwtp():
    reset_all_gpu_peaks()
    m = PWTPModernLLM(
        cfg_64m, seed=2026, device="cuda:0", use_fp16=True,
        lr=0.015, lr_embed=0.002, momentum=0.95, weight_decay=0.01,
        rank=32, lam_woodbury=1.0, lam_gn=0.30, lam_gn_lm=0.35, polar_mode="jordan_3ns",
        use_woodbury=True, sketch_every=24, inv_refresh=8, chol_refresh=32,
        lookahead_k=6, lookahead_alpha=0.5, ce_chunk_tokens=1024, shared_init=shared_64m,
    )
    # 1x vs 2x T4 throughput benchmark on throwaway warmup steps
    rng_sc = torch.Generator().manual_seed(555)
    x1, y1 = sample_batch(train_A, 16, cfg_64m.seq_len, rng_sc, dev0)
    m.train_batch(x1, y1, lr_scale=0.001)
    torch.cuda.synchronize(dev0)
    t1 = time.perf_counter()
    for _ in range(8):
        x1, y1 = sample_batch(train_A, 16, cfg_64m.seq_len, rng_sc, dev0)
        m.train_batch(x1, y1, lr_scale=0.001)
    torch.cuda.synchronize(dev0)
    toks_1g = (8 * 16 * cfg_64m.seq_len) / (time.perf_counter() - t1)

    toks_2g = toks_1g
    if use_2gpu:
        dp_w = DataParallelPWTP2GPU(m, secondary_device="cuda:1")
        xw2, yw2 = sample_batch(train_A, B_GLOBAL_64, cfg_64m.seq_len, rng_sc, torch.device("cpu"))
        dp_w.train_batch(xw2, yw2, lr_scale=0.001)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        for _ in range(8):
            x2, y2 = sample_batch(train_A, B_GLOBAL_64, cfg_64m.seq_len, rng_sc, torch.device("cpu"))
            dp_w.train_batch(x2, y2, lr_scale=0.001)
        torch.cuda.synchronize()
        toks_2g = (8 * B_GLOBAL_64 * cfg_64m.seq_len) / (time.perf_counter() - t2)
        dp_w.close()
        del dp_w
    del m
    reset_all_gpu_peaks()

    # Clean start from byte-identical shared_64m!
    m = PWTPModernLLM(
        cfg_64m, seed=2026, device="cuda:0", use_fp16=True,
        lr=0.015, lr_embed=0.002, momentum=0.95, weight_decay=0.01,
        rank=32, lam_woodbury=1.0, lam_gn=0.30, lam_gn_lm=0.35, polar_mode="jordan_3ns",
        use_woodbury=True, sketch_every=24, inv_refresh=8, chol_refresh=32,
        lookahead_k=6, lookahead_alpha=0.5, ce_chunk_tokens=1024, shared_init=shared_64m,
    )
    dp = DataParallelPWTP2GPU(m, secondary_device="cuda:1") if use_2gpu else None
    rng_64 = torch.Generator().manual_seed(4242)
    hist = []
    max_cos_seen = 0.0
    train_s = 0.0
    for st in range(1, N_STEPS_64M + 1):
        sc = warmup_cosine_scale(st, N_STEPS_64M, warmup_steps=60)
        if dp is not None:
            xb, yb = sample_batch(train_A, B_GLOBAL_64, cfg_64m.seq_len, rng_64, torch.device("cpu"))
            torch.cuda.synchronize()
            ts = time.perf_counter()
            dp.train_batch(xb, yb, lr_scale=sc)
            torch.cuda.synchronize()
            train_s += time.perf_counter() - ts
        else:
            xb, yb = sample_batch(train_A, B_GLOBAL_64, cfg_64m.seq_len, rng_64, dev0)
            torch.cuda.synchronize(dev0)
            ts = time.perf_counter()
            m.train_batch(xb, yb, lr_scale=sc)
            torch.cuda.synchronize(dev0)
            train_s += time.perf_counter() - ts

        if st in CKPT_64:
            vm = eval_fixed_val(m, val_A, 16, cfg_64m.seq_len, 32 if st == N_STEPS_64M else 24, dev0, is_pwtp=True, return_blocks=(st == N_STEPS_64M))
            ci = m.mean_credit_cosine()
            max_cos_seen = max(max_cos_seen, ci["blocks_max"])
            row = {
                "step": st, "tokens": st * B_GLOBAL_64 * cfg_64m.seq_len, "elapsed_s": round(train_s, 1),
                "loss": vm["loss"], "ppl": vm["ppl"], "acc": vm["acc"],
                "cos_mean": round(ci["blocks_mean"], 4), "cos_max": round(ci["blocks_max"], 4),
                "cos_lm": round(ci["lm_head"], 4),
            }
            if st == N_STEPS_64M:
                final_blocks = (vm["block_losses"], vm["block_accs"])
            hist.append(row)
            print(f"  [64.3M 0-BP PWTP ] st={st:4d} | t={train_s:5.1f}s | val_ppl={vm['ppl']:6.2f} | acc={vm['acc']:5.2f}% | cos_mean={ci['blocks_mean']:.4f} cos_max={ci['blocks_max']:.4f} lm={ci['lm_head']:.4f}")

    if dp is not None:
        dp.close()
    peaks = read_all_gpu_peaks()
    samples = []
    torch.manual_seed(42)
    for pr in PROMPTS_64:
        pids = torch.tensor(enc.encode_ordinary(pr), dtype=torch.long)
        out_ids = m.generate(pids, max_new_tokens=80, temperature=0.75, top_k=40)[0].tolist()
        samples.append({"prompt": pr, "generated": enc.decode(out_ids)})
    res = {
        "arm": "0-BP PWTP-LLM v0.6.2 (2x T4)",
        "params": m.param_count(),
        "use_2gpu": use_2gpu,
        "global_batch": B_GLOBAL_64,
        "train_wall_s": round(train_s, 2),
        "ms_per_step": round(1000.0 * train_s / N_STEPS_64M, 2),
        "tok_per_sec_1gpu": round(toks_1g, 1),
        "tok_per_sec_2gpu": round(toks_2g, 1),
        "gpu_scaling_x": round(toks_2g / max(1e-6, toks_1g), 2),
        "peak_vram": peaks,
        "max_blocks_cos_observed": round(max_cos_seen, 4),
        "cos_cap_0975_passed": bool(max_cos_seen <= 0.975),
        "history": hist,
        "samples": samples,
    }
    del m, dp; reset_all_gpu_peaks()
    return res, final_blocks


def run_64m_torch(opt_kind: str):
    reset_all_gpu_peaks()
    # Warmup & 1x vs 2x T4 scaling measurement
    mw = TorchModernLLM(cfg_64m, seed=2026, shared_init=shared_64m).to(dev0)
    if opt_kind == "adamw":
        ow = torch.optim.AdamW(mw.parameters(), lr=1.5e-3, betas=(0.9, 0.95), weight_decay=0.01)
    else:
        mp = [p for n, p in mw.named_parameters() if p.ndim == 2 and "tok_emb" not in n and "lm_head" not in n]
        mids = {id(p) for p in mp}
        ap = [p for p in mw.parameters() if id(p) not in mids]
        ow = OfficialGPUMuon(mp, ap, lr_muon=0.015, lr_adam=0.002, momentum=0.95, weight_decay=0.01, ns_steps=5)
    sw = torch.amp.GradScaler("cuda")
    rng_sc = torch.Generator().manual_seed(555)
    x1, y1 = sample_batch(train_A, 16, cfg_64m.seq_len, rng_sc, dev0)
    ow.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        lw0 = F.cross_entropy(mw(x1).view(-1, VOCAB_SIZE), y1.view(-1))
    sw.scale(lw0).backward()
    sw.step(ow)
    sw.update()
    torch.cuda.synchronize(dev0)
    t1 = time.perf_counter()
    for _ in range(8):
        x1, y1 = sample_batch(train_A, 16, cfg_64m.seq_len, rng_sc, dev0)
        ow.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lw = F.cross_entropy(mw(x1).view(-1, VOCAB_SIZE), y1.view(-1))
        sw.scale(lw).backward()
        sw.unscale_(ow)
        torch.nn.utils.clip_grad_norm_(mw.parameters(), 1.0)
        sw.step(ow)
        sw.update()
    torch.cuda.synchronize(dev0)
    toks_1g = (8 * 16 * cfg_64m.seq_len) / (time.perf_counter() - t1)

    toks_2g = toks_1g
    if use_2gpu:
        dp_w = DataParallelTorch2GPU(mw, secondary_device="cuda:1", use_amp=True)
        xw2, yw2 = sample_batch(train_A, B_GLOBAL_64, cfg_64m.seq_len, rng_sc, torch.device("cpu"))
        dp_w.train_batch(xw2, yw2, ow, scaler=sw, lookahead=None, max_grad_norm=1.0)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        for _ in range(8):
            x2, y2 = sample_batch(train_A, B_GLOBAL_64, cfg_64m.seq_len, rng_sc, torch.device("cpu"))
            dp_w.train_batch(x2, y2, ow, scaler=sw, lookahead=None, max_grad_norm=1.0)
        torch.cuda.synchronize()
        toks_2g = (8 * B_GLOBAL_64 * cfg_64m.seq_len) / (time.perf_counter() - t2)
        dp_w.close()
        del dp_w
    del mw, ow, sw
    reset_all_gpu_peaks()

    # Clean start from byte-identical shared_64m!
    m = TorchModernLLM(cfg_64m, seed=2026, shared_init=shared_64m).to(dev0)
    if opt_kind == "adamw":
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, betas=(0.9, 0.95), weight_decay=0.01)
    else:
        mp = [p for n, p in m.named_parameters() if p.ndim == 2 and "tok_emb" not in n and "lm_head" not in n]
        mids = {id(p) for p in mp}
        ap = [p for p in m.parameters() if id(p) not in mids]
        opt = OfficialGPUMuon(mp, ap, lr_muon=0.015, lr_adam=0.002, momentum=0.95, weight_decay=0.01, ns_steps=5)
    la = TorchLookahead(m, k=6, alpha=0.5)
    scaler = torch.amp.GradScaler("cuda")
    dp = DataParallelTorch2GPU(m, secondary_device="cuda:1", use_amp=True) if use_2gpu else None

    rng_64 = torch.Generator().manual_seed(4242)
    hist = []
    train_s = 0.0
    for st in range(1, N_STEPS_64M + 1):
        sc = warmup_cosine_scale(st, N_STEPS_64M, warmup_steps=60)
        if opt_kind == "adamw":
            for pg in opt.param_groups:
                pg["lr"] = 1.5e-3 * sc
        else:
            opt.set_lr_scale(sc)
        if dp is not None:
            xb, yb = sample_batch(train_A, B_GLOBAL_64, cfg_64m.seq_len, rng_64, torch.device("cpu"))
            torch.cuda.synchronize()
            ts = time.perf_counter()
            dp.train_batch(xb, yb, opt, scaler=scaler, lookahead=la, max_grad_norm=1.0)
            torch.cuda.synchronize()
            train_s += time.perf_counter() - ts
        else:
            xb, yb = sample_batch(train_A, B_GLOBAL_64, cfg_64m.seq_len, rng_64, dev0)
            torch.cuda.synchronize(dev0)
            ts = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(m(xb).view(-1, VOCAB_SIZE), yb.view(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            la.maybe_sync()
            torch.cuda.synchronize(dev0)
            train_s += time.perf_counter() - ts

        if st in CKPT_64:
            vm = eval_fixed_val(m, val_A, 16, cfg_64m.seq_len, 32 if st == N_STEPS_64M else 24, dev0, is_pwtp=False, return_blocks=(st == N_STEPS_64M))
            row = {"step": st, "tokens": st * B_GLOBAL_64 * cfg_64m.seq_len, "elapsed_s": round(train_s, 1),
                   "loss": vm["loss"], "ppl": vm["ppl"], "acc": vm["acc"]}
            if st == N_STEPS_64M:
                final_blocks = (vm["block_losses"], vm["block_accs"])
            hist.append(row)
            print(f"  [64.3M BP-{opt_kind.upper():5s}] st={st:4d} | t={train_s:5.1f}s | val_ppl={vm['ppl']:6.2f} | acc={vm['acc']:5.2f}%")

    if dp is not None:
        dp.close()
    peaks = read_all_gpu_peaks()
    samples = []
    torch.manual_seed(42)
    for pr in PROMPTS_64:
        pids = torch.tensor(enc.encode_ordinary(pr), dtype=torch.long)
        out_ids = generate_torch(m, pids, max_new_tokens=80, temperature=0.75, top_k=40)[0].tolist()
        samples.append({"prompt": pr, "generated": enc.decode(out_ids)})
    res = {
        "arm": f"Backprop-{opt_kind.upper()}+WC+LA (2x T4)",
        "params": m.param_count(),
        "use_2gpu": use_2gpu,
        "global_batch": B_GLOBAL_64,
        "train_wall_s": round(train_s, 2),
        "ms_per_step": round(1000.0 * train_s / N_STEPS_64M, 2),
        "tok_per_sec_1gpu": round(toks_1g, 1),
        "tok_per_sec_2gpu": round(toks_2g, 1),
        "gpu_scaling_x": round(toks_2g / max(1e-6, toks_1g), 2),
        "peak_vram": peaks,
        "history": hist,
        "samples": samples,
    }
    del m, opt, la, scaler, dp; reset_all_gpu_peaks()
    return res, final_blocks


print(f"=== EXPERIMENT 2: 64.28M 12-LAYER HEAD-TO-HEAD ON 2x T4 ({N_STEPS_64M} steps = {N_STEPS_64M*B_GLOBAL_64*256/1e6:.2f}M tokens) ===")
res64_pwtp, blk64_pwtp = run_64m_pwtp()
res64_adamw, blk64_adamw = run_64m_torch("adamw")
res64_muon, blk64_muon = run_64m_torch("muon")

exp2_paired = {
    "pwtp_vs_adamw_st1000": {
        "block_bootstrap_ppl": paired_ppl_bootstrap(blk64_pwtp[0], blk64_adamw[0]),
        "block_bootstrap_acc_pp": paired_bootstrap_stats([a - b for a, b in zip(blk64_pwtp[1], blk64_adamw[1])]),
    },
    "pwtp_vs_muon_st1000": {
        "block_bootstrap_ppl": paired_ppl_bootstrap(blk64_pwtp[0], blk64_muon[0]),
        "block_bootstrap_acc_pp": paired_bootstrap_stats([a - b for a, b in zip(blk64_pwtp[1], blk64_muon[1])]),
    },
}

exp2_summary = {
    "config": vars(cfg_64m),
    "steps": N_STEPS_64M,
    "tokens_total": N_STEPS_64M * B_GLOBAL_64 * cfg_64m.seq_len,
    "arms": [res64_pwtp, res64_muon, res64_adamw],
    "paired_stats": exp2_paired,
}

print("\\n--- EXP 2 (64.28M 2x T4) SUMMARY ---")
for a in exp2_summary["arms"]:
    fin = a["history"][-1]
    extra = f" | cos_max={a['max_blocks_cos_observed']:.4f} (cap<=0.975: {a['cos_cap_0975_passed']})" if "max_blocks_cos_observed" in a else ""
    print(f"  {a['arm']:34s} | st1000 PPL={fin['ppl']:6.2f} ({fin['acc']:5.2f}%) | wall={a['train_wall_s']:5.1f}s ({a['ms_per_step']:5.1f}ms/st) | 2xT4={a['tok_per_sec_2gpu']:,.0f} tok/s ({a['gpu_scaling_x']}x) | VRAM0={a['peak_vram']['gpu0_mb']:.0f}MB{extra}")
print("\\n--- SAMPLE 0-BP 64.3M GENERATION ---")
for s0 in res64_pwtp["samples"][:2]:
    print(f"[PROMPT] {s0['prompt']}\\n[0-BP ] {s0['generated']}\\n" + "-" * 72)"""
        ),
        _code(
            """# Cell 7: Save Complete Peer-Review Audit JSON & Crisp 4-Panel Publication Figure
import matplotlib.pyplot as plt

out_json = Path("/kaggle/working/pwtp_v062_kaggle_2xt4_rigor.json")
full_report = {
    "version": "PWTP-LLM v0.6.2 (Peer-Review Rigor Suite)",
    "hardware": gpu_info,
    "preflight": {
        "fwd_diff_vs_pytorch": _fwd_diff,
        "zero_autograd_verified": True,
        "batched_3ns_diff": _bpol_diff,
        "init_64m_blocks_cos_max": round(_cos64_init["blocks_max"], 4),
    },
    "exp1_33m_3seed_gpu_parity": exp1_summary,
    "exp2_64m_2xt4_head_to_head": exp2_summary,
    "exp3_33m_3seed_5arm_continual": exp3_summary,
}
out_json.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
print(f"Saved full rigor audit JSON -> {out_json} ({out_json.stat().st_size:,} bytes)")

fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), dpi=180)
fig.patch.set_facecolor("white")

C_TEAL, C_NAVY, C_AMBER, C_BLUE, C_MINT = "#0D5C5C", "#1B4F72", "#B9770E", "#2B6CB0", "#2A9D8F"

# Panel A: Exp 1 (33.5M, 3-Seed mean+-std at st=500 & 120s wall-clock)
ax = axes[0, 0]
names_a = ["0-BP PWTP\\nv0.6.2", "Backprop\\nMuon-5NS", "Backprop\\nAdamW"]
keys_a = ["pwtp", "muon", "adamw"]
x = np.arange(3)
w = 0.34
st500_m = [exp1_agg[k]["st500_ppl"]["mean"] for k in keys_a]
st500_s = [exp1_agg[k]["st500_ppl"]["std"] for k in keys_a]
w120_m = [exp1_agg[k]["final_ppl"]["mean"] for k in keys_a]
w120_s = [exp1_agg[k]["final_ppl"]["std"] for k in keys_a]
b1 = ax.bar(x - w/2, st500_m, w, yerr=st500_s, capsize=4, color=[C_TEAL, C_NAVY, C_AMBER], alpha=0.65, label="Equal Steps (st=500)")
b2 = ax.bar(x + w/2, w120_m, w, yerr=w120_s, capsize=4, color=[C_TEAL, C_NAVY, C_AMBER], edgecolor="black", lw=0.8, label="Equal Wall-Clock (120s)")
for rect, m_v in zip(b1, st500_m):
    ax.text(rect.get_x() + rect.get_width()/2, m_v + 0.35, f"{m_v:.2f}", ha="center", va="bottom", fontsize=8)
for rect, m_v in zip(b2, w120_m):
    ax.text(rect.get_x() + rect.get_width()/2, m_v + 0.35, f"{m_v:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(names_a)
ax.set_ylabel("Validation Perplexity (lower better)")
ax.set_title("A. Exp 1: 33.5M Modern LLM GPU Parity (3 Seeds, cuda:0)", fontweight="bold")
ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8)

# Panel B: Exp 2 (64.28M 12-Layer Head-to-Head on 2x T4)
ax = axes[0, 1]
for arm, col, mk in zip(exp2_summary["arms"], [C_TEAL, C_NAVY, C_AMBER], ["s", "o", "^"]):
    xs = [r["tokens"] / 1e6 for r in arm["history"]]
    ys = [r["ppl"] for r in arm["history"]]
    fin = arm["history"][-1]
    lbl = f"{arm['arm'].replace(' (2x T4)', '')} ({fin['ppl']:.2f} PPL, {arm['peak_vram']['gpu0_mb']/1024:.1f}GB)"
    ax.plot(xs, ys, marker=mk, lw=2.3, color=col, label=lbl)
ax.set_xlabel("Tokens Seen (Millions, GPT-2 BPE, 2x T4)")
ax.set_ylabel("Validation Perplexity (lower better)")
ax.set_title(f"B. Exp 2: 64.3M 12L Head-to-Head on 2x T4 (cos_max={res64_pwtp['max_blocks_cos_observed']:.3f}<=0.975)", fontweight="bold")
ax.grid(alpha=0.25); ax.legend(fontsize=8)

# Panel C: Exp 3 (3-Seed Confounder-Free 5-Arm Continual LLM Adaptation)
ax = axes[1, 0]
lbl_e3 = ["BP-AdamW\\n(std)", "BP-AdamW\\n(damped)", "BP-AdamW\\n+Q_cons", "0-BP PWTP\\n(no Q_cons)", "0-BP PWTP\\n+Q_cons"]
forg_m = [exp3_agg[k]["forgetting_delta_ppl_A"]["mean"] for k in exp3_arm_names]
forg_s = [exp3_agg[k]["forgetting_delta_ppl_A"]["std"] for k in exp3_arm_names]
cols_e3 = [C_AMBER, "#D68910", C_BLUE, C_MINT, C_TEAL]
x3 = np.arange(5)
bars3 = ax.bar(x3, forg_m, yerr=forg_s, capsize=4, color=cols_e3, edgecolor="black", lw=0.7)
ax.set_yscale("log")
for rect, m_v, an in zip(bars3, forg_m, exp3_arm_names):
    b_p = exp3_agg[an]["post_B_ppl"]["mean"]
    ax.text(rect.get_x() + rect.get_width()/2, max(m_v, 1.0) * 1.18, f"+{m_v:.1f}\\n(B:{b_p:.0f})", ha="center", va="bottom", fontsize=7.5)
ax.set_xticks(x3); ax.set_xticklabels(lbl_e3, fontsize=8)
ax.set_ylabel("Domain A Forgetting +Delta PPL (log, lower better)")
ax.set_title("C. Exp 3: 5-Arm Confounder-Free Continual LLM (3 Seeds, 0 Replay)", fontweight="bold")
ax.grid(axis="y", alpha=0.25)

# Panel D: GPU Peak VRAM & 2x T4 Throughput Scaling + lam_gn Sweep
ax = axes[1, 1]
arms64_lbl = ["0-BP PWTP\\nv0.6.2", "Backprop\\nMuon-5NS", "Backprop\\nAdamW"]
t1_vals = [a["tok_per_sec_1gpu"] / 1000.0 for a in exp2_summary["arms"]]
t2_vals = [a["tok_per_sec_2gpu"] / 1000.0 for a in exp2_summary["arms"]]
x4 = np.arange(3)
ax.bar(x4 - 0.18, t1_vals, 0.34, color=[C_TEAL, C_NAVY, C_AMBER], alpha=0.55, label="1x T4 (k tok/s)")
b2t = ax.bar(x4 + 0.18, t2_vals, 0.34, color=[C_TEAL, C_NAVY, C_AMBER], edgecolor="black", lw=0.8, label="2x T4 (k tok/s)")
for rect, a in zip(b2t, exp2_summary["arms"]):
    ax.text(rect.get_x() + rect.get_width()/2, rect.get_height() + 0.4, f"{a['tok_per_sec_2gpu']/1000:.1f}k\\n({a['gpu_scaling_x']}x)", ha="center", va="bottom", fontsize=8, fontweight="bold")
ax.set_xticks(x4); ax.set_xticklabels(arms64_lbl)
ax.set_ylabel("Throughput (Thousands of BPE tok/s)")
ax.set_title("D. 64.3M Scaling: 1x vs 2x NVIDIA T4 Throughput", fontweight="bold")
ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8)

plt.tight_layout()
fig_path = Path("/kaggle/working/pwtp_v062_rigor_results.png")
plt.savefig(fig_path, dpi=200, bbox_inches="tight")
plt.show()
print(f"Saved figure -> {fig_path}")"""
        ),
    ]

    for i, c in enumerate(cells):
        c["id"] = f"cell_{i:02d}"

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Generated {OUT_NB} ({OUT_NB.stat().st_size:,} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    build_notebook()
