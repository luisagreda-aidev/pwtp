"""Generate standalone Kaggle 2x T4 notebook `notebooks/pwtp_v06_kaggle_2xt4.ipynb`.

Embeds `src/wtp/pwtp_llm_gpu.py` (with `polar_express_optimal`) cleanly so the
notebook runs out-of-the-box on Kaggle 2x NVIDIA T4 GPUs with zero external repo files.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_LLM = ROOT / "src" / "wtp" / "pwtp_llm_gpu.py"
SRC_CREDIT = ROOT / "src" / "wtp" / "exp_tf_credit.py"
OUT_NB = ROOT / "notebooks" / "pwtp_v06_kaggle_2xt4.ipynb"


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
    # Replace relative import with embedded polar_express_optimal
    target = "from .exp_tf_credit import polar_express_optimal"
    assert target in txt
    polar_code = extract_polar_express_block()
    return txt.replace(target, "# --- Embedded Polar Express (from exp_tf_credit.py) ---\n" + polar_code)


def build_notebook() -> None:
    pwtp_code = extract_pwtp_llm_standalone()

    cells = [
        _md(
            """# PWTP-LLM v0.6 · GPU-Scale Backpropagation-Free Modern LLM on 2× NVIDIA T4

**Author:** Luis Eduardo Agreda Gonzalez (Independent Researcher, Caracas, Venezuela · ORCID: `0009-0005-0761-9337`)
**Preprint Lineage:** Polar-Woodbury Target Propagation (`DOI: 10.5281/zenodo.25641481`)

### Scientific Goals (Zero Hype, 100% Fair GPU Parity)
1. **Preflight Audit:** Verify 2× NVIDIA T4 GPUs, `< 1e-5` FP32 forward equivalence with PyTorch `TorchModernLLM` (`Pre-RMSNorm + RoPE + SwiGLU + weight-tied BPE`), and **strict `0` autograd even inside `torch.enable_grad()`**.
2. **Experiment 1 — Strict GPU Parity Showdown (`33.5M` Modern LLM, `L=8, d=384, H=6, d_ff=1024`, `T=256`, `cuda:0` uncontended):**
   - Head-to-head against AMP FP16 PyTorch **`AdamW + WarmupCosine + Lookahead`** and official **`Muon-5NS + WarmupCosine + Lookahead`** on real GPT-2 BPE `TinyStories`, reporting BOTH **equal-step** AND **equal GPU wall-clock time** (`120 s`), peak VRAM, tokens/sec, and `cos(W, G)` non-BP separation.
3. **Experiment 2 — 2× NVIDIA T4 Scaling (`64.3M`-Parameter 12-Layer Modern Nano-LLM, `L=12, d=512, H=8, d_ff=1408 SwiGLU, RoPE, V=50,257`, 0 Backpropagation):**
   - Lock-free 2-GPU data parallelism (`DataParallelPWTP2GPU`, zero DDP/autograd), measuring 1× vs 2× T4 throughput scaling, multi-million-token convergence, and **live autoregressive English generation samples**.
4. **Experiment 3 — Zero-Replay Continual Domain Adaptation (`TinyStories -> WikiText-2`):**
   - Test Domain A retention vs. Domain B adaptation without replay (`Backprop AdamW` vs. `0-BP PWTP + Null-Space Projection Q_cons`).

> **Kaggle Settings Required:** `Accelerator = GPU T4 x2`, `Internet = ON`. All JSON results & plots are written to `/kaggle/working/`."""
        ),
        _code(
            """# Cell 1: Hardware Audit & Lightweight Dependencies
import json, math, os, sys, time
from pathlib import Path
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
torch.backends.cuda.preferred_linalg_library("cusolver")
torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")

# Ensure tiktoken / datasets available (fast install if missing)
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
            "# Cell 2: Self-Contained PWTP-LLM v0.6 Engine (0 Backpropagation, RoPE + SwiGLU + Group-GN O(d) + 2x T4)\n"
            + pwtp_code
        ),
        _code(
            """# Cell 3: Official GPU Muon-5NS Optimizer, Lookahead Wrapper & Preflight 0-Autograd / Parity Audit

class OfficialGPUMuon(torch.optim.Optimizer):
    \"\"\"Official Muon-5NS (Jordan et al., 2024) for 2D hidden weights + decoupled AdamW for 1D/embeddings.

    Single unified `torch.optim.Optimizer` so `torch.amp.GradScaler.unscale_(opt)` / `step(opt)`
    unscales BOTH Muon and AdamW parameter groups natively with zero private-attribute hacks.
    \"\"\"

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
    \"\"\"Exact Lookahead wrapper (k=6, alpha=0.5) so PyTorch baselines share identical schedule parity.\"\"\"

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


# --- Preflight Mathematical & 0-Autograd Audit on GPU ---
dev0 = torch.device("cuda:0")
_audit_cfg = ModernLLMConfig(vocab_size=256, seq_len=32, d_model=128, n_heads=4, n_kv_heads=2, d_ff=256, n_layers=2, group_size=64)
_sh = make_shared_modern_llm_init(_audit_cfg, seed=42)
_pt = TorchModernLLM(_audit_cfg, seed=42, shared_init=_sh).to(dev0)
_pw = PWTPModernLLM(_audit_cfg, seed=42, device=dev0, use_fp16=False, shared_init=_sh)
_idx = torch.randint(0, 256, (4, 32), device=dev0)
_tgt = torch.randint(0, 256, (4, 32), device=dev0)

with torch.no_grad():
    _fwd_diff = float((_pt(_idx) - _pw.forward(_idx)).abs().max().item())

# Audit 0-autograd even inside torch.enable_grad()
with torch.enable_grad():
    _l_pw = _pw.train_batch(_idx, _tgt, lr_scale=1.0)
_any_grad = any(t.requires_grad or t.grad is not None for t in [_pw.tok_emb, _pw.norm_f, _pw.blocks[0]["q"].W, _pw.blocks[0]["d"].W])
_cos0 = _pw.mean_credit_cosine()
print(f"[PREFLIGHT PASS] Forward diff vs PyTorch = {_fwd_diff:.2e} (< 1e-5) | 0-autograd clean = {not _any_grad} | Group-GN cos = {_cos0}")
assert _fwd_diff < 1e-5 and not _any_grad
del _pt, _pw, _sh
torch.cuda.empty_cache()"""
        ),
        _code(
            """# Cell 4: Real BPE Tokenization & Dataset Loader (Domain A: TinyStories, Domain B: WikiText-2)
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
def eval_fixed_val(model, val_stream: torch.Tensor, batch_size: int, seq_len: int, n_batches: int, device: torch.device, is_pwtp: bool):
    rng = torch.Generator().manual_seed(9999)
    tot_loss = 0.0
    tot_acc = 0.0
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
        tot_loss += l
        tot_acc += a
    mean_l = tot_loss / n_batches
    return {"loss": round(mean_l, 4), "ppl": round(math.exp(min(20.0, mean_l)), 3), "acc": round(100.0 * tot_acc / n_batches, 2)}"""
        ),
        _code(
            """# Cell 5: EXPERIMENT 1 — Strict GPU Parity Showdown (33.5M Modern LLM, cuda:0 Uncontended)
# Byte-identical shared init | Identical WarmupCosine + Lookahead(k=6, alpha=0.5) | FP16 Tensor Cores
# Measures BOTH equal-step checkpoints AND equal wall-clock time (120.0 s GPU)!

cfg_exp1 = ModernLLMConfig(
    vocab_size=VOCAB_SIZE,
    seq_len=256,
    d_model=384,
    n_heads=6,
    n_kv_heads=6,
    d_ff=1024,
    n_layers=8,
    tie_embeddings=True,
    group_size=128,  # O(d * 128^2) linear-width Group-GN, cos(W,G) ~ 0.92-0.94
)
shared_exp1 = make_shared_modern_llm_init(cfg_exp1, seed=42)
B_EXP1 = 16  # 4,096 tokens/step
WALL_SEC = 120.0
TOTAL_EST_STEPS = 800
CHECKPOINT_STEPS = {100, 200, 350, 500}

def run_torch_gpu_arm(opt_kind: str):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev0)
    model = TorchModernLLM(cfg_exp1, seed=42, shared_init=shared_exp1).to(dev0)
    n_params = model.param_count()
    if opt_kind == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, betas=(0.9, 0.95), weight_decay=0.01)
    elif opt_kind == "muon":
        muon_p = [p for n, p in model.named_parameters() if p.ndim == 2 and "tok_emb" not in n and "lm_head" not in n]
        muon_ids = {id(p) for p in muon_p}
        adam_p = [p for p in model.parameters() if id(p) not in muon_ids]
        opt = OfficialGPUMuon(muon_p, adam_p, lr_muon=0.015, lr_adam=0.002, momentum=0.95, weight_decay=0.01, ns_steps=5)
    else:
        raise ValueError(opt_kind)

    la = TorchLookahead(model, k=6, alpha=0.5)
    scaler = torch.amp.GradScaler("cuda")
    rng = torch.Generator().manual_seed(1234)

    # Warmup 2 steps excluded from wall-clock timer (CUDA allocator / cuBLAS warmup)
    for _ in range(2):
        xw, yw = sample_batch(train_A, B_EXP1, cfg_exp1.seq_len, rng, dev0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lw = F.cross_entropy(model(xw).view(-1, VOCAB_SIZE), yw.view(-1))
        scaler.scale(lw).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize(dev0)
    del model, opt, la, scaler
    torch.cuda.empty_cache()

    # Reset model cleanly after warmup so step 1 starts from byte-identical init
    model = TorchModernLLM(cfg_exp1, seed=42, shared_init=shared_exp1).to(dev0)
    if opt_kind == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, betas=(0.9, 0.95), weight_decay=0.01)
    else:
        muon_p = [p for n, p in model.named_parameters() if p.ndim == 2 and "tok_emb" not in n and "lm_head" not in n]
        muon_ids = {id(p) for p in muon_p}
        adam_p = [p for p in model.parameters() if id(p) not in muon_ids]
        opt = OfficialGPUMuon(muon_p, adam_p, lr_muon=0.015, lr_adam=0.002, momentum=0.95, weight_decay=0.01, ns_steps=5)
    la = TorchLookahead(model, k=6, alpha=0.5)
    scaler = torch.amp.GradScaler("cuda")
    rng = torch.Generator().manual_seed(1234)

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
            val_m = eval_fixed_val(model, val_A, B_EXP1, cfg_exp1.seq_len, 24, dev0, is_pwtp=False)
            ckpts[str(step)] = {**val_m, "wall_s": round(train_time, 2)}
            print(f"  [{opt_kind.upper():5s}] st={step:4d} | wall={train_time:5.1f}s | val_ppl={val_m['ppl']:6.2f} | acc={val_m['acc']:5.2f}%")

    final_val = eval_fixed_val(model, val_A, B_EXP1, cfg_exp1.seq_len, 32, dev0, is_pwtp=False)
    peak_mb = torch.cuda.max_memory_allocated(dev0) / (1024 ** 2)
    res = {
        "arm": f"Backprop-{opt_kind.upper()}+WC+LA",
        "params": n_params,
        "steps": step,
        "wall_s": round(train_time, 2),
        "ms_per_step": round(1000.0 * train_time / max(1, step), 2),
        "tok_per_sec": round((step * B_EXP1 * cfg_exp1.seq_len) / max(1e-6, train_time), 1),
        "peak_vram_mb": round(peak_mb, 1),
        "final_val": final_val,
        "checkpoints": ckpts,
    }
    print(f"==> DONE {res['arm']}: st={step} | {res['ms_per_step']} ms/st | {res['tok_per_sec']} tok/s | VRAM={res['peak_vram_mb']} MB | FINAL val_ppl={final_val['ppl']} ({final_val['acc']}%)")
    return res, model


def run_pwtp_gpu_arm():
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev0)
    model = PWTPModernLLM(
        cfg_exp1, seed=42, device=dev0, use_fp16=True,
        lr=0.015, lr_embed=0.002, momentum=0.95, weight_decay=0.01,
        rank=32, lam_woodbury=1.0, lam_gn=0.50, lam_gn_lm=0.50, polar_mode="jordan_3ns",
        use_woodbury=True, sketch_every=24, inv_refresh=8, chol_refresh=32,
        lookahead_k=6, lookahead_alpha=0.5, ce_chunk_tokens=1024, shared_init=shared_exp1,
    )
    rng = torch.Generator().manual_seed(1234)
    # Warmup cuBLAS (2 steps), then recreate clean byte-identical model
    for _ in range(2):
        xw, yw = sample_batch(train_A, B_EXP1, cfg_exp1.seq_len, rng, dev0)
        model.train_batch(xw, yw, lr_scale=0.05)
    torch.cuda.synchronize(dev0)
    del model
    torch.cuda.empty_cache()

    model = PWTPModernLLM(
        cfg_exp1, seed=42, device=dev0, use_fp16=True,
        lr=0.015, lr_embed=0.002, momentum=0.95, weight_decay=0.01,
        rank=32, lam_woodbury=1.0, lam_gn=0.50, lam_gn_lm=0.50, polar_mode="jordan_3ns",
        use_woodbury=True, sketch_every=24, inv_refresh=8, chol_refresh=32,
        lookahead_k=6, lookahead_alpha=0.5, ce_chunk_tokens=1024, shared_init=shared_exp1,
    )
    rng = torch.Generator().manual_seed(1234)
    ckpts = {}
    train_time = 0.0
    step = 0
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
            val_m = eval_fixed_val(model, val_A, B_EXP1, cfg_exp1.seq_len, 24, dev0, is_pwtp=True)
            ci = model.mean_credit_cosine()
            ckpts[str(step)] = {**val_m, "wall_s": round(train_time, 2), "cos_mean": round(ci["blocks_mean"], 4), "cos_lm": round(ci["lm_head"], 4)}
            print(f"  [PWTP ] st={step:4d} | wall={train_time:5.1f}s | val_ppl={val_m['ppl']:6.2f} | acc={val_m['acc']:5.2f}% | cos={ci['blocks_mean']:.4f} | lm={ci['lm_head']:.4f}")

    final_val = eval_fixed_val(model, val_A, B_EXP1, cfg_exp1.seq_len, 32, dev0, is_pwtp=True)
    ci_end = model.mean_credit_cosine()
    peak_mb = torch.cuda.max_memory_allocated(dev0) / (1024 ** 2)
    res = {
        "arm": "0-BP PWTP-LLM v0.6.1 (Group-GN+HS+NormWB+FP16-3NS+LA)",
        "params": model.param_count(),
        "steps": step,
        "wall_s": round(train_time, 2),
        "ms_per_step": round(1000.0 * train_time / max(1, step), 2),
        "tok_per_sec": round((step * B_EXP1 * cfg_exp1.seq_len) / max(1e-6, train_time), 1),
        "peak_vram_mb": round(peak_mb, 1),
        "final_val": final_val,
        "credit_cosine": {k: round(v, 4) for k, v in ci_end.items()},
        "checkpoints": ckpts,
    }
    print(f"==> DONE {res['arm']}: st={step} | {res['ms_per_step']} ms/st | {res['tok_per_sec']} tok/s | VRAM={res['peak_vram_mb']} MB | FINAL val_ppl={final_val['ppl']} ({final_val['acc']}%) | cos={ci_end['blocks_mean']:.4f}")
    return res, model


print(f"=== EXPERIMENT 1: 33.5M Modern LLM GPU Parity Showdown ({WALL_SEC}s each, cuda:0 uncontended) ===")
res_adamw, model_adamw_e1 = run_torch_gpu_arm("adamw")
res_muon, model_muon_e1 = run_torch_gpu_arm("muon")
del model_muon_e1; torch.cuda.empty_cache()
res_pwtp, model_pwtp_e1 = run_pwtp_gpu_arm()

exp1_summary = {"config": vars(cfg_exp1), "wall_sec": WALL_SEC, "arms": [res_pwtp, res_muon, res_adamw]}
print("\\n--- EXP 1 SUMMARY ---")
for a in exp1_summary["arms"]:
    print(f"  {a['arm']:45s} | PPL={a['final_val']['ppl']:6.2f} | Acc={a['final_val']['acc']:5.2f}% | {a['ms_per_step']:6.1f} ms/st | {a['tok_per_sec']:7.1f} tok/s | VRAM={a['peak_vram_mb']:.0f} MB")"""
        ),
        _code(
            """# Cell 6: EXPERIMENT 3 (using trained 33.5M Exp1 models before freeing VRAM) — Zero-Replay Continual LLM Adaptation
# Adapt trained Domain A (TinyStories) models to Domain B (WikiText-2) for 150 steps with ZERO replay of Domain A!
# Compare Backprop AdamW vs. 0-BP PWTP with Orthogonal Input-Subspace Protection (Q_cons)!

ADAPT_STEPS = 150

# Evaluate pre-adaptation baseline on Domain A & Domain B
pre_adam_A = eval_fixed_val(model_adamw_e1, val_A, B_EXP1, cfg_exp1.seq_len, 24, dev0, is_pwtp=False)
pre_adam_B = eval_fixed_val(model_adamw_e1, val_B, B_EXP1, cfg_exp1.seq_len, 24, dev0, is_pwtp=False)
pre_pwtp_A = eval_fixed_val(model_pwtp_e1, val_A, B_EXP1, cfg_exp1.seq_len, 24, dev0, is_pwtp=True)
pre_pwtp_B = eval_fixed_val(model_pwtp_e1, val_B, B_EXP1, cfg_exp1.seq_len, 24, dev0, is_pwtp=True)
print(f"[PRE-ADAPT]  AdamW: DomA PPL={pre_adam_A['ppl']} | DomB PPL={pre_adam_B['ppl']}")
print(f"[PRE-ADAPT]  PWTP : DomA PPL={pre_pwtp_A['ppl']} | DomB PPL={pre_pwtp_B['ppl']}")

# Build compact Domain-A activation null-space projectors Q_cons = I - U_k U_k^T (rank k=64) on PWTP FFN down & attn out
@torch.no_grad()
def build_domain_a_projectors(m: PWTPModernLLM, rank_protect: int = 64):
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
        # Compute eigendecomposition on CPU (one-shot <0.1s, 100% immune to CUDA 13.0 MAGMA sm_75 bugs)
        _, Vo = torch.linalg.eigh(cov_o[li].cpu())
        Uo = Vo[:, -rank_protect:].to(dev0).contiguous()
        _, Vd = torch.linalg.eigh(cov_d[li].cpu())
        Ud = Vd[:, -min(rank_protect * 2, m.cfg.d_ff // 2):].to(dev0).contiguous()
        projs.append((Uo, Ud))
    return projs

projs_A = build_domain_a_projectors(model_pwtp_e1, rank_protect=96)
print("Built Domain-A orthogonal null-space projectors Q_cons for all 8 layers (0 stored Domain-A text!).")

# Adapt Backprop AdamW on Domain B (0 replay)
opt_ad = torch.optim.AdamW(model_adamw_e1.parameters(), lr=8e-4, betas=(0.9, 0.95), weight_decay=0.01)
scaler_ad = torch.amp.GradScaler("cuda")
rng_b = torch.Generator().manual_seed(2026)
for st in range(1, ADAPT_STEPS + 1):
    xb, yb = sample_batch(train_B, B_EXP1, cfg_exp1.seq_len, rng_b, dev0)
    opt_ad.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        lb = F.cross_entropy(model_adamw_e1(xb).view(-1, VOCAB_SIZE), yb.view(-1))
    scaler_ad.scale(lb).backward()
    scaler_ad.unscale_(opt_ad)
    torch.nn.utils.clip_grad_norm_(model_adamw_e1.parameters(), 1.0)
    scaler_ad.step(opt_ad)
    scaler_ad.update()

post_adam_A = eval_fixed_val(model_adamw_e1, val_A, B_EXP1, cfg_exp1.seq_len, 24, dev0, is_pwtp=False)
post_adam_B = eval_fixed_val(model_adamw_e1, val_B, B_EXP1, cfg_exp1.seq_len, 24, dev0, is_pwtp=False)

# Adapt 0-BP PWTP on Domain B with Q_cons null-space projection (0 replay!)
rng_b2 = torch.Generator().manual_seed(2026)
for st in range(1, ADAPT_STEPS + 1):
    xb, yb = sample_batch(train_B, B_EXP1, cfg_exp1.seq_len, rng_b2, dev0)
    _, upd = model_pwtp_e1.compute_local_updates(xb, yb)
    # Project block output updates into Domain-A null space: gW <- gW - (gW U) U^T
    for li, (Uo, Ud) in enumerate(projs_A):
        g_o, x_o, dy_o = upd["blocks"][li]["o"]
        g_o = g_o - (g_o @ Uo) @ Uo.T
        upd["blocks"][li]["o"] = (g_o, x_o, dy_o)
        g_d, x_d, dy_d = upd["blocks"][li]["d"]
        g_d = g_d - (g_d @ Ud) @ Ud.T
        upd["blocks"][li]["d"] = (g_d, x_d, dy_d)
    # Damp embedding drift softly while letting Domain-B tokens adapt
    upd["g_tok"].mul_(0.35)
    model_pwtp_e1.apply_updates(upd, lr_scale=0.35 * warmup_cosine_scale(st, ADAPT_STEPS, warmup_steps=15))

post_pwtp_A = eval_fixed_val(model_pwtp_e1, val_A, B_EXP1, cfg_exp1.seq_len, 24, dev0, is_pwtp=True)
post_pwtp_B = eval_fixed_val(model_pwtp_e1, val_B, B_EXP1, cfg_exp1.seq_len, 24, dev0, is_pwtp=True)

exp3_summary = {
    "adapt_steps": ADAPT_STEPS,
    "adamw": {"pre_A": pre_adam_A, "post_A": post_adam_A, "pre_B": pre_adam_B, "post_B": post_adam_B,
              "forgetting_delta_ppl_A": round(post_adam_A["ppl"] - pre_adam_A["ppl"], 3),
              "gain_delta_ppl_B": round(pre_adam_B["ppl"] - post_adam_B["ppl"], 3)},
    "pwtp_qcons": {"pre_A": pre_pwtp_A, "post_A": post_pwtp_A, "pre_B": pre_pwtp_B, "post_B": post_pwtp_B,
                   "forgetting_delta_ppl_A": round(post_pwtp_A["ppl"] - pre_pwtp_A["ppl"], 3),
                   "gain_delta_ppl_B": round(pre_pwtp_B["ppl"] - post_pwtp_B["ppl"], 3)},
}
print("\\n--- EXP 3: ZERO-REPLAY CONTINUAL LLM ADAPTATION (TinyStories -> WikiText-2) ---")
print(f"  Backprop AdamW     : DomA PPL {pre_adam_A['ppl']} -> {post_adam_A['ppl']} (forgetting {exp3_summary['adamw']['forgetting_delta_ppl_A']:+.2f}) | DomB PPL {pre_adam_B['ppl']} -> {post_adam_B['ppl']}")
print(f"  0-BP PWTP + Q_cons : DomA PPL {pre_pwtp_A['ppl']} -> {post_pwtp_A['ppl']} (forgetting {exp3_summary['pwtp_qcons']['forgetting_delta_ppl_A']:+.2f}) | DomB PPL {pre_pwtp_B['ppl']} -> {post_pwtp_B['ppl']}")

# Free Exp1/Exp3 models before 64.3M 2x T4 run
del model_adamw_e1, model_pwtp_e1, projs_A, shared_exp1
torch.cuda.empty_cache()"""
        ),
        _code(
            """# Cell 7: EXPERIMENT 2 — 64.3M-Parameter 12-Layer 0-Backprop Nano-LLM on 2x NVIDIA T4!
# Modern Llama-style architecture: L=12, d=512, H=8, d_ff=1408 SwiGLU, RoPE, V=50,257 BPE, T=256
# Lock-free 2x T4 DataParallelPWTP2GPU (0 DDP, 0 autograd) + Live Autoregressive Story Generation!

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
m_64m = PWTPModernLLM(
    cfg_64m, seed=2026, device="cuda:0", use_fp16=True,
    lr=0.015, lr_embed=0.002, momentum=0.95, weight_decay=0.01,
    rank=32, lam_woodbury=1.0, lam_gn=0.50, lam_gn_lm=1.5, polar_mode="jordan_3ns",
    use_woodbury=True, sketch_every=24, inv_refresh=8, chol_refresh=32,
    lookahead_k=6, lookahead_alpha=0.5, ce_chunk_tokens=1024,
)
print(f"Instantiated 0-BP PWTP-NanoLLM: {m_64m.param_count():,} parameters ({m_64m.param_count()/1e6:.2f}M)")

# Benchmark 1x T4 vs 2x T4 throughput (10 steps each)
rng_sc = torch.Generator().manual_seed(555)
x1, y1 = sample_batch(train_A, 16, cfg_64m.seq_len, rng_sc, dev0)
m_64m.train_batch(x1, y1, lr_scale=0.01)  # warmup
torch.cuda.synchronize(dev0)
t_1g = time.perf_counter()
for _ in range(8):
    x1, y1 = sample_batch(train_A, 16, cfg_64m.seq_len, rng_sc, dev0)
    m_64m.train_batch(x1, y1, lr_scale=0.01)
torch.cuda.synchronize(dev0)
toks_1gpu = (8 * 16 * cfg_64m.seq_len) / (time.perf_counter() - t_1g)
print(f"  1x T4 throughput (B=16): {toks_1gpu:,.1f} tok/s")

use_2gpu = torch.cuda.device_count() >= 2
dp_runner = None
toks_2gpu = toks_1gpu
if use_2gpu:
    dp_runner = DataParallelPWTP2GPU(m_64m, secondary_device="cuda:1")
    B_GLOBAL = 32  # 16 per T4 = 8,192 tokens/step!
    # Warmup
    xw2, yw2 = sample_batch(train_A, B_GLOBAL, cfg_64m.seq_len, rng_sc, torch.device("cpu"))
    dp_runner.train_batch(xw2, yw2, lr_scale=0.01)
    torch.cuda.synchronize()
    t_2g = time.perf_counter()
    for _ in range(8):
        x2, y2 = sample_batch(train_A, B_GLOBAL, cfg_64m.seq_len, rng_sc, torch.device("cpu"))
        dp_runner.train_batch(x2, y2, lr_scale=0.01)
    torch.cuda.synchronize()
    toks_2gpu = (8 * B_GLOBAL * cfg_64m.seq_len) / (time.perf_counter() - t_2g)
    print(f"  2x T4 throughput (B=32): {toks_2gpu:,.1f} tok/s (scaling = {toks_2gpu/toks_1gpu:.2f}x)")
else:
    B_GLOBAL = 16

# Train 64.3M 0-BP Nano-LLM for 1,000 steps (~8.19M tokens on 2x T4!)
N_STEPS_64M = 1000
rng_64 = torch.Generator().manual_seed(4242)
hist_64m = []
t_start = time.perf_counter()
for st in range(1, N_STEPS_64M + 1):
    sc = warmup_cosine_scale(st, N_STEPS_64M, warmup_steps=60)
    if dp_runner is not None:
        xb, yb = sample_batch(train_A, B_GLOBAL, cfg_64m.seq_len, rng_64, torch.device("cpu"))
        loss_tr = dp_runner.train_batch(xb, yb, lr_scale=sc)
    else:
        xb, yb = sample_batch(train_A, B_GLOBAL, cfg_64m.seq_len, rng_64, dev0)
        loss_tr = m_64m.train_batch(xb, yb, lr_scale=sc)

    if st in {100, 250, 500, 750, 1000}:
        elapsed = time.perf_counter() - t_start
        vm = eval_fixed_val(m_64m, val_A, 16, cfg_64m.seq_len, 24, dev0, is_pwtp=True)
        ci = m_64m.mean_credit_cosine()
        row = {"step": st, "tokens": st * B_GLOBAL * cfg_64m.seq_len, "elapsed_s": round(elapsed, 1),
               **vm, "cos_mean": round(ci["blocks_mean"], 4), "cos_max": round(ci["blocks_max"], 4)}
        hist_64m.append(row)
        print(f"  [64.3M 0-BP] st={st:4d}/{N_STEPS_64M} | tok={row['tokens']/1e6:4.2f}M | t={elapsed:5.1f}s | val_ppl={vm['ppl']:6.2f} | acc={vm['acc']:5.2f}% | cos={ci['blocks_mean']:.4f}")

if dp_runner is not None:
    dp_runner.close()

# Live Autoregressive Text Generation Samples (0 Backprop LLM!)
prompts = [
    "Once upon a time, a little girl named Lily found a",
    "One sunny morning, the small dog ran to the park and",
    "Tim wanted to build a big castle with his blocks, so he",
    "The brave little bird looked up at the blue sky and",
]
samples = []
print("\\n=== LIVE AUTOREGRESSIVE GENERATION (64.3M 0-Backprop PWTP-LLM) ===")
torch.manual_seed(42)
for pr in prompts:
    pids = torch.tensor(enc.encode_ordinary(pr), dtype=torch.long)
    out_ids = m_64m.generate(pids, max_new_tokens=80, temperature=0.75, top_k=40)[0].tolist()
    txt = enc.decode(out_ids)
    samples.append({"prompt": pr, "generated": txt})
    print(f"\\n[PROMPT] {pr}\\n[OUTPUT] {txt}\\n" + "-" * 72)

exp2_summary = {
    "params": m_64m.param_count(),
    "use_2gpu": use_2gpu,
    "global_batch": B_GLOBAL,
    "tok_per_sec_1gpu": round(toks_1gpu, 1),
    "tok_per_sec_2gpu": round(toks_2gpu, 1),
    "gpu_scaling_x": round(toks_2gpu / max(1e-6, toks_1gpu), 2),
    "history": hist_64m,
    "samples": samples,
}"""
        ),
        _code(
            """# Cell 8: Save Verified Audit JSON & Publication-Style GPU Summary Figure
import matplotlib.pyplot as plt

out_json = Path("/kaggle/working/pwtp_v06_kaggle_2xt4_results.json")
full_report = {
    "version": "PWTP-LLM v0.6.1",
    "hardware": gpu_info,
    "preflight": {"fwd_diff_vs_pytorch": _fwd_diff, "zero_autograd_verified": True},
    "exp1_33m_gpu_parity": exp1_summary,
    "exp2_64m_2xt4_nanollm": exp2_summary,
    "exp3_zero_replay_continual": exp3_summary,
}
out_json.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
print(f"Saved complete audit JSON -> {out_json} ({out_json.stat().st_size:,} bytes)")

# Crisp 3-panel summary figure
fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=180)
fig.patch.set_facecolor("white")

# Panel A: Exp 1 Equal-Step & Wall-Clock Parity
ax = axes[0]
colors = ["#0D5C5C", "#1B4F72", "#B9770E"]
for arm, col in zip(exp1_summary["arms"], colors):
    xs = [int(k) for k in sorted(arm["checkpoints"].keys(), key=int)]
    ys = [arm["checkpoints"][str(k)]["ppl"] for k in xs]
    lbl = f"{arm['arm'].split('(')[0].strip()} (120s: {arm['final_val']['ppl']:.2f})"
    ax.plot(xs, ys, marker="o", lw=2.2, color=col, label=lbl)
ax.set_title("A. 33.5M Modern LLM GPU Parity (TinyStories)", fontweight="bold")
ax.set_xlabel("Training Steps (4,096 BPE tok/step)")
ax.set_ylabel("Validation Perplexity (lower better)")
ax.grid(alpha=0.25)
ax.legend(fontsize=8)

# Panel B: Exp 2 64.3M 2x T4 Convergence
ax = axes[1]
xs2 = [r["tokens"] / 1e6 for r in hist_64m]
ys2 = [r["ppl"] for r in hist_64m]
ax.plot(xs2, ys2, marker="s", lw=2.5, color="#0D5C5C", label=f"64.3M 0-BP PWTP ({exp2_summary['gpu_scaling_x']}x 2xT4)")
for x_, y_ in zip(xs2, ys2):
    ax.annotate(f"{y_:.1f}", (x_, y_), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
ax.set_title("B. 64.3M 12L 0-BP Nano-LLM on 2x T4", fontweight="bold")
ax.set_xlabel("Tokens Seen (Millions, GPT-2 BPE)")
ax.set_ylabel("Validation Perplexity (lower better)")
ax.grid(alpha=0.25)
ax.legend(fontsize=8.5)

# Panel C: Exp 3 Zero-Replay Continual Adaptation
ax = axes[2]
labels = ["Dom A Forgetting\\n(+PPL, lower better)", "Dom B Gain\\n(-PPL, higher better)"]
adam_vals = [exp3_summary["adamw"]["forgetting_delta_ppl_A"], exp3_summary["adamw"]["gain_delta_ppl_B"]]
pwtp_vals = [exp3_summary["pwtp_qcons"]["forgetting_delta_ppl_A"], exp3_summary["pwtp_qcons"]["gain_delta_ppl_B"]]
x_pos = [0, 1]
w = 0.34
ax.bar([p - w/2 for p in x_pos], adam_vals, width=w, color="#B9770E", label="Backprop AdamW")
ax.bar([p + w/2 for p in x_pos], pwtp_vals, width=w, color="#0D5C5C", label="0-BP PWTP + Q_cons")
ax.set_xticks(x_pos)
ax.set_xticklabels(labels, fontsize=8.5)
ax.set_title("C. Zero-Replay Continual LLM Adaptation", fontweight="bold")
ax.grid(axis="y", alpha=0.25)
ax.legend(fontsize=8.5)

plt.tight_layout()
fig_path = Path("/kaggle/working/pwtp_v06_gpu_results.png")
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
    OUT_NB.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Built standalone Kaggle 2x T4 notebook -> {OUT_NB} ({OUT_NB.stat().st_size:,} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    build_notebook()
