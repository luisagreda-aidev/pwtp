"""Generate self-contained Kaggle 2x T4 Turbo-GPU showdown notebook `notebooks/pwtp_v07_kaggle_2xt4.ipynb`.

Benchmarks `PWTP-LLM v0.7.0 Turbo-GPU` (Triton fused kernels + 3D-stacked batched optimizer/refresh +
Dual CUDA Stream overlap + Zero-Sync + FP16 PCIe 2xT4 sync + optional INT8 IMMA credit ablation)
against BOTH `PWTP-LLM v0.6.2` (published Zenodo DOI: 10.5281/zenodo.25701727 anchor) AND
**FAIR FAST PYTORCH BACKPROP BASELINES** (`F.scaled_dot_product_attention` + fused `AdamW` +
3D-batched `Muon-5NS`) on real 2x NVIDIA Tesla T4 (`sm_75`) GPUs!
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_CREDIT = ROOT / "src" / "wtp" / "exp_tf_credit.py"
SRC_V06 = ROOT / "src" / "wtp" / "pwtp_llm_gpu.py"
SRC_V07 = ROOT / "src" / "wtp" / "pwtp_llm_gpu_v07.py"
OUT_NB = ROOT / "notebooks" / "pwtp_v07_kaggle_2xt4.ipynb"


def _md(text: str) -> dict:
    return {
        "id": "md",
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def _code(text: str) -> dict:
    return {
        "id": "code",
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def extract_combined_engines() -> str:
    txt_c = SRC_CREDIT.read_text(encoding="utf-8")
    polar_code = txt_c[txt_c.index("_POLAR_COEFFS:") : txt_c.index("@torch.no_grad()\ndef _rescale_gn_batch")].strip()

    txt_v6 = SRC_V06.read_text(encoding="utf-8")
    imp_v6 = "from .exp_tf_credit import polar_express_optimal"
    assert imp_v6 in txt_v6
    v6_standalone = txt_v6.replace(imp_v6, "# --- Embedded Polar Express ---\n" + polar_code)

    txt_v7 = SRC_V07.read_text(encoding="utf-8")
    # Strip the relative import block from .pwtp_llm_gpu (already defined directly above!)
    imp_start = txt_v7.index("from .pwtp_llm_gpu import (")
    imp_end = txt_v7.index(")", imp_start) + 1
    v7_body = txt_v7[txt_v7.index("import concurrent.futures") : imp_start] + txt_v7[imp_end:]
    return v6_standalone + "\n\n# " + "=" * 77 + "\n# PWTP-LLM v0.7.0 TURBO-GPU ENGINE\n# " + "=" * 77 + "\n" + v7_body


def build_notebook() -> None:
    engines_code = extract_combined_engines()

    cells = [
        _md(
            """# PWTP-LLM v0.7.0 Turbo-GPU · High-Throughput 0-Backprop Showdown on 2× NVIDIA T4

**Author:** Luis Eduardo Agreda Gonzalez (Independent Researcher, Caracas, Venezuela · ORCID: `0009-0005-0761-9337`)
**Preprint Lineage:** Polar-Woodbury Target Propagation (`Concept DOI: 10.5281/zenodo.25641480` · `v0.6.2 DOI: 10.5281/zenodo.25701727`)

### Engineering Innovations Tested in `v0.7.0 Turbo-GPU` (100% `@torch.no_grad()`, `0 loss.backward()`)
1. **Zero-Sync & Zero-Alloc Step:** Eliminates per-step `.item()` host stalls, preallocates persistent 3D gradient buffers with direct `out=` Tensor Core GEMMs, and uses zero-copy contiguous 3D views (`W_qkv`, `W_gu`).
2. **3D-Stacked Batched Optimizer & Batched `Group-GN`/`HS`:** Compresses ~550 sequential Python kernel launches in `apply_updates` down to ~22 batched `torch.bmm` / vectorized kernels across all layers.
3. **Dual CUDA Stream Overlap:** Runs memory-bound `50,257`-vocab `tok_emb` AdamW concurrently on a dedicated CUDA stream alongside compute-bound 3D-stacked Woodbury + Batched FP16 `3NS` Polar Express.
4. **5 Fused Triton GPU Kernels (verified against exact PyTorch in Preflight):** Online-softmax Chunked CE + FP16 `dLogits` (`>4×` less HBM traffic), Fused SwiGLU fwd/credit, Register-Resident Causal Softmax fwd/credit, Fused Pre-RMSNorm fwd/credit, and Fused Strided-RoPE fwd/direct-transposed-inverse.
5. **FP16 PCIe 2× T4 Sync + Conditional Credit Broadcast + Optional INT8 IMMA Credit (`130 TOPS` T4 ablation).**

### Strict Scientific Fairness Protocol
- Every Backprop baseline (`AdamW`, `Muon-5NS`) is ALSO upgraded with modern T4 optimizations: **`F.scaled_dot_product_attention` (cutlass/xFormers Memory-Efficient Attention)**, **fused `AdamW(fused=True)`**, and **3D-batched `Muon-5NS`**.
- We ALSO benchmark the exact `v0.6.2` eager anchors to measure true `v0.7.0 vs v0.6.2` speedup alongside fair `v0.7.0 vs Fast-Backprop` speed & perplexity!"""
        ),
        _code(
            """# Cell 1: Hardware, CUDA, Triton & Dependency Audit
import copy, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

print("Python:", sys.version.split()[0], "| PyTorch:", torch.__version__, "| CUDA:", torch.version.cuda)
try:
    import triton
    print("Triton:", triton.__version__)
except Exception as e:
    print("Triton unavailable:", e)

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
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
print("Environment ready!")"""
        ),
        _code(
            "# Cell 2: Self-Contained PWTP-LLM v0.6.2 + v0.7.0 Turbo-GPU Engines (Triton + 3D-Stack + Dual-Stream)\n"
            + engines_code
        ),
        _code(
            """# Cell 3: Fair Fast PyTorch Baselines (SDPA + Fused AdamW + Batched Muon-5NS) & Strict GPU Preflight

class TorchModernLLMFast(TorchModernLLM):
    \"\"\"Fair fast PyTorch Backprop baseline using native `F.scaled_dot_product_attention` on T4.\"\"\"

    def __init__(self, cfg: ModernLLMConfig, seed: int = 42, shared_init=None, use_sdpa: bool = True):
        super().__init__(cfg, seed=seed, shared_init=shared_init)
        self.use_sdpa = bool(use_sdpa)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        if not self.use_sdpa:
            return super().forward(idx)
        B, T = idx.shape
        D, H, H_kv, dh = self.cfg.d_model, self.cfg.n_heads, self.cfg.n_kv_heads, self.cfg.d_head
        n_rep = H // H_kv
        cos = self.rope_cos[:, :, :T, :]
        sin = self.rope_sin[:, :, :T, :]
        x = self.tok_emb(idx)
        for blk in self.blocks:
            h1 = blk.norm1(x)
            Q = blk.q(h1).view(B, T, H, dh).transpose(1, 2)
            K = blk.k(h1).view(B, T, H_kv, dh).transpose(1, 2)
            V = blk.v(h1).view(B, T, H_kv, dh).transpose(1, 2)
            Q_r = apply_rope(Q, cos, sin)
            K_r = apply_rope(K, cos, sin)
            if n_rep > 1:
                K_exp = K_r.repeat_interleave(n_rep, dim=1)
                V_exp = V.repeat_interleave(n_rep, dim=1)
            else:
                K_exp, V_exp = K_r, V
            U = F.scaled_dot_product_attention(Q_r, K_exp, V_exp, is_causal=True)
            U = U.transpose(1, 2).contiguous().view(B, T, D)
            x = x + blk.o(U)
            h2 = blk.norm2(x)
            x = x + blk.d(F.silu(blk.g(h2)) * blk.u(h2))
        x = self.norm_f(x)
        return F.linear(x, self.tok_emb.weight) if self.lm_head is None else self.lm_head(x)


class OfficialGPUMuonFast(torch.optim.Optimizer):
    \"\"\"Official Muon-5NS with shape-batched `bmm` 5NS (fair parity with PWTP's 3D-batched 3NS!).\"\"\"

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
        batched: bool = True,
    ):
        self.batched = batched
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
                    p.addcdiv_(st["m"], (st["v"] / bc2).sqrt_().add_(eps), value=-(lr / bc1))
            else:
                beta = group["momentum"]
                ns_steps = group["ns_steps"]
                if self.batched:
                    buckets = {}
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
                        shp = (p.shape[0], p.shape[1])
                        if shp not in buckets:
                            buckets[shp] = ([], [])
                        buckets[shp][0].append(p)
                        buckets[shp][1].append(upd)
                    for (r, cols), (ps, mats) in buckets.items():
                        orth_b = polar_express_gpu_batched(torch.stack(mats, dim=0), iters=ns_steps, use_fp16=ps[0].is_cuda)
                        aspect = math.sqrt(max(1.0, r / float(cols)))
                        for idx_m, p in enumerate(ps):
                            if wd > 0.0:
                                p.mul_(1.0 - lr * wd)
                            p.add_(orth_b[idx_m], alpha=-(lr * aspect))
                else:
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
                        orth = polar_express_gpu_fast(upd, iters=ns_steps, use_fp16=p.is_cuda)
                        aspect = math.sqrt(max(1.0, p.shape[0] / float(p.shape[1])))
                        if wd > 0.0:
                            p.mul_(1.0 - lr * wd)
                        p.add_(orth, alpha=-(lr * aspect))
        return loss


class TorchLookahead:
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


class DataParallelTorch2GPUFast(DataParallelTorch2GPU):
    \"\"\"Symmetric 2x T4 wrapper for `TorchModernLLMFast` preserving `use_sdpa=True` on both GPUs.\"\"\"

    def __init__(self, primary: TorchModernLLMFast, secondary_device: str | torch.device = "cuda:1", use_amp: bool = True):
        self.m0 = primary
        self.dev0 = next(primary.parameters()).device
        self.dev1 = torch.device(secondary_device)
        self.use_amp = bool(use_amp and self.dev0.type == "cuda")
        self.m1 = TorchModernLLMFast(primary.cfg, use_sdpa=primary.use_sdpa).to(self.dev1)
        self._params0, self._params1 = [], []
        seen = set()
        for p0, p1 in zip(self.m0.parameters(), self.m1.parameters()):
            if id(p0) not in seen:
                seen.add(id(p0))
                self._params0.append(p0)
                self._params1.append(p1)
        self.sync_weights_to_secondary()


def make_fast_adamw(params, lr: float):
    try:
        return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    except Exception:
        return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)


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
    a = np.asarray(loss_a_blocks, dtype=np.float64)
    b = np.asarray(loss_b_blocks, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    d_ppl = np.exp(a[idx].mean(axis=1)) - np.exp(b[idx].mean(axis=1))
    obs_dppl = float(math.exp(a.mean()) - math.exp(b.mean()))
    return {
        "n_blocks": int(n),
        "delta_ppl": round(obs_dppl, 4),
        "delta_ppl_ci95": [round(float(np.percentile(d_ppl, 2.5)), 4), round(float(np.percentile(d_ppl, 97.5)), 4)],
        "delta_ppl_ucb95": round(float(np.percentile(d_ppl, 95.0)), 4),
    }


# =============================================================================
# STRICT GPU PREFLIGHT: Verify ALL 5 Triton Kernels, INT8 IMMA, SDPA & 0-Autograd!
# =============================================================================
dev0 = torch.device("cuda:0")
TRITON_STATUS = {}
TRITON_FLAGS = {"ce": False, "swiglu": False, "softmax": False, "rmsnorm": False, "rope": False}

print("=== GPU PREFLIGHT: TRITON KERNEL ACCURACY & SPEED AUDIT (T4 sm_75) ===")
if HAS_TRITON:
    # 1. Chunked Online-Softmax CE + FP16 dLogits
    try:
        z = torch.randn(1024, 50257, device=dev0, dtype=torch.float16) * 1.5
        t = torch.randint(0, 50257, (1024,), device=dev0)
        l_ref, d_ref = fused_chunk_ce_credit(z, t, 0.25, use_triton=False)
        l_tri, d_tri = fused_chunk_ce_credit(z, t, 0.25, use_triton=True)
        ldiff = float((l_ref - l_tri).abs().item()) / 1024.0
        ddiff = float((d_ref.float() - d_tri.float()).abs().max().item())
        torch.cuda.synchronize(dev0)
        t0 = time.perf_counter()
        for _ in range(10): fused_chunk_ce_credit(z, t, 0.25, use_triton=False)
        torch.cuda.synchronize(dev0); ms_pt = (time.perf_counter() - t0) * 100.0
        t0 = time.perf_counter()
        for _ in range(10): fused_chunk_ce_credit(z, t, 0.25, use_triton=True)
        torch.cuda.synchronize(dev0); ms_tr = (time.perf_counter() - t0) * 100.0
        ok = (ldiff < 1e-3 and ddiff < 2e-3)
        TRITON_FLAGS["ce"] = ok
        TRITON_STATUS["ce"] = {"ok": ok, "loss_diff": round(ldiff, 6), "dlog_diff": round(ddiff, 6), "pt_ms": round(ms_pt, 2), "triton_ms": round(ms_tr, 2), "speedup": round(ms_pt / max(1e-6, ms_tr), 2)}
        print(f"  [Triton CE     ] ok={ok} | loss_diff={ldiff:.2e} dlog_diff={ddiff:.2e} | PyTorch={ms_pt:.2f}ms -> Triton={ms_tr:.2f}ms ({ms_pt/max(1e-6,ms_tr):.2f}x)")
        del z, t, l_ref, d_ref, l_tri, d_tri
    except Exception as e:
        TRITON_STATUS["ce"] = {"ok": False, "error": str(e)}
        print("  [Triton CE     ] FAILED:", e)

    # 2. SwiGLU Fwd + Single-Pass Credit
    try:
        gu = torch.randn(16, 256, 2048, device=dev0, dtype=torch.float16) * 0.5
        dh = torch.randn(16, 256, 1024, device=dev0, dtype=torch.float16) * 0.5
        h_ref = fused_swiglu_fwd(gu, False); h_tri = fused_swiglu_fwd(gu, True)
        c_ref = fused_swiglu_credit(dh, gu, False); c_tri = fused_swiglu_credit(dh, gu, True)
        df = float((h_ref.float() - h_tri.float()).abs().max().item())
        dc = float((c_ref.float() - c_tri.float()).abs().max().item())
        ok = (df < 2e-3 and dc < 2e-3)
        TRITON_FLAGS["swiglu"] = ok
        TRITON_STATUS["swiglu"] = {"ok": ok, "fwd_diff": round(df, 6), "cred_diff": round(dc, 6)}
        print(f"  [Triton SwiGLU ] ok={ok} | fwd_diff={df:.2e} cred_diff={dc:.2e}")
        del gu, dh, h_ref, h_tri, c_ref, c_tri
    except Exception as e:
        TRITON_STATUS["swiglu"] = {"ok": False, "error": str(e)}
        print("  [Triton SwiGLU ] FAILED:", e)

    # 3. Causal Softmax Fwd + Credit
    try:
        sc = torch.randn(16, 6, 256, 256, device=dev0, dtype=torch.float16)
        da = torch.randn(16, 6, 256, 256, device=dev0, dtype=torch.float16)
        msk = torch.triu(torch.full((256, 256), float("-inf"), device=dev0), diagonal=1)
        a_ref = fused_causal_softmax_fwd(sc, msk, 0.125, False); a_tri = fused_causal_softmax_fwd(sc, msk, 0.125, True)
        ds_ref = fused_causal_softmax_credit(a_ref, da, 0.125, False); ds_tri = fused_causal_softmax_credit(a_ref, da, 0.125, True)
        df = float((a_ref.float() - a_tri.float()).abs().max().item())
        dc = float((ds_ref.float() - ds_tri.float()).abs().max().item())
        ok = (df < 2e-3 and dc < 2e-3)
        TRITON_FLAGS["softmax"] = ok
        TRITON_STATUS["softmax"] = {"ok": ok, "fwd_diff": round(df, 6), "cred_diff": round(dc, 6)}
        print(f"  [Triton Softmax] ok={ok} | fwd_diff={df:.2e} cred_diff={dc:.2e}")
        del sc, da, msk, a_ref, a_tri, ds_ref, ds_tri
    except Exception as e:
        TRITON_STATUS["softmax"] = {"ok": False, "error": str(e)}
        print("  [Triton Softmax] FAILED:", e)

    # 4. Pre-RMSNorm Fwd + Credit
    try:
        x = torch.randn(16, 256, 384, device=dev0, dtype=torch.float16)
        dy = torch.randn(16, 256, 384, device=dev0, dtype=torch.float16)
        g = torch.ones(384, device=dev0, dtype=torch.float32) * 1.1
        y_ref, ir_ref = fused_rmsnorm_fwd(x, g, 1e-6, False)
        y_tri, ir_tri = fused_rmsnorm_fwd(x, g, 1e-6, True)
        dx_ref, gg_ref = fused_rmsnorm_credit(dy, x, ir_ref, g, False)
        dx_tri, gg_tri = fused_rmsnorm_credit(dy, x, ir_tri, g, True)
        df = float((y_ref.float() - y_tri.float()).abs().max().item())
        dc = float((dx_ref.float() - dx_tri.float()).abs().max().item())
        dg = float((gg_ref - gg_tri).abs().max().item()) / (float(gg_ref.abs().max().item()) + 1e-6)
        ok = (df < 2e-3 and dc < 5e-3 and dg < 5e-3)
        TRITON_FLAGS["rmsnorm"] = ok
        TRITON_STATUS["rmsnorm"] = {"ok": ok, "fwd_diff": round(df, 6), "dx_diff": round(dc, 6), "gg_rel": round(dg, 6)}
        print(f"  [Triton RMSNorm] ok={ok} | fwd_diff={df:.2e} dx_diff={dc:.2e} gg_rel={dg:.2e}")
        del x, dy, g, y_ref, ir_ref, y_tri, ir_tri, dx_ref, gg_ref, dx_tri, gg_tri
    except Exception as e:
        TRITON_STATUS["rmsnorm"] = {"ok": False, "error": str(e)}
        print("  [Triton RMSNorm] FAILED:", e)

    # 5. Strided RoPE Fwd + Direct Transposed RoPE Inverse
    try:
        qkv_raw = torch.randn(16, 256, 3 * 384, device=dev0, dtype=torch.float16)
        Q_strided = qkv_raw[:, :, :384].view(16, 256, 6, 64).transpose(1, 2)
        rcos, rsin = build_rope_cache(256, 64, device=dev0, dtype=torch.float16)
        qr_ref = fused_rope_fwd(Q_strided, rcos, rsin, False)
        qr_tri = fused_rope_fwd(Q_strided, rcos, rsin, True)
        o_ref = torch.empty(16, 256, 6, 64, device=dev0, dtype=torch.float16)
        o_tri = torch.empty_like(o_ref)
        fused_rope_inv_into_btd(qr_ref, rcos, rsin, o_ref, False)
        fused_rope_inv_into_btd(qr_ref, rcos, rsin, o_tri, True)
        df = float((qr_ref.float() - qr_tri.float()).abs().max().item())
        di = float((o_ref.float() - o_tri.float()).abs().max().item())
        ok = (df < 2e-3 and di < 2e-3)
        TRITON_FLAGS["rope"] = ok
        TRITON_STATUS["rope"] = {"ok": ok, "fwd_diff": round(df, 6), "inv_diff": round(di, 6)}
        print(f"  [Triton RoPE   ] ok={ok} | fwd_diff={df:.2e} inv_diff={di:.2e}")
        del qkv_raw, Q_strided, rcos, rsin, qr_ref, qr_tri, o_ref, o_tri
    except Exception as e:
        TRITON_STATUS["rope"] = {"ok": False, "error": str(e)}
        print("  [Triton RoPE   ] FAILED:", e)

# 6. INT8 IMMA Tensor Core (`torch._int_mm`) Preflight & Microbenchmark on T4 sm_75
INT8_STATUS = {"ok": False}
try:
    dY_t = torch.randn(4096, 1024, device=dev0, dtype=torch.float16) * 0.1
    G_t = torch.randn(1024, 384, device=dev0, dtype=torch.float32) * 0.03
    G_h = G_t.half()
    G_i8, G_sc = quantize_int8_per_col(G_t)
    ref_mm = torch.matmul(dY_t, G_h)
    i8_mm = int8_credit_matmul(dY_t, G_i8, G_sc)
    cos_i8 = float((ref_mm.float() * i8_mm.float()).sum().item()) / (float(ref_mm.float().norm().item() * i8_mm.float().norm().item()) + 1e-12)
    rel_i8 = float((ref_mm.float() - i8_mm.float()).norm().item() / (ref_mm.float().norm().item() + 1e-12))
    torch.cuda.synchronize(dev0)
    t0 = time.perf_counter()
    for _ in range(40): _ = torch.matmul(dY_t, G_h)
    torch.cuda.synchronize(dev0); ms_fp16 = (time.perf_counter() - t0) * 25.0
    t0 = time.perf_counter()
    for _ in range(40): _ = int8_credit_matmul(dY_t, G_i8, G_sc)
    torch.cuda.synchronize(dev0); ms_i8 = (time.perf_counter() - t0) * 25.0
    INT8_STATUS = {
        "ok": bool(cos_i8 > 0.998 and rel_i8 < 0.025),
        "cos": round(cos_i8, 6), "rel_err": round(rel_i8, 5),
        "fp16_ms": round(ms_fp16, 3), "int8_ms": round(ms_i8, 3),
        "speedup": round(ms_fp16 / max(1e-6, ms_i8), 2),
    }
    print(f"  [INT8 IMMA T4  ] ok={INT8_STATUS['ok']} | cos={cos_i8:.6f} rel={rel_i8:.4f} | FP16={ms_fp16:.3f}ms vs INT8={ms_i8:.3f}ms ({INT8_STATUS['speedup']:.2f}x)")
    del dY_t, G_t, G_h, G_i8, G_sc, ref_mm, i8_mm
except Exception as e:
    INT8_STATUS = {"ok": False, "error": str(e)}
    print("  [INT8 IMMA T4  ] FAILED:", e)

# 7. End-to-End Parity + Strict 0-Autograd Verification
_acfg = ModernLLMConfig(vocab_size=256, seq_len=32, d_model=128, n_heads=4, n_kv_heads=2, d_ff=256, n_layers=2, group_size=64)
_sh = make_shared_modern_llm_init(_acfg, seed=42)
_pt_e = TorchModernLLM(_acfg, seed=42, shared_init=_sh).to(dev0)
_pt_s = TorchModernLLMFast(_acfg, seed=42, shared_init=_sh, use_sdpa=True).to(dev0)
_pw_7 = PWTPModernLLMv07(_acfg, seed=42, device=dev0, use_fp16=False, use_triton=False, shared_init=_sh)
_ix = torch.randint(0, 256, (4, 32), device=dev0)
_ty = torch.randint(0, 256, (4, 32), device=dev0)
with torch.no_grad():
    _fwd_diff_v7 = float((_pt_e(_ix) - _pw_7.forward(_ix)).abs().max().item())
    _fwd_diff_sdpa = float((_pt_e(_ix) - _pt_s(_ix)).abs().max().item())
with torch.enable_grad():
    _lt = _pw_7.train_batch(_ix, _ty, lr_scale=1.0)
_any_grad = _lt.requires_grad or any(t.requires_grad or t.grad is not None for t in [_pw_7.tok_emb, _pw_7.norms, _pw_7.grp_qkv.W, _pw_7.grp_d.W])
print(f"[PREFLIGHT PASS] fwd_v7={_fwd_diff_v7:.2e} | fwd_sdpa={_fwd_diff_sdpa:.2e} | 0-autograd={not _any_grad} | Triton active={TRITON_FLAGS}")
assert _fwd_diff_v7 < 1e-5 and _fwd_diff_sdpa < 1e-5 and not _any_grad
del _pt_e, _pt_s, _pw_7, _sh
torch.cuda.empty_cache()


def apply_verified_triton_flags(model: PWTPModernLLMv07, enabled: bool = True) -> None:
    model.use_triton = bool(enabled and any(TRITON_FLAGS.values()) and model.use_fp16)
    model.triton_ce = bool(enabled and TRITON_FLAGS["ce"] and model.use_fp16)
    model.triton_swiglu = bool(enabled and TRITON_FLAGS["swiglu"] and model.use_fp16)
    model.triton_softmax = bool(enabled and TRITON_FLAGS["softmax"] and model.use_fp16)
    model.triton_rmsnorm = bool(enabled and TRITON_FLAGS["rmsnorm"] and model.use_fp16)
    model.triton_rope = bool(enabled and TRITON_FLAGS["rope"] and model.use_fp16)"""
        ),
        _code(
            """# Cell 4: Real GPT-2 BPE Dataset Loader (TinyStories, V=50,257 — identical splits to v0.6.2)
import tiktoken
from datasets import load_dataset

enc = tiktoken.get_encoding("gpt2")
VOCAB_SIZE = enc.n_vocab  # 50,257 real GPT-2 BPE tokens
print(f"GPT-2 BPE ready | vocab_size={VOCAB_SIZE}")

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

t0 = time.perf_counter()
ds_a_tr = load_dataset("roneneldan/TinyStories", split="train[:28000]")
ds_a_va = load_dataset("roneneldan/TinyStories", split="validation[:1500]")
train_A = tokenize_texts(ds_a_tr["text"], max_tokens=6_000_000)
val_A = tokenize_texts(ds_a_va["text"], max_tokens=300_000)
print(f"TinyStories ready in {time.perf_counter()-t0:.1f}s | train={len(train_A):,} tok | val={len(val_A):,} tok")


def sample_batch(stream: torch.Tensor, batch_size: int, seq_len: int, rng: torch.Generator, device: torch.device):
    max_start = len(stream) - seq_len - 1
    starts = torch.randint(0, max_start, (batch_size,), generator=rng)
    offsets = torch.arange(seq_len + 1).unsqueeze(0)
    chunk = stream[starts.unsqueeze(1) + offsets].to(device, non_blocking=True)
    return chunk[:, :-1].contiguous(), chunk[:, 1:].contiguous()


@torch.no_grad()
def eval_fixed_val(model, val_stream: torch.Tensor, batch_size: int, seq_len: int, n_batches: int, device: torch.device, is_pwtp: bool, return_blocks: bool = False):
    rng = torch.Generator().manual_seed(9999)
    losses, accs = [], []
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
    out = {"loss": round(mean_l, 5), "ppl": round(math.exp(min(20.0, mean_l)), 3), "acc": round(sum(accs) / n_batches, 2)}
    if return_blocks:
        out["block_losses"] = [round(v, 5) for v in losses]
        out["block_accs"] = [round(v, 3) for v in accs]
    return out"""
        ),
        _code(
            """# Cell 5: EXPERIMENT 0 — Component-Level GPU Latency Micro-Profiler (33.5M, B=16, T=256, cuda:0)
cfg_exp1 = ModernLLMConfig(
    vocab_size=VOCAB_SIZE, seq_len=256, d_model=384, n_heads=6, n_kv_heads=6,
    d_ff=1024, n_layers=8, tie_embeddings=True, group_size=128,
)
B_EXP1 = 16
sh_prof = make_shared_modern_llm_init(cfg_exp1, seed=42)
N_WARM = 4
N_PROF = 24


def bench_pwtp_cfg(label: str, builder):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev0)
    m = builder()
    rng = torch.Generator().manual_seed(1234)
    for _ in range(N_WARM):
        x, y = sample_batch(train_A, B_EXP1, cfg_exp1.seq_len, rng, dev0)
        m.train_batch(x, y, lr_scale=0.1)
    torch.cuda.synchronize(dev0)
    t0 = time.perf_counter()
    for _ in range(N_PROF):
        x, y = sample_batch(train_A, B_EXP1, cfg_exp1.seq_len, rng, dev0)
        m.train_batch(x, y, lr_scale=0.5)
    torch.cuda.synchronize(dev0)
    dt = time.perf_counter() - t0
    ms = 1000.0 * dt / N_PROF
    toks = (N_PROF * B_EXP1 * cfg_exp1.seq_len) / dt
    vram = torch.cuda.max_memory_allocated(dev0) / (1024 ** 2)
    breakdown = None
    if hasattr(m, "profile_step"):
        xp, yp = sample_batch(train_A, B_EXP1, cfg_exp1.seq_len, rng, dev0)
        breakdown = m.profile_step(xp, yp, lr_scale=0.5)
    del m; torch.cuda.empty_cache()
    row = {"label": label, "ms_per_step": round(ms, 2), "tok_per_sec": round(toks, 1), "peak_vram_mb": round(vram, 1), "breakdown": breakdown}
    print(f"  {label:44s} | {ms:6.2f} ms/st | {toks:8,.0f} tok/s | VRAM={vram:6.0f} MB" + (f" | {breakdown}" if breakdown else ""))
    return row


def bench_torch_cfg(label: str, opt_kind: str, use_sdpa: bool, batched_muon: bool = True, fused_adam: bool = True):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev0)
    m = TorchModernLLMFast(cfg_exp1, seed=42, shared_init=sh_prof, use_sdpa=use_sdpa).to(dev0)
    if opt_kind == "adamw":
        opt = make_fast_adamw(m.parameters(), 1.5e-3) if fused_adam else torch.optim.AdamW(m.parameters(), lr=1.5e-3, betas=(0.9, 0.95), weight_decay=0.01)
    else:
        mp = [p for n, p in m.named_parameters() if p.ndim == 2 and "tok_emb" not in n and "lm_head" not in n]
        mids = {id(p) for p in mp}
        ap = [p for p in m.parameters() if id(p) not in mids]
        opt = OfficialGPUMuonFast(mp, ap, lr_muon=0.015, lr_adam=0.002, momentum=0.95, weight_decay=0.01, ns_steps=5, batched=batched_muon)
    la = TorchLookahead(m, k=6, alpha=0.5)
    scaler = torch.amp.GradScaler("cuda")
    rng = torch.Generator().manual_seed(1234)
    for _ in range(N_WARM):
        x, y = sample_batch(train_A, B_EXP1, cfg_exp1.seq_len, rng, dev0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = F.cross_entropy(m(x).view(-1, VOCAB_SIZE), y.view(-1))
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        scaler.step(opt); scaler.update(); la.maybe_sync()
    torch.cuda.synchronize(dev0)
    t0 = time.perf_counter()
    for _ in range(N_PROF):
        x, y = sample_batch(train_A, B_EXP1, cfg_exp1.seq_len, rng, dev0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = F.cross_entropy(m(x).view(-1, VOCAB_SIZE), y.view(-1))
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        scaler.step(opt); scaler.update(); la.maybe_sync()
    torch.cuda.synchronize(dev0)
    dt = time.perf_counter() - t0
    ms = 1000.0 * dt / N_PROF
    toks = (N_PROF * B_EXP1 * cfg_exp1.seq_len) / dt
    vram = torch.cuda.max_memory_allocated(dev0) / (1024 ** 2)
    del m, opt, la, scaler; torch.cuda.empty_cache()
    row = {"label": label, "ms_per_step": round(ms, 2), "tok_per_sec": round(toks, 1), "peak_vram_mb": round(vram, 1), "breakdown": None}
    print(f"  {label:44s} | {ms:6.2f} ms/st | {toks:8,.0f} tok/s | VRAM={vram:6.0f} MB")
    return row


print("=== EXP 0: COMPONENT-LEVEL GPU LATENCY PROFILER (33.5M, B=16, T=256, cuda:0) ===")
exp0_rows = []
exp0_rows.append(bench_pwtp_cfg(
    "0-BP PWTP v0.6.2 (anchor)",
    lambda: PWTPModernLLM(cfg_exp1, seed=42, device=dev0, use_fp16=True, lam_gn=0.30, lam_gn_lm=0.35, shared_init=sh_prof),
))
def _mk_v7_notri():
    m = PWTPModernLLMv07(cfg_exp1, seed=42, device=dev0, use_fp16=True, use_triton=False, use_dual_stream=True, lam_gn=0.30, lam_gn_lm=0.35, shared_init=sh_prof)
    return m
exp0_rows.append(bench_pwtp_cfg("0-BP PWTP v0.7.0 (3D-Stack+DualStream)", _mk_v7_notri))

def _mk_v7_full():
    m = PWTPModernLLMv07(cfg_exp1, seed=42, device=dev0, use_fp16=True, use_triton=True, use_dual_stream=True, lam_gn=0.30, lam_gn_lm=0.35, shared_init=sh_prof)
    apply_verified_triton_flags(m, True)
    return m
exp0_rows.append(bench_pwtp_cfg("0-BP PWTP v0.7.0 Turbo (Full Triton+3D)", _mk_v7_full))

if INT8_STATUS.get("ok", False):
    def _mk_v7_i8():
        m = PWTPModernLLMv07(cfg_exp1, seed=42, device=dev0, use_fp16=True, use_triton=True, use_dual_stream=True, use_int8_credit=True, lam_gn=0.30, lam_gn_lm=0.35, shared_init=sh_prof)
        apply_verified_triton_flags(m, True)
        return m
    exp0_rows.append(bench_pwtp_cfg("0-BP PWTP v0.7.0 Turbo + INT8 IMMA", _mk_v7_i8))

exp0_rows.append(bench_torch_cfg("Backprop AdamW (v0.6.2 eager)", "adamw", use_sdpa=False, fused_adam=False))
exp0_rows.append(bench_torch_cfg("Backprop AdamW-Fused + SDPA (fair fast)", "adamw", use_sdpa=True, fused_adam=True))
exp0_rows.append(bench_torch_cfg("Backprop Muon-5NS (v0.6.2 eager)", "muon", use_sdpa=False, batched_muon=False))
exp0_rows.append(bench_torch_cfg("Backprop Muon-5NS-Batched + SDPA (fair fast)", "muon", use_sdpa=True, batched_muon=True))

del sh_prof; torch.cuda.empty_cache()
Path("/kaggle/working/pwtp_v07_ckpt_exp0.json").write_text(
    json.dumps({"triton_status": TRITON_STATUS, "int8_status": INT8_STATUS, "exp0": exp0_rows}, indent=2), encoding="utf-8"
)
print("Saved Exp 0 profiler checkpoint!")"""
        ),
        _code(
            """# Cell 6: EXPERIMENT 1 — 3-Seed 33.5M GPU Wall-Clock (120s) & Equal-Step Showdown (FAIR FAST PARITY!)
SEEDS_E1 = [42, 77, 113]
WALL_SEC = 120.0
TOTAL_EST_STEPS = 1000
CHECKPOINT_STEPS = {100, 250, 500, 750}


def run_torch_fast_e1(opt_kind: str, seed: int, shared_init: dict):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev0)
    # 3-step throwaway warmup
    mw = TorchModernLLMFast(cfg_exp1, seed=seed, shared_init=shared_init, use_sdpa=True).to(dev0)
    if opt_kind == "adamw":
        ow = make_fast_adamw(mw.parameters(), 1.5e-3)
    else:
        mp = [p for n, p in mw.named_parameters() if p.ndim == 2 and "tok_emb" not in n and "lm_head" not in n]
        mids = {id(p) for p in mp}
        ap = [p for p in mw.parameters() if id(p) not in mids]
        ow = OfficialGPUMuonFast(mp, ap, lr_muon=0.015, lr_adam=0.002, momentum=0.95, weight_decay=0.01, ns_steps=5, batched=True)
    sw = torch.amp.GradScaler("cuda")
    rw = torch.Generator().manual_seed(1000 + seed)
    for _ in range(3):
        xw, yw = sample_batch(train_A, B_EXP1, cfg_exp1.seq_len, rw, dev0)
        ow.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lw = F.cross_entropy(mw(xw).view(-1, VOCAB_SIZE), yw.view(-1))
        sw.scale(lw).backward(); sw.step(ow); sw.update()
    torch.cuda.synchronize(dev0)
    del mw, ow, sw; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev0)

    model = TorchModernLLMFast(cfg_exp1, seed=seed, shared_init=shared_init, use_sdpa=True).to(dev0)
    if opt_kind == "adamw":
        opt = make_fast_adamw(model.parameters(), 1.5e-3)
        arm_lbl = "Backprop-AdamW(Fused+SDPA)+WC+LA"
    else:
        mp = [p for n, p in model.named_parameters() if p.ndim == 2 and "tok_emb" not in n and "lm_head" not in n]
        mids = {id(p) for p in mp}
        ap = [p for p in model.parameters() if id(p) not in mids]
        opt = OfficialGPUMuonFast(mp, ap, lr_muon=0.015, lr_adam=0.002, momentum=0.95, weight_decay=0.01, ns_steps=5, batched=True)
        arm_lbl = "Backprop-Muon5NS(Batched+SDPA)+WC+LA"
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
    del model, opt, la, scaler; torch.cuda.empty_cache()
    res = {
        "seed": seed, "arm": arm_lbl, "steps": step, "wall_s": round(train_time, 2),
        "ms_per_step": round(1000.0 * train_time / max(1, step), 2),
        "tok_per_sec": round((step * B_EXP1 * cfg_exp1.seq_len) / max(1e-6, train_time), 1),
        "peak_vram_mb": round(peak_mb, 1), "final_val": final_val, "checkpoints": ckpts,
    }
    print(f"  [seed={seed} | {opt_kind.upper():5s}-FAST] st={step:4d} | {res['ms_per_step']:6.2f} ms/st | {res['tok_per_sec']:8,.0f} tok/s | VRAM={peak_mb:5.0f}MB | st500={ckpts.get('500',{}).get('ppl')} | 120s={final_val['ppl']} ({final_val['acc']}%)")
    return res


def run_pwtp_v7_e1(seed: int, shared_init: dict, use_int8: bool = False, anchor_v062: bool = False):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev0)

    def _build():
        if anchor_v062:
            return PWTPModernLLM(
                cfg_exp1, seed=seed, device=dev0, use_fp16=True,
                lr=0.015, lr_embed=0.002, momentum=0.95, weight_decay=0.01,
                rank=32, lam_woodbury=1.0, lam_gn=0.30, lam_gn_lm=0.35, polar_mode="jordan_3ns",
                use_woodbury=True, sketch_every=24, inv_refresh=8, chol_refresh=32,
                lookahead_k=6, lookahead_alpha=0.5, ce_chunk_tokens=1024, shared_init=shared_init,
            )
        m_loc = PWTPModernLLMv07(
            cfg_exp1, seed=seed, device=dev0, use_fp16=True, use_triton=True,
            use_dual_stream=True, use_int8_credit=use_int8, adaptive_refresh=True,
            lr=0.015, lr_embed=0.002, momentum=0.95, weight_decay=0.01,
            rank=32, lam_woodbury=1.0, lam_gn=0.30, lam_gn_lm=0.35, ns_iters=3,
            use_woodbury=True, sketch_every=24, inv_refresh=8, chol_refresh=32,
            lookahead_k=6, lookahead_alpha=0.5, ce_chunk_tokens=1024, shared_init=shared_init,
        )
        apply_verified_triton_flags(m_loc, True)
        return m_loc

    # 3-step warmup (compiles Triton kernels cleanly outside timed loop!)
    mw = _build()
    rw = torch.Generator().manual_seed(1000 + seed)
    for _ in range(3):
        xw, yw = sample_batch(train_A, B_EXP1, cfg_exp1.seq_len, rw, dev0)
        mw.train_batch(xw, yw, lr_scale=0.05)
    torch.cuda.synchronize(dev0)
    del mw; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev0)

    model = _build()
    arm_lbl = "0-BP PWTP-LLM v0.6.2 (anchor)" if anchor_v062 else ("0-BP PWTP-LLM v0.7.0 Turbo+INT8" if use_int8 else "0-BP PWTP-LLM v0.7.0 Turbo")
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
            ckpts[str(step)] = {**val_m, "wall_s": round(train_time, 2), "cos_mean": round(ci["blocks_mean"], 4), "cos_max": round(ci["blocks_max"], 4)}

    final_val = eval_fixed_val(model, val_A, B_EXP1, cfg_exp1.seq_len, 32, dev0, is_pwtp=True, return_blocks=True)
    ci_end = model.mean_credit_cosine()
    max_cos_seen = max(max_cos_seen, ci_end["blocks_max"])
    peak_mb = torch.cuda.max_memory_allocated(dev0) / (1024 ** 2)
    del model; torch.cuda.empty_cache()
    res = {
        "seed": seed, "arm": arm_lbl, "steps": step, "wall_s": round(train_time, 2),
        "ms_per_step": round(1000.0 * train_time / max(1, step), 2),
        "tok_per_sec": round((step * B_EXP1 * cfg_exp1.seq_len) / max(1e-6, train_time), 1),
        "peak_vram_mb": round(peak_mb, 1), "final_val": final_val,
        "credit_cosine": {k: round(v, 4) for k, v in ci_end.items()},
        "max_blocks_cos_observed": round(max_cos_seen, 4), "checkpoints": ckpts,
    }
    tag = "v0.6.2" if anchor_v062 else ("v0.7+I8" if use_int8 else "v0.7.0 ")
    print(f"  [seed={seed} | PWTP {tag}] st={step:4d} | {res['ms_per_step']:6.2f} ms/st | {res['tok_per_sec']:8,.0f} tok/s | VRAM={peak_mb:5.0f}MB | st500={ckpts.get('500',{}).get('ppl')} | 120s={final_val['ppl']} ({final_val['acc']}%) | cos_max={max_cos_seen:.4f}")
    return res


print(f"=== EXP 1: 3-SEED 33.5M GPU SHOWDOWN ({WALL_SEC}s/arm, FAIR FAST SDPA+BATCHED BASELINES) ===")
exp1_per_seed = {"pwtp_v07": [], "muon_fast": [], "adamw_fast": []}
exp1_anchors_s42 = {}

for s in SEEDS_E1:
    print(f"\\n--- SEED {s} ---")
    sh_s = make_shared_modern_llm_init(cfg_exp1, seed=s)
    exp1_per_seed["adamw_fast"].append(run_torch_fast_e1("adamw", s, sh_s))
    exp1_per_seed["muon_fast"].append(run_torch_fast_e1("muon", s, sh_s))
    exp1_per_seed["pwtp_v07"].append(run_pwtp_v7_e1(s, sh_s, use_int8=False, anchor_v062=False))
    if s == 42:
        exp1_anchors_s42["pwtp_v062"] = run_pwtp_v7_e1(s, sh_s, use_int8=False, anchor_v062=True)
        if INT8_STATUS.get("ok", False):
            exp1_anchors_s42["pwtp_v07_int8"] = run_pwtp_v7_e1(s, sh_s, use_int8=True, anchor_v062=False)
    del sh_s; torch.cuda.empty_cache()


def agg_arm(rows):
    def _ms(vals):
        a = np.asarray(vals, dtype=np.float64)
        return {"mean": round(float(a.mean()), 3), "std": round(float(a.std(ddof=1)), 3)}
    agg = {
        "arm": rows[0]["arm"],
        "steps": _ms([r["steps"] for r in rows]),
        "ms_per_step": _ms([r["ms_per_step"] for r in rows]),
        "tok_per_sec": _ms([r["tok_per_sec"] for r in rows]),
        "peak_vram_mb": _ms([r["peak_vram_mb"] for r in rows]),
        "final_ppl": _ms([r["final_val"]["ppl"] for r in rows]),
        "final_acc": _ms([r["final_val"]["acc"] for r in rows]),
        "st500_ppl": _ms([r["checkpoints"]["500"]["ppl"] for r in rows]),
        "st500_acc": _ms([r["checkpoints"]["500"]["acc"] for r in rows]),
    }
    if "max_blocks_cos_observed" in rows[0]:
        agg["cos_mean_end"] = _ms([r["credit_cosine"]["blocks_mean"] for r in rows])
        agg["cos_max_all_seeds"] = round(max(r["max_blocks_cos_observed"] for r in rows), 4)
    return agg


exp1_agg = {k: agg_arm(v) for k, v in exp1_per_seed.items()}


def _collect_blk(rows, where: str):
    ol, oa = [], []
    for r in rows:
        src = r["final_val"] if where == "final" else r["checkpoints"]["500"]
        ol.extend(src["block_losses"]); oa.extend(src["block_accs"])
    return ol, oa


pw_fl, pw_fa = _collect_blk(exp1_per_seed["pwtp_v07"], "final")
ad_fl, ad_fa = _collect_blk(exp1_per_seed["adamw_fast"], "final")
mu_fl, mu_fa = _collect_blk(exp1_per_seed["muon_fast"], "final")
pw_5l, pw_5a = _collect_blk(exp1_per_seed["pwtp_v07"], "500")
ad_5l, ad_5a = _collect_blk(exp1_per_seed["adamw_fast"], "500")
mu_5l, mu_5a = _collect_blk(exp1_per_seed["muon_fast"], "500")

exp1_paired = {
    "v07_vs_adamw_fast_120s": {
        "pwtp_wins_seeds": sum(a["final_val"]["ppl"] < b["final_val"]["ppl"] for a, b in zip(exp1_per_seed["pwtp_v07"], exp1_per_seed["adamw_fast"])),
        "block_bootstrap_ppl": paired_ppl_bootstrap(pw_fl, ad_fl),
        "block_bootstrap_acc_pp": paired_bootstrap_stats([a - b for a, b in zip(pw_fa, ad_fa)]),
    },
    "v07_vs_adamw_fast_st500": {
        "pwtp_wins_seeds": sum(a["checkpoints"]["500"]["ppl"] < b["checkpoints"]["500"]["ppl"] for a, b in zip(exp1_per_seed["pwtp_v07"], exp1_per_seed["adamw_fast"])),
        "block_bootstrap_ppl": paired_ppl_bootstrap(pw_5l, ad_5l),
        "block_bootstrap_acc_pp": paired_bootstrap_stats([a - b for a, b in zip(pw_5a, ad_5a)]),
    },
    "v07_vs_muon_fast_120s": {
        "pwtp_wins_seeds": sum(a["final_val"]["ppl"] < b["final_val"]["ppl"] for a, b in zip(exp1_per_seed["pwtp_v07"], exp1_per_seed["muon_fast"])),
        "block_bootstrap_ppl": paired_ppl_bootstrap(pw_fl, mu_fl),
        "block_bootstrap_acc_pp": paired_bootstrap_stats([a - b for a, b in zip(pw_fa, mu_fa)]),
    },
}

def _strip_blocks(r):
    out = {k: v for k, v in r.items() if k not in ("final_val", "checkpoints")}
    out["final_val"] = {k: v for k, v in r["final_val"].items() if not k.startswith("block_")}
    out["checkpoints"] = {ck: {k: v for k, v in cv.items() if not k.startswith("block_")} for ck, cv in r["checkpoints"].items()}
    return out

exp1_summary = {
    "seeds": SEEDS_E1, "wall_sec": WALL_SEC,
    "aggregate": exp1_agg, "paired_stats": exp1_paired,
    "seed42_anchors": {k: _strip_blocks(v) for k, v in exp1_anchors_s42.items()},
    "per_seed": {k: [_strip_blocks(r) for r in v] for k, v in exp1_per_seed.items()},
}
Path("/kaggle/working/pwtp_v07_ckpt_exp1.json").write_text(json.dumps(exp1_summary, indent=2), encoding="utf-8")

print("\\n=== EXP 1 (3-SEED) SUMMARY ===")
for k in ["pwtp_v07", "muon_fast", "adamw_fast"]:
    a = exp1_agg[k]
    print(f"  {a['arm']:36s} | {a['ms_per_step']['mean']:6.2f} ms/st | {a['tok_per_sec']['mean']:8,.0f} tok/s | st500={a['st500_ppl']['mean']:5.2f} | 120s={a['final_ppl']['mean']:5.2f}+-{a['final_ppl']['std']:.2f} ({a['final_acc']['mean']:.2f}%) | VRAM={a['peak_vram_mb']['mean']:.0f}MB")
v6_ms = exp1_anchors_s42["pwtp_v062"]["ms_per_step"]
v7_ms = exp1_per_seed["pwtp_v07"][0]["ms_per_step"]
print(f"  Direct Seed-42 Speedup: PWTP v0.6.2 ({v6_ms:.2f} ms/st) -> v0.7.0 Turbo ({v7_ms:.2f} ms/st) = {v6_ms/v7_ms:.2f}x faster!")
print("  Paired v0.7.0 vs AdamW-Fast (120s):", exp1_paired["v07_vs_adamw_fast_120s"]["block_bootstrap_ppl"])
print("  Paired v0.7.0 vs AdamW-Fast (st500):", exp1_paired["v07_vs_adamw_fast_st500"]["block_bootstrap_ppl"])"""
        ),
        _code(
            """# Cell 7: EXPERIMENT 2 — 64.28M 12-Layer Head-to-Head on 2x NVIDIA T4 (1,000 steps = 8.19M BPE tokens)
cfg_64m = ModernLLMConfig(
    vocab_size=VOCAB_SIZE, seq_len=256, d_model=512, n_heads=8, n_kv_heads=8,
    d_ff=1408, n_layers=12, tie_embeddings=True, group_size=128,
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
def generate_torch(model: TorchModernLLMFast, prompt_ids: torch.Tensor, max_new_tokens: int = 80):
    idx = prompt_ids.to(dev0).unsqueeze(0)
    for _ in range(max_new_tokens):
        ctx = idx[:, -model.cfg.seq_len :]
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(ctx)[:, -1, :].float()
        logits = logits / 0.75
        v, _ = torch.topk(logits, 40)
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


def run_64m_pwtp_v07():
    reset_all_gpu_peaks()
    def _mk():
        m_loc = PWTPModernLLMv07(
            cfg_64m, seed=2026, device="cuda:0", use_fp16=True, use_triton=True,
            use_dual_stream=True, use_int8_credit=False, adaptive_refresh=True,
            lr=0.015, lr_embed=0.002, momentum=0.95, weight_decay=0.01,
            rank=32, lam_woodbury=1.0, lam_gn=0.30, lam_gn_lm=0.35, ns_iters=3,
            use_woodbury=True, sketch_every=24, inv_refresh=8, chol_refresh=32,
            lookahead_k=6, lookahead_alpha=0.5, ce_chunk_tokens=1024, shared_init=shared_64m,
        )
        apply_verified_triton_flags(m_loc, True)
        return m_loc

    # Measure 1x vs 2x T4 scaling on throwaway warmup
    mw = _mk()
    rng_sc = torch.Generator().manual_seed(555)
    for _ in range(3):
        x1, y1 = sample_batch(train_A, 16, cfg_64m.seq_len, rng_sc, dev0)
        mw.train_batch(x1, y1, lr_scale=0.001)
    torch.cuda.synchronize(dev0)
    t1 = time.perf_counter()
    for _ in range(10):
        x1, y1 = sample_batch(train_A, 16, cfg_64m.seq_len, rng_sc, dev0)
        mw.train_batch(x1, y1, lr_scale=0.001)
    torch.cuda.synchronize(dev0)
    toks_1g = (10 * 16 * cfg_64m.seq_len) / (time.perf_counter() - t1)

    toks_2g = toks_1g
    if use_2gpu:
        dp_w = DataParallelPWTP2GPUv07(mw, secondary_device="cuda:1")
        apply_verified_triton_flags(dp_w.m1, True)
        for _ in range(2):
            xw2, yw2 = sample_batch(train_A, B_GLOBAL_64, cfg_64m.seq_len, rng_sc, torch.device("cpu"))
            dp_w.train_batch(xw2, yw2, lr_scale=0.001)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        for _ in range(10):
            x2, y2 = sample_batch(train_A, B_GLOBAL_64, cfg_64m.seq_len, rng_sc, torch.device("cpu"))
            dp_w.train_batch(x2, y2, lr_scale=0.001)
        torch.cuda.synchronize()
        toks_2g = (10 * B_GLOBAL_64 * cfg_64m.seq_len) / (time.perf_counter() - t2)
        dp_w.close(); del dp_w
    del mw; reset_all_gpu_peaks()

    # Clean 1,000-step run from byte-identical shared_64m!
    m = _mk()
    dp = DataParallelPWTP2GPUv07(m, secondary_device="cuda:1") if use_2gpu else None
    if dp is not None:
        apply_verified_triton_flags(dp.m1, True)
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
                "cos_mean": round(ci["blocks_mean"], 4), "cos_max": round(ci["blocks_max"], 4), "cos_lm": round(ci["lm_head"], 4),
            }
            if st == N_STEPS_64M:
                final_blocks = (vm["block_losses"], vm["block_accs"])
            hist.append(row)
            print(f"  [64.3M 0-BP PWTP v0.7] st={st:4d} | t={train_s:5.1f}s | val_ppl={vm['ppl']:6.2f} | acc={vm['acc']:5.2f}% | cos_max={ci['blocks_max']:.4f}")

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
        "arm": "0-BP PWTP-LLM v0.7.0 Turbo (2x T4)",
        "params": m.param_count(), "use_2gpu": use_2gpu, "global_batch": B_GLOBAL_64,
        "train_wall_s": round(train_s, 2), "ms_per_step": round(1000.0 * train_s / N_STEPS_64M, 2),
        "tok_per_sec_1gpu": round(toks_1g, 1), "tok_per_sec_2gpu": round(toks_2g, 1),
        "gpu_scaling_x": round(toks_2g / max(1e-6, toks_1g), 2),
        "peak_vram": peaks, "max_blocks_cos_observed": round(max_cos_seen, 4),
        "cos_cap_0975_passed": bool(max_cos_seen <= 0.975), "history": hist, "samples": samples,
    }
    del m, dp; reset_all_gpu_peaks()
    return res, final_blocks


def run_64m_torch_fast(opt_kind: str):
    reset_all_gpu_peaks()
    mw = TorchModernLLMFast(cfg_64m, seed=2026, shared_init=shared_64m, use_sdpa=True).to(dev0)
    if opt_kind == "adamw":
        ow = make_fast_adamw(mw.parameters(), 1.5e-3)
    else:
        mp = [p for n, p in mw.named_parameters() if p.ndim == 2 and "tok_emb" not in n and "lm_head" not in n]
        mids = {id(p) for p in mp}
        ap = [p for p in mw.parameters() if id(p) not in mids]
        ow = OfficialGPUMuonFast(mp, ap, lr_muon=0.015, lr_adam=0.002, momentum=0.95, weight_decay=0.01, ns_steps=5, batched=True)
    sw = torch.amp.GradScaler("cuda")
    rng_sc = torch.Generator().manual_seed(555)
    for _ in range(3):
        x1, y1 = sample_batch(train_A, 16, cfg_64m.seq_len, rng_sc, dev0)
        ow.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lw = F.cross_entropy(mw(x1).view(-1, VOCAB_SIZE), y1.view(-1))
        sw.scale(lw).backward(); sw.step(ow); sw.update()
    torch.cuda.synchronize(dev0)
    t1 = time.perf_counter()
    for _ in range(10):
        x1, y1 = sample_batch(train_A, 16, cfg_64m.seq_len, rng_sc, dev0)
        ow.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lw = F.cross_entropy(mw(x1).view(-1, VOCAB_SIZE), y1.view(-1))
        sw.scale(lw).backward(); sw.unscale_(ow)
        torch.nn.utils.clip_grad_norm_(mw.parameters(), 1.0)
        sw.step(ow); sw.update()
    torch.cuda.synchronize(dev0)
    toks_1g = (10 * 16 * cfg_64m.seq_len) / (time.perf_counter() - t1)

    toks_2g = toks_1g
    if use_2gpu:
        dp_w = DataParallelTorch2GPUFast(mw, secondary_device="cuda:1", use_amp=True)
        for _ in range(2):
            xw2, yw2 = sample_batch(train_A, B_GLOBAL_64, cfg_64m.seq_len, rng_sc, torch.device("cpu"))
            dp_w.train_batch(xw2, yw2, ow, scaler=sw, lookahead=None, max_grad_norm=1.0)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        for _ in range(10):
            x2, y2 = sample_batch(train_A, B_GLOBAL_64, cfg_64m.seq_len, rng_sc, torch.device("cpu"))
            dp_w.train_batch(x2, y2, ow, scaler=sw, lookahead=None, max_grad_norm=1.0)
        torch.cuda.synchronize()
        toks_2g = (10 * B_GLOBAL_64 * cfg_64m.seq_len) / (time.perf_counter() - t2)
        dp_w.close(); del dp_w
    del mw, ow, sw; reset_all_gpu_peaks()

    m = TorchModernLLMFast(cfg_64m, seed=2026, shared_init=shared_64m, use_sdpa=True).to(dev0)
    if opt_kind == "adamw":
        opt = make_fast_adamw(m.parameters(), 1.5e-3)
        arm_lbl = "Backprop-AdamW(Fused+SDPA) (2x T4)"
    else:
        mp = [p for n, p in m.named_parameters() if p.ndim == 2 and "tok_emb" not in n and "lm_head" not in n]
        mids = {id(p) for p in mp}
        ap = [p for p in m.parameters() if id(p) not in mids]
        opt = OfficialGPUMuonFast(mp, ap, lr_muon=0.015, lr_adam=0.002, momentum=0.95, weight_decay=0.01, ns_steps=5, batched=True)
        arm_lbl = "Backprop-Muon5NS(Batched+SDPA) (2x T4)"
    la = TorchLookahead(m, k=6, alpha=0.5)
    scaler = torch.amp.GradScaler("cuda")
    dp = DataParallelTorch2GPUFast(m, secondary_device="cuda:1", use_amp=True) if use_2gpu else None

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
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt); scaler.update(); la.maybe_sync()
            torch.cuda.synchronize(dev0)
            train_s += time.perf_counter() - ts

        if st in CKPT_64:
            vm = eval_fixed_val(m, val_A, 16, cfg_64m.seq_len, 32 if st == N_STEPS_64M else 24, dev0, is_pwtp=False, return_blocks=(st == N_STEPS_64M))
            row = {"step": st, "tokens": st * B_GLOBAL_64 * cfg_64m.seq_len, "elapsed_s": round(train_s, 1), "loss": vm["loss"], "ppl": vm["ppl"], "acc": vm["acc"]}
            if st == N_STEPS_64M:
                final_blocks = (vm["block_losses"], vm["block_accs"])
            hist.append(row)
            print(f"  [64.3M BP-{opt_kind.upper():5s}-FAST] st={st:4d} | t={train_s:5.1f}s | val_ppl={vm['ppl']:6.2f} | acc={vm['acc']:5.2f}%")

    if dp is not None:
        dp.close()
    peaks = read_all_gpu_peaks()
    samples = []
    torch.manual_seed(42)
    for pr in PROMPTS_64:
        pids = torch.tensor(enc.encode_ordinary(pr), dtype=torch.long)
        out_ids = generate_torch(m, pids, max_new_tokens=80)[0].tolist()
        samples.append({"prompt": pr, "generated": enc.decode(out_ids)})
    res = {
        "arm": arm_lbl, "params": m.param_count(), "use_2gpu": use_2gpu, "global_batch": B_GLOBAL_64,
        "train_wall_s": round(train_s, 2), "ms_per_step": round(1000.0 * train_s / N_STEPS_64M, 2),
        "tok_per_sec_1gpu": round(toks_1g, 1), "tok_per_sec_2gpu": round(toks_2g, 1),
        "gpu_scaling_x": round(toks_2g / max(1e-6, toks_1g), 2),
        "peak_vram": peaks, "history": hist, "samples": samples,
    }
    del m, opt, la, scaler, dp; reset_all_gpu_peaks()
    return res, final_blocks


print(f"=== EXP 2: 64.28M 12-LAYER TURBO HEAD-TO-HEAD ON 2x T4 ({N_STEPS_64M} steps = {N_STEPS_64M*B_GLOBAL_64*256/1e6:.2f}M tokens) ===")
res64_pwtp, blk64_pwtp = run_64m_pwtp_v07()
res64_adamw, blk64_adamw = run_64m_torch_fast("adamw")
res64_muon, blk64_muon = run_64m_torch_fast("muon")

exp2_paired = {
    "v07_vs_adamw_fast_st1000": {
        "block_bootstrap_ppl": paired_ppl_bootstrap(blk64_pwtp[0], blk64_adamw[0]),
        "block_bootstrap_acc_pp": paired_bootstrap_stats([a - b for a, b in zip(blk64_pwtp[1], blk64_adamw[1])]),
    },
    "v07_vs_muon_fast_st1000": {
        "block_bootstrap_ppl": paired_ppl_bootstrap(blk64_pwtp[0], blk64_muon[0]),
        "block_bootstrap_acc_pp": paired_bootstrap_stats([a - b for a, b in zip(blk64_pwtp[1], blk64_muon[1])]),
    },
}
exp2_summary = {
    "config": vars(cfg_64m), "steps": N_STEPS_64M, "tokens_total": N_STEPS_64M * B_GLOBAL_64 * cfg_64m.seq_len,
    "arms": [res64_pwtp, res64_muon, res64_adamw], "paired_stats": exp2_paired,
}

print("\\n--- EXP 2 (64.28M 2x T4 TURBO) SUMMARY ---")
for a in exp2_summary["arms"]:
    fin = a["history"][-1]
    extra = f" | cos_max={a['max_blocks_cos_observed']:.4f}" if "max_blocks_cos_observed" in a else ""
    print(f"  {a['arm']:40s} | PPL={fin['ppl']:6.2f} ({fin['acc']:5.2f}%) | wall={a['train_wall_s']:5.1f}s ({a['ms_per_step']:5.1f}ms/st) | 2xT4={a['tok_per_sec_2gpu']:,.0f} tok/s ({a['gpu_scaling_x']}x) | VRAM0={a['peak_vram']['gpu0_mb']:.0f}MB{extra}")"""
        ),
        _code(
            """# Cell 8: Save Full Audit JSON & Crisp 4-Panel Turbo-GPU Publication Figure
import matplotlib.pyplot as plt

out_json = Path("/kaggle/working/pwtp_v07_turbo_kaggle_2xt4.json")
full_report = {
    "version": "PWTP-LLM v0.7.0 Turbo-GPU",
    "hardware": gpu_info,
    "preflight": {
        "triton_status": TRITON_STATUS,
        "triton_flags_enabled": TRITON_FLAGS,
        "int8_imma_status": INT8_STATUS,
        "fwd_diff_v7": _fwd_diff_v7,
        "fwd_diff_sdpa": _fwd_diff_sdpa,
        "zero_autograd_verified": True,
    },
    "exp0_gpu_micro_profiler": exp0_rows,
    "exp1_33m_3seed_fair_fast": exp1_summary,
    "exp2_64m_2xt4_fair_fast": exp2_summary,
}
out_json.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
print(f"Saved full v0.7.0 Turbo audit JSON -> {out_json} ({out_json.stat().st_size:,} bytes)")

fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.4), dpi=180)
fig.patch.set_facecolor("white")
C_TEAL, C_NAVY, C_AMBER, C_MINT, C_GRAY = "#0D5C5C", "#1B4F72", "#B9770E", "#2A9D8F", "#64748B"

# Panel A: Exp 0 Step Latency (ms/step) — v0.6.2 -> v0.7.0 Turbo vs Fair Fast Backprop
ax = axes[0, 0]
lbls0 = [r["label"].replace(" (fair fast)", "\\n(fair fast)").replace(" (v0.6.2 eager)", "\\n(v0.6.2 eager)").replace(" (Full Triton+3D)", "\\n(Full Triton+3D)").replace(" (3D-Stack+DualStream)", "\\n(3D+Stream)") for r in exp0_rows]
ms0 = [r["ms_per_step"] for r in exp0_rows]
cols0 = [C_TEAL if "v0.7.0 Turbo (" in r["label"] else (C_MINT if "v0.7.0" in r["label"] else (C_GRAY if "v0.6.2" in r["label"] else (C_NAVY if "Muon" in r["label"] else C_AMBER))) for r in exp0_rows]
y0 = np.arange(len(exp0_rows))
bars0 = ax.barh(y0, ms0, color=cols0, edgecolor="black", lw=0.6)
ax.invert_yaxis()
for rect, v in zip(bars0, ms0):
    ax.text(v + 3.0, rect.get_y() + rect.get_height()/2, f"{v:.1f} ms", va="center", fontsize=8, fontweight="bold")
ax.set_yticks(y0); ax.set_yticklabels(lbls0, fontsize=7.5)
ax.set_xlabel("Milliseconds per Step (lower is faster)")
ax.set_title("A. Exp 0: 33.5M T4 Step Latency Ladder (v0.6.2 -> v0.7.0 vs Fast BP)", fontweight="bold")
ax.grid(axis="x", alpha=0.25)

# Panel B: Exp 1 (33.5M, 3-Seed Wall-Clock 120s & st=500 PPL)
ax = axes[0, 1]
keys1 = ["pwtp_v07", "muon_fast", "adamw_fast"]
names1 = ["0-BP PWTP\\nv0.7.0 Turbo", "BP Muon-5NS\\n(Batched+SDPA)", "BP AdamW\\n(Fused+SDPA)"]
x1 = np.arange(3); w = 0.34
m500 = [exp1_agg[k]["st500_ppl"]["mean"] for k in keys1]
s500 = [exp1_agg[k]["st500_ppl"]["std"] for k in keys1]
m120 = [exp1_agg[k]["final_ppl"]["mean"] for k in keys1]
s120 = [exp1_agg[k]["final_ppl"]["std"] for k in keys1]
b1 = ax.bar(x1 - w/2, m500, w, yerr=s500, capsize=4, color=[C_TEAL, C_NAVY, C_AMBER], alpha=0.6, label="Equal Steps (st=500)")
b2 = ax.bar(x1 + w/2, m120, w, yerr=s120, capsize=4, color=[C_TEAL, C_NAVY, C_AMBER], edgecolor="black", lw=0.8, label="Equal Wall-Clock (120s)")
for rect, v in zip(b1, m500): ax.text(rect.get_x()+rect.get_width()/2, v+0.3, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
for rect, v in zip(b2, m120): ax.text(rect.get_x()+rect.get_width()/2, v+0.3, f"{v:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
ax.set_xticks(x1); ax.set_xticklabels(names1)
ax.set_ylabel("Validation Perplexity (lower better)")
ax.set_title("B. Exp 1: 33.5M 3-Seed Fair Fast GPU Parity (cuda:0)", fontweight="bold")
ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8)

# Panel C: Exp 2 (64.28M 12-Layer vs Wall-Clock Time on 2x T4!)
ax = axes[1, 0]
for arm, col, mk in zip(exp2_summary["arms"], [C_TEAL, C_NAVY, C_AMBER], ["s", "o", "^"]):
    xs = [r["elapsed_s"] for r in arm["history"]]
    ys = [r["ppl"] for r in arm["history"]]
    fin = arm["history"][-1]
    lbl = f"{arm['arm'].replace(' (2x T4)', '')}\\n({fin['ppl']:.2f} PPL in {arm['train_wall_s']:.0f}s, {arm['peak_vram']['gpu0_mb']/1024:.1f}GB)"
    ax.plot(xs, ys, marker=mk, lw=2.3, color=col, label=lbl)
ax.set_xlabel("2x NVIDIA T4 Training Wall-Clock Time (seconds)")
ax.set_ylabel("Validation Perplexity (lower better)")
ax.set_title(f"C. Exp 2: 64.3M 12L Wall-Clock Convergence on 2x T4 (cos_max={res64_pwtp['max_blocks_cos_observed']:.3f})", fontweight="bold")
ax.grid(alpha=0.25); ax.legend(fontsize=7.5)

# Panel D: 64.3M 1x vs 2x T4 Throughput (k tok/s) & Peak VRAM
ax = axes[1, 1]
arms_l = ["0-BP PWTP\\nv0.7.0 Turbo", "BP Muon-5NS\\n(Batched+SDPA)", "BP AdamW\\n(Fused+SDPA)"]
t1_v = [a["tok_per_sec_1gpu"]/1000.0 for a in exp2_summary["arms"]]
t2_v = [a["tok_per_sec_2gpu"]/1000.0 for a in exp2_summary["arms"]]
x4 = np.arange(3)
ax.bar(x4 - 0.18, t1_v, 0.34, color=[C_TEAL, C_NAVY, C_AMBER], alpha=0.55, label="1x T4 (k tok/s)")
b2t = ax.bar(x4 + 0.18, t2_v, 0.34, color=[C_TEAL, C_NAVY, C_AMBER], edgecolor="black", lw=0.8, label="2x T4 (k tok/s)")
for rect, a in zip(b2t, exp2_summary["arms"]):
    ax.text(rect.get_x()+rect.get_width()/2, rect.get_height()+0.5, f"{a['tok_per_sec_2gpu']/1000:.1f}k\\n({a['gpu_scaling_x']}x)", ha="center", va="bottom", fontsize=8, fontweight="bold")
ax.set_xticks(x4); ax.set_xticklabels(arms_l)
ax.set_ylabel("Throughput (Thousands of BPE tok/s)")
ax.set_title("D. 64.3M Scaling: 1x vs 2x NVIDIA T4 Throughput (v0.7.0 Turbo)", fontweight="bold")
ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8)

plt.tight_layout()
fig_path = Path("/kaggle/working/pwtp_v07_turbo_results.png")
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
