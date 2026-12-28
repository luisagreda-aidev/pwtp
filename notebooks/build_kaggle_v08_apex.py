"""Generate self-contained Kaggle 2x T4 `PWTP-LLM v0.8.0 Apex-GPU` showdown notebook.

Tests ALL 4 architectural & systems fixes identified from `v0.7.0`:
  1. Adaptive-Lambda Group-GN (`cos_target=0.945`, hard cap `<= 0.960 < 0.975`) eliminating `cos_lm=0.8001` collapse
  2. True Non-Stationary Minimax Polar Express (`pe_4ns`) + fast 1-step Hotelling-Schultz refresh
  3. Fused Triton `AdamW + FP16 Shadow Copy` kernel + Tied Zero-Copy Embedding Accumulation + `ce_chunk=2048`
  4. Zero-Autograd Triton Flash-Credit Attention (`O(T)` VRAM) + FP32-Verified Triton RoPE

Includes:
  - Exp 0: 33.5M GPU Micro-Profiler (`v0.7.0` -> `v0.8.0` vs fair fast SDPA Backprop AdamW & Muon-5NS)
  - Exp 1: 3-Seed 33.5M 120s Wall-Clock Showdown (`v0.8.0` vs `Muon-5NS(Batched+SDPA)` vs `AdamW(Fused+SDPA)`)
  - Exp 2A: 64.28M 12L Equal-Wall-Clock (240s) Showdown on `2x T4`
  - Exp 2B: 124.2M GPT-2 Small (`12L, D=768, H=12, D_ff=2048`) Showdown on `2x T4` (300 steps)
  - Exp 2C: 124.2M `T=512` Long-Context VRAM & Max-Batch OOM Boundary Audit on `15.6 GB` T4
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_CREDIT = ROOT / "src" / "wtp" / "exp_tf_credit.py"
SRC_V06 = ROOT / "src" / "wtp" / "pwtp_llm_gpu.py"
SRC_V07 = ROOT / "src" / "wtp" / "pwtp_llm_gpu_v07.py"
SRC_V08 = ROOT / "src" / "wtp" / "pwtp_llm_gpu_v08.py"
OUT_NB = ROOT / "notebooks" / "pwtp_v08_kaggle_2xt4.ipynb"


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


def extract_all_engines() -> str:
    txt_c = SRC_CREDIT.read_text(encoding="utf-8")
    polar_code = txt_c[txt_c.index("_POLAR_COEFFS:") : txt_c.index("@torch.no_grad()\ndef _rescale_gn_batch")].strip()

    txt_v6 = SRC_V06.read_text(encoding="utf-8")
    imp_v6 = "from .exp_tf_credit import polar_express_optimal"
    assert imp_v6 in txt_v6
    v6_code = txt_v6.replace(imp_v6, "# --- Embedded Polar Express ---\n" + polar_code)

    txt_v7 = SRC_V07.read_text(encoding="utf-8")
    s7 = txt_v7.index("from .pwtp_llm_gpu import (")
    e7 = txt_v7.index(")", s7) + 1
    v7_code = txt_v7[txt_v7.index("import concurrent.futures") : s7] + txt_v7[e7:]

    txt_v8 = SRC_V08.read_text(encoding="utf-8")
    s8_a = txt_v8.index("from .pwtp_llm_gpu import (")
    e8_a = txt_v8.index(")", s8_a) + 1
    s8_b = txt_v8.index("from .pwtp_llm_gpu_v07 import (")
    e8_b = txt_v8.index(")", s8_b) + 1
    v8_code = txt_v8[txt_v8.index("import concurrent.futures") : s8_a] + txt_v8[e8_b:]

    return (
        v6_code
        + "\n\n# " + "=" * 77 + "\n# PWTP-LLM v0.7.0 TURBO-GPU ENGINE\n# " + "=" * 77 + "\n" + v7_code
        + "\n\n# " + "=" * 77 + "\n# PWTP-LLM v0.8.0 APEX-GPU ENGINE\n# " + "=" * 77 + "\n" + v8_code
    )


def build_notebook() -> None:
    engines_code = extract_all_engines()

    cells = [
        _md(
            r"""# PWTP-LLM v0.8.0 Apex-GPU · Closing the Muon Wall-Clock Gap & 123.6M GPT-2 Small on 2× T4

**Author:** Luis Eduardo Agreda Gonzalez (Independent Researcher, Caracas, Venezuela · ORCID: `0009-0005-0761-9337`)
**Preprint Lineage:** Polar-Woodbury Target Propagation (`Concept DOI: 10.5281/zenodo.25641480` · `v0.6.2 DOI: 10.5281/zenodo.25701727`)

### Four Engineering & Mathematical Breakthroughs in `v0.8.0` (100% `@torch.no_grad()`, `0 loss.backward()`)
1. **Adaptive-$\lambda$ Group-GN (`cos_target = 0.945`, hard ceiling `<= 0.960 < 0.975`):** Exact Gram-only cosine controller eliminating the `cos_lm = 0.8001` Zipf plunge and boosting hidden alignment from `0.860` to `0.945` with zero extra `W` matmuls.
2. **True Non-Stationary Minimax Polar Express (`pe_4ns`, Amsel et al. 2025) + Crisp `hs_steps=1` Refresh:** Surpasses Muon's `jordan_5ns` orthogonalization accuracy in 4 FP16 `bmm` iterations while removing `v0.7.0`'s `+0.24` PPL staleness penalty.
3. **Fused Triton `AdamW + FP16 Shadow Copy` + Tied Zero-Copy Embedding Buffer + `ce_chunk=2048`:** Cuts `50,257`-vocab embedding HBM traffic by `8×` (`opt_3d_ms: 21.9 ms -> ~6 ms`) and saves another `77–154 MB` VRAM.
4. **Zero-Autograd Triton Flash-Credit Causal Attention (`O(T)` VRAM) + FP32-Verified Triton RoPE:** Never materializes `(B, H, T, T)` attention matrices in HBM — unlocking **`124.2M` GPT-2 Small (`12L, D=768`)** and **`T=512` long-context headroom** on `2× NVIDIA T4`!"""
        ),
        _code(
            """# Cell 1: Hardware, CUDA, Triton & Dependencies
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

assert n_gpus >= 1, "Please enable Accelerator: GPU T4 x2!"
torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")

for pkg in ["tiktoken", "datasets"]:
    try:
        __import__(pkg)
    except ImportError:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
print("Environment ready!")"""
        ),
        _code(
            "# Cell 2: Self-Contained PWTP-LLM v0.6.2 + v0.7.0 + v0.8.0 Apex-GPU Engines\n"
            + engines_code
        ),
        _code(
            """# Cell 3: Fair Fast PyTorch Baselines & Strict 7-Kernel Triton GPU Preflight Audit

class TorchModernLLMFast(TorchModernLLM):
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
    def __init__(self, muon_params, adam_params, lr_muon=0.015, lr_adam=0.002, momentum=0.95, betas=(0.9, 0.95), weight_decay=0.01, ns_steps=5):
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
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            if group["kind"] == "adamw":
                b1, b2, eps = group["betas"][0], group["betas"][1], group["eps"]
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
                    bc1, bc2 = 1.0 - b1 ** st["step"], 1.0 - b2 ** st["step"]
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(st["m"], (st["v"] / bc2).sqrt_().add_(eps), value=-(lr / bc1))
            else:
                beta, ns_steps = group["momentum"], group["ns_steps"]
                buckets = {}
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.float()
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(g)
                    st["buf"].mul_(beta).add_(g)
                    upd = g.add(st["buf"], alpha=beta)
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
        return loss


class TorchLookahead:
    def __init__(self, model: nn.Module, k: int = 6, alpha: float = 0.5):
        self.k, self.alpha, self.step_count = k, alpha, 0
        seen, self.params = set(), []
        for p in model.parameters():
            if id(p) not in seen:
                seen.add(id(p)); self.params.append(p)
        self.slow = [p.detach().clone() for p in self.params]

    @torch.no_grad()
    def maybe_sync(self):
        self.step_count += 1
        if self.k > 0 and (self.step_count % self.k == 0):
            for p, s in zip(self.params, self.slow):
                s.lerp_(p, self.alpha); p.copy_(s)


class DataParallelTorch2GPUFast(DataParallelTorch2GPU):
    def __init__(self, primary: TorchModernLLMFast, secondary_device="cuda:1", use_amp=True):
        self.m0 = primary
        self.dev0 = next(primary.parameters()).device
        self.dev1 = torch.device(secondary_device)
        self.use_amp = bool(use_amp and self.dev0.type == "cuda")
        self.m1 = TorchModernLLMFast(primary.cfg, use_sdpa=primary.use_sdpa).to(self.dev1)
        self._params0, self._params1, seen = [], [], set()
        for p0, p1 in zip(self.m0.parameters(), self.m1.parameters()):
            if id(p0) not in seen:
                seen.add(id(p0)); self._params0.append(p0); self._params1.append(p1)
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
    means = arr[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    return {"n": int(n), "mean": round(float(arr.mean()), 5), "ci95": [round(float(np.percentile(means, 2.5)), 5), round(float(np.percentile(means, 97.5)), 5)], "lcb95": round(float(np.percentile(means, 5.0)), 5)}


def paired_ppl_bootstrap(loss_a_blocks, loss_b_blocks, n_boot: int = 10000, seed: int = 2026):
    a, b = np.asarray(loss_a_blocks, dtype=np.float64), np.asarray(loss_b_blocks, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    d_ppl = np.exp(a[idx].mean(axis=1)) - np.exp(b[idx].mean(axis=1))
    return {"n_blocks": int(n), "delta_ppl": round(float(math.exp(a.mean()) - math.exp(b.mean())), 4), "delta_ppl_ci95": [round(float(np.percentile(d_ppl, 2.5)), 4), round(float(np.percentile(d_ppl, 97.5)), 4)], "delta_ppl_ucb95": round(float(np.percentile(d_ppl, 95.0)), 4)}


# =============================================================================
# STRICT GPU PREFLIGHT FOR ALL 7 TRITON KERNELS + ADAPTIVE-LAM + PE_4NS + 0-AUTOGRAD
# =============================================================================
dev0 = torch.device("cuda:0")
TRITON_STATUS = {}
TRITON_FLAGS = {"ce": False, "swiglu": False, "softmax": False, "rmsnorm": False, "rope": False, "adamw": False, "flash_attn": False}
FLASH_FASTER_T256 = False

print("=== GPU PREFLIGHT: 7-KERNEL TRITON ACCURACY & SPEED AUDIT (T4 sm_75) ===")
if HAS_TRITON:
    # 1. Triton CE (C=2048!)
    try:
        z = torch.randn(2048, 50257, device=dev0, dtype=torch.float16) * 1.5
        t = torch.randint(0, 50257, (2048,), device=dev0)
        l_r, d_r = fused_chunk_ce_credit(z, t, 0.25, False)
        l_t, d_t = fused_chunk_ce_credit(z, t, 0.25, True)
        ldiff, ddiff = float((l_r - l_t).abs().item()) / 2048.0, float((d_r.float() - d_t.float()).abs().max().item())
        TRITON_FLAGS["ce"] = (ldiff < 1e-3 and ddiff < 2e-3)
        TRITON_STATUS["ce"] = {"ok": TRITON_FLAGS["ce"], "loss_diff": round(ldiff, 6), "dlog_diff": round(ddiff, 6)}
        print(f"  [1. Triton CE     ] ok={TRITON_FLAGS['ce']} | loss_diff={ldiff:.2e} dlog_diff={ddiff:.2e}")
        del z, t, l_r, d_r, l_t, d_t
    except Exception as e:
        TRITON_STATUS["ce"] = {"ok": False, "error": str(e)}; print("  [1. Triton CE] FAILED:", e)

    # 2. Triton SwiGLU
    try:
        gu = torch.randn(16, 256, 2048, device=dev0, dtype=torch.float16) * 0.5
        dh = torch.randn(16, 256, 1024, device=dev0, dtype=torch.float16) * 0.5
        df = float((fused_swiglu_fwd(gu, False).float() - fused_swiglu_fwd(gu, True).float()).abs().max().item())
        dc = float((fused_swiglu_credit(dh, gu, False).float() - fused_swiglu_credit(dh, gu, True).float()).abs().max().item())
        TRITON_FLAGS["swiglu"] = (df < 2e-3 and dc < 2e-3)
        TRITON_STATUS["swiglu"] = {"ok": TRITON_FLAGS["swiglu"], "fwd_diff": round(df, 6), "cred_diff": round(dc, 6)}
        print(f"  [2. Triton SwiGLU ] ok={TRITON_FLAGS['swiglu']} | fwd_diff={df:.2e} cred_diff={dc:.2e}")
        del gu, dh
    except Exception as e:
        TRITON_STATUS["swiglu"] = {"ok": False, "error": str(e)}; print("  [2. Triton SwiGLU] FAILED:", e)

    # 3. Triton Softmax
    try:
        sc = torch.randn(16, 6, 256, 256, device=dev0, dtype=torch.float16)
        da = torch.randn(16, 6, 256, 256, device=dev0, dtype=torch.float16)
        msk = torch.triu(torch.full((256, 256), float("-inf"), device=dev0), diagonal=1)
        ar = fused_causal_softmax_fwd(sc, msk, 0.125, False); at = fused_causal_softmax_fwd(sc, msk, 0.125, True)
        df = float((ar.float() - at.float()).abs().max().item())
        dc = float((fused_causal_softmax_credit(ar, da, 0.125, False).float() - fused_causal_softmax_credit(ar, da, 0.125, True).float()).abs().max().item())
        TRITON_FLAGS["softmax"] = (df < 2e-3 and dc < 2e-3)
        TRITON_STATUS["softmax"] = {"ok": TRITON_FLAGS["softmax"], "fwd_diff": round(df, 6), "cred_diff": round(dc, 6)}
        print(f"  [3. Triton Softmax] ok={TRITON_FLAGS['softmax']} | fwd_diff={df:.2e} cred_diff={dc:.2e}")
        del sc, da, msk, ar, at
    except Exception as e:
        TRITON_STATUS["softmax"] = {"ok": False, "error": str(e)}; print("  [3. Triton Softmax] FAILED:", e)

    # 4. Triton RMSNorm
    try:
        x = torch.randn(16, 256, 384, device=dev0, dtype=torch.float16)
        dy = torch.randn(16, 256, 384, device=dev0, dtype=torch.float16)
        g = torch.ones(384, device=dev0, dtype=torch.float32) * 1.1
        yr, irr = fused_rmsnorm_fwd(x, g, 1e-6, False); yt, irt = fused_rmsnorm_fwd(x, g, 1e-6, True)
        dxr, ggr = fused_rmsnorm_credit(dy, x, irr, g, False); dxt, ggt = fused_rmsnorm_credit(dy, x, irt, g, True)
        df = float((yr.float() - yt.float()).abs().max().item())
        dc = float((dxr.float() - dxt.float()).abs().max().item())
        dg = float((ggr - ggt).abs().max().item()) / (float(ggr.abs().max().item()) + 1e-6)
        TRITON_FLAGS["rmsnorm"] = (df < 2e-3 and dc < 5e-3 and dg < 5e-3)
        TRITON_STATUS["rmsnorm"] = {"ok": TRITON_FLAGS["rmsnorm"], "fwd_diff": round(df, 6), "dx_diff": round(dc, 6)}
        print(f"  [4. Triton RMSNorm] ok={TRITON_FLAGS['rmsnorm']} | fwd_diff={df:.2e} dx_diff={dc:.2e}")
        del x, dy, g, yr, irr, yt, irt, dxr, ggr, dxt, ggt
    except Exception as e:
        TRITON_STATUS["rmsnorm"] = {"ok": False, "error": str(e)}; print("  [4. Triton RMSNorm] FAILED:", e)

    # 5. Triton RoPE — verified against EXACT FP32 reference!
    try:
        qkv_raw = torch.randn(16, 256, 3 * 384, device=dev0, dtype=torch.float16)
        Qs = qkv_raw[:, :, :384].view(16, 256, 6, 64).transpose(1, 2)
        rc, rs = build_rope_cache(256, 64, device=dev0, dtype=torch.float16)
        qr_fp32 = apply_rope(Qs.float(), rc.float(), rs.float())
        qr_pt = fused_rope_fwd(Qs, rc, rs, False)
        qr_tr = fused_rope_fwd(Qs, rc, rs, True)
        err_tr = float((qr_fp32 - qr_tr.float()).abs().max().item())
        err_pt = float((qr_fp32 - qr_pt.float()).abs().max().item())
        o_tr = torch.empty(16, 256, 6, 64, device=dev0, dtype=torch.float16)
        o_fp32 = apply_rope_inverse(qr_tr.float(), rc.float(), rs.float()).transpose(1, 2)
        fused_rope_inv_into_btd(qr_tr, rc, rs, o_tr, True)
        err_inv = float((o_fp32 - o_tr.float()).abs().max().item())
        TRITON_FLAGS["rope"] = (err_tr <= max(3e-3, err_pt * 1.1) and err_inv <= 3e-3)
        TRITON_STATUS["rope"] = {"ok": TRITON_FLAGS["rope"], "triton_vs_fp32": round(err_tr, 6), "pt_fp16_vs_fp32": round(err_pt, 6), "inv_vs_fp32": round(err_inv, 6)}
        print(f"  [5. Triton RoPE   ] ok={TRITON_FLAGS['rope']} | Triton_vs_FP32={err_tr:.2e} (PyTorch_FP16={err_pt:.2e}) | inv={err_inv:.2e}")
        del qkv_raw, Qs, rc, rs, qr_fp32, qr_pt, qr_tr, o_tr, o_fp32
    except Exception as e:
        TRITON_STATUS["rope"] = {"ok": False, "error": str(e)}; print("  [5. Triton RoPE] FAILED:", e)

    # 6. NEW: Fused Triton AdamW + FP16 Shadow Copy (50,257 x 384!)
    try:
        p1 = torch.randn(50257, 384, device=dev0, dtype=torch.float32) * 0.02
        p2 = p1.clone()
        ph1 = p1.half(); ph2 = p2.half()
        g0 = torch.randn_like(p1) * 0.01
        o1 = _FusedTritonAdamW(p1.shape, dev0); o2 = _FusedTritonAdamW(p2.shape, dev0)
        o1.step_fused(p1, g0, 0.002, param_h=ph1, use_triton=False)
        o2.step_fused(p2, g0, 0.002, param_h=ph2, use_triton=True)
        pdiff = float((p1 - p2).abs().max().item())
        hdiff = float((ph1.float() - ph2.float()).abs().max().item())
        torch.cuda.synchronize(dev0)
        t0 = time.perf_counter()
        for _ in range(15): o1.step_fused(p1, g0, 0.002, param_h=ph1, use_triton=False)
        torch.cuda.synchronize(dev0); ms_eag = (time.perf_counter() - t0) * 1000.0 / 15.0
        t0 = time.perf_counter()
        for _ in range(15): o2.step_fused(p2, g0, 0.002, param_h=ph2, use_triton=True)
        torch.cuda.synchronize(dev0); ms_tri = (time.perf_counter() - t0) * 1000.0 / 15.0
        TRITON_FLAGS["adamw"] = (pdiff < 1e-5 and hdiff < 2e-3)
        TRITON_STATUS["adamw"] = {"ok": TRITON_FLAGS["adamw"], "p_diff": round(pdiff, 8), "eager_ms": round(ms_eag, 2), "triton_ms": round(ms_tri, 2), "speedup": round(ms_eag / max(1e-6, ms_tri), 2)}
        print(f"  [6. Triton AdamW  ] ok={TRITON_FLAGS['adamw']} | p_diff={pdiff:.2e} | Eager={ms_eag:.2f}ms -> Triton={ms_tri:.2f}ms ({ms_eag/max(1e-6,ms_tri):.2f}x)")
        del p1, p2, ph1, ph2, g0, o1, o2
    except Exception as e:
        TRITON_STATUS["adamw"] = {"ok": False, "error": str(e)}; print("  [6. Triton AdamW] FAILED:", e)

    # 7. NEW: Zero-Autograd Triton Flash-Credit Causal Attention (T=256 & T=512 accuracy + speed!)
    try:
        B_f, H_f, T_f, dh_f = 16, 6, 256, 64
        qf = torch.randn(B_f, H_f, T_f, dh_f, device=dev0, dtype=torch.float16) * 0.5
        kf = torch.randn_like(qf) * 0.5
        vf = torch.randn_like(qf) * 0.5
        duf = torch.randn_like(qf) * 0.5
        mskf = torch.triu(torch.full((T_f, T_f), float("-inf"), device=dev0), diagonal=1)
        u_ref, _, a_ref = fused_flash_attn_fwd(qf, kf, vf, mskf, 0.125, use_flash=False, use_triton_softmax=True)
        dq_r, dk_r, dv_r = fused_flash_attn_credit(qf, kf, vf, u_ref, duf, None, a_ref, 0.125, use_triton_softmax=True)
        u_fl, lse_fl, _ = fused_flash_attn_fwd(qf, kf, vf, mskf, 0.125, use_flash=True, use_triton_softmax=True)
        dq_f, dk_f, dv_f = fused_flash_attn_credit(qf, kf, vf, u_fl, duf, lse_fl, None, 0.125, use_triton_softmax=True)
        eu = float((u_ref.float() - u_fl.float()).abs().max().item())
        eq = float((dq_r.float() - dq_f.float()).abs().max().item())
        ek = float((dk_r.float() - dk_f.float()).abs().max().item())
        ev = float((dv_r.float() - dv_f.float()).abs().max().item())
        # Benchmark T=256 fwd+credit speed: Flash-Credit vs Softmax-Credit
        torch.cuda.synchronize(dev0)
        t0 = time.perf_counter()
        for _ in range(20):
            u_, _, a_ = fused_flash_attn_fwd(qf, kf, vf, mskf, 0.125, False, True)
            fused_flash_attn_credit(qf, kf, vf, u_, duf, None, a_, 0.125, True)
        torch.cuda.synchronize(dev0); ms_soft = (time.perf_counter() - t0) * 50.0
        t0 = time.perf_counter()
        for _ in range(20):
            u_, l_, _ = fused_flash_attn_fwd(qf, kf, vf, mskf, 0.125, True, True)
            fused_flash_attn_credit(qf, kf, vf, u_, duf, l_, None, 0.125, True)
        torch.cuda.synchronize(dev0); ms_flash = (time.perf_counter() - t0) * 50.0
        ok_fl = (eu < 5e-3 and eq < 5e-3 and ek < 5e-3 and ev < 5e-3)
        TRITON_FLAGS["flash_attn"] = ok_fl
        FLASH_FASTER_T256 = bool(ok_fl and ms_flash <= ms_soft * 1.02)
        TRITON_STATUS["flash_attn"] = {
            "ok": ok_fl, "u_diff": round(eu, 5), "dq_diff": round(eq, 5), "dk_diff": round(ek, 5), "dv_diff": round(ev, 5),
            "t256_softmax_ms": round(ms_soft, 3), "t256_flash_ms": round(ms_flash, 3), "flash_faster_t256": FLASH_FASTER_T256,
        }
        print(f"  [7. Triton Flash  ] ok={ok_fl} | diff(u/q/k/v)={eu:.1e}/{eq:.1e}/{ek:.1e}/{ev:.1e} | T=256 Softmax={ms_soft:.2f}ms vs Flash={ms_flash:.2f}ms (faster={FLASH_FASTER_T256})")
        del qf, kf, vf, duf, mskf, u_ref, a_ref, dq_r, dk_r, dv_r, u_fl, lse_fl, dq_f, dk_f, dv_f
    except Exception as e:
        TRITON_STATUS["flash_attn"] = {"ok": False, "error": str(e)}; print("  [7. Triton Flash] FAILED:", e)

# 8. End-to-End 0-Autograd + 125M Adaptive-Lambda Cos-Cap Audit
_acfg = ModernLLMConfig(vocab_size=256, seq_len=32, d_model=128, n_heads=4, n_kv_heads=2, d_ff=256, n_layers=2, group_size=64)
_sh = make_shared_modern_llm_init(_acfg, seed=42)
_pt_e = TorchModernLLM(_acfg, seed=42, shared_init=_sh).to(dev0)
_pw_8 = PWTPModernLLMv08(_acfg, seed=42, device=dev0, use_fp16=False, use_triton=False, shared_init=_sh)
_ix = torch.randint(0, 256, (4, 32), device=dev0)
_ty = torch.randint(0, 256, (4, 32), device=dev0)
with torch.no_grad():
    _fwd_v8 = float((_pt_e(_ix) - _pw_8.forward(_ix)).abs().max().item())
with torch.enable_grad():
    _lt = _pw_8.train_batch(_ix, _ty, lr_scale=1.0)
_any_grad = _lt.requires_grad or any(t.requires_grad or t.grad is not None for t in [_pw_8.tok_emb, _pw_8.norms, _pw_8.grp_qkv.W, _pw_8.grp_d.W])
print(f"[PREFLIGHT PASS] fwd_v8={_fwd_v8:.2e} | 0-autograd={not _any_grad} | Triton={TRITON_FLAGS}")
assert _fwd_v8 < 1e-5 and not _any_grad
del _pt_e, _pw_8, _sh
torch.cuda.empty_cache()


def apply_v08_triton(model: PWTPModernLLMv08, use_flash: bool | None = None) -> None:
    fp = model.use_fp16
    model.use_triton = bool(any(TRITON_FLAGS.values()) and fp)
    model.triton_ce = bool(TRITON_FLAGS["ce"] and fp)
    model.triton_swiglu = bool(TRITON_FLAGS["swiglu"] and fp)
    model.triton_softmax = bool(TRITON_FLAGS["softmax"] and fp)
    model.triton_rmsnorm = bool(TRITON_FLAGS["rmsnorm"] and fp)
    model.triton_rope = bool(TRITON_FLAGS["rope"] and fp)
    model.triton_adamw = bool(TRITON_FLAGS["adamw"] and fp)
    fl = FLASH_FASTER_T256 if use_flash is None else bool(use_flash)
    model.triton_flash_attn = bool(fl and TRITON_FLAGS["flash_attn"] and fp and model.cfg.d_head in (32, 64, 128))


def apply_v07_triton(model: PWTPModernLLMv07) -> None:
    fp = model.use_fp16
    model.use_triton = bool(fp)
    model.triton_ce = bool(TRITON_FLAGS["ce"] and fp)
    model.triton_swiglu = bool(TRITON_FLAGS["swiglu"] and fp)
    model.triton_softmax = bool(TRITON_FLAGS["softmax"] and fp)
    model.triton_rmsnorm = bool(TRITON_FLAGS["rmsnorm"] and fp)
    model.triton_rope = False"""
        ),
        _code(
            """# Cell 4: Real GPT-2 BPE TinyStories Dataset Loader (V=50,257 — identical splits to v0.6.2 & v0.7.0)
import tiktoken
from datasets import load_dataset

enc = tiktoken.get_encoding("gpt2")
VOCAB_SIZE = enc.n_vocab
print(f"GPT-2 BPE ready | vocab_size={VOCAB_SIZE}")

def tokenize_texts(texts, max_tokens: int) -> torch.Tensor:
    ids, eot = [], enc.eot_token
    for t in texts:
        if not t or not t.strip():
            continue
        ids.extend(enc.encode_ordinary(t)); ids.append(eot)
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
        losses.append(l); accs.append(a * 100.0)
    mean_l = sum(losses) / n_batches
    out = {"loss": round(mean_l, 5), "ppl": round(math.exp(min(20.0, mean_l)), 3), "acc": round(sum(accs) / n_batches, 2)}
    if return_blocks:
        out["block_losses"] = [round(v, 5) for v in losses]
        out["block_accs"] = [round(v, 3) for v in accs]
    return out"""
        ),
        _code(
            """# Cell 5: EXPERIMENT 0 — 33.5M GPU Micro-Profiler (`v0.7.0` -> `v0.8.0 Apex` vs Fair Fast Backprop)
cfg_exp1 = ModernLLMConfig(
    vocab_size=VOCAB_SIZE, seq_len=256, d_model=384, n_heads=6, n_kv_heads=6,
    d_ff=1024, n_layers=8, tie_embeddings=True, group_size=128,
)
B_EXP1 = 16
sh_prof = make_shared_modern_llm_init(cfg_exp1, seed=42)
N_WARM, N_PROF = 4, 24


def bench_pwtp(label: str, builder):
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
    xp, yp = sample_batch(train_A, B_EXP1, cfg_exp1.seq_len, rng, dev0)
    bd = m.profile_step(xp, yp, lr_scale=0.5)
    del m; torch.cuda.empty_cache()
    row = {"label": label, "ms_per_step": round(ms, 2), "tok_per_sec": round(toks, 1), "peak_vram_mb": round(vram, 1), "breakdown": bd}
    print(f"  {label:46s} | {ms:6.2f} ms/st | {toks:8,.0f} tok/s | VRAM={vram:5.0f} MB | {bd}")
    return row


def bench_torch(label: str, opt_kind: str):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev0)
    m = TorchModernLLMFast(cfg_exp1, seed=42, shared_init=sh_prof, use_sdpa=True).to(dev0)
    if opt_kind == "adamw":
        opt = make_fast_adamw(m.parameters(), 1.5e-3)
    else:
        mp = [p for n, p in m.named_parameters() if p.ndim == 2 and "tok_emb" not in n and "lm_head" not in n]
        ap = [p for p in m.parameters() if id(p) not in {id(x) for x in mp}]
        opt = OfficialGPUMuonFast(mp, ap, lr_muon=0.015, lr_adam=0.002, momentum=0.95, weight_decay=0.01, ns_steps=5)
    la, scaler = TorchLookahead(m, k=6, alpha=0.5), torch.amp.GradScaler("cuda")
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
    print(f"  {label:46s} | {ms:6.2f} ms/st | {toks:8,.0f} tok/s | VRAM={vram:5.0f} MB")
    return row


print("=== EXP 0: 33.5M GPU MICRO-PROFILER (v0.7.0 -> v0.8.0 Apex vs Fair Fast Backprop) ===")
exp0_rows = []
def _mk_v7():
    m = PWTPModernLLMv07(cfg_exp1, seed=42, device=dev0, use_fp16=True, lam_gn=0.30, lam_gn_lm=0.35, shared_init=sh_prof)
    apply_v07_triton(m); return m
exp0_rows.append(bench_pwtp("0-BP PWTP v0.7.0 Turbo (anchor)", _mk_v7))

def _mk_v8_soft():
    m = PWTPModernLLMv08(cfg_exp1, seed=42, device=dev0, use_fp16=True, use_flash_attn=False, polar_mode="pe_4ns", shared_init=sh_prof)
    apply_v08_triton(m, use_flash=False); return m
r_v8_soft = bench_pwtp("0-BP PWTP v0.8.0 Apex (Triton Softmax+pe4)", _mk_v8_soft)
exp0_rows.append(r_v8_soft)

r_v8_flash = None
if TRITON_FLAGS["flash_attn"]:
    def _mk_v8_fl():
        m = PWTPModernLLMv08(cfg_exp1, seed=42, device=dev0, use_fp16=True, use_flash_attn=True, polar_mode="pe_4ns", shared_init=sh_prof)
        apply_v08_triton(m, use_flash=True); return m
    r_v8_flash = bench_pwtp("0-BP PWTP v0.8.0 Apex (Triton Flash+pe4)", _mk_v8_fl)
    exp0_rows.append(r_v8_flash)

exp0_rows.append(bench_torch("Backprop AdamW-Fused + SDPA (fair fast)", "adamw"))
exp0_rows.append(bench_torch("Backprop Muon-5NS-Batched + SDPA (fair fast)", "muon"))

# Pick the empirically faster verified T=256 attention mode for Exp 1 & Exp 2A/2B
USE_FLASH_T256 = bool(r_v8_flash is not None and r_v8_flash["ms_per_step"] <= r_v8_soft["ms_per_step"])
print(f"Selected T=256 attention kernel for Exp 1/2: {'Triton Flash-Credit' if USE_FLASH_T256 else 'Triton Softmax-Credit'} (Flash ALWAYS enabled for T=512 stress test!)")
del sh_prof; torch.cuda.empty_cache()
Path("/kaggle/working/pwtp_v08_ckpt_exp0.json").write_text(
    json.dumps({"triton_status": TRITON_STATUS, "use_flash_t256": USE_FLASH_T256, "exp0": exp0_rows}, indent=2), encoding="utf-8"
)"""
        ),
        _code(
            """# Cell 6: EXPERIMENT 1 — 3-Seed 33.5M 120s Wall-Clock Showdown (Can 0-BP v0.8.0 Match/Beat Muon-5NS?)
SEEDS_E1 = [42, 77, 113]
WALL_SEC = 120.0
TOTAL_EST_STEPS = 1250
CHECKPOINT_STEPS = {100, 250, 500, 750, 1000}


def run_torch_fast_e1(opt_kind: str, seed: int, shared_init: dict):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev0)
    mw = TorchModernLLMFast(cfg_exp1, seed=seed, shared_init=shared_init, use_sdpa=True).to(dev0)
    if opt_kind == "adamw":
        ow = make_fast_adamw(mw.parameters(), 1.5e-3)
    else:
        mp = [p for n, p in mw.named_parameters() if p.ndim == 2 and "tok_emb" not in n and "lm_head" not in n]
        ap = [p for p in mw.parameters() if id(p) not in {id(x) for x in mp}]
        ow = OfficialGPUMuonFast(mp, ap, lr_muon=0.015, lr_adam=0.002, momentum=0.95, weight_decay=0.01, ns_steps=5)
    sw, rw = torch.amp.GradScaler("cuda"), torch.Generator().manual_seed(1000 + seed)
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
        opt, arm_lbl = make_fast_adamw(model.parameters(), 1.5e-3), "Backprop-AdamW(Fused+SDPA)+WC+LA"
    else:
        mp = [p for n, p in model.named_parameters() if p.ndim == 2 and "tok_emb" not in n and "lm_head" not in n]
        ap = [p for p in model.parameters() if id(p) not in {id(x) for x in mp}]
        opt, arm_lbl = OfficialGPUMuonFast(mp, ap, lr_muon=0.015, lr_adam=0.002, momentum=0.95, weight_decay=0.01, ns_steps=5), "Backprop-Muon5NS(Batched+SDPA)+WC+LA"
    la, scaler = TorchLookahead(model, k=6, alpha=0.5), torch.amp.GradScaler("cuda")
    rng = torch.Generator().manual_seed(1000 + seed)

    ckpts, train_time, step = {}, 0.0, 0
    while train_time < WALL_SEC:
        step += 1
        sc = warmup_cosine_scale(step, TOTAL_EST_STEPS, warmup_steps=40)
        x, y = sample_batch(train_A, B_EXP1, cfg_exp1.seq_len, rng, dev0)
        torch.cuda.synchronize(dev0); ts = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = F.cross_entropy(model(x).view(-1, VOCAB_SIZE), y.view(-1))
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if opt_kind == "adamw":
            for pg in opt.param_groups: pg["lr"] = 1.5e-3 * sc
        else:
            opt.set_lr_scale(sc)
        scaler.step(opt); scaler.update(); la.maybe_sync()
        torch.cuda.synchronize(dev0); train_time += time.perf_counter() - ts
        if step in CHECKPOINT_STEPS:
            vm = eval_fixed_val(model, val_A, B_EXP1, cfg_exp1.seq_len, 32 if step == 500 else 16, dev0, is_pwtp=False, return_blocks=(step == 500))
            ckpts[str(step)] = {**vm, "wall_s": round(train_time, 2)}

    final_val = eval_fixed_val(model, val_A, B_EXP1, cfg_exp1.seq_len, 32, dev0, is_pwtp=False, return_blocks=True)
    peak_mb = torch.cuda.max_memory_allocated(dev0) / (1024 ** 2)
    del model, opt, la, scaler; torch.cuda.empty_cache()
    res = {
        "seed": seed, "arm": arm_lbl, "steps": step, "wall_s": round(train_time, 2),
        "ms_per_step": round(1000.0 * train_time / max(1, step), 2),
        "tok_per_sec": round((step * B_EXP1 * cfg_exp1.seq_len) / max(1e-6, train_time), 1),
        "peak_vram_mb": round(peak_mb, 1), "final_val": final_val, "checkpoints": ckpts,
    }
    print(f"  [seed={seed} | {opt_kind.upper():5s}-FAST] st={step:4d} | {res['ms_per_step']:6.2f} ms/st | {res['tok_per_sec']:8,.0f} tok/s | VRAM={peak_mb:5.0f}MB | st500={ckpts['500']['ppl']} | 120s={final_val['ppl']} ({final_val['acc']}%)")
    return res


def run_pwtp_v8_e1(seed: int, shared_init: dict, anchor_v07: bool = False):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev0)
    def _build():
        if anchor_v07:
            m_loc = PWTPModernLLMv07(cfg_exp1, seed=seed, device=dev0, use_fp16=True, lam_gn=0.30, lam_gn_lm=0.35, shared_init=shared_init)
            apply_v07_triton(m_loc); return m_loc
        m_loc = PWTPModernLLMv08(
            cfg_exp1, seed=seed, device=dev0, use_fp16=True, use_flash_attn=USE_FLASH_T256,
            lr=0.015, lr_embed=0.002, momentum=0.95, weight_decay=0.01,
            rank=32, lam_woodbury=1.0, cos_target=0.940, cos_cap=0.955, cos_target_lm=0.945,
            polar_mode="pe_4ns", use_woodbury=True, sketch_every=24, inv_refresh=8, chol_refresh=48,
            hs_steps=1, lookahead_k=6, lookahead_alpha=0.5, ce_chunk_tokens=2048, shared_init=shared_init,
        )
        apply_v08_triton(m_loc, use_flash=USE_FLASH_T256); return m_loc

    mw = _build(); rw = torch.Generator().manual_seed(1000 + seed)
    for _ in range(3):
        xw, yw = sample_batch(train_A, B_EXP1, cfg_exp1.seq_len, rw, dev0)
        mw.train_batch(xw, yw, lr_scale=0.05)
    torch.cuda.synchronize(dev0)
    del mw; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev0)

    model = _build()
    arm_lbl = "0-BP PWTP-LLM v0.7.0 Turbo (anchor)" if anchor_v07 else "0-BP PWTP-LLM v0.8.0 Apex"
    rng = torch.Generator().manual_seed(1000 + seed)
    ckpts, train_time, step, max_cos_seen = {}, 0.0, 0, 0.0
    while train_time < WALL_SEC:
        step += 1
        sc = warmup_cosine_scale(step, TOTAL_EST_STEPS, warmup_steps=40)
        x, y = sample_batch(train_A, B_EXP1, cfg_exp1.seq_len, rng, dev0)
        torch.cuda.synchronize(dev0); ts = time.perf_counter()
        model.train_batch(x, y, lr_scale=sc)
        torch.cuda.synchronize(dev0); train_time += time.perf_counter() - ts
        if step in CHECKPOINT_STEPS:
            vm = eval_fixed_val(model, val_A, B_EXP1, cfg_exp1.seq_len, 32 if step == 500 else 16, dev0, is_pwtp=True, return_blocks=(step == 500))
            ci = model.mean_credit_cosine()
            max_cos_seen = max(max_cos_seen, ci["all_max"])
            ckpts[str(step)] = {**vm, "wall_s": round(train_time, 2), "cos_mean": round(ci["blocks_mean"], 4), "cos_max": round(ci["blocks_max"], 4), "cos_lm": round(ci["lm_head"], 4)}

    final_val = eval_fixed_val(model, val_A, B_EXP1, cfg_exp1.seq_len, 32, dev0, is_pwtp=True, return_blocks=True)
    ci_end = model.mean_credit_cosine()
    max_cos_seen = max(max_cos_seen, ci_end["all_max"])
    peak_mb = torch.cuda.max_memory_allocated(dev0) / (1024 ** 2)
    del model; torch.cuda.empty_cache()
    res = {
        "seed": seed, "arm": arm_lbl, "steps": step, "wall_s": round(train_time, 2),
        "ms_per_step": round(1000.0 * train_time / max(1, step), 2),
        "tok_per_sec": round((step * B_EXP1 * cfg_exp1.seq_len) / max(1e-6, train_time), 1),
        "peak_vram_mb": round(peak_mb, 1), "final_val": final_val,
        "credit_cosine": {k: round(v, 4) for k, v in ci_end.items()},
        "max_all_cos_observed": round(max_cos_seen, 4), "checkpoints": ckpts,
    }
    tag = "v0.7.0" if anchor_v07 else "v0.8.0"
    print(f"  [seed={seed} | PWTP {tag}] st={step:4d} | {res['ms_per_step']:6.2f} ms/st | {res['tok_per_sec']:8,.0f} tok/s | VRAM={peak_mb:5.0f}MB | st500={ckpts['500']['ppl']} | 120s={final_val['ppl']} ({final_val['acc']}%) | cos_mean={ci_end['blocks_mean']:.4f} cos_lm={ci_end['lm_head']:.4f} max={max_cos_seen:.4f}")
    return res


print(f"=== EXP 1: 3-SEED 33.5M 120s GPU WALL-CLOCK SHOWDOWN (FAIR FAST BASELINES) ===")
exp1_per_seed = {"pwtp_v08": [], "muon_fast": [], "adamw_fast": []}
exp1_anchor_v07 = None

for s in SEEDS_E1:
    print(f"\\n--- SEED {s} ---")
    sh_s = make_shared_modern_llm_init(cfg_exp1, seed=s)
    exp1_per_seed["adamw_fast"].append(run_torch_fast_e1("adamw", s, sh_s))
    exp1_per_seed["muon_fast"].append(run_torch_fast_e1("muon", s, sh_s))
    exp1_per_seed["pwtp_v08"].append(run_pwtp_v8_e1(s, sh_s, anchor_v07=False))
    if s == 42:
        exp1_anchor_v07 = run_pwtp_v8_e1(s, sh_s, anchor_v07=True)
    del sh_s; torch.cuda.empty_cache()


def agg_arm(rows):
    def _ms(vals):
        a = np.asarray(vals, dtype=np.float64)
        return {"mean": round(float(a.mean()), 3), "std": round(float(a.std(ddof=1)), 3)}
    agg = {
        "arm": rows[0]["arm"], "steps": _ms([r["steps"] for r in rows]),
        "ms_per_step": _ms([r["ms_per_step"] for r in rows]),
        "tok_per_sec": _ms([r["tok_per_sec"] for r in rows]),
        "peak_vram_mb": _ms([r["peak_vram_mb"] for r in rows]),
        "final_ppl": _ms([r["final_val"]["ppl"] for r in rows]),
        "final_acc": _ms([r["final_val"]["acc"] for r in rows]),
        "st500_ppl": _ms([r["checkpoints"]["500"]["ppl"] for r in rows]),
        "st500_acc": _ms([r["checkpoints"]["500"]["acc"] for r in rows]),
    }
    if "max_all_cos_observed" in rows[0]:
        agg["cos_mean_end"] = _ms([r["credit_cosine"]["blocks_mean"] for r in rows])
        agg["cos_lm_end"] = _ms([r["credit_cosine"]["lm_head"] for r in rows])
        agg["cos_max_all_seeds"] = round(max(r["max_all_cos_observed"] for r in rows), 4)
    return agg


exp1_agg = {k: agg_arm(v) for k, v in exp1_per_seed.items()}


def _collect_blk(rows, where: str):
    ol, oa = [], []
    for r in rows:
        src = r["final_val"] if where == "final" else r["checkpoints"]["500"]
        ol.extend(src["block_losses"]); oa.extend(src["block_accs"])
    return ol, oa


pw_fl, pw_fa = _collect_blk(exp1_per_seed["pwtp_v08"], "final")
ad_fl, ad_fa = _collect_blk(exp1_per_seed["adamw_fast"], "final")
mu_fl, mu_fa = _collect_blk(exp1_per_seed["muon_fast"], "final")
pw_5l, pw_5a = _collect_blk(exp1_per_seed["pwtp_v08"], "500")
ad_5l, ad_5a = _collect_blk(exp1_per_seed["adamw_fast"], "500")
mu_5l, mu_5a = _collect_blk(exp1_per_seed["muon_fast"], "500")

exp1_paired = {
    "v08_vs_adamw_fast_120s": {"pwtp_wins_seeds": sum(a["final_val"]["ppl"] < b["final_val"]["ppl"] for a, b in zip(exp1_per_seed["pwtp_v08"], exp1_per_seed["adamw_fast"])), "block_bootstrap_ppl": paired_ppl_bootstrap(pw_fl, ad_fl), "block_bootstrap_acc_pp": paired_bootstrap_stats([a - b for a, b in zip(pw_fa, ad_fa)])},
    "v08_vs_muon_fast_120s": {"pwtp_wins_seeds": sum(a["final_val"]["ppl"] < b["final_val"]["ppl"] for a, b in zip(exp1_per_seed["pwtp_v08"], exp1_per_seed["muon_fast"])), "block_bootstrap_ppl": paired_ppl_bootstrap(pw_fl, mu_fl), "block_bootstrap_acc_pp": paired_bootstrap_stats([a - b for a, b in zip(pw_fa, mu_fa)])},
    "v08_vs_adamw_fast_st500": {"pwtp_wins_seeds": sum(a["checkpoints"]["500"]["ppl"] < b["checkpoints"]["500"]["ppl"] for a, b in zip(exp1_per_seed["pwtp_v08"], exp1_per_seed["adamw_fast"])), "block_bootstrap_ppl": paired_ppl_bootstrap(pw_5l, ad_5l)},
    "v08_vs_muon_fast_st500": {"pwtp_wins_seeds": sum(a["checkpoints"]["500"]["ppl"] < b["checkpoints"]["500"]["ppl"] for a, b in zip(exp1_per_seed["pwtp_v08"], exp1_per_seed["muon_fast"])), "block_bootstrap_ppl": paired_ppl_bootstrap(pw_5l, mu_5l)},
}

def _strip(r):
    out = {k: v for k, v in r.items() if k not in ("final_val", "checkpoints")}
    out["final_val"] = {k: v for k, v in r["final_val"].items() if not k.startswith("block_")}
    out["checkpoints"] = {ck: {k: v for k, v in cv.items() if not k.startswith("block_")} for ck, cv in r["checkpoints"].items()}
    return out

exp1_summary = {
    "seeds": SEEDS_E1, "wall_sec": WALL_SEC, "aggregate": exp1_agg, "paired_stats": exp1_paired,
    "seed42_v07_anchor": _strip(exp1_anchor_v07),
    "per_seed": {k: [_strip(r) for r in v] for k, v in exp1_per_seed.items()},
}
Path("/kaggle/working/pwtp_v08_ckpt_exp1.json").write_text(json.dumps(exp1_summary, indent=2), encoding="utf-8")

print("\\n=== EXP 1 (3-SEED 33.5M) SUMMARY ===")
for k in ["pwtp_v08", "muon_fast", "adamw_fast"]:
    a = exp1_agg[k]
    print(f"  {a['arm']:36s} | {a['ms_per_step']['mean']:6.2f} ms/st | {a['tok_per_sec']['mean']:8,.0f} tok/s | st500={a['st500_ppl']['mean']:5.2f} | 120s={a['final_ppl']['mean']:5.2f}+-{a['final_ppl']['std']:.2f} ({a['final_acc']['mean']:.2f}%) | VRAM={a['peak_vram_mb']['mean']:.0f}MB")
print("  Paired v0.8.0 vs Muon-Fast  (120s):", exp1_paired["v08_vs_muon_fast_120s"]["block_bootstrap_ppl"])
print("  Paired v0.8.0 vs AdamW-Fast (120s):", exp1_paired["v08_vs_adamw_fast_120s"]["block_bootstrap_ppl"])"""
        ),
        _code(
            """# Cell 7: EXP 2A (64.3M 2x T4 Equal-240s Wall-Clock Duel) + EXP 2B (124.2M GPT-2 Small on 2x T4!) + EXP 2C (124.2M T=512 VRAM/OOM Stress Test!)
use_2gpu = torch.cuda.device_count() >= 2
B_GLOBAL_2GPU = 32 if use_2gpu else 16

PROMPTS_LLM = [
    "Once upon a time, a little girl named Lily found a",
    "One sunny morning, the small dog ran to the park and",
    "Tim wanted to build a big castle with his blocks, so he",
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
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(i)


def read_all_gpu_peaks():
    return {f"gpu{i}_mb": round(torch.cuda.max_memory_allocated(i) / (1024 ** 2), 1) for i in range(torch.cuda.device_count())}


def run_2gpu_duel(tag: str, cfg_m: ModernLLMConfig, shared_m: dict, wall_limit_s: float | None, max_steps: int, ckpt_steps: set, total_cos_steps: int, warmup_steps: int, gen_samples: bool = False):
    \"\"\"Run symmetric 2x T4 duel across v0.8.0 Apex, Muon-5NS(Batched+SDPA) & AdamW(Fused+SDPA).\"\"\"
    results = {}
    blocks_map = {}

    # --- 1. 0-BP PWTP-LLM v0.8.0 Apex (2x T4) ---
    reset_all_gpu_peaks()
    def _mk_pwtp():
        m_loc = PWTPModernLLMv08(
            cfg_m, seed=2026, device="cuda:0", use_fp16=True, use_flash_attn=USE_FLASH_T256,
            lr=0.015, lr_embed=0.002, momentum=0.95, weight_decay=0.01,
            rank=32, lam_woodbury=1.0, cos_target=0.940, cos_cap=0.955, cos_target_lm=0.945,
            polar_mode="pe_4ns", use_woodbury=True, sketch_every=24, inv_refresh=8, chol_refresh=48,
            hs_steps=1, lookahead_k=6, lookahead_alpha=0.5, ce_chunk_tokens=2048, shared_init=shared_m,
        )
        apply_v08_triton(m_loc, use_flash=USE_FLASH_T256); return m_loc

    # 1x vs 2x T4 scaling measurement on throwaway warmup
    mw = _mk_pwtp(); rng_sc = torch.Generator().manual_seed(555)
    for _ in range(2):
        x1, y1 = sample_batch(train_A, 16, cfg_m.seq_len, rng_sc, dev0)
        mw.train_batch(x1, y1, lr_scale=0.001)
    torch.cuda.synchronize(dev0); t1 = time.perf_counter()
    for _ in range(8):
        x1, y1 = sample_batch(train_A, 16, cfg_m.seq_len, rng_sc, dev0)
        mw.train_batch(x1, y1, lr_scale=0.001)
    torch.cuda.synchronize(dev0)
    toks_1g = (8 * 16 * cfg_m.seq_len) / (time.perf_counter() - t1)

    toks_2g = toks_1g
    if use_2gpu:
        dp_w = DataParallelPWTP2GPUv08(mw, secondary_device="cuda:1")
        for _ in range(2):
            xw2, yw2 = sample_batch(train_A, B_GLOBAL_2GPU, cfg_m.seq_len, rng_sc, torch.device("cpu"))
            dp_w.train_batch(xw2, yw2, lr_scale=0.001)
        torch.cuda.synchronize(); t2 = time.perf_counter()
        for _ in range(8):
            x2, y2 = sample_batch(train_A, B_GLOBAL_2GPU, cfg_m.seq_len, rng_sc, torch.device("cpu"))
            dp_w.train_batch(x2, y2, lr_scale=0.001)
        torch.cuda.synchronize()
        toks_2g = (8 * B_GLOBAL_2GPU * cfg_m.seq_len) / (time.perf_counter() - t2)
        dp_w.close(); del dp_w
    del mw; reset_all_gpu_peaks()

    m = _mk_pwtp()
    dp = DataParallelPWTP2GPUv08(m, secondary_device="cuda:1") if use_2gpu else None
    rng_run = torch.Generator().manual_seed(4242)
    hist, max_cos_seen, train_s, st = [], 0.0, 0.0, 0
    while st < max_steps and (wall_limit_s is None or train_s < wall_limit_s):
        st += 1
        sc = warmup_cosine_scale(st, total_cos_steps, warmup_steps=warmup_steps)
        if dp is not None:
            xb, yb = sample_batch(train_A, B_GLOBAL_2GPU, cfg_m.seq_len, rng_run, torch.device("cpu"))
            torch.cuda.synchronize(); ts = time.perf_counter()
            dp.train_batch(xb, yb, lr_scale=sc)
            torch.cuda.synchronize(); train_s += time.perf_counter() - ts
        else:
            xb, yb = sample_batch(train_A, B_GLOBAL_2GPU, cfg_m.seq_len, rng_run, dev0)
            torch.cuda.synchronize(dev0); ts = time.perf_counter()
            m.train_batch(xb, yb, lr_scale=sc)
            torch.cuda.synchronize(dev0); train_s += time.perf_counter() - ts
        if st in ckpt_steps:
            vm = eval_fixed_val(m, val_A, 16, cfg_m.seq_len, 24, dev0, is_pwtp=True)
            ci = m.mean_credit_cosine()
            max_cos_seen = max(max_cos_seen, ci["all_max"])
            hist.append({"step": st, "tokens": st * B_GLOBAL_2GPU * cfg_m.seq_len, "elapsed_s": round(train_s, 1), **vm, "cos_mean": round(ci["blocks_mean"], 4), "cos_lm": round(ci["lm_head"], 4), "cos_max": round(ci["all_max"], 4)})
            print(f"  [{tag} 0-BP v0.8] st={st:4d} | t={train_s:5.1f}s | PPL={vm['ppl']:6.2f} ({vm['acc']:5.2f}%) | cos_mean={ci['blocks_mean']:.4f} cos_lm={ci['lm_head']:.4f} max={ci['all_max']:.4f}")

    fin_vm = eval_fixed_val(m, val_A, 16, cfg_m.seq_len, 32, dev0, is_pwtp=True, return_blocks=True)
    ci_end = m.mean_credit_cosine()
    max_cos_seen = max(max_cos_seen, ci_end["all_max"])
    if dp is not None: dp.close()
    peaks = read_all_gpu_peaks()
    samples = []
    if gen_samples:
        torch.manual_seed(42)
        for pr in PROMPTS_LLM:
            pids = torch.tensor(enc.encode_ordinary(pr), dtype=torch.long)
            samples.append({"prompt": pr, "generated": enc.decode(m.generate(pids, max_new_tokens=80, temperature=0.75, top_k=40)[0].tolist())})
    blocks_map["pwtp_v08"] = (fin_vm.pop("block_losses"), fin_vm.pop("block_accs"))
    results["pwtp_v08"] = {
        "arm": "0-BP PWTP-LLM v0.8.0 Apex (2x T4)", "params": m.param_count(), "steps": st,
        "tokens": st * B_GLOBAL_2GPU * cfg_m.seq_len, "train_wall_s": round(train_s, 2),
        "ms_per_step": round(1000.0 * train_s / max(1, st), 2),
        "tok_per_sec_1gpu": round(toks_1g, 1), "tok_per_sec_2gpu": round(toks_2g, 1),
        "gpu_scaling_x": round(toks_2g / max(1e-6, toks_1g), 2),
        "peak_vram": peaks, "final_val": fin_vm,
        "credit_cosine_end": {k: round(v, 4) for k, v in ci_end.items()},
        "max_all_cos_observed": round(max_cos_seen, 4), "cos_cap_0975_passed": bool(max_cos_seen <= 0.975),
        "history": hist, "samples": samples,
    }
    print(f"  [{tag} 0-BP v0.8 FINAL] st={st} | t={train_s:.1f}s ({results['pwtp_v08']['ms_per_step']}ms/st) | 2xT4={toks_2g:,.0f} tok/s ({results['pwtp_v08']['gpu_scaling_x']}x) | VRAM0={peaks['gpu0_mb']:.0f}MB | PPL={fin_vm['ppl']} ({fin_vm['acc']}%) | max_cos={max_cos_seen:.4f}")
    del m, dp; reset_all_gpu_peaks()

    # --- 2 & 3. Fair Fast Backprop Baselines (Muon-5NS & AdamW) ---
    for opt_kind in ["muon", "adamw"]:
        mw = TorchModernLLMFast(cfg_m, seed=2026, shared_init=shared_m, use_sdpa=True).to(dev0)
        if opt_kind == "adamw":
            ow = make_fast_adamw(mw.parameters(), 1.5e-3)
        else:
            mp = [p for n, p in mw.named_parameters() if p.ndim == 2 and "tok_emb" not in n and "lm_head" not in n]
            ap = [p for p in mw.parameters() if id(p) not in {id(x) for x in mp}]
            ow = OfficialGPUMuonFast(mp, ap, lr_muon=0.015, lr_adam=0.002, momentum=0.95, weight_decay=0.01, ns_steps=5)
        sw, rng_sc = torch.amp.GradScaler("cuda"), torch.Generator().manual_seed(555)
        for _ in range(2):
            x1, y1 = sample_batch(train_A, 16, cfg_m.seq_len, rng_sc, dev0)
            ow.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16): lw = F.cross_entropy(mw(x1).view(-1, VOCAB_SIZE), y1.view(-1))
            sw.scale(lw).backward(); sw.step(ow); sw.update()
        torch.cuda.synchronize(dev0); t1 = time.perf_counter()
        for _ in range(8):
            x1, y1 = sample_batch(train_A, 16, cfg_m.seq_len, rng_sc, dev0)
            ow.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16): lw = F.cross_entropy(mw(x1).view(-1, VOCAB_SIZE), y1.view(-1))
            sw.scale(lw).backward(); sw.unscale_(ow); torch.nn.utils.clip_grad_norm_(mw.parameters(), 1.0); sw.step(ow); sw.update()
        torch.cuda.synchronize(dev0)
        toks_1g = (8 * 16 * cfg_m.seq_len) / (time.perf_counter() - t1)

        toks_2g = toks_1g
        if use_2gpu:
            dp_w = DataParallelTorch2GPUFast(mw, secondary_device="cuda:1", use_amp=True)
            for _ in range(2):
                xw2, yw2 = sample_batch(train_A, B_GLOBAL_2GPU, cfg_m.seq_len, rng_sc, torch.device("cpu"))
                dp_w.train_batch(xw2, yw2, ow, scaler=sw, lookahead=None, max_grad_norm=1.0)
            torch.cuda.synchronize(); t2 = time.perf_counter()
            for _ in range(8):
                x2, y2 = sample_batch(train_A, B_GLOBAL_2GPU, cfg_m.seq_len, rng_sc, torch.device("cpu"))
                dp_w.train_batch(x2, y2, ow, scaler=sw, lookahead=None, max_grad_norm=1.0)
            torch.cuda.synchronize()
            toks_2g = (8 * B_GLOBAL_2GPU * cfg_m.seq_len) / (time.perf_counter() - t2)
            dp_w.close(); del dp_w
        del mw, ow, sw; reset_all_gpu_peaks()

        m = TorchModernLLMFast(cfg_m, seed=2026, shared_init=shared_m, use_sdpa=True).to(dev0)
        if opt_kind == "adamw":
            opt, arm_lbl = make_fast_adamw(m.parameters(), 1.5e-3), "Backprop-AdamW(Fused+SDPA) (2x T4)"
        else:
            mp = [p for n, p in m.named_parameters() if p.ndim == 2 and "tok_emb" not in n and "lm_head" not in n]
            ap = [p for p in m.parameters() if id(p) not in {id(x) for x in mp}]
            opt, arm_lbl = OfficialGPUMuonFast(mp, ap, lr_muon=0.015, lr_adam=0.002, momentum=0.95, weight_decay=0.01, ns_steps=5), "Backprop-Muon5NS(Batched+SDPA) (2x T4)"
        la, scaler = TorchLookahead(m, k=6, alpha=0.5), torch.amp.GradScaler("cuda")
        dp = DataParallelTorch2GPUFast(m, secondary_device="cuda:1", use_amp=True) if use_2gpu else None

        rng_run = torch.Generator().manual_seed(4242)
        hist, train_s, st = [], 0.0, 0
        while st < max_steps and (wall_limit_s is None or train_s < wall_limit_s):
            st += 1
            sc = warmup_cosine_scale(st, total_cos_steps, warmup_steps=warmup_steps)
            if opt_kind == "adamw":
                for pg in opt.param_groups: pg["lr"] = 1.5e-3 * sc
            else:
                opt.set_lr_scale(sc)
            if dp is not None:
                xb, yb = sample_batch(train_A, B_GLOBAL_2GPU, cfg_m.seq_len, rng_run, torch.device("cpu"))
                torch.cuda.synchronize(); ts = time.perf_counter()
                dp.train_batch(xb, yb, opt, scaler=scaler, lookahead=la, max_grad_norm=1.0)
                torch.cuda.synchronize(); train_s += time.perf_counter() - ts
            else:
                xb, yb = sample_batch(train_A, B_GLOBAL_2GPU, cfg_m.seq_len, rng_run, dev0)
                torch.cuda.synchronize(dev0); ts = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16): loss = F.cross_entropy(m(xb).view(-1, VOCAB_SIZE), yb.view(-1))
                scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                scaler.step(opt); scaler.update(); la.maybe_sync()
                torch.cuda.synchronize(dev0); train_s += time.perf_counter() - ts
            if st in ckpt_steps:
                vm = eval_fixed_val(m, val_A, 16, cfg_m.seq_len, 24, dev0, is_pwtp=False)
                hist.append({"step": st, "tokens": st * B_GLOBAL_2GPU * cfg_m.seq_len, "elapsed_s": round(train_s, 1), **vm})
                print(f"  [{tag} BP-{opt_kind.upper():5s}] st={st:4d} | t={train_s:5.1f}s | PPL={vm['ppl']:6.2f} ({vm['acc']:5.2f}%)")

        fin_vm = eval_fixed_val(m, val_A, 16, cfg_m.seq_len, 32, dev0, is_pwtp=False, return_blocks=True)
        if dp is not None: dp.close()
        peaks = read_all_gpu_peaks()
        blocks_map[f"{opt_kind}_fast"] = (fin_vm.pop("block_losses"), fin_vm.pop("block_accs"))
        results[f"{opt_kind}_fast"] = {
            "arm": arm_lbl, "params": m.param_count(), "steps": st,
            "tokens": st * B_GLOBAL_2GPU * cfg_m.seq_len, "train_wall_s": round(train_s, 2),
            "ms_per_step": round(1000.0 * train_s / max(1, st), 2),
            "tok_per_sec_1gpu": round(toks_1g, 1), "tok_per_sec_2gpu": round(toks_2g, 1),
            "gpu_scaling_x": round(toks_2g / max(1e-6, toks_1g), 2),
            "peak_vram": peaks, "final_val": fin_vm, "history": hist,
        }
        print(f"  [{tag} BP-{opt_kind.upper():5s} FINAL] st={st} | t={train_s:.1f}s ({results[f'{opt_kind}_fast']['ms_per_step']}ms/st) | 2xT4={toks_2g:,.0f} tok/s ({results[f'{opt_kind}_fast']['gpu_scaling_x']}x) | VRAM0={peaks['gpu0_mb']:.0f}MB | PPL={fin_vm['ppl']} ({fin_vm['acc']}%)")
        del m, opt, la, scaler, dp; reset_all_gpu_peaks()

    paired = {
        "v08_vs_muon_fast": {"block_bootstrap_ppl": paired_ppl_bootstrap(blocks_map["pwtp_v08"][0], blocks_map["muon_fast"][0]), "block_bootstrap_acc_pp": paired_bootstrap_stats([a - b for a, b in zip(blocks_map["pwtp_v08"][1], blocks_map["muon_fast"][1])])},
        "v08_vs_adamw_fast": {"block_bootstrap_ppl": paired_ppl_bootstrap(blocks_map["pwtp_v08"][0], blocks_map["adamw_fast"][0]), "block_bootstrap_acc_pp": paired_bootstrap_stats([a - b for a, b in zip(blocks_map["pwtp_v08"][1], blocks_map["adamw_fast"][1])])},
    }
    return {"config": vars(cfg_m), "arms": results, "paired_stats": paired}


# === EXP 2A: 64.28M 12-Layer EQUAL WALL-CLOCK (240s) SHOWDOWN ON 2x T4 ===
print("\\n=== EXP 2A: 64.28M 12-LAYER EQUAL WALL-CLOCK (240s) DUEL ON 2x T4 ===")
cfg_64m = ModernLLMConfig(vocab_size=VOCAB_SIZE, seq_len=256, d_model=512, n_heads=8, n_kv_heads=8, d_ff=1408, n_layers=12, tie_embeddings=True, group_size=128)
sh_64m = make_shared_modern_llm_init(cfg_64m, seed=2026)
exp2a_64m = run_2gpu_duel("64.3M", cfg_64m, sh_64m, wall_limit_s=240.0, max_steps=1400, ckpt_steps={100, 250, 500, 750, 1000}, total_cos_steps=1200, warmup_steps=60, gen_samples=False)
del sh_64m; reset_all_gpu_peaks()
Path("/kaggle/working/pwtp_v08_ckpt_exp2a.json").write_text(json.dumps(exp2a_64m, indent=2), encoding="utf-8")

# === EXP 2B: 124.2M GPT-2 SMALL (12L, D=768, H=12, D_ff=2048) SHOWDOWN ON 2x T4 (350 steps) ===
print("\\n=== EXP 2B: 124.2M GPT-2 SMALL (12L, D=768) HEAD-TO-HEAD ON 2x T4 (350 steps = 2.87M tokens) ===")
cfg_125m = ModernLLMConfig(vocab_size=VOCAB_SIZE, seq_len=256, d_model=768, n_heads=12, n_kv_heads=12, d_ff=2048, n_layers=12, tie_embeddings=True, group_size=128)
sh_125m = make_shared_modern_llm_init(cfg_125m, seed=2026)
exp2b_125m = run_2gpu_duel("124.2M", cfg_125m, sh_125m, wall_limit_s=None, max_steps=350, ckpt_steps={100, 200, 350}, total_cos_steps=350, warmup_steps=30, gen_samples=True)
del sh_125m; reset_all_gpu_peaks()

# === EXP 2C: 124.2M T=512 LONG-CONTEXT VRAM & OOM BOUNDARY AUDIT ON SINGLE 15.6 GB T4 ===
print("\\n=== EXP 2C: 124.2M GPT-2 SMALL (T=512) VRAM & MAX-BATCH OOM BOUNDARY ON 15.6 GB T4 ===")
cfg_125m_512 = ModernLLMConfig(vocab_size=VOCAB_SIZE, seq_len=512, d_model=768, n_heads=12, n_kv_heads=12, d_ff=2048, n_layers=12, tie_embeddings=True, group_size=128)
vram_stress = []
for B_test in [8, 12, 16, 24]:
    row_s = {"batch_size": B_test, "seq_len": 512, "tokens_per_step": B_test * 512}
    # 1. 0-BP PWTP v0.8.0 (Flash-Credit O(T) VRAM!)
    reset_all_gpu_peaks()
    try:
        m8 = PWTPModernLLMv08(cfg_125m_512, seed=42, device=dev0, use_fp16=True, use_flash_attn=True, ce_chunk_tokens=1024)
        apply_v08_triton(m8, use_flash=True)
        xs = torch.randint(0, VOCAB_SIZE, (B_test, 512), device=dev0)
        ys = torch.randint(0, VOCAB_SIZE, (B_test, 512), device=dev0)
        for _ in range(2): m8.train_batch(xs, ys, lr_scale=0.1)
        torch.cuda.synchronize(dev0); t0 = time.perf_counter()
        m8.train_batch(xs, ys, lr_scale=0.1); torch.cuda.synchronize(dev0)
        row_s["pwtp_v08_flash"] = {"ok": True, "vram_mb": round(torch.cuda.max_memory_allocated(dev0)/(1024**2), 1), "ms": round((time.perf_counter()-t0)*1000.0, 1)}
        del m8, xs, ys
    except Exception as e:
        row_s["pwtp_v08_flash"] = {"ok": False, "error": str(e)[:120]}
    reset_all_gpu_peaks()

    # 2. Backprop AdamW(Fused+SDPA)
    try:
        mt = TorchModernLLMFast(cfg_125m_512, seed=42, use_sdpa=True).to(dev0)
        ot = make_fast_adamw(mt.parameters(), 1e-3); st_sc = torch.amp.GradScaler("cuda")
        xs = torch.randint(0, VOCAB_SIZE, (B_test, 512), device=dev0)
        ys = torch.randint(0, VOCAB_SIZE, (B_test, 512), device=dev0)
        for _ in range(2):
            ot.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16): lt = F.cross_entropy(mt(xs).view(-1, VOCAB_SIZE), ys.view(-1))
            st_sc.scale(lt).backward(); st_sc.step(ot); st_sc.update()
        torch.cuda.synchronize(dev0); t0 = time.perf_counter()
        ot.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16): lt = F.cross_entropy(mt(xs).view(-1, VOCAB_SIZE), ys.view(-1))
        st_sc.scale(lt).backward(); st_sc.step(ot); st_sc.update()
        torch.cuda.synchronize(dev0)
        row_s["bp_adamw_sdpa"] = {"ok": True, "vram_mb": round(torch.cuda.max_memory_allocated(dev0)/(1024**2), 1), "ms": round((time.perf_counter()-t0)*1000.0, 1)}
        del mt, ot, st_sc, xs, ys
    except Exception as e:
        row_s["bp_adamw_sdpa"] = {"ok": False, "error": str(e)[:120]}
    reset_all_gpu_peaks()
    vram_stress.append(row_s)
    print(f"  [124.2M T=512 B={B_test:2d}] 0-BP v0.8 Flash={row_s['pwtp_v08_flash']} | BP-AdamW+SDPA={row_s['bp_adamw_sdpa']}")"""
        ),
        _code(
            """# Cell 8: Save Full Audit JSON & Crisp 4-Panel Publication Figure
import matplotlib.pyplot as plt

out_json = Path("/kaggle/working/pwtp_v08_apex_kaggle_2xt4.json")
full_report = {
    "version": "PWTP-LLM v0.8.0 Apex-GPU",
    "hardware": gpu_info,
    "preflight": {"triton_status": TRITON_STATUS, "triton_flags": TRITON_FLAGS, "use_flash_t256": USE_FLASH_T256, "fwd_diff_v8": _fwd_v8, "zero_autograd_verified": True},
    "exp0_gpu_micro_profiler": exp0_rows,
    "exp1_33m_3seed_120s": exp1_summary,
    "exp2a_64m_2xt4_240s_wallclock": exp2a_64m,
    "exp2b_124m_gpt2small_2xt4": exp2b_125m,
    "exp2c_124m_t512_vram_oom_boundary": vram_stress,
}
out_json.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
print(f"Saved full v0.8.0 Apex audit JSON -> {out_json} ({out_json.stat().st_size:,} bytes)")

fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.4), dpi=180)
fig.patch.set_facecolor("white")
C_TEAL, C_NAVY, C_AMBER, C_MINT, C_GRAY = "#0D5C5C", "#1B4F72", "#B9770E", "#2A9D8F", "#64748B"

# Panel A: Exp 1 (33.5M 3-Seed Equal-120s Wall-Clock PPL & Throughput)
ax = axes[0, 0]
keys1 = ["pwtp_v08", "muon_fast", "adamw_fast"]
names1 = ["0-BP PWTP\\nv0.8.0 Apex", "BP Muon-5NS\\n(Batched+SDPA)", "BP AdamW\\n(Fused+SDPA)"]
x1 = np.arange(3); w = 0.34
m500 = [exp1_agg[k]["st500_ppl"]["mean"] for k in keys1]
s500 = [exp1_agg[k]["st500_ppl"]["std"] for k in keys1]
m120 = [exp1_agg[k]["final_ppl"]["mean"] for k in keys1]
s120 = [exp1_agg[k]["final_ppl"]["std"] for k in keys1]
b1 = ax.bar(x1 - w/2, m500, w, yerr=s500, capsize=4, color=[C_TEAL, C_NAVY, C_AMBER], alpha=0.55, label="Equal Steps (st=500)")
b2 = ax.bar(x1 + w/2, m120, w, yerr=s120, capsize=4, color=[C_TEAL, C_NAVY, C_AMBER], edgecolor="black", lw=0.8, label="Equal Wall-Clock (120s)")
for rect, v in zip(b1, m500): ax.text(rect.get_x()+rect.get_width()/2, v+0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
for rect, v in zip(b2, m120): ax.text(rect.get_x()+rect.get_width()/2, v+0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
ax.set_xticks(x1); ax.set_xticklabels(names1)
ax.set_ylabel("Validation Perplexity (lower better)")
ax.set_title(f"A. Exp 1: 33.5M 3-Seed 120s Wall-Clock Duel (v0.8={exp1_agg['pwtp_v08']['ms_per_step']['mean']:.1f}ms/st)", fontweight="bold")
ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8)

# Panel B: Exp 2A (64.28M 12L Equal-240s Wall-Clock Curve on 2x T4!)
ax = axes[0, 1]
for key, col, mk in [("pwtp_v08", C_TEAL, "s"), ("muon_fast", C_NAVY, "o"), ("adamw_fast", C_AMBER, "^")]:
    arm = exp2a_64m["arms"][key]
    xs = [r["elapsed_s"] for r in arm["history"]] + [arm["train_wall_s"]]
    ys = [r["ppl"] for r in arm["history"]] + [arm["final_val"]["ppl"]]
    lbl = f"{arm['arm'].replace(' (2x T4)', '')}\\n(240s: {arm['final_val']['ppl']:.2f} PPL, {arm['steps']}st, {arm['peak_vram']['gpu0_mb']/1024:.1f}GB)"
    ax.plot(xs, ys, marker=mk, lw=2.3, color=col, label=lbl)
ax.set_xlabel("2x NVIDIA T4 Wall-Clock Time (seconds)")
ax.set_ylabel("Validation Perplexity (lower better)")
ax.set_title("B. Exp 2A: 64.3M 12L Equal-240s Wall-Clock Showdown on 2x T4", fontweight="bold")
ax.grid(alpha=0.25); ax.legend(fontsize=7.5)

# Panel C: Exp 2B (124.2M GPT-2 Small 12L on 2x T4 — Speed & Wall-Clock!)
ax = axes[1, 0]
for key, col, mk in [("pwtp_v08", C_TEAL, "s"), ("muon_fast", C_NAVY, "o"), ("adamw_fast", C_AMBER, "^")]:
    arm = exp2b_125m["arms"][key]
    xs = [r["elapsed_s"] for r in arm["history"]]
    ys = [r["ppl"] for r in arm["history"]]
    lbl = f"{arm['arm'].replace(' (2x T4)', '')}\\n(350st: {arm['final_val']['ppl']:.2f} PPL in {arm['train_wall_s']:.0f}s, {arm['peak_vram']['gpu0_mb']/1024:.1f}GB)"
    ax.plot(xs, ys, marker=mk, lw=2.3, color=col, label=lbl)
ax.set_xlabel("2x NVIDIA T4 Wall-Clock Time (seconds)")
ax.set_ylabel("Validation Perplexity (lower better)")
ax.set_title("C. Exp 2B: 124.2M GPT-2 Small (12L, D=768) on 2x T4", fontweight="bold")
ax.grid(alpha=0.25); ax.legend(fontsize=7.5)

# Panel D: Exp 2C (124.2M T=512 VRAM & OOM Boundary on 15.6 GB T4!)
ax = axes[1, 1]
bs_l = [f"B={r['batch_size']}\\n({r['tokens_per_step']:,} tok)" for r in vram_stress]
x4 = np.arange(len(vram_stress))
vp = [r["pwtp_v08_flash"]["vram_mb"]/1024.0 if r["pwtp_v08_flash"]["ok"] else 15.8 for r in vram_stress]
va = [r["bp_adamw_sdpa"]["vram_mb"]/1024.0 if r["bp_adamw_sdpa"]["ok"] else 15.8 for r in vram_stress]
bp_b = ax.bar(x4 - 0.18, vp, 0.34, color=C_TEAL, edgecolor="black", lw=0.7, label="0-BP PWTP v0.8.0 (Flash-Credit)")
ba_b = ax.bar(x4 + 0.18, va, 0.34, color=C_AMBER, edgecolor="black", lw=0.7, label="Backprop AdamW (Fused+SDPA)")
ax.axhline(15.64, color="red", ls="--", lw=1.2, label="Tesla T4 Limit (15.64 GB)")
for rect, r in zip(bp_b, vram_stress):
    txt = f"{r['pwtp_v08_flash']['vram_mb']/1024:.1f}GB" if r["pwtp_v08_flash"]["ok"] else "OOM"
    ax.text(rect.get_x()+rect.get_width()/2, rect.get_height()+0.25, txt, ha="center", va="bottom", fontsize=8, fontweight="bold", color=(C_TEAL if txt!="OOM" else "red"))
for rect, r in zip(ba_b, vram_stress):
    txt = f"{r['bp_adamw_sdpa']['vram_mb']/1024:.1f}GB" if r["bp_adamw_sdpa"]["ok"] else "OOM!"
    ax.text(rect.get_x()+rect.get_width()/2, rect.get_height()+0.25, txt, ha="center", va="bottom", fontsize=8, fontweight="bold", color=("black" if txt!="OOM!" else "red"))
ax.set_xticks(x4); ax.set_xticklabels(bs_l)
ax.set_ylim(0, 17.6)
ax.set_ylabel("Peak GPU VRAM (GB, lower better)")
ax.set_title("D. Exp 2C: 124.2M GPT-2 Small (T=512) VRAM & OOM Boundary (1x T4)", fontweight="bold")
ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.5)

plt.tight_layout()
fig_path = Path("/kaggle/working/pwtp_v08_apex_results.png")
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
