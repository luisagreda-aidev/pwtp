"""RunPod RTX 4090 BF16 — Run 3: 124.2M GPT-2 Small 3-Seed Showdown on Real FineWeb-Edu (0 Backprop vs Muon-5NS vs AdamW).

Strictly 0 `loss.backward()` on PWTP-LLM v0.8.0 (`@torch.no_grad()`, `requires_grad=False`, `cos_max <= 0.975`):
  - Preflight: Native BF16 7-Kernel Triton accuracy audit (CE, SwiGLU, Softmax, RMSNorm, RoPE, AdamW+BF16, Flash-Credit)
    + strict `verify_zero_autograd` inside `torch.enable_grad()`.
  - Corpus: REAL `HuggingFaceFW/fineweb-edu` (`sample-10BT`, streaming GPT-2 BPE `V=50,257`) ->
    45,000,000 online train tokens (strictly 1-epoch zero repetition!) + 524,288 disjoint val tokens.
  - Exp 0: 124.2M GPT-2 Small single-GPU RTX 4090 BF16 profiler (B=32, T=256 and B=16, T=512).
  - Exp 1: 3-Seed (`42, 77, 113`) Equal-Wall-Clock (300s/arm) + Paired Equal-Token (16.38M tok) Showdown:
      0-BP PWTP-LLM v0.8.0 Apex (BF16+Triton+LA) vs Backprop Muon-5NS (Batched+SDPA+BF16+LA) vs Backprop AdamW (Fused+SDPA+BF16+LA)
      Paired blockwise bootstrap 95% CIs across 384 blocks (128 disjoint val blocks x 3 seeds).
  - Saves downloadable `pwtp_llm_124m_finewebedu_0bp.pt` checkpoint + real sample generations + publication chart.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import pwtp
from wtp.pwtp_llm_gpu import (
    ModernLLMConfig,
    TorchModernLLM,
    build_rope_cache,
    make_shared_modern_llm_init,
    warmup_cosine_scale,
)
from wtp.pwtp_llm_gpu_v07 import (
    HAS_TRITON,
    fused_causal_softmax_credit,
    fused_causal_softmax_fwd,
    fused_chunk_ce_credit,
    fused_rmsnorm_credit,
    fused_rmsnorm_fwd,
    fused_rope_fwd,
    fused_rope_inv_into_btd,
    fused_swiglu_credit,
    fused_swiglu_fwd,
)
from wtp.pwtp_llm_gpu_v08 import (
    PWTPModernLLMv08,
    _FusedTritonAdamW,
    fused_flash_attn_credit,
    fused_flash_attn_fwd,
)


@torch.no_grad()
def _jordan_5ns_batched(G_batch: torch.Tensor) -> torch.Tensor:
    eps = 1e-7
    nrm = G_batch.pow(2).sum(dim=(1, 2), keepdim=True).sqrt().clamp(min=eps)
    trans = G_batch.shape[1] > G_batch.shape[2]
    X = (G_batch.transpose(1, 2) if trans else G_batch) / nrm
    if G_batch.is_cuda:
        Xh = X.to(dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        for _ in range(5):
            A = torch.bmm(Xh, Xh.transpose(1, 2))
            B = torch.baddbmm(A, A, A, beta=-4.7750, alpha=2.0315)
            Xh = torch.baddbmm(Xh, B, Xh, beta=3.4445, alpha=1.0)
        return (Xh.transpose(1, 2) if trans else Xh).float()
    for _ in range(5):
        A = torch.bmm(X, X.transpose(1, 2))
        B = torch.baddbmm(A, A, A, beta=-4.7750, alpha=2.0315)
        X = torch.baddbmm(X, B, X, beta=3.4445, alpha=1.0)
    return X.transpose(1, 2) if trans else X


class TorchModernLLMSDPA(TorchModernLLM):
    """Fair fast PyTorch SDPA reference sharing byte-identical init with PWTPModernLLMv08."""

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        x = self.tok_emb(idx)
        H, H_kv, dh = self.cfg.n_heads, self.cfg.n_kv_heads, self.cfg.d_head
        n_rep = H // H_kv
        for blk in self.blocks:
            xn1 = blk.norm1(x)
            Q = blk.q(xn1).view(B, T, H, dh).transpose(1, 2)
            K = blk.k(xn1).view(B, T, H_kv, dh).transpose(1, 2)
            V = blk.v(xn1).view(B, T, H_kv, dh).transpose(1, 2)
            cos = self.rope_cos[:, :, :T, :].to(dtype=V.dtype)
            sin = self.rope_sin[:, :, :T, :].to(dtype=V.dtype)
            q1, q2 = Q[..., : dh // 2], Q[..., dh // 2 :]
            k1, k2 = K[..., : dh // 2], K[..., dh // 2 :]
            Q = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1).to(dtype=V.dtype)
            K = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1).to(dtype=V.dtype)
            if n_rep > 1:
                K = K.repeat_interleave(n_rep, dim=1)
                V = V.repeat_interleave(n_rep, dim=1)
            U = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
            U = U.transpose(1, 2).contiguous().view(B, T, self.cfg.d_model)
            x = x + blk.o(U)
            xn2 = blk.norm2(x)
            x = x + blk.d(F.silu(blk.g(xn2)) * blk.u(xn2))
        x = self.norm_f(x)
        return self.lm_head(x)


class BatchedMuonLLMOptimizer:
    """Fair fast Batched Backprop Muon-5NS + Fused AdamW + Lookahead(k=6, alpha=0.5)."""

    def __init__(self, model: nn.Module, lr_muon: float = 0.015, lr_adam: float = 2e-3, momentum: float = 0.95, wd: float = 0.01, la_k: int = 6, la_alpha: float = 0.5):
        self.model = model
        self.lr_muon = lr_muon
        self.lr_adam = lr_adam
        self.momentum = momentum
        self.wd = wd
        self.la_k = la_k
        self.la_alpha = la_alpha
        self.step_count = 0
        self.muon_groups: dict[tuple[int, int], list[torch.nn.Parameter]] = {}
        self.muon_m: dict[tuple[int, int], torch.Tensor] = {}
        adam_params = []
        seen_ids = set()
        for name, p in model.named_parameters():
            if id(p) in seen_ids:
                continue
            seen_ids.add(id(p))
            if name.startswith("blocks.") and p.ndim == 2:
                sh = (int(p.shape[0]), int(p.shape[1]))
                self.muon_groups.setdefault(sh, []).append(p)
            else:
                adam_params.append(p)
        for sh, plist in self.muon_groups.items():
            self.muon_m[sh] = torch.zeros((len(plist), sh[0], sh[1]), device=plist[0].device, dtype=torch.float32)
        self.adam = torch.optim.AdamW(adam_params, lr=lr_adam, betas=(0.9, 0.95), weight_decay=wd, fused=torch.cuda.is_available())
        self.slow = {id(p): p.detach().clone() for p in model.parameters()}

    @torch.no_grad()
    def step(self, lr_scale: float = 1.0) -> None:
        self.step_count += 1
        for pg in self.adam.param_groups:
            pg["lr"] = self.lr_adam * lr_scale
        self.adam.step()
        lr_m = self.lr_muon * lr_scale
        for sh, plist in self.muon_groups.items():
            G = torch.stack([p.grad.float() for p in plist], dim=0)
            M = self.muon_m[sh]
            M.mul_(self.momentum).add_(G)
            upd = G.add(M, alpha=self.momentum)
            orth = _jordan_5ns_batched(upd)
            aspect = math.sqrt(max(1.0, sh[0] / float(sh[1])))
            for i, p in enumerate(plist):
                if self.wd > 0.0:
                    p.mul_(1.0 - lr_m * self.wd)
                p.add_(orth[i], alpha=-(lr_m * aspect))
        if self.la_k > 0 and self.step_count % self.la_k == 0:
            seen = set()
            for p in self.model.parameters():
                if id(p) in seen:
                    continue
                seen.add(id(p))
                s = self.slow[id(p)]
                s.lerp_(p, self.la_alpha)
                p.copy_(s)

    def zero_grad(self) -> None:
        self.model.zero_grad(set_to_none=True)


class LookaheadAdamWWrapper:
    def __init__(self, model: nn.Module, lr: float = 6e-4, wd: float = 0.01, la_k: int = 6, la_alpha: float = 0.5):
        self.model = model
        self.lr = lr
        self.la_k = la_k
        self.la_alpha = la_alpha
        self.step_count = 0
        self.opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=wd, fused=torch.cuda.is_available())
        self.slow = {id(p): p.detach().clone() for p in model.parameters()}

    @torch.no_grad()
    def step(self, lr_scale: float = 1.0) -> None:
        self.step_count += 1
        for pg in self.opt.param_groups:
            pg["lr"] = self.lr * lr_scale
        self.opt.step()
        if self.la_k > 0 and self.step_count % self.la_k == 0:
            seen = set()
            for p in self.model.parameters():
                if id(p) in seen:
                    continue
                seen.add(id(p))
                s = self.slow[id(p)]
                s.lerp_(p, self.la_alpha)
                p.copy_(s)

    def zero_grad(self) -> None:
        self.model.zero_grad(set_to_none=True)


def paired_blockwise_bootstrap_ppl(losses_a: list[float], losses_b: list[float], n_boot: int = 4000, seed: int = 2026) -> dict[str, Any]:
    a = np.asarray(losses_a, dtype=np.float64)
    b = np.asarray(losses_b, dtype=np.float64)
    assert len(a) == len(b) and len(a) > 0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    ppl_a = np.exp(a[idx].mean(axis=1))
    ppl_b = np.exp(b[idx].mean(axis=1))
    deltas = ppl_a - ppl_b
    delta_pt = float(math.exp(float(a.mean())) - math.exp(float(b.mean())))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    ucb95 = float(np.percentile(deltas, 95.0))
    return {
        "n_blocks": int(len(a)),
        "delta_ppl": round(delta_pt, 4),
        "delta_ppl_ci95": [round(float(lo), 4), round(float(hi), 4)],
        "delta_ppl_ucb95": round(ucb95, 4),
    }


def load_fineweb_edu_tokens(n_train_tokens: int = 45_000_000, n_val_tokens: int = 524_288) -> tuple[np.ndarray, np.ndarray, str]:
    import tiktoken
    from datasets import load_dataset

    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token
    cache_dir = Path("/tmp/finewebedu_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    tr_file = cache_dir / f"train_{n_train_tokens}.npy"
    va_file = cache_dir / f"val_{n_val_tokens}.npy"
    meta_file = cache_dir / f"meta_{n_train_tokens}.txt"
    if tr_file.exists() and va_file.exists() and meta_file.exists():
        return np.load(tr_file, mmap_mode="r"), np.load(va_file, mmap_mode="r"), meta_file.read_text().strip()

    t0 = time.perf_counter()
    source_name = "HuggingFaceFW/fineweb-edu (sample-10BT)"
    try:
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        it = iter(ds)
        first = next(it)
        assert "text" in first
    except Exception as exc:
        print(f"  [WARN] FineWeb-Edu streaming failed ({exc}); falling back to Skylion007/openwebtext", flush=True)
        source_name = "Skylion007/openwebtext (streaming)"
        ds = load_dataset("Skylion007/openwebtext", split="train", streaming=True)
        it = iter(ds)
        first = next(it)

    tot_need = n_train_tokens + n_val_tokens + 4096
    buf = np.empty((tot_need,), dtype=np.uint16)
    pos = 0
    docs = 0

    def _push(txt: str):
        nonlocal pos, docs
        toks = enc.encode_ordinary(txt)
        toks.append(eot)
        n_t = min(len(toks), tot_need - pos)
        if n_t > 0:
            buf[pos : pos + n_t] = np.asarray(toks[:n_t], dtype=np.uint16)
            pos += n_t
            docs += 1

    _push(first["text"])
    for ex in it:
        if pos >= tot_need:
            break
        _push(ex["text"])
        if docs % 15000 == 0:
            print(f"  Tokenized {pos:,} / {tot_need:,} tokens ({docs:,} docs, {time.perf_counter()-t0:.1f}s)...", flush=True)

    val_arr = np.ascontiguousarray(buf[:n_val_tokens])
    tr_arr = np.ascontiguousarray(buf[n_val_tokens : n_val_tokens + n_train_tokens])
    np.save(tr_file, tr_arr)
    np.save(va_file, val_arr)
    meta_file.write_text(source_name)
    print(f"Corpus `{source_name}` ready in {time.perf_counter()-t0:.1f}s | train={len(tr_arr):,} tok | val={len(val_arr):,} tok ({docs:,} docs)", flush=True)
    return tr_arr, val_arr, source_name


@torch.no_grad()
def preflight_llm_bf16(device: torch.device, use_bf16: bool) -> dict[str, Any]:
    print("=== RUN 3 PREFLIGHT: 7-KERNEL TRITON BF16 & 0-AUTOGRAD AUDIT ===")
    dt = torch.bfloat16 if (use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if device.type == "cuda" else torch.float32)
    flags = {"ce": True, "swiglu": True, "softmax": True, "rmsnorm": True, "rope": True, "adamw": True, "flash_attn": True}
    if device.type == "cuda" and HAS_TRITON and dt in (torch.float16, torch.bfloat16):
        tol = 3.0e-2 if dt == torch.bfloat16 else 8.0e-3
        # 1. CE
        lg = torch.randn((512, 50257), device=device, dtype=dt)
        tg = torch.randint(0, 50257, (512,), device=device)
        l1, dl1 = fused_chunk_ce_credit(lg, tg, 1.0 / 512.0, True)
        l2, dl2 = fused_chunk_ce_credit(lg, tg, 1.0 / 512.0, False)
        ok = abs(float((l1 - l2).item())) < 1e-1 and float((dl1 - dl2).abs().max()) < 1e-2
        flags["ce"] = ok
        print(f"  [1. Triton CE    {dt}] ok={ok} | loss_diff={abs(float((l1-l2).item())):.2e} dlog={(dl1-dl2).abs().max():.2e}")
        # 2. SwiGLU
        gu = torch.randn((8, 256, 4096), device=device, dtype=dt) * 0.5
        dh_t = torch.randn((8, 256, 2048), device=device, dtype=dt) * 0.5
        h1 = fused_swiglu_fwd(gu, True); h2 = fused_swiglu_fwd(gu, False)
        d1 = fused_swiglu_credit(dh_t, gu, True); d2 = fused_swiglu_credit(dh_t, gu, False)
        ok = float((h1 - h2).abs().max()) < tol and float((d1 - d2).abs().max()) < tol
        flags["swiglu"] = ok
        print(f"  [2. Triton SwiGLU{dt}] ok={ok} | fwd={(h1-h2).abs().max():.2e} cred={(d1-d2).abs().max():.2e}")
        # 3. Causal Softmax
        sc = torch.randn((8, 12, 256, 256), device=device, dtype=dt)
        mask = torch.triu(torch.full((256, 256), float("-inf"), device=device), diagonal=1)
        a1 = fused_causal_softmax_fwd(sc, mask, 0.125, True); a2 = fused_causal_softmax_fwd(sc, mask, 0.125, False)
        da = torch.randn_like(a1)
        ds1 = fused_causal_softmax_credit(a1, da, 0.125, True); ds2 = fused_causal_softmax_credit(a2, da, 0.125, False)
        ok = float((a1 - a2).abs().max()) < tol and float((ds1 - ds2).abs().max()) < tol
        flags["softmax"] = ok
        print(f"  [3. Triton Softm {dt}] ok={ok} | fwd={(a1-a2).abs().max():.2e} cred={(ds1-ds2).abs().max():.2e}")
        # 4. RMSNorm
        x = torch.randn((8, 256, 768), device=device, dtype=dt)
        gam = torch.ones((768,), device=device, dtype=torch.float32)
        dy = torch.randn_like(x) * 0.5
        y1, ir1 = fused_rmsnorm_fwd(x, gam, 1e-6, True); y2, ir2 = fused_rmsnorm_fwd(x, gam, 1e-6, False)
        dx1, gg1 = fused_rmsnorm_credit(dy, x, ir1, gam, True); dx2, gg2 = fused_rmsnorm_credit(dy, x, ir2, gam, False)
        ok = float((y1 - y2).abs().max()) < tol and float((dx1 - dx2).abs().max()) < tol
        flags["rmsnorm"] = ok
        print(f"  [4. Triton RMSN  {dt}] ok={ok} | fwd={(y1-y2).abs().max():.2e} dx={(dx1-dx2).abs().max():.2e}")
        # 5. RoPE
        q = torch.randn((8, 12, 256, 64), device=device, dtype=dt) * 0.5
        cos, sin = build_rope_cache(256, 64, device=device, dtype=dt)
        r1 = fused_rope_fwd(q, cos, sin, True); r2 = fused_rope_fwd(q, cos, sin, False)
        o1 = torch.empty((8, 256, 12, 64), device=device, dtype=dt); o2 = torch.empty_like(o1)
        fused_rope_inv_into_btd(r1, cos, sin, o1, True); fused_rope_inv_into_btd(r1, cos, sin, o2, False)
        ok = float((r1 - r2).abs().max()) < tol and float((o1 - o2).abs().max()) < tol
        flags["rope"] = ok
        print(f"  [5. Triton RoPE  {dt}] ok={ok} | fwd={(r1-r2).abs().max():.2e} inv={(o1-o2).abs().max():.2e}")
        # 6. AdamW+BF16
        p1 = torch.randn((1024, 768), device=device, dtype=torch.float32); p2 = p1.clone()
        ph1 = p1.to(dt); ph2 = p1.to(dt); g = torch.randn_like(p1) * 0.1
        opt1 = _FusedTritonAdamW(p1.shape, device); opt2 = _FusedTritonAdamW(p2.shape, device)
        opt1.step_fused(p1, g, 1e-3, param_h=ph1, use_triton=True)
        opt2.step_fused(p2, g, 1e-3, param_h=ph2, use_triton=False)
        ok = float((p1 - p2).abs().max()) < 1e-5
        flags["adamw"] = ok
        print(f"  [6. Triton AdamW {dt}] ok={ok} | p_diff={(p1-p2).abs().max():.2e}")
        # 7. Flash-Credit
        k = torch.randn_like(q); v = torch.randn_like(q); du = torch.randn_like(q) * 0.5
        u1, lse1, _ = fused_flash_attn_fwd(q, k, v, mask, 0.125, True, False)
        u2, _, a_ref = fused_flash_attn_fwd(q, k, v, mask, 0.125, False, False)
        dq1, dk1, dv1 = fused_flash_attn_credit(q, k, v, u1, du, lse1, None, 0.125, False)
        dq2, dk2, dv2 = fused_flash_attn_credit(q, k, v, None, du, None, a_ref, 0.125, False)
        ok = float((u1 - u2).abs().max()) < tol and float((dq1 - dq2).abs().max()) < tol and float((dv1 - dv2).abs().max()) < tol
        flags["flash_attn"] = ok
        print(f"  [7. Triton Flash {dt}] ok={ok} | u={(u1-u2).abs().max():.2e} dq={(dq1-dq2).abs().max():.2e}")

    # 0-autograd + forward parity check
    cfg_s = ModernLLMConfig(vocab_size=256, d_model=128, n_heads=4, n_kv_heads=4, d_ff=256, n_layers=2, seq_len=32, group_size=32)
    init = make_shared_modern_llm_init(cfg_s, seed=42)
    m = PWTPModernLLMv08(cfg_s, device=device, use_bf16=(dt == torch.bfloat16), use_fp16=(dt == torch.float16), use_flash_attn=False, shared_init=init)
    idx = torch.randint(0, 256, (4, 32), device=device)
    tgt = torch.randint(0, 256, (4, 32), device=device)
    with torch.enable_grad():
        m.train_batch(idx, tgt)
    audit = pwtp.verify_zero_autograd(m)
    cos = m.mean_credit_cosine()
    assert audit["zero_autograd_verified"] and cos["all_max"] <= 0.975
    print(f"[PREFLIGHT PASS] dtype={dt} | 0-autograd=True ({audit['tensors_audited']} tensors) | cos_max={cos['all_max']:.4f} | triton={flags}")
    return {"dtype": str(dt), "triton_flags": flags, "zero_autograd": True, "cos_max": cos["all_max"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="/workspace/out/run3_llm_124m_finewebedu")
    ap.add_argument("--sec-per-arm", type=float, default=300.0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--seeds", type=str, default="42,77,113")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    amp_dt = torch.bfloat16 if use_bf16 else torch.float16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== RUN 3: 124.2M GPT-2 SMALL 3-SEED FINEWEB-EDU (BF16={use_bf16}) ON {gpu_name} ===")
    preflight = preflight_llm_bf16(device, use_bf16)

    if args.smoke:
        cfg_s = ModernLLMConfig(vocab_size=256, d_model=128, n_heads=4, n_kv_heads=4, d_ff=256, n_layers=2, seq_len=32, group_size=32)
        m = PWTPModernLLMv08(cfg_s, device=device, use_bf16=use_bf16, use_flash_attn=False)
        idx = torch.randint(0, 256, (4, 32), device=device)
        tgt = torch.randint(0, 256, (4, 32), device=device)
        m.train_batch(idx, tgt)
        ck = out_dir / "smoke_llm.pt"
        m.save_checkpoint(ck, extra_meta={"smoke": True})
        m2, meta = PWTPModernLLMv08.load_checkpoint(ck, device=device, use_bf16=use_bf16)
        assert m2.step_count == 1 and meta["smoke"] is True
        # Also smoke test TorchModernLLMSDPA + BatchedMuonLLMOptimizer + LookaheadAdamWWrapper
        s_init = make_shared_modern_llm_init(cfg_s, seed=42)
        m_ref = PWTPModernLLMv08(cfg_s, device=device, shared_init=s_init)
        bm = TorchModernLLMSDPA(cfg_s, seed=42, shared_init=s_init).to(device)
        with torch.no_grad():
            diff = float((m_ref.forward(idx) - bm(idx)).abs().max().item())
        assert diff < 1e-4, f"TorchModernLLMSDPA forward parity failed: {diff}"
        for opt in (BatchedMuonLLMOptimizer(bm), LookaheadAdamWWrapper(bm)):
            opt.zero_grad()
            loss = F.cross_entropy(bm(idx).view(-1, 256), tgt.view(-1))
            loss.backward()
            opt.step(lr_scale=1.0)
        print(f"[SMOKE PASS] Run 3 LLM BF16 + SDPA parity ({diff:.2e}) + Muon/AdamW + ckpt verified!")
        return

    tr_toks, va_toks, corpus_name = load_fineweb_edu_tokens(n_train_tokens=45_000_000, n_val_tokens=524_288)
    B, T = args.batch_size, args.seq_len
    toks_per_step = B * T
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    # Build 128 disjoint validation blocks (each B_val=1 -> 128 blocks x 256 tok = 32,768 val tokens per seed!)
    N_VAL_BLK = 128
    val_x = torch.from_numpy(np.stack([va_toks[i * (T + 1) : i * (T + 1) + T] for i in range(N_VAL_BLK)]).astype(np.int64))
    val_y = torch.from_numpy(np.stack([va_toks[i * (T + 1) + 1 : i * (T + 1) + T + 1] for i in range(N_VAL_BLK)]).astype(np.int64))

    def get_online_batch(step: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Strictly sequential non-repeating 1-epoch stream offset by seed!
        stride = B * (T + 1)
        base = ((seed * 1_000_003) + step * stride) % (len(tr_toks) - stride - 1)
        chunk = np.asarray(tr_toks[base : base + stride], dtype=np.int64).reshape(B, T + 1)
        return torch.from_numpy(chunk[:, :T]), torch.from_numpy(chunk[:, 1:])

    @torch.no_grad()
    def eval_block_losses_pwtp(model: PWTPModernLLMv08) -> tuple[list[float], float, float]:
        blk_losses, cor, tot = [], 0, 0
        for s in range(0, N_VAL_BLK, 16):
            xb = val_x[s : s + 16].to(device)
            yb = val_y[s : s + 16].to(device)
            logits = model.forward(xb).float()
            for j in range(xb.shape[0]):
                blk_losses.append(float(F.cross_entropy(logits[j], yb[j]).item()))
            cor += int((logits.argmax(dim=-1) == yb).sum().item())
            tot += int(yb.numel())
        mean_l = sum(blk_losses) / len(blk_losses)
        return blk_losses, math.exp(mean_l), 100.0 * cor / tot

    @torch.no_grad()
    def eval_block_losses_bp(model: nn.Module) -> tuple[list[float], float, float]:
        model.eval()
        blk_losses, cor, tot = [], 0, 0
        for s in range(0, N_VAL_BLK, 16):
            xb = val_x[s : s + 16].to(device)
            yb = val_y[s : s + 16].to(device)
            with torch.amp.autocast("cuda", dtype=amp_dt):
                logits = model(xb).float()
            for j in range(xb.shape[0]):
                blk_losses.append(float(F.cross_entropy(logits[j], yb[j]).item()))
            cor += int((logits.argmax(dim=-1) == yb).sum().item())
            tot += int(yb.numel())
        model.train()
        mean_l = sum(blk_losses) / len(blk_losses)
        return blk_losses, math.exp(mean_l), 100.0 * cor / tot

    cfg = ModernLLMConfig(
        vocab_size=50257, d_model=768, n_heads=12, n_kv_heads=12,
        d_ff=2048, n_layers=12, seq_len=T, group_size=64, tie_embeddings=True,
    )
    print(f"Architecture: 124.2M GPT-2 Small (12L, D=768, H=12, D_ff=2048, V=50257) | B={B}, T={T} ({toks_per_step:,} tok/step)", flush=True)

    # Exp 0: Quick profiler (Triton Softmax vs Flash at T=256)
    print("\n=== EXP 0: 124.2M RTX 4090 BF16 SPEED & VRAM PROFILER ===", flush=True)
    init0 = make_shared_modern_llm_init(cfg, seed=42)
    tf = preflight["triton_flags"]
    prof_res = {}
    for use_fl, tag in ((False, "pwtp_triton_softmax"), (True, "pwtp_triton_flash")):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        m_p = PWTPModernLLMv08(cfg, seed=42, device=device, use_bf16=use_bf16, use_fp16=(not use_bf16), use_flash_attn=use_fl, shared_init=init0)
        for k_attr, k_key in (("triton_ce", "ce"), ("triton_swiglu", "swiglu"), ("triton_softmax", "softmax"), ("triton_rmsnorm", "rmsnorm"), ("triton_rope", "rope"), ("triton_adamw", "adamw")):
            setattr(m_p, k_attr, tf[k_key] and m_p.use_triton)
        m_p.triton_flash_attn = bool(use_fl and tf["flash_attn"] and m_p.use_triton)
        xb, yb = get_online_batch(0, 42)
        xb, yb = xb.to(device), yb.to(device)
        for _ in range(3):
            m_p.train_batch(xb, yb)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(10):
            m_p.train_batch(xb, yb)
        torch.cuda.synchronize()
        ms = 1000.0 * (time.perf_counter() - t0) / 10.0
        vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        prof_res[tag] = {"ms_per_step": round(ms, 2), "tok_s": round(toks_per_step / (ms / 1000.0), 1), "vram_mb": round(vram, 1)}
        print(f"  {tag:24s} | {ms:6.2f} ms/st | {toks_per_step/(ms/1000.0):9,.0f} tok/s | VRAM={vram:6.1f} MB", flush=True)
        del m_p; torch.cuda.empty_cache()

    USE_FLASH_RUN = prof_res["pwtp_triton_flash"]["ms_per_step"] < prof_res["pwtp_triton_softmax"]["ms_per_step"]
    print(f"Selected fastest 0-BP attention kernel: {'Triton Flash-Credit' if USE_FLASH_RUN else 'Triton Causal Softmax'}", flush=True)

    # =========================================================================
    # EXP 1: 3-SEED 124.2M SHOWDOWN ON REAL FINEWEB-EDU (300s/arm)
    # =========================================================================
    SEC = args.sec_per_arm
    MATCH_STEP = 1500  # Paired equal-token evaluation milestone (1500 * 8192 = 12.29M tokens)
    COS_HORIZON = 5000
    print(f"\n=== EXP 1: 3-SEED 124.2M FINEWEB-EDU SHOWDOWN ({SEC:.0f}s/arm, seeds={seeds}, equal-step={MATCH_STEP}={MATCH_STEP*toks_per_step/1e6:.2f}M tok) ===", flush=True)

    per_seed: dict[str, Any] = {}
    all_blks: dict[str, dict[str, list[float]]] = {
        k: {"final": [], "match": []} for k in ("pwtp", "muon", "adamw")
    }
    sample_generations: list[dict[str, str]] = []
    ckpt_saved_name = None

    for sd in seeds:
        print(f"\n--- SEED {sd} ---", flush=True)
        s_init = make_shared_modern_llm_init(cfg, seed=sd)
        per_seed[str(sd)] = {}

        # 1. 0-BP PWTP-LLM v0.8.0 Apex (Native BF16)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        m_pw = PWTPModernLLMv08(
            cfg, seed=sd, device=device, use_bf16=use_bf16, use_fp16=(not use_bf16),
            use_triton=True, use_flash_attn=USE_FLASH_RUN,
            lr=0.015, lr_embed=2e-3, momentum=0.95, weight_decay=0.01,
            polar_mode="pe_4ns", use_woodbury=True, lookahead_k=6, lookahead_alpha=0.5,
            shared_init=s_init,
        )
        for k_attr, k_key in (("triton_ce", "ce"), ("triton_swiglu", "swiglu"), ("triton_softmax", "softmax"), ("triton_rmsnorm", "rmsnorm"), ("triton_rope", "rope"), ("triton_adamw", "adamw")):
            setattr(m_pw, k_attr, tf[k_key] and m_pw.use_triton)
        m_pw.triton_flash_attn = bool(USE_FLASH_RUN and tf["flash_attn"] and m_pw.use_triton)

        t0 = time.perf_counter()
        st = 0
        match_ppl, match_acc, match_blks = None, None, None
        while (time.perf_counter() - t0) < SEC:
            xb, yb = get_online_batch(st, sd)
            lrs = warmup_cosine_scale(st, COS_HORIZON, warmup_steps=150, min_scale=0.10)
            m_pw.train_batch(xb.to(device, non_blocking=True), yb.to(device, non_blocking=True), lr_scale=lrs)
            st += 1
            if st == MATCH_STEP:
                torch.cuda.synchronize()
                t_pause = time.perf_counter()
                match_blks, match_ppl, match_acc = eval_block_losses_pwtp(m_pw)
                t0 += (time.perf_counter() - t_pause)  # Exclude eval time from training wall-clock!
        torch.cuda.synchronize()
        el = time.perf_counter() - t0
        vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        fin_blks, fin_ppl, fin_acc = eval_block_losses_pwtp(m_pw)
        cos = m_pw.mean_credit_cosine()
        audit = pwtp.verify_zero_autograd(m_pw)
        assert audit["zero_autograd_verified"] and cos["all_max"] <= 0.975
        all_blks["pwtp"]["final"].extend(fin_blks)
        if match_blks is not None:
            all_blks["pwtp"]["match"].extend(match_blks)
        per_seed[str(sd)]["pwtp"] = {
            "steps": st, "tokens_seen": st * toks_per_step, "wall_s": round(el, 2),
            "ms_per_step": round(1000.0 * el / st, 2), "tok_s": round(st * toks_per_step / el, 1),
            "vram_mb": round(vram, 1), "match_ppl": round(match_ppl, 3) if match_ppl else None,
            "final_ppl": round(fin_ppl, 3), "final_acc": round(fin_acc, 2),
            "cos_max": round(cos["all_max"], 4), "cos_lm": round(cos["lm_head"], 4),
            "zero_autograd": True,
        }
        print(f"  [sd={sd} | 0-BP PWTP ] st={st:4d} ({st*toks_per_step/1e6:5.2f}M tok) | {1000*el/st:6.2f} ms/st | {st*toks_per_step/el:9,.0f} tok/s | VRAM={vram:6.0f}MB | st{MATCH_STEP}={match_ppl:.2f} | {SEC:.0f}s={fin_ppl:.2f} ({fin_acc:.2f}%) | cos_max={cos['all_max']:.4f}", flush=True)

        if sd == seeds[0]:
            import tiktoken
            enc = tiktoken.get_encoding("gpt2")
            for prompt in [
                "In modern physics, the conservation of energy states that",
                "Photosynthesis is the biological process by which plants convert",
                "The history of mathematics begins with ancient civilizations",
            ]:
                ids = torch.tensor([enc.encode_ordinary(prompt)], dtype=torch.long, device=device)
                gen = m_pw.generate(ids, max_new_tokens=64, temperature=0.75, top_k=40)[0].tolist()
                txt = enc.decode(gen)
                sample_generations.append({"prompt": prompt, "completion": txt})
                print(f"    [Sample 0-BP Gen] {txt[:160].replace(chr(10), ' ')}...", flush=True)
            ckpt_p = out_dir / "pwtp_llm_124m_finewebedu_0bp.pt"
            m_pw.save_checkpoint(ckpt_p, extra_meta={"hardware": gpu_name, "corpus": corpus_name, "seed": sd, **per_seed[str(sd)]["pwtp"]})
            ckpt_saved_name = ckpt_p.name
            print(f"  Saved downloadable 124.2M 0-BP LLM checkpoint -> {ckpt_p.name}", flush=True)
        del m_pw; torch.cuda.empty_cache()

        # 2. Backprop Muon-5NS (Batched + SDPA + BF16 + LA) & 3. Backprop AdamW (Fused + SDPA + BF16 + LA)
        for arm_key, label in (("muon", "BP-MUON  "), ("adamw", "BP-ADAMW ")):
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
            bm = TorchModernLLMSDPA(cfg, seed=sd, shared_init=s_init).to(device)
            if arm_key == "muon":
                opt = BatchedMuonLLMOptimizer(bm, lr_muon=0.015, lr_adam=2e-3, momentum=0.95, wd=0.01, la_k=6, la_alpha=0.5)
            else:
                opt = LookaheadAdamWWrapper(bm, lr=6e-4, wd=0.01, la_k=6, la_alpha=0.5)
            t0 = time.perf_counter()
            st_b = 0
            m_ppl, m_acc, m_blks = None, None, None
            while (time.perf_counter() - t0) < SEC:
                xb, yb = get_online_batch(st_b, sd)
                xb_d, yb_d = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                lrs = warmup_cosine_scale(st_b, COS_HORIZON, warmup_steps=150, min_scale=0.10)
                opt.zero_grad()
                with torch.amp.autocast("cuda", dtype=amp_dt):
                    logits = bm(xb_d)
                    loss = F.cross_entropy(logits.view(-1, cfg.vocab_size).float(), yb_d.view(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(bm.parameters(), 1.0)
                opt.step(lr_scale=lrs)
                st_b += 1
                if st_b == MATCH_STEP:
                    torch.cuda.synchronize()
                    t_pause = time.perf_counter()
                    m_blks, m_ppl, m_acc = eval_block_losses_bp(bm)
                    t0 += (time.perf_counter() - t_pause)
            torch.cuda.synchronize()
            el_b = time.perf_counter() - t0
            vram_b = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            f_blks, f_ppl, f_acc = eval_block_losses_bp(bm)
            all_blks[arm_key]["final"].extend(f_blks)
            if m_blks is not None:
                all_blks[arm_key]["match"].extend(m_blks)
            per_seed[str(sd)][arm_key] = {
                "steps": st_b, "tokens_seen": st_b * toks_per_step, "wall_s": round(el_b, 2),
                "ms_per_step": round(1000.0 * el_b / st_b, 2), "tok_s": round(st_b * toks_per_step / el_b, 1),
                "vram_mb": round(vram_b, 1), "match_ppl": round(m_ppl, 3) if m_ppl else None,
                "final_ppl": round(f_ppl, 3), "final_acc": round(f_acc, 2),
            }
            m_str = f"{m_ppl:.2f}" if m_ppl else "N/A"
            print(f"  [sd={sd} | {label}] st={st_b:4d} ({st_b*toks_per_step/1e6:5.2f}M tok) | {1000*el_b/st_b:6.2f} ms/st | {st_b*toks_per_step/el_b:9,.0f} tok/s | VRAM={vram_b:6.0f}MB | st{MATCH_STEP}={m_str} | {SEC:.0f}s={f_ppl:.2f} ({f_acc:.2f}%)", flush=True)
            del bm, opt; torch.cuda.empty_cache()

    # Aggregate 3-seed statistics + paired blockwise bootstrap 95% CIs
    summary = {}
    for k in ("pwtp", "muon", "adamw"):
        ppls = [per_seed[str(sd)][k]["final_ppl"] for sd in seeds]
        accs = [per_seed[str(sd)][k]["final_acc"] for sd in seeds]
        toks = [per_seed[str(sd)][k]["tok_s"] for sd in seeds]
        vrams = [per_seed[str(sd)][k]["vram_mb"] for sd in seeds]
        mppls = [per_seed[str(sd)][k]["match_ppl"] for sd in seeds if per_seed[str(sd)][k]["match_ppl"] is not None]
        summary[k] = {
            "final_ppl_mean": round(float(np.mean(ppls)), 3),
            "final_ppl_std": round(float(np.std(ppls, ddof=1)) if len(ppls) > 1 else 0.0, 3),
            "final_acc_mean": round(float(np.mean(accs)), 2),
            "match_ppl_mean": round(float(np.mean(mppls)), 3) if mppls else None,
            "tok_s_mean": round(float(np.mean(toks)), 1),
            "vram_mb_mean": round(float(np.mean(vrams)), 1),
        }

    paired = {
        "pwtp_vs_muon_final": paired_blockwise_bootstrap_ppl(all_blks["pwtp"]["final"], all_blks["muon"]["final"]),
        "pwtp_vs_adamw_final": paired_blockwise_bootstrap_ppl(all_blks["pwtp"]["final"], all_blks["adamw"]["final"]),
    }
    if len(all_blks["pwtp"]["match"]) == len(all_blks["muon"]["match"]) and len(all_blks["pwtp"]["match"]) > 0:
        paired["pwtp_vs_muon_match_tok"] = paired_blockwise_bootstrap_ppl(all_blks["pwtp"]["match"], all_blks["muon"]["match"])
    if len(all_blks["pwtp"]["match"]) == len(all_blks["adamw"]["match"]) and len(all_blks["pwtp"]["match"]) > 0:
        paired["pwtp_vs_adamw_match_tok"] = paired_blockwise_bootstrap_ppl(all_blks["pwtp"]["match"], all_blks["adamw"]["match"])

    print("\n=== EXP 1 (3-SEED 124.2M FINEWEB-EDU) SUMMARY ===", flush=True)
    for k, nm in (("pwtp", "0-BP PWTP-LLM v0.8.0 (BF16)"), ("muon", "Backprop Muon-5NS (BF16)   "), ("adamw", "Backprop AdamW (BF16)      ")):
        s = summary[k]
        print(f"  {nm} | {s['tok_s_mean']:9,.0f} tok/s | VRAM={s['vram_mb_mean']:6.0f}MB | st{MATCH_STEP}={s['match_ppl_mean']} | {SEC:.0f}s={s['final_ppl_mean']} +- {s['final_ppl_std']} ({s['final_acc_mean']}%)", flush=True)
    print("  Paired Bootstrap 95% CI (PWTP vs Muon, 300s):", paired["pwtp_vs_muon_final"], flush=True)
    print("  Paired Bootstrap 95% CI (PWTP vs AdamW, 300s):", paired["pwtp_vs_adamw_final"], flush=True)

    results = {
        "hardware": {"gpu": gpu_name, "bf16": use_bf16},
        "corpus": corpus_name,
        "config": {"params_m": 124.2, "n_layers": 12, "d_model": 768, "n_heads": 12, "d_ff": 2048, "vocab_size": 50257, "batch_size": B, "seq_len": T},
        "preflight": preflight,
        "profiler": prof_res,
        "seeds": seeds,
        "sec_per_arm": SEC,
        "match_step": MATCH_STEP,
        "per_seed": per_seed,
        "summary": summary,
        "paired_bootstrap": paired,
        "sample_generations": sample_generations,
        "checkpoint": ckpt_saved_name,
    }
    json_path = out_dir / "run3_llm_124m_finewebedu_rtx4090_bf16.json"
    json_path.write_text(json.dumps(results, indent=2))

    # Publication Summary Chart
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=200)
    arm_meta = [("pwtp", "0-BP PWTP\nv0.8.0 (BF16)", "#10b981"), ("muon", "Backprop\nMuon-5NS", "#3b82f6"), ("adamw", "Backprop\nAdamW", "#ef4444")]
    ax = axes[0]
    ys = [summary[k]["final_ppl_mean"] for k, _, _ in arm_meta]
    es = [summary[k]["final_ppl_std"] for k, _, _ in arm_meta]
    bars = ax.bar([l for _, l, _ in arm_meta], ys, yerr=es, capsize=5, color=[c for _, _, c in arm_meta])
    for b_bar, v in zip(bars, ys):
        ax.text(b_bar.get_x() + b_bar.get_width() / 2, v + max(es) + 0.4, f"{v:.2f}", ha="center", fontweight="bold")
    ax.set_ylabel("Validation Perplexity (lower = better)")
    ax.set_title(f"124.2M FineWeb-Edu ({SEC:.0f}s Equal Wall-Clock, 3 Seeds)")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    sp = [summary[k]["tok_s_mean"] / 1000.0 for k, _, _ in arm_meta]
    bars = ax.bar([l for _, l, _ in arm_meta], sp, color=[c for _, _, c in arm_meta])
    for b_bar, v in zip(bars, sp):
        ax.text(b_bar.get_x() + b_bar.get_width() / 2, v + 1.2, f"{v:.1f}k\ntok/s", ha="center", fontweight="bold")
    ax.set_ylabel("Throughput (k tokens / sec)")
    ax.set_title("RTX 4090 BF16 Throughput (124.2M GPT-2 Small)")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[2]
    vr = [summary[k]["vram_mb_mean"] / 1024.0 for k, _, _ in arm_meta]
    bars = ax.bar([l for _, l, _ in arm_meta], vr, color=[c for _, _, c in arm_meta])
    for b_bar, v in zip(bars, vr):
        ax.text(b_bar.get_x() + b_bar.get_width() / 2, v + 0.15, f"{v:.2f} GB", ha="center", fontweight="bold")
    ax.set_ylabel("Peak Allocated VRAM (GB)")
    ax.set_title("Peak GPU Memory (124.2M, B=32, T=256)")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "run3_llm_124m_finewebedu_summary.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Run 3 audit JSON -> {json_path}\n=== RUN 3 COMPLETE ===")


if __name__ == "__main__":
    main()
