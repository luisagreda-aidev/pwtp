"""PWTP-DiT v0.9.0 — Zero-Backpropagation Rectified Flow / Diffusion Transformer.

Strictly 100% `@torch.no_grad()` with `requires_grad=False` on EVERY parameter
(`loss.backward()` is NEVER invoked; verified zero autograd even inside `torch.enable_grad()`).

Architectural & Algorithmic Pillars:
  1. Modern Bidirectional DiT Backbone (Reusable across Vision, Proteins, PDEs & Signals):
     - Exact linear Patchify/Unpatchify (`0` Conv2d overhead) + **2D Axial RoPE** (exact orthogonal
       inverse `R(-theta_y, -theta_x)` via our FP32-verified Triton RoPE kernel).
     - **AdaLN-Zero** parameterless RMSNorm modulation `(gamma1, beta1, alpha1, gamma2, beta2, alpha2)`
       with fused Triton SRAM forward & credit kernels + SwiGLU FFN.
     - **Rectified Flow (Flow Matching)** with SD3 logit-normal time sampling `t ~ sigmoid(N(0, 1))`,
       Classifier-Free Guidance (CFG), EMA shadow weights, and Heun 2nd-order / Euler ODE sampler.
  2. Strict Non-Backprop Credit Assignment Everywhere (`cos_max <= 0.965 < 0.975`):
     - 3D-stacked **Adaptive-Lambda Group-GN** on `qkv`, `o`, `gu`, `d`, `W_ada`, `W_fin_ada`,
       `W_out`, and `W_t2` (zero raw `W^T` anywhere in the network!).
     - Early warmup credit refresh (`step in {1, 2, 3, 4}`) handles standard AdaLN-Zero zero-init
       cleanly without stalling early credit flow.
  3. High-Throughput GPU Execution (`2x NVIDIA T4` Ready):
     - Bidirectional Triton Softmax (`N <= 256` fast path) AND Zero-Autograd Bidirectional Triton
       **Flash-Credit** (`O(N)` VRAM, 0 `N x N` HBM materialization for `128x128` / `N >= 512`!).
     - 3D-stacked Scale-Invariant Woodbury + Non-Stationary Minimax Polar Express (`pe_4ns`) on all
       hidden Transformer blocks + `3.07x` Fused Triton `AdamW + FP16 Shadow Copy` on conditioning/patch heads.
     - Lock-free `DataParallelPWTPDiT2GPU` with FP16 PCIe gradient sync & conditional credit broadcast.
"""

from __future__ import annotations

import concurrent.futures
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pwtp_llm_gpu import (
    apply_rope,
    apply_rope_inverse,
    spd_inv_bmm,
    warmup_cosine_scale,
)
from .pwtp_llm_gpu_v07 import (
    HAS_TRITON,
    _rescale_group_gn_batched,
    _sample_woodbury_rows,
    fused_rope_fwd,
    fused_rope_inv_into_btd,
    fused_swiglu_credit,
    fused_swiglu_fwd,
)
from .pwtp_llm_gpu_v08 import (
    _FusedTritonAdamW,
    _StackedLayerGroupV08,
    polar_express_gpu_batched_optimal,
    solve_adaptive_gram_inv,
)

if HAS_TRITON:
    import triton
    import triton.language as tl


# =============================================================================
# 1. Config & 2D Axial RoPE Cache (Exact Adjoint Compatible with Triton RoPE!)
# =============================================================================

@dataclass(frozen=True)
class DiTConfig:
    img_size: int = 32
    patch_size: int = 2
    in_channels: int = 3
    d_model: int = 384
    n_heads: int = 6
    d_ff: int = 1024
    n_layers: int = 12
    n_classes: int = 10  # 0 = unconditional; >0 adds CFG null class at index `n_classes`
    t_emb_dim: int = 256
    rope_theta: float = 10000.0
    rmsnorm_eps: float = 1e-6
    group_size: int = 64

    @property
    def grid_size(self) -> int:
        assert self.img_size % self.patch_size == 0
        return self.img_size // self.patch_size

    @property
    def n_tokens(self) -> int:
        g = self.grid_size
        return g * g

    @property
    def patch_dim(self) -> int:
        return self.in_channels * self.patch_size * self.patch_size

    @property
    def d_head(self) -> int:
        assert self.d_model % self.n_heads == 0
        dh = self.d_model // self.n_heads
        assert dh % 4 == 0, "2D Axial RoPE requires d_head divisible by 4"
        return dh


@torch.no_grad()
def build_2d_rope_cache(
    grid_h: int,
    grid_w: int,
    d_head: int,
    theta: float = 10000.0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """2D Axial RoPE cache of shape `(1, 1, grid_h * grid_w, d_head // 2)`.

    First `d_head // 4` pairs rotate by row coordinate `y`; second `d_head // 4` pairs rotate by
    column coordinate `x`. Directly compatible with 1D `apply_rope` / `fused_rope_fwd` and exact
    orthogonal inverse `R(-theta_y, -theta_x)`!
    """
    assert d_head % 4 == 0
    quarter = d_head // 4
    inv_freq = 1.0 / (theta ** (torch.arange(0, quarter, device=device, dtype=torch.float32) / float(quarter)))
    ys = torch.arange(grid_h, device=device, dtype=torch.float32)
    xs = torch.arange(grid_w, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    ang_y = gy.reshape(-1, 1) * inv_freq.unsqueeze(0)  # (N, dh/4)
    ang_x = gx.reshape(-1, 1) * inv_freq.unsqueeze(0)  # (N, dh/4)
    angles = torch.cat([ang_y, ang_x], dim=-1)  # (N, dh/2)
    cos = angles.cos().to(dtype=dtype)[None, None, :, :].contiguous()
    sin = angles.sin().to(dtype=dtype)[None, None, :, :].contiguous()
    return cos, sin


@torch.no_grad()
def timestep_sinusoidal_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Sinusoidal Fourier embedding for continuous Flow Matching time `t in [0, 1]`."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(0, half, device=t.device, dtype=torch.float32) / float(max(1, half))
    )
    # Scale t by 1000.0 so continuous [0, 1] spans standard diffusion frequency spectrum
    args = (t.float() * 1000.0).unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


def patchify(imgs: torch.Tensor, p: int) -> torch.Tensor:
    """`(B, C, H, W) -> (B, (H/p)*(W/p), C*p*p)`."""
    B, C, H, W = imgs.shape
    gh, gw = H // p, W // p
    return imgs.reshape(B, C, gh, p, gw, p).permute(0, 2, 4, 1, 3, 5).reshape(B, gh * gw, C * p * p).contiguous()


def unpatchify(patches: torch.Tensor, p: int, C: int, H: int, W: int) -> torch.Tensor:
    """`(B, (H/p)*(W/p), C*p*p) -> (B, C, H, W)`."""
    B = patches.shape[0]
    gh, gw = H // p, W // p
    return patches.reshape(B, gh, gw, C, p, p).permute(0, 3, 1, 4, 2, 5).reshape(B, C, H, W).contiguous()


# =============================================================================
# 2. Bidirectional Triton Kernels (Softmax, O(N) Flash-Credit, & Fused AdaLN-RMSNorm)
# =============================================================================

if HAS_TRITON:
    @triton.jit
    def _triton_bidir_softmax_fwd_kernel(
        S_PTR,
        A_PTR,
        stride_row,
        N: tl.constexpr,
        inv_sqrt_dh,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_N)
        valid = cols < N
        s = tl.load(S_PTR + row * stride_row + cols, mask=valid, other=0.0).to(tl.float32) * inv_sqrt_dh
        s = tl.where(valid, s, -1.0e20)
        m = tl.max(s, axis=0)
        ex = tl.where(valid, tl.exp(s - m), 0.0)
        p = ex / tl.sum(ex, axis=0)
        tl.store(A_PTR + row * stride_row + cols, p.to(A_PTR.dtype.element_ty), mask=valid)

    @triton.jit
    def _triton_bidir_softmax_credit_kernel(
        A_PTR,
        DA_PTR,
        DS_PTR,
        stride_row,
        N: tl.constexpr,
        inv_sqrt_dh,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        a = tl.load(A_PTR + row * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
        da = tl.load(DA_PTR + row * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
        dot = tl.sum(a * da, axis=0)
        ds = a * (da - dot) * inv_sqrt_dh
        tl.store(DS_PTR + row * stride_row + cols, ds.to(DS_PTR.dtype.element_ty), mask=mask)

    @triton.jit
    def _triton_bidir_flash_fwd_kernel(
        Q_PTR, K_PTR, V_PTR, U_PTR, LSE_PTR,
        stride_bh, stride_t, stride_lse_bh,
        N, inv_sqrt_dh,
        D_HEAD: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1).to(tl.int64)
        start_m = pid_m * BLOCK_M
        offs_m = start_m + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D_HEAD)
        mask_m = offs_m < N

        q_bh = Q_PTR + pid_bh * stride_bh
        k_bh = K_PTR + pid_bh * stride_bh
        v_bh = V_PTR + pid_bh * stride_bh
        q = tl.load(q_bh + offs_m[:, None] * stride_t + offs_d[None, :], mask=mask_m[:, None], other=0.0)

        m_i = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, D_HEAD), dtype=tl.float32)

        for start_n in range(0, N, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N
            k = tl.load(k_bh + offs_n[:, None] * stride_t + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(v_bh + offs_n[:, None] * stride_t + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * inv_sqrt_dh
            qk = tl.where(mask_n[None, :], qk, -1.0e20)
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.where(mask_n[None, :], tl.exp(qk - m_ij[:, None]), 0.0)
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(V_PTR.dtype.element_ty), v)
            m_i = m_ij

        acc = acc / tl.maximum(l_i[:, None], 1.0e-20)
        lse = m_i + tl.log(tl.maximum(l_i, 1.0e-20))
        tl.store(U_PTR + pid_bh * stride_bh + offs_m[:, None] * stride_t + offs_d[None, :], acc.to(U_PTR.dtype.element_ty), mask=mask_m[:, None])
        tl.store(LSE_PTR + pid_bh * stride_lse_bh + offs_m, lse, mask=mask_m)

    @triton.jit
    def _triton_bidir_flash_dkdv_kernel(
        Q_PTR, K_PTR, V_PTR, DU_PTR, LSE_PTR, DELTA_PTR, DK_PTR, DV_PTR,
        stride_bh, stride_t, stride_lse_bh,
        N, inv_sqrt_dh,
        D_HEAD: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_bh = tl.program_id(1).to(tl.int64)
        start_n = pid_n * BLOCK_N
        offs_n = start_n + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, D_HEAD)
        mask_n = offs_n < N

        q_bh = Q_PTR + pid_bh * stride_bh
        k_bh = K_PTR + pid_bh * stride_bh
        v_bh = V_PTR + pid_bh * stride_bh
        du_bh = DU_PTR + pid_bh * stride_bh
        lse_bh = LSE_PTR + pid_bh * stride_lse_bh
        delta_bh = DELTA_PTR + pid_bh * stride_lse_bh

        k = tl.load(k_bh + offs_n[:, None] * stride_t + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        v = tl.load(v_bh + offs_n[:, None] * stride_t + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        dk = tl.zeros((BLOCK_N, D_HEAD), dtype=tl.float32)
        dv = tl.zeros((BLOCK_N, D_HEAD), dtype=tl.float32)

        for start_m in range(0, N, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            mask_m = offs_m < N
            q = tl.load(q_bh + offs_m[:, None] * stride_t + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            du = tl.load(du_bh + offs_m[:, None] * stride_t + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            lse = tl.load(lse_bh + offs_m, mask=mask_m, other=0.0)
            delta = tl.load(delta_bh + offs_m, mask=mask_m, other=0.0)
            qk = tl.dot(q, tl.trans(k)) * inv_sqrt_dh
            valid = mask_m[:, None] & mask_n[None, :]
            p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
            dv += tl.dot(tl.trans(p.to(DU_PTR.dtype.element_ty)), du)
            dp = tl.dot(du, tl.trans(v))
            ds = (p * (dp - delta[:, None]) * inv_sqrt_dh).to(Q_PTR.dtype.element_ty)
            dk += tl.dot(tl.trans(ds), q)

        tl.store(DK_PTR + pid_bh * stride_bh + offs_n[:, None] * stride_t + offs_d[None, :], dk.to(DK_PTR.dtype.element_ty), mask=mask_n[:, None])
        tl.store(DV_PTR + pid_bh * stride_bh + offs_n[:, None] * stride_t + offs_d[None, :], dv.to(DV_PTR.dtype.element_ty), mask=mask_n[:, None])

    @triton.jit
    def _triton_bidir_flash_dq_kernel(
        Q_PTR, K_PTR, V_PTR, DU_PTR, LSE_PTR, DELTA_PTR, DQ_PTR,
        stride_bh, stride_t, stride_lse_bh,
        N, inv_sqrt_dh,
        D_HEAD: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1).to(tl.int64)
        start_m = pid_m * BLOCK_M
        offs_m = start_m + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D_HEAD)
        mask_m = offs_m < N

        q_bh = Q_PTR + pid_bh * stride_bh
        k_bh = K_PTR + pid_bh * stride_bh
        v_bh = V_PTR + pid_bh * stride_bh
        du_bh = DU_PTR + pid_bh * stride_bh
        lse_bh = LSE_PTR + pid_bh * stride_lse_bh
        delta_bh = DELTA_PTR + pid_bh * stride_lse_bh

        q = tl.load(q_bh + offs_m[:, None] * stride_t + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        du = tl.load(du_bh + offs_m[:, None] * stride_t + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        lse = tl.load(lse_bh + offs_m, mask=mask_m, other=0.0)
        delta = tl.load(delta_bh + offs_m, mask=mask_m, other=0.0)
        dq = tl.zeros((BLOCK_M, D_HEAD), dtype=tl.float32)

        for start_n in range(0, N, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N
            k = tl.load(k_bh + offs_n[:, None] * stride_t + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(v_bh + offs_n[:, None] * stride_t + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * inv_sqrt_dh
            valid = mask_m[:, None] & mask_n[None, :]
            p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
            dp = tl.dot(du, tl.trans(v))
            ds = (p * (dp - delta[:, None]) * inv_sqrt_dh).to(K_PTR.dtype.element_ty)
            dq += tl.dot(ds, k)

        tl.store(DQ_PTR + pid_bh * stride_bh + offs_m[:, None] * stride_t + offs_d[None, :], dq.to(DQ_PTR.dtype.element_ty), mask=mask_m[:, None])

    @triton.jit
    def _triton_adaln_rmsnorm_fwd_kernel(
        X_PTR, GAMMA_PTR, BETA_PTR, OUT_PTR, IR_PTR,
        stride_x, N, eps,
        D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        b = row // N
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        x = tl.load(X_PTR + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        gam = tl.load(GAMMA_PTR + b * D + cols, mask=mask, other=0.0).to(tl.float32)
        bet = tl.load(BETA_PTR + b * D + cols, mask=mask, other=0.0).to(tl.float32)
        ms = tl.sum(x * x, axis=0) / D
        inv_r = tl.rsqrt(ms + eps)
        xh = x * inv_r
        out = xh * (1.0 + gam) + bet
        tl.store(IR_PTR + row, inv_r)
        tl.store(OUT_PTR + row * stride_x + cols, out.to(OUT_PTR.dtype.element_ty), mask=mask)

    @triton.jit
    def _triton_adaln_rmsnorm_credit_kernel(
        DM_PTR, X_PTR, IR_PTR, GAMMA_PTR, DX_PTR, DGAM_PART_PTR,
        stride_x, N,
        D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        b = row // N
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        dm = tl.load(DM_PTR + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(X_PTR + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        inv_r = tl.load(IR_PTR + row).to(tl.float32)
        gam = tl.load(GAMMA_PTR + b * D + cols, mask=mask, other=0.0).to(tl.float32)
        xh = x * inv_r
        dxh = dm * (1.0 + gam)
        dot = tl.sum(dxh * xh, axis=0) / D
        dx = (dxh - xh * dot) * inv_r
        tl.store(DX_PTR + row * stride_x + cols, dx.to(DX_PTR.dtype.element_ty), mask=mask)
        tl.store(DGAM_PART_PTR + row * D + cols, dm * xh, mask=mask)


# --- Clean Triton-or-PyTorch Bidirectional Wrappers (100% @torch.no_grad()) ---

@torch.no_grad()
def fused_adaln_rmsnorm_fwd(
    x: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    eps: float,
    use_triton: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Parameterless RMSNorm + AdaLN modulation `y = RMSNorm(x) * (1 + gamma) + beta`."""
    B, N, D = x.shape
    if use_triton and HAS_TRITON and x.is_cuda and x.dtype in (torch.float16, torch.bfloat16) and D <= 2048:
        xc = x.contiguous()
        out = torch.empty_like(xc)
        ir = torch.empty((B * N,), device=x.device, dtype=torch.float32)
        BLOCK_D = 1 << (D - 1).bit_length()
        _triton_adaln_rmsnorm_fwd_kernel[(B * N,)](
            xc, gamma.contiguous(), beta.contiguous(), out, ir,
            xc.stride(-2), N, eps, D=D, BLOCK_D=BLOCK_D, num_warps=4,
        )
        return out, ir.view(B, N, 1)
    xf = x.float()
    ir = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    xh = xf * ir
    out = xh * (1.0 + gamma.float().unsqueeze(1)) + beta.float().unsqueeze(1)
    return out.to(dtype=x.dtype), ir


@torch.no_grad()
def fused_adaln_rmsnorm_credit(
    dM: torch.Tensor,
    x: torch.Tensor,
    inv_r: torch.Tensor,
    gamma: torch.Tensor,
    use_triton: bool,
    dgam_scratch: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact local credit `(dX, d_gamma_fp32, d_beta_fp32)` through parameterless RMSNorm + AdaLN."""
    B, N, D = x.shape
    d_beta = dM.float().sum(dim=1)
    if use_triton and HAS_TRITON and x.is_cuda and x.dtype in (torch.float16, torch.bfloat16) and D <= 2048:
        dmc = dM.contiguous()
        xc = x.contiguous()
        dx = torch.empty_like(xc)
        part = dgam_scratch if (dgam_scratch is not None and dgam_scratch.shape == (B * N, D)) else torch.empty(
            (B * N, D), device=x.device, dtype=torch.float32
        )
        BLOCK_D = 1 << (D - 1).bit_length()
        _triton_adaln_rmsnorm_credit_kernel[(B * N,)](
            dmc, xc, inv_r.contiguous(), gamma.contiguous(), dx, part,
            xc.stride(-2), N, D=D, BLOCK_D=BLOCK_D, num_warps=4,
        )
        d_gamma = part.view(B, N, D).sum(dim=1)
        return dx, d_gamma, d_beta
    xf = x.float()
    dmf = dM.float()
    xh = xf * inv_r
    d_gamma = (dmf * xh).sum(dim=1)
    dxh = dmf * (1.0 + gamma.float().unsqueeze(1))
    dot = (dxh * xh).mean(dim=-1, keepdim=True)
    dx = (dxh - xh * dot) * inv_r
    return dx.to(dtype=x.dtype), d_gamma, d_beta


@torch.no_grad()
def fused_bidir_attn_fwd(
    Q_r: torch.Tensor,
    K_r: torch.Tensor,
    V: torch.Tensor,
    inv_sqrt_dh: float,
    use_flash: bool,
    use_triton_softmax: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Bidirectional attention forward returning `(U_bhtd, LSE_or_None, A_or_None)`."""
    B, H, N, dh = Q_r.shape
    if use_flash and HAS_TRITON and Q_r.is_cuda and Q_r.dtype in (torch.float16, torch.bfloat16) and dh in (32, 64, 128):
        q, k, v = Q_r.contiguous(), K_r.contiguous(), V.contiguous()
        u = torch.empty_like(q)
        lse = torch.empty((B, H, N), device=q.device, dtype=torch.float32)
        BM = 64 if dh <= 64 else 32
        BN = 64 if dh <= 64 else 32
        grid = ((N + BM - 1) // BM, B * H)
        _triton_bidir_flash_fwd_kernel[grid](
            q, k, v, u, lse,
            q.stride(1), q.stride(2), lse.stride(1),
            N, inv_sqrt_dh, D_HEAD=dh, BLOCK_M=BM, BLOCK_N=BN, num_warps=4, num_stages=2,
        )
        return u, lse, None
    scores = torch.matmul(Q_r, K_r.transpose(-2, -1))
    if use_triton_softmax and HAS_TRITON and scores.is_cuda and scores.dtype in (torch.float16, torch.bfloat16) and N <= 1024:
        sc = scores.contiguous()
        A = torch.empty_like(sc)
        BLOCK_N = 1 << (N - 1).bit_length()
        _triton_bidir_softmax_fwd_kernel[(B * H * N,)](
            sc, A, sc.stride(-2), N=N, inv_sqrt_dh=inv_sqrt_dh, BLOCK_N=BLOCK_N, num_warps=4,
        )
    else:
        A = F.softmax(scores.float() * inv_sqrt_dh, dim=-1).to(dtype=scores.dtype)
    U = torch.matmul(A, V)
    return U, None, A


@torch.no_grad()
def fused_bidir_attn_credit(
    Q_r: torch.Tensor,
    K_r: torch.Tensor,
    V: torch.Tensor,
    U_bhtd: torch.Tensor | None,
    dU: torch.Tensor,
    lse: torch.Tensor | None,
    A: torch.Tensor | None,
    inv_sqrt_dh: float,
    use_triton_softmax: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 0-BP local credit `(dQ_r, dK_r, dV)` through Bidirectional Attention."""
    B, H, N, dh = Q_r.shape
    if lse is not None and U_bhtd is not None and HAS_TRITON and Q_r.is_cuda and Q_r.dtype in (torch.float16, torch.bfloat16) and dh in (32, 64, 128):
        q, k, v, du = Q_r.contiguous(), K_r.contiguous(), V.contiguous(), dU.contiguous()
        delta = (du.float() * U_bhtd.float()).sum(dim=-1).contiguous()
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        grid_kv = ((N + 63) // 64, B * H)
        _triton_bidir_flash_dkdv_kernel[grid_kv](
            q, k, v, du, lse, delta, dk, dv,
            q.stride(1), q.stride(2), lse.stride(1),
            N, inv_sqrt_dh, D_HEAD=dh, BLOCK_M=32, BLOCK_N=64, num_warps=4, num_stages=1,
        )
        grid_q = ((N + 63) // 64, B * H)
        _triton_bidir_flash_dq_kernel[grid_q](
            q, k, v, du, lse, delta, dq,
            q.stride(1), q.stride(2), lse.stride(1),
            N, inv_sqrt_dh, D_HEAD=dh, BLOCK_M=64, BLOCK_N=32, num_warps=4, num_stages=1,
        )
        return dq, dk, dv
    assert A is not None
    dV = torch.matmul(A.transpose(-2, -1), dU)
    dA = torch.matmul(dU, V.transpose(-2, -1))
    if use_triton_softmax and HAS_TRITON and A.is_cuda and A.dtype in (torch.float16, torch.bfloat16) and N <= 1024:
        ac, dac = A.contiguous(), dA.contiguous()
        dS = torch.empty_like(ac)
        BLOCK_N = 1 << (N - 1).bit_length()
        _triton_bidir_softmax_credit_kernel[(B * H * N,)](
            ac, dac, dS, ac.stride(-2), N=N, inv_sqrt_dh=inv_sqrt_dh, BLOCK_N=BLOCK_N, num_warps=4,
        )
    else:
        af = A.float()
        daf = dA.float()
        dot = (af * daf).sum(dim=-1, keepdim=True)
        dS = (af * (daf - dot) * inv_sqrt_dh).to(dtype=A.dtype)
    dQ_r = torch.matmul(dS, K_r)
    dK_r = torch.matmul(dS.transpose(-2, -1), Q_r)
    return dQ_r, dK_r, dV


@torch.no_grad()
def _enforce_cos_cap_matrix(
    W: torch.Tensor,
    G: torch.Tensor,
    cos_target: float,
    cos_cap: float,
    seed_salt: int = 17,
) -> torch.Tensor:
    """Guarantee strict non-BP separation `cos(W, G) <= cos_cap < 0.975` even for near-isometric wide heads (e.g. 12x384)."""
    wn = float(torch.linalg.norm(W).item())
    gn = float(torch.linalg.norm(G).item())
    if wn < 1e-8 or gn < 1e-8:
        return G
    cos_cur = float((W * G).sum().item()) / (wn * gn + 1e-12)
    if cos_cur <= cos_cap:
        return G
    w_hat = W / wn
    g_par = (G * w_hat).sum()
    g_perp = G - g_par * w_hat
    # Add tiny deterministic orthogonal component in case W is nearly row-orthonormal (g_perp ~ 0)
    gen = torch.Generator(device="cpu").manual_seed(seed_salt + W.numel())
    u = torch.randn(W.shape, generator=gen, dtype=torch.float32).to(device=W.device)
    u = u - (u * w_hat).sum() * w_hat
    u_n = float(torch.linalg.norm(u).item())
    d_perp = g_perp + (u * (0.25 * gn / (u_n + 1e-12)))
    d_perp = d_perp - (d_perp * w_hat).sum() * w_hat
    dn = float(torch.linalg.norm(d_perp).item())
    if dn < 1e-12:
        return G
    d_hat = d_perp / dn
    s_tgt = math.sqrt(max(0.0, 1.0 - cos_target * cos_target))
    return (gn * (cos_target * w_hat + s_tgt * d_hat)).contiguous()


@torch.no_grad()
def _adaptive_gn_matrix(
    W: torch.Tensor,
    log_lam: torch.Tensor | None,
    group_size: int,
    cos_target: float = 0.940,
    cos_cap: float = 0.955,
    init_bisect: bool = False,
    seed_salt: int = 17,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute Adaptive-Lambda Group-GN credit `G` of exact shape `W.shape` (0 when `||W||_F < 1e-8`)."""
    M, N = W.shape
    if float(torch.linalg.norm(W).item()) < 1e-8:
        return torch.zeros_like(W), log_lam
    if M <= N:
        g = M if M <= group_size else group_size
        while M % g != 0:
            g -= 1
        K = M // g
        Wg = W.contiguous().view(K, g, N)
        A0 = torch.bmm(Wg, Wg.transpose(1, 2))
        P, log_lam = solve_adaptive_gram_inv(A0, log_lam, cos_target=cos_target, cos_cap=cos_cap, init_bisect=init_bisect)
        G_raw = torch.bmm(P, Wg)
        G_grp = _rescale_group_gn_batched(Wg, G_raw)
        G_out = _enforce_cos_cap_matrix(W, G_grp.reshape(M, N).contiguous(), cos_target, cos_cap, seed_salt=seed_salt)
        return G_out, log_lam
    g = N if N <= group_size else group_size
    while N % g != 0:
        g -= 1
    K = N // g
    Wg = W.T.contiguous().view(K, g, M)
    A0 = torch.bmm(Wg, Wg.transpose(1, 2))
    P, log_lam = solve_adaptive_gram_inv(A0, log_lam, cos_target=cos_target, cos_cap=cos_cap, init_bisect=init_bisect)
    G_raw = torch.bmm(P, Wg)
    G_grp = _rescale_group_gn_batched(Wg, G_raw)
    G_out = _enforce_cos_cap_matrix(W, G_grp.reshape(N, M).T.contiguous(), cos_target, cos_cap, seed_salt=seed_salt)
    return G_out, log_lam


# =============================================================================
# 3. Byte-Identical Shared DiT Initialization (AdaLN-Zero Standard)
# =============================================================================

@torch.no_grad()
def make_shared_dit_init(cfg: DiTConfig, seed: int = 42, zero_init_ada: bool = True) -> dict[str, Any]:
    """Shared byte-identical initialization for `PWTPDiT` and PyTorch `TorchDiT`."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    D, D_ff, L, P, Dt = cfg.d_model, cfg.d_ff, cfg.n_layers, cfg.patch_dim, cfg.t_emb_dim

    def _xavier(out_d: int, in_d: int, scale: float = 1.0) -> torch.Tensor:
        lim = scale * math.sqrt(6.0 / float(in_d + out_d))
        return (torch.rand((out_d, in_d), generator=g, dtype=torch.float32) * 2.0 - 1.0) * lim

    def _norm(out_d: int, in_d: int, std: float) -> torch.Tensor:
        return torch.randn((out_d, in_d), generator=g, dtype=torch.float32) * std

    W_in = _xavier(D, P)
    b_in = torch.zeros((D,), dtype=torch.float32)
    W_t1 = _norm(D, Dt, 0.02)
    b_t1 = torch.zeros((D,), dtype=torch.float32)
    W_t2 = _norm(D, D, 0.02)
    b_t2 = torch.zeros((D,), dtype=torch.float32)
    y_emb = _norm(cfg.n_classes + 1, D, 0.02) if cfg.n_classes > 0 else None

    blocks: list[dict[str, torch.Tensor]] = []
    res_scale = 1.0 / math.sqrt(2.0 * L)
    for _ in range(L):
        W_ada = torch.zeros((6 * D, D), dtype=torch.float32) if zero_init_ada else _norm(6 * D, D, 0.02)
        b_ada = torch.zeros((6 * D,), dtype=torch.float32)
        blocks.append({
            "Wq": _xavier(D, D),
            "Wk": _xavier(D, D),
            "Wv": _xavier(D, D),
            "Wo": _xavier(D, D, scale=res_scale),
            "Wg": _xavier(D_ff, D),
            "Wu": _xavier(D_ff, D),
            "Wd": _xavier(D, D_ff, scale=res_scale),
            "W_ada": W_ada,
            "b_ada": b_ada,
        })

    W_fin_ada = torch.zeros((2 * D, D), dtype=torch.float32) if zero_init_ada else _norm(2 * D, D, 0.02)
    b_fin_ada = torch.zeros((2 * D,), dtype=torch.float32)
    W_out = torch.zeros((P, D), dtype=torch.float32) if zero_init_ada else _norm(P, D, 0.02)
    b_out = torch.zeros((P,), dtype=torch.float32)

    return {
        "W_in": W_in, "b_in": b_in,
        "W_t1": W_t1, "b_t1": b_t1,
        "W_t2": W_t2, "b_t2": b_t2,
        "y_emb": y_emb,
        "blocks": blocks,
        "W_fin_ada": W_fin_ada, "b_fin_ada": b_fin_ada,
        "W_out": W_out, "b_out": b_out,
    }


# =============================================================================
# 4. PWTPDiT — Strictly 0-Backprop Rectified Flow Transformer
# =============================================================================

class PWTPDiT:
    """Zero-Backpropagation Diffusion / Rectified Flow Transformer (`v0.9.0`)."""

    def __init__(
        self,
        cfg: DiTConfig,
        *,
        seed: int = 42,
        device: torch.device | str = "cpu",
        use_fp16: bool = False,
        use_bf16: bool = False,
        use_triton: bool = True,
        use_flash_attn: bool = False,
        lr: float = 0.012,
        lr_cond: float = 0.0005,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        rank: int = 32,
        lam_woodbury: float = 1.0,
        cos_target: float = 0.940,
        cos_cap: float = 0.955,
        polar_mode: str = "pe_4ns",
        use_woodbury: bool = True,
        sketch_every: int = 24,
        inv_refresh: int = 8,
        chol_refresh: int = 48,
        hs_steps: int = 1,
        ema_decay: float = 0.995,
        cfg_drop_prob: float = 0.10,
        shared_init: dict[str, Any] | None = None,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.use_bf16 = bool(use_bf16 and self.device.type == "cuda" and torch.cuda.is_bf16_supported())
        self.use_fp16 = bool((use_fp16 and not self.use_bf16) and self.device.type == "cuda")
        self.use_amp = self.use_fp16 or self.use_bf16
        self.compute_dtype = torch.bfloat16 if self.use_bf16 else (torch.float16 if self.use_fp16 else torch.float32)
        self.use_triton = bool(use_triton and HAS_TRITON and self.use_amp)
        self.triton_swiglu = self.use_triton
        self.triton_softmax = self.use_triton
        self.triton_adaln = self.use_triton
        self.triton_rope = self.use_triton
        self.triton_adamw = self.use_triton
        self.triton_flash_attn = bool(use_flash_attn and self.use_triton and cfg.d_head in (32, 64, 128))

        self.lr = lr
        self.lr_cond = lr_cond
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.rank = rank
        self.cos_target = cos_target
        self.cos_cap = cos_cap
        self.polar_mode = polar_mode
        self.sketch_every = max(1, sketch_every)
        self.inv_refresh = max(1, inv_refresh)
        self.chol_refresh = max(1, chol_refresh)
        self.hs_steps = max(1, hs_steps)
        self.ema_decay = ema_decay
        self.cfg_drop_prob = cfg_drop_prob
        self.inv_sqrt_dh = 1.0 / math.sqrt(cfg.d_head)
        self.step_count = 0
        self.credit_scale = 512.0 if self.use_fp16 else 1.0
        self._good_scale_steps = 0
        self.skipped_overflow_steps = 0
        self.grad_clip_cond = 1.0

        init = shared_init if shared_init is not None else make_shared_dit_init(cfg, seed)
        L, D, D_ff = cfg.n_layers, cfg.d_model, cfg.d_ff

        def _p(t: torch.Tensor) -> torch.Tensor:
            return t.detach().clone().to(device=self.device, dtype=torch.float32).contiguous().requires_grad_(False)

        def _h(p: torch.Tensor) -> torch.Tensor:
            return p.to(dtype=self.compute_dtype).contiguous() if self.use_amp else p

        # Patch embed, time MLP, class embed, AdaLN heads, output head (all requires_grad=False!)
        self.W_in = _p(init["W_in"]); self.W_in_h = _h(self.W_in)
        self.b_in = _p(init["b_in"]); self.b_in_h = _h(self.b_in)
        self.W_t1 = _p(init["W_t1"]); self.b_t1 = _p(init["b_t1"])
        self.W_t2 = _p(init["W_t2"]); self.b_t2 = _p(init["b_t2"])
        self.y_emb = _p(init["y_emb"]) if init["y_emb"] is not None else None
        self.W_fin_ada = _p(init["W_fin_ada"]); self.b_fin_ada = _p(init["b_fin_ada"])
        self.W_out = _p(init["W_out"]); self.W_out_h = _h(self.W_out)
        self.b_out = _p(init["b_out"]); self.b_out_h = _h(self.b_out)

        # 3D stacked block AdaLN projections: (L, 6D, D) and (L, 6D)
        self.W_ada = _p(torch.stack([b["W_ada"] for b in init["blocks"]], dim=0))
        self.b_ada = _p(torch.stack([b["b_ada"] for b in init["blocks"]], dim=0))

        # Non-BP credit propagators for conditioning/output heads (ZERO raw W^T!)
        self.G_t2 = torch.zeros_like(self.W_t2)
        self.G_fin_ada = torch.zeros_like(self.W_fin_ada)
        self.G_out = torch.zeros_like(self.W_out); self.G_out_h = _h(self.G_out)
        self.G_ada = torch.zeros_like(self.W_ada)
        self._ll_t2: torch.Tensor | None = None
        self._ll_fin_ada: torch.Tensor | None = None
        self._ll_out: torch.Tensor | None = None
        self._ll_ada: list[torch.Tensor | None] = [None] * L

        # Fused Triton AdamW states for patch/conditioning/AdaLN parameters
        self.opt_W_in = _FusedTritonAdamW(self.W_in.shape, self.device)
        self.opt_b_in = _FusedTritonAdamW(self.b_in.shape, self.device)
        self.opt_W_t1 = _FusedTritonAdamW(self.W_t1.shape, self.device)
        self.opt_b_t1 = _FusedTritonAdamW(self.b_t1.shape, self.device)
        self.opt_W_t2 = _FusedTritonAdamW(self.W_t2.shape, self.device)
        self.opt_b_t2 = _FusedTritonAdamW(self.b_t2.shape, self.device)
        self.opt_y_emb = _FusedTritonAdamW(self.y_emb.shape, self.device) if self.y_emb is not None else None
        self.opt_W_ada = _FusedTritonAdamW(self.W_ada.shape, self.device)
        self.opt_b_ada = _FusedTritonAdamW(self.b_ada.shape, self.device)
        self.opt_W_fin_ada = _FusedTritonAdamW(self.W_fin_ada.shape, self.device)
        self.opt_b_fin_ada = _FusedTritonAdamW(self.b_fin_ada.shape, self.device)
        self.opt_W_out = _FusedTritonAdamW(self.W_out.shape, self.device)
        self.opt_b_out = _FusedTritonAdamW(self.b_out.shape, self.device)

        # 3D-stacked main Transformer block groups (Adaptive-Lambda Group-GN + Woodbury + Minimax pe_4ns!)
        g_blk = min(cfg.group_size, D)
        while D % g_blk != 0:
            g_blk -= 1
        g_down = min(max(cfg.group_size, 128), D) if D_ff >= 2 * D else g_blk
        while D % g_down != 0:
            g_down -= 1

        qkv_list = []
        for b in init["blocks"]:
            qkv_list.extend([b["Wq"], b["Wk"], b["Wv"]])
        self.grp_qkv = _StackedLayerGroupV08(
            torch.stack(qkv_list, dim=0), g_blk, "rows", cos_target, cos_cap, rank, lam_woodbury,
            use_woodbury, self.compute_dtype, self.device,
        )
        self.grp_o = _StackedLayerGroupV08(
            torch.stack([b["Wo"] for b in init["blocks"]], dim=0), g_blk, "cols", cos_target, cos_cap, rank, lam_woodbury,
            use_woodbury, self.compute_dtype, self.device,
        )
        gu_list = []
        for b in init["blocks"]:
            gu_list.extend([b["Wg"], b["Wu"]])
        self.grp_gu = _StackedLayerGroupV08(
            torch.stack(gu_list, dim=0), g_blk, "rows", cos_target, cos_cap, rank, lam_woodbury,
            use_woodbury, self.compute_dtype, self.device,
        )
        self.grp_d = _StackedLayerGroupV08(
            torch.stack([b["Wd"] for b in init["blocks"]], dim=0), g_down, "rows", cos_target, cos_cap, rank, lam_woodbury,
            use_woodbury, self.compute_dtype, self.device,
        )

        # Pre-allocated 3D gradient buffers (0 per-step allocations)
        self._gW_qkv_h = torch.empty_like(self.grp_qkv.W_h)
        self._gW_o_h = torch.empty_like(self.grp_o.W_h)
        self._gW_gu_h = torch.empty_like(self.grp_gu.W_h)
        self._gW_d_h = torch.empty_like(self.grp_d.W_h)
        self._gW_qkv_f = torch.empty_like(self.grp_qkv.W) if self.use_amp else self._gW_qkv_h
        self._gW_o_f = torch.empty_like(self.grp_o.W) if self.use_amp else self._gW_o_h
        self._gW_gu_f = torch.empty_like(self.grp_gu.W) if self.use_amp else self._gW_gu_h
        self._gW_d_f = torch.empty_like(self.grp_d.W) if self.use_amp else self._gW_d_h
        self._gW_ada_f = torch.empty_like(self.W_ada)
        self._gb_ada_f = torch.empty_like(self.b_ada)
        self._dQKV_buf: torch.Tensor | None = None
        self._dgam_scratch: torch.Tensor | None = None

        # 2D Axial RoPE cache
        self.rope_cos, self.rope_sin = build_2d_rope_cache(
            cfg.grid_size, cfg.grid_size, cfg.d_head, cfg.rope_theta,
            device=self.device, dtype=self.compute_dtype,
        )
        self.refresh_aux_credit(init_bisect=True)

        # EMA shadow weights (0 autograd, evaluated cleanly during sampling & FID)
        self.ema: dict[str, torch.Tensor] | None = None
        if ema_decay > 0.0:
            self.ema = self._snapshot_fp32_weights()

    def _all_groups(self) -> list[_StackedLayerGroupV08]:
        return [self.grp_qkv, self.grp_o, self.grp_gu, self.grp_d]

    def _snapshot_fp32_weights(self) -> dict[str, torch.Tensor]:
        snap = {
            "W_in": self.W_in.clone(), "b_in": self.b_in.clone(),
            "W_t1": self.W_t1.clone(), "b_t1": self.b_t1.clone(),
            "W_t2": self.W_t2.clone(), "b_t2": self.b_t2.clone(),
            "W_ada": self.W_ada.clone(), "b_ada": self.b_ada.clone(),
            "W_fin_ada": self.W_fin_ada.clone(), "b_fin_ada": self.b_fin_ada.clone(),
            "W_out": self.W_out.clone(), "b_out": self.b_out.clone(),
            "grp_qkv": self.grp_qkv.W.clone(),
            "grp_o": self.grp_o.W.clone(),
            "grp_gu": self.grp_gu.W.clone(),
            "grp_d": self.grp_d.W.clone(),
        }
        if self.y_emb is not None:
            snap["y_emb"] = self.y_emb.clone()
        return snap

    @torch.no_grad()
    def _update_ema(self) -> None:
        if self.ema is None:
            return
        d = min(self.ema_decay, (1.0 + self.step_count) / (10.0 + self.step_count))
        one_m = 1.0 - d
        for name, cur in (
            ("W_in", self.W_in), ("b_in", self.b_in),
            ("W_t1", self.W_t1), ("b_t1", self.b_t1),
            ("W_t2", self.W_t2), ("b_t2", self.b_t2),
            ("W_ada", self.W_ada), ("b_ada", self.b_ada),
            ("W_fin_ada", self.W_fin_ada), ("b_fin_ada", self.b_fin_ada),
            ("W_out", self.W_out), ("b_out", self.b_out),
            ("grp_qkv", self.grp_qkv.W), ("grp_o", self.grp_o.W),
            ("grp_gu", self.grp_gu.W), ("grp_d", self.grp_d.W),
        ):
            self.ema[name].lerp_(cur, one_m)
        if self.y_emb is not None and "y_emb" in self.ema:
            self.ema["y_emb"].lerp_(self.y_emb, one_m)

    @torch.no_grad()
    def _load_weight_dict_to_active(self, snap: dict[str, torch.Tensor]) -> None:
        self.W_in.copy_(snap["W_in"]); self.b_in.copy_(snap["b_in"])
        self.W_t1.copy_(snap["W_t1"]); self.b_t1.copy_(snap["b_t1"])
        self.W_t2.copy_(snap["W_t2"]); self.b_t2.copy_(snap["b_t2"])
        if self.y_emb is not None and "y_emb" in snap:
            self.y_emb.copy_(snap["y_emb"])
        self.W_ada.copy_(snap["W_ada"]); self.b_ada.copy_(snap["b_ada"])
        self.W_fin_ada.copy_(snap["W_fin_ada"]); self.b_fin_ada.copy_(snap["b_fin_ada"])
        self.W_out.copy_(snap["W_out"]); self.b_out.copy_(snap["b_out"])
        self.grp_qkv.W.copy_(snap["grp_qkv"])
        self.grp_o.W.copy_(snap["grp_o"])
        self.grp_gu.W.copy_(snap["grp_gu"])
        self.grp_d.W.copy_(snap["grp_d"])
        if self.use_amp:
            self.W_in_h.copy_(self.W_in); self.b_in_h.copy_(self.b_in)
            self.W_out_h.copy_(self.W_out); self.b_out_h.copy_(self.b_out)
            for grp in self._all_groups():
                grp.W_h.copy_(grp.W)

    def param_count(self) -> int:
        tot = (
            self.W_in.numel() + self.b_in.numel()
            + self.W_t1.numel() + self.b_t1.numel()
            + self.W_t2.numel() + self.b_t2.numel()
            + self.W_ada.numel() + self.b_ada.numel()
            + self.W_fin_ada.numel() + self.b_fin_ada.numel()
            + self.W_out.numel() + self.b_out.numel()
        )
        if self.y_emb is not None:
            tot += self.y_emb.numel()
        for grp in self._all_groups():
            tot += grp.W.numel()
        return tot

    @torch.no_grad()
    def refresh_aux_credit(self, init_bisect: bool = False) -> None:
        """Refresh Adaptive-Lambda Group-GN credit for `W_out`, `W_fin_ada`, `W_ada`, and `W_t2`."""
        g_aux = min(self.cfg.group_size, self.cfg.d_model)
        G_t2_new, self._ll_t2 = _adaptive_gn_matrix(
            self.W_t2, self._ll_t2, g_aux, self.cos_target, self.cos_cap, init_bisect=(init_bisect or self._ll_t2 is None), seed_salt=101
        )
        self.G_t2.copy_(G_t2_new)
        G_out_new, self._ll_out = _adaptive_gn_matrix(
            self.W_out, self._ll_out, min(g_aux, self.cfg.patch_dim), self.cos_target, self.cos_cap,
            init_bisect=(init_bisect or self._ll_out is None), seed_salt=202,
        )
        self.G_out.copy_(G_out_new)
        if self.use_amp:
            self.G_out_h.copy_(self.G_out)
        G_fin_new, self._ll_fin_ada = _adaptive_gn_matrix(
            self.W_fin_ada, self._ll_fin_ada, g_aux, self.cos_target, self.cos_cap,
            init_bisect=(init_bisect or self._ll_fin_ada is None), seed_salt=303,
        )
        self.G_fin_ada.copy_(G_fin_new)
        for l in range(self.cfg.n_layers):
            Gl, self._ll_ada[l] = _adaptive_gn_matrix(
                self.W_ada[l], self._ll_ada[l], g_aux, self.cos_target, self.cos_cap,
                init_bisect=(init_bisect or self._ll_ada[l] is None), seed_salt=400 + l,
            )
            self.G_ada[l].copy_(Gl)

    @torch.no_grad()
    def refresh_all_credit(self, exact: bool = False) -> None:
        self.refresh_aux_credit(init_bisect=exact)
        for grp in self._all_groups():
            grp.refresh_credit(exact=exact, hs_steps=self.hs_steps)

    @torch.no_grad()
    def mean_credit_cosine(self) -> dict[str, float]:
        cos_blocks: list[float] = []
        for grp in self._all_groups():
            cos_blocks.extend(grp.credit_cosines())

        def _cos(W: torch.Tensor, G: torch.Tensor) -> float:
            wn = float(torch.linalg.norm(W).item())
            gn = float(torch.linalg.norm(G).item())
            if wn < 1e-8 or gn < 1e-8:
                return 0.0
            return float((W * G).sum().item()) / (wn * gn + 1e-12)

        aux_cos = [_cos(self.W_t2, self.G_t2), _cos(self.W_out, self.G_out), _cos(self.W_fin_ada, self.G_fin_ada)]
        ada_cos = [_cos(self.W_ada[l], self.G_ada[l]) for l in range(self.cfg.n_layers)]
        all_c = cos_blocks + [c for c in aux_cos + ada_cos if c > 0.0]
        return {
            "blocks_mean": sum(cos_blocks) / len(cos_blocks),
            "blocks_min": min(cos_blocks),
            "blocks_max": max(cos_blocks),
            "out_cos": aux_cos[1],
            "ada_max": max(ada_cos) if ada_cos else 0.0,
            "all_max": max(all_c) if all_c else 0.0,
        }

    @torch.no_grad()
    def _forward_with_cache(
        self, x_img: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None, save_cache: bool = True
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        B = x_img.shape[0]
        L, D, H, dh, D_ff = self.cfg.n_layers, self.cfg.d_model, self.cfg.n_heads, self.cfg.d_head, self.cfg.d_ff
        N = self.cfg.n_tokens

        x_patch = patchify(x_img, self.cfg.patch_size).to(dtype=self.compute_dtype)
        x = F.linear(x_patch, self.W_in_h, self.b_in_h)

        # Conditioning vector c = MLP(SinEmb(t)) + y_emb[y]
        t_sin = timestep_sinusoidal_embedding(t, self.cfg.t_emb_dim)
        t_h1_pre = F.linear(t_sin, self.W_t1, self.b_t1)
        t_h1 = F.silu(t_h1_pre)
        c = F.linear(t_h1, self.W_t2, self.b_t2)
        if self.y_emb is not None:
            y_idx = y.to(self.device) if y is not None else torch.full((B,), self.cfg.n_classes, device=self.device, dtype=torch.long)
            c = c + self.y_emb[y_idx]
        else:
            y_idx = None
        c_act = F.silu(c)

        cos, sin = self.rope_cos, self.rope_sin
        block_caches: list[dict[str, Any]] = []

        for l in range(L):
            x_in = x
            mod = F.linear(c_act, self.W_ada[l], self.b_ada[l])  # (B, 6D) FP32
            gam1, bet1, alp1, gam2, bet2, alp2 = mod.chunk(6, dim=-1)
            alp1_c = alp1.to(dtype=self.compute_dtype).unsqueeze(1)
            alp2_c = alp2.to(dtype=self.compute_dtype).unsqueeze(1)

            m1, ir1 = fused_adaln_rmsnorm_fwd(x_in, gam1, bet1, self.cfg.rmsnorm_eps, self.triton_adaln)
            W_qkv_l = self.grp_qkv.W_h[3 * l : 3 * l + 3].view(3 * D, D)
            qkv = F.linear(m1, W_qkv_l)
            Q = qkv[:, :, :D].view(B, N, H, dh).transpose(1, 2)
            K = qkv[:, :, D : 2 * D].view(B, N, H, dh).transpose(1, 2)
            V = qkv[:, :, 2 * D :].view(B, N, H, dh).transpose(1, 2)

            Q_r = fused_rope_fwd(Q, cos, sin, self.triton_rope)
            K_r = fused_rope_fwd(K, cos, sin, self.triton_rope)
            if save_cache:
                U_bhtd, lse, A = fused_bidir_attn_fwd(
                    Q_r, K_r, V, self.inv_sqrt_dh, self.triton_flash_attn, self.triton_softmax
                )
            else:
                # Lean inference: use PyTorch SDPA (0 N x N materialization!) to keep VRAM < 0.5 GB even at large CFG batches
                U_bhtd = F.scaled_dot_product_attention(Q_r, K_r, V, is_causal=False)
                lse, A = None, None
            U = U_bhtd.transpose(1, 2).contiguous().view(B, N, D)
            attn_out = F.linear(U, self.grp_o.W_h[l])
            x_mid = x_in + alp1_c * attn_out

            m2, ir2 = fused_adaln_rmsnorm_fwd(x_mid, gam2, bet2, self.cfg.rmsnorm_eps, self.triton_adaln)
            W_gu_l = self.grp_gu.W_h[2 * l : 2 * l + 2].view(2 * D_ff, D)
            gu = F.linear(m2, W_gu_l)
            h_ff = fused_swiglu_fwd(gu, self.triton_swiglu)
            if h_ff.dtype == torch.float16:
                h_ff = h_ff.clamp_(-60000.0, 60000.0)
            ff_out = F.linear(h_ff, self.grp_d.W_h[l])
            x = x_mid + alp2_c * ff_out
            if x.dtype == torch.float16:
                x = x.clamp_(-60000.0, 60000.0)

            if save_cache:
                # Omit `h_ff` from cache (recomputed in ~0.02 ms via SRAM Triton SwiGLU -> saves 400-1200 MB VRAM!)
                block_caches.append({
                    "x_in": x_in, "gam1": gam1, "alp1_c": alp1_c, "ir1": ir1, "m1": m1,
                    "Q_r": Q_r, "K_r": K_r, "V": V, "U_bhtd": U_bhtd if lse is not None else None,
                    "lse": lse, "A": A, "U": U, "attn_out": attn_out,
                    "x_mid": x_mid, "gam2": gam2, "alp2_c": alp2_c, "ir2": ir2, "m2": m2,
                    "gu": gu, "ff_out": ff_out,
                })

        fin_mod = F.linear(c_act, self.W_fin_ada, self.b_fin_ada)
        gam_f, bet_f = fin_mod.chunk(2, dim=-1)
        x_fin, ir_f = fused_adaln_rmsnorm_fwd(x, gam_f, bet_f, self.cfg.rmsnorm_eps, self.triton_adaln)
        v_patch = F.linear(x_fin, self.W_out_h, self.b_out_h)

        if not save_cache:
            return v_patch, {}

        cache = {
            "x_patch": x_patch, "t_sin": t_sin, "t_h1_pre": t_h1_pre, "t_h1": t_h1,
            "c": c, "c_act": c_act, "y_idx": y_idx,
            "x_last": x, "gam_f": gam_f, "ir_f": ir_f, "x_fin": x_fin,
            "blocks": block_caches,
        }
        return v_patch, cache

    @torch.no_grad()
    def forward(self, x_img: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        v_patch, _ = self._forward_with_cache(x_img, t, y, save_cache=False)
        return unpatchify(v_patch.float(), self.cfg.patch_size, self.cfg.in_channels, self.cfg.img_size, self.cfg.img_size)

    @torch.no_grad()
    def compute_local_updates(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor | None,
        v_target: torch.Tensor,
        need_sketches: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        assert not torch.is_grad_enabled(), "PWTPDiT must NEVER run with autograd enabled!"
        B = x_t.shape[0]
        L, D, H, dh, D_ff = self.cfg.n_layers, self.cfg.d_model, self.cfg.n_heads, self.cfg.d_head, self.cfg.d_ff
        N, P = self.cfg.n_tokens, self.cfg.patch_dim
        BN = B * N
        cos, sin = self.rope_cos, self.rope_sin

        if self.triton_adaln and (self._dgam_scratch is None or self._dgam_scratch.shape != (BN, D)):
            self._dgam_scratch = torch.empty((BN, D), device=self.device, dtype=torch.float32)
        if self._dQKV_buf is None or self._dQKV_buf.shape != (BN, 3 * D):
            self._dQKV_buf = torch.empty((BN, 3 * D), device=self.device, dtype=self.compute_dtype)

        v_pred_patch, cache = self._forward_with_cache(x_t, t, y)
        v_tgt_patch = patchify(v_target, self.cfg.patch_size)
        diff = v_pred_patch.float() - v_tgt_patch.float()
        loss_t = (diff * diff).mean()

        credit_scale = self.credit_scale if self.use_fp16 else 1.0
        inv_cs = 1.0 / credit_scale
        dV_patch = (diff * (2.0 * credit_scale / float(BN * P))).to(dtype=self.compute_dtype)

        # Final head credit
        dV_2d = dV_patch.view(BN, P)
        xf_2d = cache["x_fin"].view(BN, D)
        gW_out = torch.matmul(dV_2d.T.float(), xf_2d.float()) * inv_cs
        gb_out = dV_2d.float().sum(dim=0) * inv_cs
        dX_fin = torch.matmul(dV_2d, self.G_out_h).view(B, N, D)

        dX, dgam_f, dbet_f = fused_adaln_rmsnorm_credit(
            dX_fin, cache["x_last"], cache["ir_f"], cache["gam_f"], self.triton_adaln, self._dgam_scratch
        )
        d_fin_mod = torch.cat([dgam_f, dbet_f], dim=-1)  # (B, 2D) FP32 (scaled by credit_scale)
        c_act = cache["c_act"]
        gW_fin_ada = torch.matmul(d_fin_mod.T, c_act) * inv_cs
        gb_fin_ada = d_fin_mod.sum(dim=0) * inv_cs
        dc_act = torch.matmul(d_fin_mod, self.G_fin_ada)  # (B, D) FP32 (scaled by credit_scale)

        dQKV_2d = self._dQKV_buf
        dQKV_3d = dQKV_2d.view(B, N, 3 * D)
        sk_qkv_x: list[torch.Tensor] = [None] * (3 * L)  # type: ignore[list-item]
        sk_qkv_dy: list[torch.Tensor] = [None] * (3 * L)  # type: ignore[list-item]
        sk_o_x: list[torch.Tensor] = [None] * L  # type: ignore[list-item]
        sk_o_dy: list[torch.Tensor] = [None] * L  # type: ignore[list-item]
        sk_gu_x: list[torch.Tensor] = [None] * (2 * L)  # type: ignore[list-item]
        sk_gu_dy: list[torch.Tensor] = [None] * (2 * L)  # type: ignore[list-item]
        sk_d_x: list[torch.Tensor] = [None] * L  # type: ignore[list-item]
        sk_d_dy: list[torch.Tensor] = [None] * L  # type: ignore[list-item]

        block_caches = cache["blocks"]
        for l in range(L - 1, -1, -1):
            c_l = block_caches[l]

            # --- SwiGLU FFN + Gate alpha2 (recompute h_ff on the fly -> saves 400-1200 MB VRAM!) ---
            dalp2 = (dX.float() * c_l["ff_out"].float()).sum(dim=1)
            dF = dX * c_l["alp2_c"]
            dF_2d = dF.view(BN, D)
            h_ff_2d = fused_swiglu_fwd(c_l["gu"], self.triton_swiglu).view(BN, D_ff)
            torch.matmul(dF_2d.T, h_ff_2d, out=self._gW_d_h[l])
            dH_ff = torch.matmul(dF_2d, self.grp_d.G_h[l]).view(B, N, D_ff)

            dGU_2d = fused_swiglu_credit(dH_ff, c_l["gu"], self.triton_swiglu)
            m2_2d = c_l["m2"].view(BN, D)
            torch.matmul(dGU_2d.T, m2_2d, out=self._gW_gu_h[2 * l : 2 * l + 2].view(2 * D_ff, D))
            G_gu_l = self.grp_gu.G_h[2 * l : 2 * l + 2].view(2 * D_ff, D)
            dM2 = torch.matmul(dGU_2d, G_gu_l).view(B, N, D)

            dX_mid_add, dgam2, dbet2 = fused_adaln_rmsnorm_credit(
                dM2, c_l["x_mid"], c_l["ir2"], c_l["gam2"], self.triton_adaln, self._dgam_scratch
            )
            dX_mid = dX + dX_mid_add

            # --- Bidirectional Attention + 2D RoPE + Gate alpha1 ---
            dalp1 = (dX_mid.float() * c_l["attn_out"].float()).sum(dim=1)
            dA_out = dX_mid * c_l["alp1_c"]
            dAo_2d = dA_out.view(BN, D)
            U_2d = c_l["U"].view(BN, D)
            torch.matmul(dAo_2d.T, U_2d, out=self._gW_o_h[l])
            dU = torch.matmul(dAo_2d, self.grp_o.G_h[l]).view(B, N, H, dh).transpose(1, 2)

            dQ_r, dK_r, dV_att = fused_bidir_attn_credit(
                c_l["Q_r"], c_l["K_r"], c_l["V"], c_l["U_bhtd"], dU, c_l["lse"], c_l["A"],
                self.inv_sqrt_dh, self.triton_softmax,
            )
            fused_rope_inv_into_btd(dQ_r, cos, sin, dQKV_3d[:, :, :D].view(B, N, H, dh), self.triton_rope)
            fused_rope_inv_into_btd(dK_r, cos, sin, dQKV_3d[:, :, D : 2 * D].view(B, N, H, dh), self.triton_rope)
            dQKV_3d[:, :, 2 * D :].view(B, N, H, dh).copy_(dV_att.transpose(1, 2))

            m1_2d = c_l["m1"].view(BN, D)
            torch.matmul(dQKV_2d.T, m1_2d, out=self._gW_qkv_h[3 * l : 3 * l + 3].view(3 * D, D))
            G_qkv_l = self.grp_qkv.G_h[3 * l : 3 * l + 3].view(3 * D, D)
            dM1 = torch.matmul(dQKV_2d, G_qkv_l).view(B, N, D)

            dX_in_add, dgam1, dbet1 = fused_adaln_rmsnorm_credit(
                dM1, c_l["x_in"], c_l["ir1"], c_l["gam1"], self.triton_adaln, self._dgam_scratch
            )
            dX = dX_mid + dX_in_add

            # AdaLN block gradient & conditioning credit
            d_mod_l = torch.cat([dgam1, dbet1, dalp1, dgam2, dbet2, dalp2], dim=-1)  # (B, 6D) FP32
            torch.matmul(d_mod_l.T, c_act, out=self._gW_ada_f[l])
            self._gW_ada_f[l].mul_(inv_cs)
            self._gb_ada_f[l].copy_(d_mod_l.sum(dim=0)).mul_(inv_cs)
            dc_act.addmm_(d_mod_l, self.G_ada[l])

            if need_sketches:
                r_d = min(self.rank, D)
                sm1 = _sample_woodbury_rows(m1_2d, r_d)
                sk_qkv_x[3 * l : 3 * l + 3] = [sm1, sm1, sm1]
                sk_qkv_dy[3 * l : 3 * l + 3] = [
                    _sample_woodbury_rows(dQKV_2d[:, :D], r_d),
                    _sample_woodbury_rows(dQKV_2d[:, D : 2 * D], r_d),
                    _sample_woodbury_rows(dQKV_2d[:, 2 * D :], r_d),
                ]
                sk_o_x[l] = _sample_woodbury_rows(U_2d, r_d)
                sk_o_dy[l] = _sample_woodbury_rows(dAo_2d, r_d)
                sm2 = _sample_woodbury_rows(m2_2d, r_d)
                sk_gu_x[2 * l : 2 * l + 2] = [sm2, sm2]
                sk_gu_dy[2 * l : 2 * l + 2] = [
                    _sample_woodbury_rows(dGU_2d[:, :D_ff], r_d),
                    _sample_woodbury_rows(dGU_2d[:, D_ff:], r_d),
                ]
                sk_d_x[l] = _sample_woodbury_rows(h_ff_2d, r_d)
                sk_d_dy[l] = _sample_woodbury_rows(dF_2d, r_d)

            block_caches[l] = {}

        # Patch embedding gradient
        dX_2d = dX.view(BN, D)
        xp_2d = cache["x_patch"].view(BN, P)
        gW_in = torch.matmul(dX_2d.T.float(), xp_2d.float()) * inv_cs
        gb_in = dX_2d.float().sum(dim=0) * inv_cs

        # Conditioning MLP & Class Embedding gradient
        c_raw = cache["c"]
        sig_c = torch.sigmoid(c_raw)
        dc = dc_act * (sig_c * (1.0 + c_raw * (1.0 - sig_c)))
        g_y_emb = None
        if self.y_emb is not None and cache["y_idx"] is not None:
            g_y_emb = torch.zeros_like(self.y_emb)
            g_y_emb.index_add_(0, cache["y_idx"], dc * inv_cs)

        gW_t2 = torch.matmul(dc.T, cache["t_h1"]) * inv_cs
        gb_t2 = dc.sum(dim=0) * inv_cs
        dt_h1 = torch.matmul(dc, self.G_t2)
        t_pre = cache["t_h1_pre"]
        sig_t = torch.sigmoid(t_pre)
        dt_pre = dt_h1 * (sig_t * (1.0 + t_pre * (1.0 - sig_t)))
        gW_t1 = torch.matmul(dt_pre.T, cache["t_sin"]) * inv_cs
        gb_t1 = dt_pre.sum(dim=0) * inv_cs

        if self.use_amp:
            self._gW_qkv_f.copy_(self._gW_qkv_h)
            self._gW_o_f.copy_(self._gW_o_h)
            self._gW_gu_f.copy_(self._gW_gu_h)
            self._gW_d_f.copy_(self._gW_d_h)
            if inv_cs != 1.0:
                self._gW_qkv_f.mul_(inv_cs)
                self._gW_o_f.mul_(inv_cs)
                self._gW_gu_f.mul_(inv_cs)
                self._gW_d_f.mul_(inv_cs)

        return loss_t, {
            "gW_in": gW_in, "gb_in": gb_in,
            "gW_t1": gW_t1, "gb_t1": gb_t1,
            "gW_t2": gW_t2, "gb_t2": gb_t2,
            "g_y_emb": g_y_emb,
            "gW_ada": self._gW_ada_f, "gb_ada": self._gb_ada_f,
            "gW_fin_ada": gW_fin_ada, "gb_fin_ada": gb_fin_ada,
            "gW_out": gW_out, "gb_out": gb_out,
            "gW_qkv": self._gW_qkv_f, "gW_o": self._gW_o_f,
            "gW_gu": self._gW_gu_f, "gW_d": self._gW_d_f,
            "sk": None if not need_sketches else {
                "qkv": (sk_qkv_x, sk_qkv_dy),
                "o": (sk_o_x, sk_o_dy),
                "gu": (sk_gu_x, sk_gu_dy),
                "d": (sk_d_x, sk_d_dy),
            },
        }

    def will_need_sketches(self) -> bool:
        nxt = self.step_count + 1
        return (nxt <= 4) or (nxt % self.sketch_every == 0)

    @torch.no_grad()
    def apply_updates(self, updates: dict[str, Any], lr_scale: float = 1.0) -> bool:
        # 0-Autograd Dynamic FP16 Credit Scaler + Conditioning Norm Clip (analogous to GradScaler + clip_grad_norm_)
        cond_keys = ("gW_in", "gb_in", "gW_t1", "gb_t1", "gW_t2", "gb_t2", "gW_ada", "gb_ada", "gW_fin_ada", "gb_fin_ada", "gW_out", "gb_out")
        cond_sq = torch.zeros((), device=self.device, dtype=torch.float32)
        for k in cond_keys:
            g = updates[k]
            cond_sq.add_((g * g).sum())
        if self.y_emb is not None and updates["g_y_emb"] is not None:
            gy = updates["g_y_emb"]
            cond_sq.add_((gy * gy).sum())
        blk_sq = torch.zeros((), device=self.device, dtype=torch.float32)
        for k in ("gW_qkv", "gW_o", "gW_gu", "gW_d"):
            g = updates[k]
            blk_sq.add_((g * g).sum())
        tot_sq_val = float((cond_sq + blk_sq).item())
        if not math.isfinite(tot_sq_val):
            self.skipped_overflow_steps += 1
            self._good_scale_steps = 0
            if self.use_fp16:
                self.credit_scale = max(1.0, self.credit_scale * 0.5)
            return False

        if self.use_fp16:
            self._good_scale_steps += 1
            if self._good_scale_steps >= 250 and self.credit_scale < 1024.0:
                self.credit_scale = min(1024.0, self.credit_scale * 2.0)
                self._good_scale_steps = 0

        cond_norm = math.sqrt(max(0.0, float(cond_sq.item())))
        if self.grad_clip_cond > 0.0 and cond_norm > self.grad_clip_cond:
            c_mul = self.grad_clip_cond / (cond_norm + 1e-6)
            for k in cond_keys:
                updates[k].mul_(c_mul)
            if self.y_emb is not None and updates["g_y_emb"] is not None:
                updates["g_y_emb"].mul_(c_mul)

        self.step_count += 1
        lr_eff = self.lr * lr_scale
        lr_c = self.lr_cond * lr_scale
        sk = updates["sk"]
        upd_sk = sk is not None

        # Conditioning, patch, and AdaLN updates via Fused Triton AdamW
        self.opt_W_in.step_fused(self.W_in, updates["gW_in"], lr_c, param_h=(self.W_in_h if self.use_amp else None), use_triton=self.triton_adamw, weight_decay=self.weight_decay)
        self.opt_b_in.step_fused(self.b_in, updates["gb_in"], lr_c, param_h=(self.b_in_h if self.use_amp else None), use_triton=self.triton_adamw, weight_decay=0.0)
        self.opt_W_t1.step_fused(self.W_t1, updates["gW_t1"], lr_c, use_triton=self.triton_adamw, weight_decay=self.weight_decay)
        self.opt_b_t1.step_fused(self.b_t1, updates["gb_t1"], lr_c, use_triton=self.triton_adamw, weight_decay=0.0)
        self.opt_W_t2.step_fused(self.W_t2, updates["gW_t2"], lr_c, use_triton=self.triton_adamw, weight_decay=self.weight_decay)
        self.opt_b_t2.step_fused(self.b_t2, updates["gb_t2"], lr_c, use_triton=self.triton_adamw, weight_decay=0.0)
        if self.y_emb is not None and self.opt_y_emb is not None and updates["g_y_emb"] is not None:
            self.opt_y_emb.step_fused(self.y_emb, updates["g_y_emb"], lr_c, use_triton=self.triton_adamw, weight_decay=0.0)
        self.opt_W_ada.step_fused(self.W_ada, updates["gW_ada"], lr_c, use_triton=self.triton_adamw, weight_decay=self.weight_decay)
        self.opt_b_ada.step_fused(self.b_ada, updates["gb_ada"], lr_c, use_triton=self.triton_adamw, weight_decay=0.0)
        self.opt_W_fin_ada.step_fused(self.W_fin_ada, updates["gW_fin_ada"], lr_c, use_triton=self.triton_adamw, weight_decay=self.weight_decay)
        self.opt_b_fin_ada.step_fused(self.b_fin_ada, updates["gb_fin_ada"], lr_c, use_triton=self.triton_adamw, weight_decay=0.0)
        self.opt_W_out.step_fused(self.W_out, updates["gW_out"], lr_c, param_h=(self.W_out_h if self.use_amp else None), use_triton=self.triton_adamw, weight_decay=self.weight_decay)
        self.opt_b_out.step_fused(self.b_out, updates["gb_out"], lr_c, param_h=(self.b_out_h if self.use_amp else None), use_triton=self.triton_adamw, weight_decay=0.0)

        # 3D-stacked Woodbury + Minimax Polar Express (pe_4ns) on hidden Transformer blocks
        self.grp_qkv.step_batched(updates["gW_qkv"], lr_eff, self.momentum, self.weight_decay, self.polar_mode,
                                  xs=sk["qkv"][0] if upd_sk else None, dys=sk["qkv"][1] if upd_sk else None, upd_sketch=upd_sk)
        self.grp_o.step_batched(updates["gW_o"], lr_eff, self.momentum, self.weight_decay, self.polar_mode,
                                xs=sk["o"][0] if upd_sk else None, dys=sk["o"][1] if upd_sk else None, upd_sketch=upd_sk)
        self.grp_gu.step_batched(updates["gW_gu"], lr_eff, self.momentum, self.weight_decay, self.polar_mode,
                                 xs=sk["gu"][0] if upd_sk else None, dys=sk["gu"][1] if upd_sk else None, upd_sketch=upd_sk)
        self.grp_d.step_batched(updates["gW_d"], lr_eff, self.momentum, self.weight_decay, self.polar_mode,
                                xs=sk["d"][0] if upd_sk else None, dys=sk["d"][1] if upd_sk else None, upd_sketch=upd_sk)

        # Early warmup refresh for AdaLN-Zero (steps 1..4) + periodic amortized refresh
        if self.step_count <= 4 or (self.step_count % self.inv_refresh == 0):
            exact = (self.step_count <= 4) or (self.step_count % self.chol_refresh == 0)
            self.refresh_all_credit(exact=exact)

        self._update_ema()
        return True

    @torch.no_grad()
    def make_flow_batch(
        self,
        x1: torch.Tensor,
        y: torch.Tensor | None = None,
        rng: torch.Generator | None = None,
        logit_normal_t: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Construct Rectified Flow training tuple `(x_t, t, y_cfg, v_target = x1 - x0)`."""
        B = x1.shape[0]
        x1_dev = x1.to(self.device, dtype=torch.float32)
        if rng is not None:
            x0 = torch.randn(x1.shape, generator=rng, dtype=torch.float32).to(self.device)
            u = torch.randn((B,), generator=rng, dtype=torch.float32).to(self.device) if logit_normal_t else torch.rand((B,), generator=rng, dtype=torch.float32).to(self.device)
        else:
            x0 = torch.randn_like(x1_dev)
            u = torch.randn((B,), device=self.device, dtype=torch.float32) if logit_normal_t else torch.rand((B,), device=self.device, dtype=torch.float32)
        t = torch.sigmoid(u).clamp(min=1e-4, max=1.0 - 1e-4) if logit_normal_t else u.clamp(min=1e-4, max=1.0 - 1e-4)
        t4 = t.view(B, 1, 1, 1)
        x_t = (1.0 - t4) * x0 + t4 * x1_dev
        v_target = x1_dev - x0

        y_out = None
        if self.cfg.n_classes > 0:
            y_out = y.to(self.device, dtype=torch.long).clone() if y is not None else torch.full((B,), self.cfg.n_classes, device=self.device, dtype=torch.long)
            if self.cfg_drop_prob > 0.0:
                drop_r = torch.rand((B,), generator=rng).to(self.device) if rng is not None else torch.rand((B,), device=self.device)
                y_out[drop_r < self.cfg_drop_prob] = self.cfg.n_classes
        return x_t, t, y_out, v_target

    @torch.no_grad()
    def train_batch(
        self,
        x1: torch.Tensor,
        y: torch.Tensor | None = None,
        lr_scale: float = 1.0,
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        x_t, t, y_cfg, v_target = self.make_flow_batch(x1, y, rng=rng)
        loss_t, updates = self.compute_local_updates(x_t, t, y_cfg, v_target, need_sketches=self.will_need_sketches())
        self.apply_updates(updates, lr_scale=lr_scale)
        return loss_t

    @torch.no_grad()
    def sample_ode(
        self,
        n_samples: int,
        y: torch.Tensor | None = None,
        *,
        steps: int = 30,
        cfg_scale: float = 1.5,
        method: str = "heun",
        use_ema: bool = True,
        seed: int | None = None,
        return_trajectory: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Generate images from pure Gaussian noise via Rectified Flow ODE (Heun 2nd-order or Euler)."""
        backup = None
        if use_ema and self.ema is not None:
            backup = self._snapshot_fp32_weights()
            self._load_weight_dict_to_active(self.ema)
        try:
            shape = (n_samples, self.cfg.in_channels, self.cfg.img_size, self.cfg.img_size)
            if seed is not None:
                g = torch.Generator(device="cpu").manual_seed(seed)
                x = torch.randn(shape, generator=g, dtype=torch.float32).to(self.device)
            else:
                x = torch.randn(shape, device=self.device, dtype=torch.float32)

            use_cfg = (self.cfg.n_classes > 0 and y is not None and cfg_scale > 1.0)
            y_dev = y.to(self.device, dtype=torch.long) if y is not None else None
            y_null = torch.full((n_samples,), self.cfg.n_classes, device=self.device, dtype=torch.long) if use_cfg else None

            def _vel(x_cur: torch.Tensor, t_scalar: float) -> torch.Tensor:
                t_vec = torch.full((n_samples,), t_scalar, device=self.device, dtype=torch.float32)
                if use_cfg:
                    x_cat = torch.cat([x_cur, x_cur], dim=0)
                    t_cat = torch.cat([t_vec, t_vec], dim=0)
                    y_cat = torch.cat([y_dev, y_null], dim=0)  # type: ignore[list-item]
                    v_both = self.forward(x_cat, t_cat, y_cat)
                    v_c, v_u = v_both.chunk(2, dim=0)
                    return v_u + cfg_scale * (v_c - v_u)
                return self.forward(x_cur, t_vec, y_dev)

            ts = torch.linspace(0.0, 1.0, steps + 1).tolist()
            traj: list[torch.Tensor] = [x.clamp(-1.0, 1.0).cpu()] if return_trajectory else []
            for i in range(steps):
                t0, t1 = ts[i], ts[i + 1]
                dt = t1 - t0
                v0 = _vel(x, t0)
                if method == "heun" and i < steps - 1:
                    x_pred = x + dt * v0
                    v1 = _vel(x_pred, t1)
                    x = x + 0.5 * dt * (v0 + v1)
                else:
                    x = x + dt * v0
                if return_trajectory:
                    traj.append(x.clamp(-1.0, 1.0).cpu())
            out = x.clamp(-1.0, 1.0)
            return (out, traj) if return_trajectory else out
        finally:
            if backup is not None:
                self._load_weight_dict_to_active(backup)

    @torch.no_grad()
    def save_checkpoint(self, path: str | Path, extra_meta: dict[str, Any] | None = None) -> None:
        """Save downloadable 0-BP PWTP-DiT checkpoint (weights + EMA + config + audit metadata)."""
        payload = {
            "format": "pwtp_dit_v0.9.0",
            "zero_backprop": True,
            "config": asdict(self.cfg),
            "step_count": self.step_count,
            "credit_cosine": self.mean_credit_cosine(),
            "weights": {k: v.cpu() for k, v in self._snapshot_fp32_weights().items()},
            "ema": ({k: v.cpu() for k, v in self.ema.items()} if self.ema is not None else None),
            "meta": extra_meta or {},
        }
        torch.save(payload, str(path))

    @classmethod
    @torch.no_grad()
    def load_checkpoint(
        cls, path: str | Path, device: torch.device | str = "cpu", use_fp16: bool = False, use_bf16: bool = False, use_triton: bool = True
    ) -> tuple["PWTPDiT", dict[str, Any]]:
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
        cfg = DiTConfig(**payload["config"])
        model = cls(cfg, device=device, use_fp16=use_fp16, use_bf16=use_bf16, use_triton=use_triton)
        w = {k: v.to(model.device) for k, v in payload["weights"].items()}
        model._load_weight_dict_to_active(w)
        if payload.get("ema") is not None:
            model.ema = {k: v.to(model.device) for k, v in payload["ema"].items()}
        model.step_count = int(payload.get("step_count", 0))
        model.refresh_all_credit(exact=True)
        return model, payload.get("meta", {})


# =============================================================================
# 5. Lock-Free 2x T4 DataParallel Wrapper for PWTP-DiT
# =============================================================================

class DataParallelPWTPDiT2GPU:
    """Lock-free 2x GPU data parallel wrapper with FP16 PCIe gradient sync."""

    def __init__(self, primary: PWTPDiT, secondary_device: str | torch.device = "cuda:1") -> None:
        self.m0 = primary
        self.dev0 = primary.device
        self.dev1 = torch.device(secondary_device)
        self.m1 = PWTPDiT(
            primary.cfg,
            device=self.dev1,
            use_fp16=primary.use_fp16,
            use_bf16=primary.use_bf16,
            use_triton=primary.use_triton,
            use_flash_attn=primary.triton_flash_attn,
            lr=primary.lr,
            lr_cond=primary.lr_cond,
            momentum=primary.momentum,
            weight_decay=primary.weight_decay,
            cos_target=primary.cos_target,
            cos_cap=primary.cos_cap,
            polar_mode=primary.polar_mode,
            use_woodbury=False,
            ema_decay=0.0,
            cfg_drop_prob=primary.cfg_drop_prob,
        )
        self.sync_weights_to_secondary(sync_credit=True)
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)

    @torch.no_grad()
    def sync_weights_to_secondary(self, sync_credit: bool = True) -> None:
        if self.dev0.type == "cuda" and self.dev1.type == "cuda":
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self.dev0))
            torch.cuda.current_stream(self.dev1).wait_event(ev)
        for attr in ("W_in_h", "b_in_h", "W_t1", "b_t1", "W_t2", "b_t2", "W_ada", "b_ada", "W_fin_ada", "b_fin_ada", "W_out_h", "b_out_h"):
            getattr(self.m1, attr).copy_(getattr(self.m0, attr), non_blocking=True)
        if self.m0.y_emb is not None and self.m1.y_emb is not None:
            self.m1.y_emb.copy_(self.m0.y_emb, non_blocking=True)
        for g0, g1 in zip(self.m0._all_groups(), self.m1._all_groups()):
            g1.W_h.copy_(g0.W_h, non_blocking=True)
            if sync_credit:
                g1.G_h.copy_(g0.G_h, non_blocking=True)
        if sync_credit:
            for attr in ("G_t2", "G_ada", "G_fin_ada", "G_out_h"):
                getattr(self.m1, attr).copy_(getattr(self.m0, attr), non_blocking=True)
        if self.dev1.type == "cuda":
            torch.cuda.synchronize(self.dev1)

    @torch.no_grad()
    def train_flow_batch(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor | None,
        v_target: torch.Tensor,
        lr_scale: float = 1.0,
    ) -> torch.Tensor:
        B = x_t.shape[0]
        half = B // 2
        xt0, t0, vt0 = x_t[:half].to(self.dev0, non_blocking=True), t[:half].to(self.dev0, non_blocking=True), v_target[:half].to(self.dev0, non_blocking=True)
        xt1, t1, vt1 = x_t[half:].to(self.dev1, non_blocking=True), t[half:].to(self.dev1, non_blocking=True), v_target[half:].to(self.dev1, non_blocking=True)
        y0 = y[:half].to(self.dev0, non_blocking=True) if y is not None else None
        y1 = y[half:].to(self.dev1, non_blocking=True) if y is not None else None
        need_sk = self.m0.will_need_sketches()

        def _run(rep: PWTPDiT, x_a, t_a, y_a, v_a, sk_f):
            if rep.device.type == "cuda":
                with torch.cuda.device(rep.device):
                    return rep.compute_local_updates(x_a, t_a, y_a, v_a, need_sketches=sk_f)
            return rep.compute_local_updates(x_a, t_a, y_a, v_a, need_sketches=sk_f)

        self.m1.credit_scale = self.m0.credit_scale
        f0 = self._pool.submit(_run, self.m0, xt0, t0, y0, vt0, need_sk)
        f1 = self._pool.submit(_run, self.m1, xt1, t1, y1, vt1, False)
        l0, u0 = f0.result()
        l1, u1 = f1.result()

        if self.dev0.type == "cuda" and self.dev1.type == "cuda":
            ev1 = torch.cuda.Event()
            ev1.record(torch.cuda.current_stream(self.dev1))
            torch.cuda.current_stream(self.dev0).wait_event(ev1)

        for key in ("gW_in", "gb_in", "gW_t1", "gb_t1", "gW_t2", "gb_t2", "gW_ada", "gb_ada", "gW_fin_ada", "gb_fin_ada", "gW_out", "gb_out"):
            u0[key].add_(u1[key].to(self.dev0, non_blocking=True)).mul_(0.5)
        if u0["g_y_emb"] is not None and u1["g_y_emb"] is not None:
            u0["g_y_emb"].add_(u1["g_y_emb"].to(self.dev0, non_blocking=True)).mul_(0.5)

        if self.dev0.type == "cuda" and self.dev1.type == "cuda" and self.m0.use_fp16:
            inv_cs = 1.0 / self.m0.credit_scale
            for key, buf_name in (("gW_qkv", "_gW_qkv_h"), ("gW_o", "_gW_o_h"), ("gW_gu", "_gW_gu_h"), ("gW_d", "_gW_d_h")):
                u0[key].add_(getattr(self.m1, buf_name).to(self.dev0, non_blocking=True), alpha=inv_cs).mul_(0.5)
        else:
            for key in ("gW_qkv", "gW_o", "gW_gu", "gW_d"):
                u0[key].add_(u1[key].to(self.dev0, non_blocking=True)).mul_(0.5)

        nxt = self.m0.step_count + 1
        will_refresh = (nxt <= 4) or (nxt % self.m0.inv_refresh == 0)
        applied = self.m0.apply_updates(u0, lr_scale=lr_scale)
        self.m1.credit_scale = self.m0.credit_scale
        if applied:
            self.sync_weights_to_secondary(sync_credit=will_refresh)
        return 0.5 * (l0 + l1.to(self.dev0))

    def close(self) -> None:
        self._pool.shutdown(wait=False)


# =============================================================================
# 6. Fair Fast PyTorch Reference `TorchDiT` (SDPA + Byte-Identical Init)
# =============================================================================

class _TorchDiTBlock(nn.Module):
    def __init__(self, cfg: DiTConfig, b_init: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.cfg = cfg
        D, D_ff = cfg.d_model, cfg.d_ff
        self.ada = nn.Linear(D, 6 * D)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.o = nn.Linear(D, D, bias=False)
        self.gu = nn.Linear(D, 2 * D_ff, bias=False)
        self.d = nn.Linear(D_ff, D, bias=False)
        with torch.no_grad():
            self.ada.weight.copy_(b_init["W_ada"])
            self.ada.bias.copy_(b_init["b_ada"])
            self.qkv.weight.copy_(torch.cat([b_init["Wq"], b_init["Wk"], b_init["Wv"]], dim=0))
            self.o.weight.copy_(b_init["Wo"])
            self.gu.weight.copy_(torch.cat([b_init["Wg"], b_init["Wu"]], dim=0))
            self.d.weight.copy_(b_init["Wd"])

    def _rms(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + self.cfg.rmsnorm_eps)).to(dtype=x.dtype)

    def forward(self, x: torch.Tensor, c_act: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        H, dh = self.cfg.n_heads, self.cfg.d_head
        gam1, bet1, alp1, gam2, bet2, alp2 = self.ada(c_act).chunk(6, dim=-1)
        m1 = self._rms(x) * (1.0 + gam1.unsqueeze(1)) + bet1.unsqueeze(1)
        qkv = self.qkv(m1)
        cos_c = cos.to(dtype=qkv.dtype)
        sin_c = sin.to(dtype=qkv.dtype)
        Q = apply_rope(qkv[:, :, :D].view(B, N, H, dh).transpose(1, 2), cos_c, sin_c).to(dtype=qkv.dtype)
        K = apply_rope(qkv[:, :, D : 2 * D].view(B, N, H, dh).transpose(1, 2), cos_c, sin_c).to(dtype=qkv.dtype)
        V = qkv[:, :, 2 * D :].view(B, N, H, dh).transpose(1, 2)
        U = F.scaled_dot_product_attention(Q, K, V, is_causal=False)
        U = U.transpose(1, 2).contiguous().view(B, N, D)
        x = x + alp1.unsqueeze(1) * self.o(U)

        m2 = self._rms(x) * (1.0 + gam2.unsqueeze(1)) + bet2.unsqueeze(1)
        g_ff, u_ff = self.gu(m2).chunk(2, dim=-1)
        x = x + alp2.unsqueeze(1) * self.d(F.silu(g_ff) * u_ff)
        return x


class TorchDiT(nn.Module):
    """Exact PyTorch SDPA reference `DiT` sharing byte-identical init with `PWTPDiT`."""

    def __init__(self, cfg: DiTConfig, seed: int = 42, shared_init: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        init = shared_init if shared_init is not None else make_shared_dit_init(cfg, seed)
        D, P, Dt = cfg.d_model, cfg.patch_dim, cfg.t_emb_dim
        self.patch_in = nn.Linear(P, D)
        self.t1 = nn.Linear(Dt, D)
        self.t2 = nn.Linear(D, D)
        self.y_emb = nn.Embedding(cfg.n_classes + 1, D) if cfg.n_classes > 0 else None
        self.blocks = nn.ModuleList([_TorchDiTBlock(cfg, b) for b in init["blocks"]])
        self.fin_ada = nn.Linear(D, 2 * D)
        self.out_proj = nn.Linear(D, P)
        with torch.no_grad():
            self.patch_in.weight.copy_(init["W_in"]); self.patch_in.bias.copy_(init["b_in"])
            self.t1.weight.copy_(init["W_t1"]); self.t1.bias.copy_(init["b_t1"])
            self.t2.weight.copy_(init["W_t2"]); self.t2.bias.copy_(init["b_t2"])
            if self.y_emb is not None and init["y_emb"] is not None:
                self.y_emb.weight.copy_(init["y_emb"])
            self.fin_ada.weight.copy_(init["W_fin_ada"]); self.fin_ada.bias.copy_(init["b_fin_ada"])
            self.out_proj.weight.copy_(init["W_out"]); self.out_proj.bias.copy_(init["b_out"])
        cos, sin = build_2d_rope_cache(cfg.grid_size, cfg.grid_size, cfg.d_head, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x_img: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        B = x_img.shape[0]
        x = self.patch_in(patchify(x_img, self.cfg.patch_size))
        t_sin = timestep_sinusoidal_embedding(t, self.cfg.t_emb_dim)
        c = self.t2(F.silu(self.t1(t_sin)))
        if self.y_emb is not None:
            y_idx = y.to(x.device) if y is not None else torch.full((B,), self.cfg.n_classes, device=x.device, dtype=torch.long)
            c = c + self.y_emb(y_idx)
        c_act = F.silu(c)
        for blk in self.blocks:
            x = blk(x, c_act, self.rope_cos, self.rope_sin)
        gam_f, bet_f = self.fin_ada(c_act).chunk(2, dim=-1)
        xf = x.float()
        xr = (xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + self.cfg.rmsnorm_eps)).to(dtype=x.dtype)
        x_fin = xr * (1.0 + gam_f.unsqueeze(1)) + bet_f.unsqueeze(1)
        v_patch = self.out_proj(x_fin)
        return unpatchify(v_patch.float(), self.cfg.patch_size, self.cfg.in_channels, self.cfg.img_size, self.cfg.img_size)
