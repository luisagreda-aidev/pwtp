"""Turbo-Deep-PWTP ResNet-8 (`exp_resnet_turbo.py`) — 0-Backprop High-Speed + High-Accuracy ResNet-8.

100% `@torch.no_grad()`, `requires_grad=False` on EVERY weight & bias, exact `< 1e-5` forward match
with `TorchResNet8` on shared init (`make_shared_resnet8_init`), genuinely non-backprop credit
(`cos(W, G) <= 0.975`).

Key Speed Optimizations (0 approximations, 0 autograd):
  1. **End-to-end `channels_last` (NHWC) execution:** 30–40% faster oneDNN `F.conv2d` forward +
     exact `F.conv2d(dY, G_flip_T)` credit propagation (replacing slower `F.conv_transpose2d`!) +
     zero-copy NHWC matmul for `1x1` residual skips.
  2. **Compiled Rust NHWC fused kernels (`src/wtp/exp_rust_ops/resnet_ops.dll`):**
     - Fused `Channel-RMSNorm + LeakyReLU` forward & `Channel-RMSNorm + ResidualAdd` forward.
     - Fused `MaxPool2x2 + LeakyReLU` forward with `u8` local indices (8x less index bandwidth than `i64`!).
     - Fused `LeakyReLU-gate + MaxUnpool2x2` backward.
     - Stack-resident single-pass `LeakyReLU-gate + Channel-RMSNorm projection + bias-grad sum` backward
       (computes `gb` in-register for free!).
     - Fast `3*C_in` contiguous-row NHWC `im2col + MKL addmm` weight-gradient for large spatial maps
       (`H >= 16`), hybrid with `F.conv2d` for small spatial maps (`H <= 8`), plus pre-allocated buffers!
  3. **2-Step Polar Express (`2NS`) + Amortized Refresh (`inv_refresh=16`, `sketch_every=48`).**

Key Mathematical Quality Upgrades (0 backprop):
  1. **Channel-Group Gauss-Newton Credit (`Group-GN`):** splits `C_out` of `3x3` Conv filters into
     groups preserving per-group filter Frobenius energy `||W_g||_F`, analogous to `Head-GN` in
     Transformers, with well-conditioned damping `lam_gn` keeping `cos(W, G) <= 0.975`.
  2. **DTP-Residual Local Nonlinear Correction:**
     - `"block_deep"` (RECOMMENDED): Difference-Target-Propagation residual discrepancy correction
       `dY_c2 = dY_res + beta * (dY_res - (n2 - RMSNorm(c2(a1 - eta*G^T dZ2))) / eta)` on deep blocks
       (`b2, b3`), one extra local forward conv per deep block (~+8% step time).
     - `"manifold"` (kept for the record, NOT recommended): finite-difference LeakyReLU secant +
       spherical RMSNorm target. In the seed-42 screen it HURT accuracy (45.1% vs 52.4% @st210),
       and `manifold+block_deep` hurt more (37.6%).
  3. **Warmup + Cosine LR Schedule + Higher-Rank Woodbury (`r=32`) + Lookahead (`k=6, alpha=0.55`).**
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
from typing import Any, Literal, Sequence

import torch
import torch.nn.functional as F

from .deep_pwtp import (
    _chan_rmsnorm_fwd,
    _chan_rmsnorm_proj,
    damped_gn_inverse,
    make_shared_resnet8_init,
)
from .turbo_pwtp import (
    _CachedWoodburyState,
    _LocalRMSState,
    _TurboLinear,
    polar_express_step,
)
from .wtp_core import newton_schulz_polar


# =============================================================================
# Optional Compiled Rust NHWC Kernel Loader (zero external deps, auto-fallback)
# =============================================================================

_RUST_LIB: ctypes.CDLL | None = None
_RUST_TRIED: bool = False
_C_FP = ctypes.POINTER(ctypes.c_float)
_C_U8P = ctypes.POINTER(ctypes.c_uint8)
_C_SZ = ctypes.c_size_t
_C_F = ctypes.c_float
_C_I = ctypes.c_int


def _load_rust_ops() -> ctypes.CDLL | None:
    global _RUST_LIB, _RUST_TRIED
    if _RUST_TRIED:
        return _RUST_LIB
    _RUST_TRIED = True
    ops_dir = Path(__file__).resolve().parent / "exp_rust_ops"
    dll_path = next(
        (p for name in ("resnet_ops.dll", "libresnet_ops.so", "resnet_ops.so", "libresnet_ops.dylib") if (p := ops_dir / name).exists()),
        None,
    )
    if dll_path is None:
        return None
    try:
        lib = ctypes.CDLL(str(dll_path))
        lib.rmsnorm_lrelu_fwd_nhwc.argtypes = [_C_FP, _C_FP, _C_FP, _C_FP, _C_SZ, _C_SZ, _C_F, _C_F, _C_SZ]
        lib.rmsnorm_add_fwd_nhwc.argtypes = [_C_FP, _C_FP, _C_FP, _C_FP, _C_FP, _C_SZ, _C_SZ, _C_F, _C_SZ]
        lib.maxpool2x2_lrelu_fwd_nhwc.argtypes = [_C_FP, _C_FP, _C_FP, _C_U8P, _C_SZ, _C_SZ, _C_SZ, _C_SZ, _C_F, _C_SZ]
        lib.lrelu_maxunpool2x2_bwd_nhwc.argtypes = [_C_FP, _C_FP, _C_U8P, _C_FP, _C_SZ, _C_SZ, _C_SZ, _C_SZ, _C_F, _C_F, _C_SZ]
        lib.lrelu_rmsnorm_proj_bwd_nhwc.argtypes = [_C_FP, _C_FP, _C_FP, _C_FP, _C_FP, _C_SZ, _C_SZ, _C_F, _C_F, _C_F, _C_I, _C_SZ]
        lib.im2col_3x3_nhwc.argtypes = [_C_FP, _C_FP, _C_SZ, _C_SZ, _C_SZ, _C_SZ, _C_SZ]
        lib.lrelu_bwd_flat.argtypes = [_C_FP, _C_FP, _C_FP, _C_SZ, _C_F, _C_F, _C_SZ]
        _RUST_LIB = lib
    except Exception:
        _RUST_LIB = None
    return _RUST_LIB


def _fptr(t: torch.Tensor) -> Any:
    return ctypes.cast(t.data_ptr(), _C_FP)


def _u8ptr(t: torch.Tensor) -> Any:
    return ctypes.cast(t.data_ptr(), _C_U8P)


# =============================================================================
# Channel-Group Gauss-Newton Credit Operator (`Group-GN`, 0 Backprop)
# =============================================================================

@torch.no_grad()
def group_damped_gn_inverse(
    W_2d: torch.Tensor,
    n_groups: int = 4,
    lam_rel: float = 0.25,
    spectral_power: float = 1.0,
) -> torch.Tensor:
    """Channel-Group Gauss-Newton inverse on 2D unfolded conv weights `(C_out, C_in*k*k)`.

    Splits output filters into `n_groups` blocks along `C_out`, computes damped Gauss-Newton
    `G_g = (W_g W_g^T + lam_g I)^{-1} W_g` per group while preserving each group's relative
    Frobenius energy `||W_g||_F` (directly analogous to `Head-GN` in Transformers!).
    Smaller `lam_rel` (e.g. `0.20..0.35`) gives stronger curvature inversion and keeps
    `G` genuinely distinct from `W^T` (`cos(W, G) <= 0.96`).
    """
    c_out, d_in = W_2d.shape
    if n_groups <= 1 or c_out < n_groups * 4 or (c_out % n_groups != 0):
        return damped_gn_inverse(W_2d, lam_rel=lam_rel)

    dg = c_out // n_groups
    parts: list[torch.Tensor] = []
    for g in range(n_groups):
        Wg = W_2d[g * dg : (g + 1) * dg, :]
        # Batched Gram within group: (dg, dg) — n_groups^2 times faster than full (c_out, c_out)!
        A = Wg @ Wg.T
        s2_mean = float(A.diagonal().mean().item()) + 1e-8
        A.diagonal().add_(lam_rel * s2_mean)
        G_t = torch.linalg.solve(A, Wg)
        nrm_w = float(torch.linalg.norm(Wg).item())
        nrm_g = float(torch.linalg.norm(G_t).item()) + 1e-8
        parts.append(G_t * (nrm_w / nrm_g))
    return torch.cat(parts, dim=0).contiguous()


@torch.no_grad()
def _cosine_sim_flat(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.reshape(-1)
    bf = b.reshape(-1)
    na = float(torch.linalg.norm(af).item())
    nb = float(torch.linalg.norm(bf).item())
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(torch.dot(af, bf).item()) / (na * nb)


# =============================================================================
# Fast Turbo Conv Layer (0 Backprop, Channels-Last + Hybrid Rust im2col/addmm)
# =============================================================================

class _TurboDeepConvLayer:
    """High-speed 0-backprop Conv2d (3x3 or 1x1) with `channels_last`, `Group-GN`, and pre-allocated buffers."""

    def __init__(
        self,
        W_init: torch.Tensor,
        b_init: torch.Tensor,
        seed: int,
        *,
        rank: int = 24,
        lam_woodbury: float = 0.22,
        lam_gn: float = 0.75,
        polar_iters: int = 2,
        credit_mode: Literal["gn", "group_gn", "polar"] = "gn",
        gn_groups: int = 4,
        use_channels_last: bool = True,
        use_rust_im2col: bool = True,
    ) -> None:
        self.c_out, self.c_in, self.kh, self.kw = W_init.shape
        self.pad = 1 if self.kh == 3 else 0
        self.d_patch = self.c_in * self.kh * self.kw
        self.use_channels_last = use_channels_last
        self.use_rust_im2col = use_rust_im2col

        # Canonical contiguous NCHW master weight (for exact 2D view `(c_out, d_patch)` in optimizer)
        self.W = W_init.detach().clone().contiguous().requires_grad_(False)
        self.b = b_init.detach().clone().contiguous().requires_grad_(False)
        self.W_cl = self.W.to(memory_format=torch.channels_last) if use_channels_last else self.W

        self.vW = torch.zeros((self.c_out, self.d_patch), dtype=torch.float32)
        self.vb = torch.zeros_like(self.b)
        self.V_nes_buf = torch.empty_like(self.vW)

        self.polar_iters = polar_iters
        self.lam_gn = lam_gn
        self.credit_mode = credit_mode
        self.gn_groups = gn_groups
        self.shape_scale = math.sqrt(max(1.0, float(self.c_out) / max(1.0, float(self.d_patch))))
        self.ema_sq_b = 0.0
        self.t = 0
        self.wb = _CachedWoodburyState(self.c_out, self.d_patch, seed, rank=rank, lam_woodbury=lam_woodbury)

        # Credit operator in canonical `(c_out, c_in, kh, kw)` AND flipped/transposed `(c_in, c_out, kh, kw)` for fast F.conv2d!
        self.G_4d = torch.empty_like(self.W)
        self.G_bwd = torch.empty((self.c_in, self.c_out, self.kh, self.kw), dtype=torch.float32)
        if use_channels_last:
            self.G_bwd = self.G_bwd.to(memory_format=torch.channels_last)
        self.G_2d_1x1 = torch.empty((self.c_out, self.c_in), dtype=torch.float32) if self.kh == 1 else None
        self.W_2d_1x1 = self.W.view(self.c_out, self.c_in) if self.kh == 1 else None
        self._gW_nhwc_buf = torch.empty((self.c_out, 9 * self.c_in), dtype=torch.float32) if self.kh == 3 else None

        self.refresh_credit()

    @torch.no_grad()
    def sync_weight_cl(self) -> None:
        if self.use_channels_last and self.kh == 3:
            self.W_cl.copy_(self.W)

    @torch.no_grad()
    def refresh_credit(self) -> None:
        W_2d = self.W.view(self.c_out, self.d_patch)
        if self.credit_mode == "group_gn" and self.kh == 3:
            G_2d = group_damped_gn_inverse(W_2d, n_groups=self.gn_groups, lam_rel=self.lam_gn)
        elif self.credit_mode in ("gn", "group_gn"):
            G_2d = damped_gn_inverse(W_2d, lam_rel=self.lam_gn)
        else:
            w_rms = float(torch.linalg.norm(W_2d).item()) / math.sqrt(max(1, min(self.c_out, self.d_patch)))
            G_2d = newton_schulz_polar(W_2d, iters=2, cubic=False) * max(0.35, min(1.40, w_rms))
        self.G_4d.copy_(G_2d.view_as(self.W))
        if self.kh == 1:
            assert self.G_2d_1x1 is not None
            self.G_2d_1x1.copy_(G_2d)
            self.G_bwd.copy_(self.G_4d.transpose(0, 1))
        else:
            # Exact adjoint of 3x3 pad=1 conv2d is conv2d with flipped & transposed kernel!
            # Avoids slower F.conv_transpose2d and enables fast oneDNN channels_last F.conv2d!
            g_ft = self.G_4d.flip(2, 3).transpose(0, 1)
            self.G_bwd.copy_(g_ft)

    @torch.no_grad()
    def cos_w_g(self) -> float:
        return _cosine_sim_flat(self.W, self.G_4d)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kh == 1 and self.use_channels_last:
            # Zero-copy NHWC 1x1 conv via single BLAS addmm!
            B, _, H, W_s = x.shape
            x_2d = x.permute(0, 2, 3, 1).reshape(B * H * W_s, self.c_in)
            out_2d = F.linear(x_2d, self.W.view(self.c_out, self.c_in), self.b)
            return out_2d.view(B, H, W_s, self.c_out).permute(0, 3, 1, 2)
        return F.conv2d(x, self.W_cl if self.use_channels_last else self.W, self.b, stride=1, padding=self.pad)

    @torch.no_grad()
    def compute_dx_only(self, dY: torch.Tensor) -> torch.Tensor:
        if self.kh == 1 and self.use_channels_last:
            assert self.G_2d_1x1 is not None
            B, _, H, W_s = dY.shape
            dy_2d = dY.permute(0, 2, 3, 1).reshape(B * H * W_s, self.c_out)
            dx_2d = dy_2d @ self.G_2d_1x1
            return dx_2d.view(B, H, W_s, self.c_in).permute(0, 3, 1, 2)
        return F.conv2d(dY, self.G_bwd, stride=1, padding=self.pad)

    @torch.no_grad()
    def update_and_propagate(
        self,
        x_in: torch.Tensor,
        dY: torch.Tensor,
        *,
        lr: float,
        momentum: float,
        weight_decay: float,
        update_sketch: bool,
        need_dx: bool = True,
        gb_precomputed: torch.Tensor | None = None,
        rust_lib: ctypes.CDLL | None = None,
        col_buf: torch.Tensor | None = None,
        n_threads: int = 4,
    ) -> torch.Tensor | None:
        self.t += 1
        B, _, H, W_s = dY.shape

        if self.kh == 1:
            if self.use_channels_last:
                # Zero-copy contiguous NHWC views!
                dY_nh = dY.permute(0, 2, 3, 1).reshape(B * H * W_s, self.c_out)
                X_nh = x_in.permute(0, 2, 3, 1).reshape(B * H * W_s, self.c_in)
                gW = dY_nh.T @ X_nh
                gb = gb_precomputed if gb_precomputed is not None else dY_nh.sum(dim=0)
                if update_sketch:
                    step_s = max(1, (B * H * W_s) // 256)
                    self.wb.refresh(X_nh[::step_s][:256], dY_nh[::step_s][:256])
            else:
                dY_2d = dY.permute(1, 0, 2, 3).reshape(self.c_out, B * H * W_s)
                X_2d = x_in.permute(0, 2, 3, 1).reshape(B * H * W_s, self.c_in)
                gW = dY_2d @ X_2d
                gb = gb_precomputed if gb_precomputed is not None else dY_2d.sum(dim=1)
                if update_sketch:
                    step_s = max(1, (B * H * W_s) // 256)
                    self.wb.refresh(X_2d[::step_s][:256], dY_2d.T[::step_s][:256])
        else:
            # Hybrid 3x3 weight gradient:
            #   - For H >= 16 + channels_last + Rust: NHWC 3*Ci-row im2col + MKL addmm (1.3-2.0x faster!)
            #   - For H <= 8 (or without Rust): F.conv2d(x.T, dY.T)
            if self.use_channels_last and self.use_rust_im2col and rust_lib is not None and H >= 16 and col_buf is not None:
                x_nh = x_in.permute(0, 2, 3, 1)  # (B, H, W, Ci) contiguous
                d_nh = dY.permute(0, 2, 3, 1)    # (B, H, W, Co) contiguous
                pix_per_img = H * W_s
                floats_per_img = pix_per_img * 9 * self.c_in
                max_b = max(1, min(B, col_buf.numel() // floats_per_img))
                acc = self._gW_nhwc_buf
                assert acc is not None
                acc.zero_()
                for bs in range(0, B, max_b):
                    bc = min(max_b, B - bs)
                    col_flat = col_buf[: bc * floats_per_img].view(bc * pix_per_img, 9 * self.c_in)
                    rust_lib.im2col_3x3_nhwc(_fptr(x_nh[bs : bs + bc]), _fptr(col_flat), bc, H, W_s, self.c_in, n_threads)
                    d_sub = d_nh[bs : bs + bc].reshape(bc * pix_per_img, self.c_out)
                    acc.addmm_(d_sub.T, col_flat)
                    if update_sketch and bs == 0:
                        # Reuse the ALREADY-COMPUTED col_flat for Woodbury sketch (0 F.unfold!!)
                        stride_p = max(1, (bc * pix_per_img) // 256)
                        X_sk_raw = col_flat[::stride_p][:256].view(-1, 9, self.c_in).permute(0, 2, 1).reshape(-1, self.d_patch)
                        dY_sk = d_sub[::stride_p][:256]
                        self.wb.refresh(X_sk_raw, dY_sk)
                gW = acc.view(self.c_out, 3, 3, self.c_in).permute(0, 3, 1, 2).reshape(self.c_out, self.d_patch).contiguous()
                gb = gb_precomputed if gb_precomputed is not None else d_nh.reshape(B * pix_per_img, self.c_out).sum(dim=0)
            else:
                gW_4d = F.conv2d(x_in.transpose(0, 1), dY.transpose(0, 1), stride=1, padding=self.pad).transpose(0, 1)
                gW = gW_4d.reshape(self.c_out, self.d_patch)
                gb = gb_precomputed if gb_precomputed is not None else dY.sum(dim=(0, 2, 3))
                if update_sketch:
                    b_sub = min(16, B)
                    x_sub = x_in[:b_sub].contiguous() if self.use_channels_last else x_in[:b_sub]
                    P_sub = F.unfold(x_sub, kernel_size=(self.kh, self.kw), padding=self.pad)
                    stride_p = max(1, (H * W_s) // 16)
                    X_sk = P_sub[:, :, ::stride_p].transpose(1, 2).reshape(-1, self.d_patch)
                    if self.use_channels_last:
                        dY_sk = dY[:b_sub].permute(0, 2, 3, 1).reshape(b_sub, H * W_s, self.c_out)[:, ::stride_p, :].reshape(-1, self.c_out)
                    else:
                        dY_sk = dY[:b_sub].view(b_sub, self.c_out, H * W_s)[:, :, ::stride_p].transpose(1, 2).reshape(-1, self.c_out)
                    self.wb.refresh(X_sk, dY_sk)

        # Bilinear Woodbury preconditioning
        gW = self.wb.apply_mat(gW)
        gb = self.wb.apply_vec_out(gb)

        # Nesterov momentum + Polar Express orthogonalization
        W_2d = self.W.view(self.c_out, self.d_patch)
        self.vW.mul_(momentum).add_(gW)
        torch.add(gW, self.vW, alpha=momentum, out=self.V_nes_buf)
        step_W = polar_express_step(self.V_nes_buf, iters=self.polar_iters)
        if weight_decay > 0.0:
            W_2d.mul_(1.0 - lr * weight_decay)
        W_2d.sub_(step_W, alpha=lr * self.shape_scale)
        self.sync_weight_cl()

        # Bias RMS-normalized momentum update
        sqb = float((gb * gb).mean().item())
        self.ema_sq_b = 0.99 * self.ema_sq_b + 0.01 * sqb
        vb_hat = self.ema_sq_b / (1.0 - 0.99 ** self.t)
        gb_n = gb * (1.0 / (math.sqrt(vb_hat) + 1e-8))
        self.vb.mul_(momentum).add_(gb_n, alpha=1.0 - momentum)
        self.b.sub_(self.vb, alpha=(lr * 0.25) / (1.0 - momentum ** self.t))

        if need_dx:
            return self.compute_dx_only(dY)
        return None


# =============================================================================
# Main Model: TurboDeepPWTPResNet (ResNet-8, 0 Backprop, Modular Combinatorial Grid)
# =============================================================================

class TurboDeepPWTPResNet:
    """High-speed & upgraded 0-backprop ResNet-8 (9 Conv2d + 3 Skip 1x1 + Channel-RMSNorm + GAP).

    100% `@torch.no_grad()`, `requires_grad=False`, exact `< 1e-5` forward match vs `TorchResNet8`.
    """

    def __init__(
        self,
        in_channels: int = 3,
        stages: Sequence[int] = (32, 64, 96, 128),
        num_classes: int = 10,
        seed: int = 42,
        *,
        lr_conv: float = 0.022,
        lr_head: float = 0.004,
        momentum: float = 0.93,
        weight_decay: float = 0.01,
        rank: int = 24,
        lam_woodbury: float = 0.22,
        lam_gn: float = 0.75,
        sketch_every: int = 48,
        inv_refresh: int = 16,
        polar_iters: int = 2,
        adaptive_step_decay: float = 0.0005,
        # Speed options
        use_channels_last: bool = True,
        use_rust_ops: bool = True,
        # Quality options (0 backprop)
        credit_mode: Literal["gn", "group_gn", "polar"] = "gn",
        gn_groups: int = 4,
        dtp_mode: Literal["none", "manifold", "block_deep", "manifold+block_deep"] = "none",
        dtp_lrelu_eps: float = 0.20,
        dtp_rms_eps: float = 0.15,
        dtp_block_eta: float = 0.08,
        dtp_block_beta: float = 0.35,
        lr_schedule: Literal["inv_decay", "warmup_cosine"] = "inv_decay",
        warmup_steps: int = 8,
        cosine_horizon: int = 320,
        cosine_min_ratio: float = 0.15,
        lookahead_k: int = 0,
        lookahead_alpha: float = 0.55,
        shared_init: dict[str, Any] | None = None,
    ) -> None:
        self.stages = tuple(stages)
        self.lr_conv = lr_conv
        self.lr_head = lr_head
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.lam_gn = lam_gn
        self.sketch_every = max(1, sketch_every)
        self.inv_refresh = max(1, inv_refresh)
        self.adaptive_step_decay = adaptive_step_decay
        self.credit_mode = credit_mode
        self.gn_groups = gn_groups
        self.use_channels_last = use_channels_last
        self.rust_lib = _load_rust_ops() if (use_rust_ops and use_channels_last) else None
        self.use_rust_ops = self.rust_lib is not None

        self.dtp_mode = dtp_mode
        self.use_dtp_manifold = dtp_mode in ("manifold", "manifold+block_deep")
        self.use_dtp_block = dtp_mode in ("block_deep", "manifold+block_deep")
        self.dtp_lrelu_eps = dtp_lrelu_eps if self.use_dtp_manifold else 0.0
        self.dtp_rms_eps = dtp_rms_eps if self.use_dtp_manifold else 0.0
        self.dtp_block_eta = dtp_block_eta
        self.dtp_block_beta = dtp_block_beta

        self.lr_schedule = lr_schedule
        self.warmup_steps = max(1, warmup_steps)
        self.cosine_horizon = max(20, cosine_horizon)
        self.cosine_min_ratio = cosine_min_ratio

        self.lookahead_k = max(0, lookahead_k)
        self.lookahead_alpha = lookahead_alpha
        self.step_count = 0

        init = shared_init if shared_init is not None else make_shared_resnet8_init(in_channels, stages, num_classes, seed)
        conv_kw = dict(
            rank=rank,
            lam_woodbury=lam_woodbury,
            lam_gn=lam_gn,
            polar_iters=polar_iters,
            credit_mode=credit_mode,
            gn_groups=gn_groups,
            use_channels_last=use_channels_last,
            use_rust_im2col=self.use_rust_ops,
        )
        self.stem = _TurboDeepConvLayer(init["stem"]["W"], init["stem"]["b"], seed + 11, **conv_kw)
        self.blocks: list[dict[str, Any]] = []
        for idx_b, b_init in enumerate(init["blocks"]):
            sd_b = seed + 100 * (idx_b + 1)
            c1 = _TurboDeepConvLayer(b_init["c1"]["W"], b_init["c1"]["b"], sd_b + 1, **conv_kw)
            c2 = _TurboDeepConvLayer(b_init["c2"]["W"], b_init["c2"]["b"], sd_b + 2, **conv_kw)
            sk = (
                _TurboDeepConvLayer(b_init["skip"]["W"], b_init["skip"]["b"], sd_b + 3, **conv_kw)
                if b_init["skip"] is not None
                else None
            )
            self.blocks.append({"c1": c1, "c2": c2, "skip": sk})

        self.fc = _TurboLinear(init["fc"]["W"], init["fc"]["b"], seed + 999, rank=rank, lam_woodbury=lam_woodbury, polar_step=False)
        self.fc.G_T = damped_gn_inverse(self.fc.W, lam_rel=lam_gn) if credit_mode in ("gn", "group_gn") else self.fc.G_T
        self.rms_fcW = _LocalRMSState(self.fc.W.shape)
        self.rms_fcb = _LocalRMSState(self.fc.b.shape)

        # Pre-allocated scratch buffers (allocated lazily on first batch shape)
        self._buf_key: tuple[int, int, int] | None = None
        self._bufs: dict[str, Any] = {}
        # Shared im2col scratch buffer (~18.8 MB max for chunk_b=16 on 32x32x32, reused across all layers!)
        self._col_buf: torch.Tensor | None = None

        # Lookahead slow shadow parameters (0 backprop!)
        self._slow_params: list[tuple[torch.Tensor, torch.Tensor]] = []
        if self.lookahead_k > 0:
            for p in self._all_param_tensors():
                self._slow_params.append((p, p.detach().clone().requires_grad_(False)))

    def _all_param_tensors(self) -> list[torch.Tensor]:
        ps = [self.stem.W, self.stem.b]
        for blk in self.blocks:
            ps.extend([blk["c1"].W, blk["c1"].b, blk["c2"].W, blk["c2"].b])
            if blk["skip"] is not None:
                ps.extend([blk["skip"].W, blk["skip"].b])
        ps.extend([self.fc.W, self.fc.b])
        return ps

    def param_count(self) -> int:
        return sum(p.numel() for p in self._all_param_tensors())

    @torch.no_grad()
    def cos_w_g_per_layer(self) -> dict[str, float]:
        out: dict[str, float] = {"stem": round(self.stem.cos_w_g(), 5)}
        for idx_b, blk in enumerate(self.blocks):
            out[f"b{idx_b}.c1"] = round(blk["c1"].cos_w_g(), 5)
            out[f"b{idx_b}.c2"] = round(blk["c2"].cos_w_g(), 5)
            if blk["skip"] is not None:
                out[f"b{idx_b}.skip"] = round(blk["skip"].cos_w_g(), 5)
        out["fc"] = round(_cosine_sim_flat(self.fc.W, self.fc.G_T), 5)
        return out

    @torch.no_grad()
    def mean_cos_w_g(self) -> float:
        vals = [self.stem.cos_w_g()]
        for blk in self.blocks:
            vals.append(blk["c1"].cos_w_g())
            vals.append(blk["c2"].cos_w_g())
            if blk["skip"] is not None:
                vals.append(blk["skip"].cos_w_g())
        return float(sum(vals) / len(vals))

    @torch.no_grad()
    def _ensure_buffers(self, B: int, H: int, W: int) -> None:
        key = (B, H, W)
        if self._buf_key == key:
            return
        self._buf_key = key
        mf = torch.channels_last if self.use_channels_last else torch.contiguous_format

        def mk(shape: tuple[int, int, int, int]) -> torch.Tensor:
            return torch.empty(shape, dtype=torch.float32, memory_format=mf)

        c0 = self.stages[0]
        bufs: dict[str, Any] = {
            "n_s": mk((B, c0, H, W)),
            "h_s": mk((B, c0, H, W)),
            "ir_s": torch.empty(B * H * W, dtype=torch.float32),
            "dZ_s": mk((B, c0, H, W)),
            "gb_s": torch.empty(c0, dtype=torch.float32),
            "blocks": [],
        }
        cur_h, cur_w = H, W
        for idx_b, c_out in enumerate(self.stages):
            pooled = idx_b < len(self.stages) - 1
            bb: dict[str, Any] = {
                "n1": mk((B, c_out, cur_h, cur_w)),
                "a1": mk((B, c_out, cur_h, cur_w)),
                "ir1": torch.empty(B * cur_h * cur_w, dtype=torch.float32),
                "n2": mk((B, c_out, cur_h, cur_w)),
                "y_res": mk((B, cur_h, cur_w, c_out)).permute(0, 3, 1, 2) if False else mk((B, c_out, cur_h, cur_w)),
                "ir2": torch.empty(B * cur_h * cur_w, dtype=torch.float32),
                "dY_res": mk((B, c_out, cur_h, cur_w)),
                "dZ2": mk((B, c_out, cur_h, cur_w)),
                "gb2": torch.empty(c_out, dtype=torch.float32),
                "dZ1": mk((B, c_out, cur_h, cur_w)),
                "gb1": torch.empty(c_out, dtype=torch.float32),
            }
            if pooled:
                nh, nw = cur_h // 2, cur_w // 2
                bb["p_z"] = mk((B, c_out, nh, nw))
                bb["h_out"] = mk((B, c_out, nh, nw))
                bb["p_idx"] = torch.empty((B, c_out, nh, nw), dtype=torch.uint8, memory_format=mf)
                cur_h, cur_w = nh, nw
            else:
                bb["h_out"] = mk((B, c_out, cur_h, cur_w))
            bufs["blocks"].append(bb)

        # Shared im2col buffer: sized for chunk_b=16 on 32x32x32 (16*1024*288 = 4.7M floats = 18.8MB)
        # Also fits chunk_b=16 on 16x16x64 (16*256*576 = 2.36M floats = 9.4MB)!
        if self.use_rust_ops:
            max_floats = max(
                min(B, 16) * H * W * 9 * self.stages[0],
                min(B, 16) * (H // 2) * (W // 2) * 9 * (self.stages[1] if len(self.stages) > 1 else self.stages[0]),
            )
            self._col_buf = torch.empty(max_floats, dtype=torch.float32)
        self._bufs = bufs

    @torch.no_grad()
    def _lr_scale(self, step: int) -> float:
        if self.lr_schedule == "warmup_cosine":
            if step <= self.warmup_steps:
                return 0.25 + 0.75 * (step / float(self.warmup_steps))
            prog = min(1.0, float(step - self.warmup_steps) / float(max(1, self.cosine_horizon - self.warmup_steps)))
            return self.cosine_min_ratio + 0.5 * (1.0 - self.cosine_min_ratio) * (1.0 + math.cos(math.pi * prog))
        return 1.0 / (1.0 + self.adaptive_step_decay * step)

    @torch.no_grad()
    def _refresh_all_credit(self) -> None:
        if self.credit_mode in ("gn", "group_gn"):
            self.fc.G_T = damped_gn_inverse(self.fc.W, lam_rel=self.lam_gn)
        else:
            self.fc.G_T = newton_schulz_polar(self.fc.W, iters=2)
        self.stem.refresh_credit()
        for blk in self.blocks:
            blk["c1"].refresh_credit()
            blk["c2"].refresh_credit()
            if blk["skip"] is not None:
                blk["skip"].refresh_credit()

    @torch.no_grad()
    def _forward_eval(self, x: torch.Tensor) -> torch.Tensor:
        """Fast allocation-light inference forward (exact match <1e-5 with TorchResNet8)."""
        nt = torch.get_num_threads()
        if self.use_channels_last:
            x = x.to(memory_format=torch.channels_last)
        if self.use_rust_ops and self.rust_lib is not None:
            lib = self.rust_lib
            B, _, H, W = x.shape
            z_s = self.stem.forward(x)
            n_s = torch.empty_like(z_s)
            h = torch.empty_like(z_s)
            ir = torch.empty(B * H * W, dtype=torch.float32)
            lib.rmsnorm_lrelu_fwd_nhwc(_fptr(z_s), _fptr(n_s), _fptr(h), _fptr(ir), B * H * W, z_s.shape[1], 0.2, 1e-5, nt)
            for idx_b, blk in enumerate(self.blocks):
                c_out = blk["c1"].c_out
                bh, bw = h.shape[2], h.shape[3]
                z1 = blk["c1"].forward(h)
                n1 = torch.empty_like(z1)
                a1 = torch.empty_like(z1)
                ir1 = torch.empty(B * bh * bw, dtype=torch.float32)
                lib.rmsnorm_lrelu_fwd_nhwc(_fptr(z1), _fptr(n1), _fptr(a1), _fptr(ir1), B * bh * bw, c_out, 0.2, 1e-5, nt)
                z2 = blk["c2"].forward(a1)
                skip_out = blk["skip"].forward(h) if blk["skip"] is not None else h
                n2 = torch.empty_like(z2)
                y_res = torch.empty_like(z2)
                lib.rmsnorm_add_fwd_nhwc(_fptr(z2), _fptr(skip_out), _fptr(n2), _fptr(y_res), _fptr(ir1), B * bh * bw, c_out, 1e-5, nt)
                if idx_b < len(self.blocks) - 1:
                    pz = torch.empty((B, c_out, bh // 2, bw // 2), dtype=torch.float32, memory_format=torch.channels_last)
                    h_next = torch.empty_like(pz)
                    pidx = torch.empty((B, c_out, bh // 2, bw // 2), dtype=torch.uint8, memory_format=torch.channels_last)
                    lib.maxpool2x2_lrelu_fwd_nhwc(_fptr(y_res), _fptr(pz), _fptr(h_next), _u8ptr(pidx), B, bh, bw, c_out, 0.2, nt)
                    h = h_next
                else:
                    h = F.leaky_relu(y_res, 0.2)
            gap = h.mean(dim=(2, 3))
            return self.fc.forward(gap)

        # Pure PyTorch path (NCHW or channels_last)
        z_s = self.stem.forward(x)
        n_s, _ = _chan_rmsnorm_fwd(z_s)
        h = F.leaky_relu(n_s, 0.2)
        for idx_b, blk in enumerate(self.blocks):
            z1 = blk["c1"].forward(h)
            n1, _ = _chan_rmsnorm_fwd(z1)
            a1 = F.leaky_relu(n1, 0.2)
            z2 = blk["c2"].forward(a1)
            n2, _ = _chan_rmsnorm_fwd(z2)
            skip_out = blk["skip"].forward(h) if blk["skip"] is not None else h
            y_res = skip_out + n2
            if idx_b < len(self.blocks) - 1:
                h = F.leaky_relu(F.max_pool2d(y_res, 2, 2), 0.2)
            else:
                h = F.leaky_relu(y_res, 0.2)
        return self.fc.forward(h.mean(dim=(2, 3)))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_eval(x)

    @torch.no_grad()
    def _forward_with_cache(self, x: torch.Tensor, nt: int) -> tuple[torch.Tensor, dict[str, Any]]:
        B, _, H, W = x.shape
        if self.use_channels_last:
            x = x.to(memory_format=torch.channels_last)

        if self.use_rust_ops and self.rust_lib is not None:
            self._ensure_buffers(B, H, W)
            lib = self.rust_lib
            bufs = self._bufs

            z_s = self.stem.forward(x)
            lib.rmsnorm_lrelu_fwd_nhwc(
                _fptr(z_s), _fptr(bufs["n_s"]), _fptr(bufs["h_s"]), _fptr(bufs["ir_s"]),
                B * H * W, self.stages[0], 0.2, 1e-5, nt,
            )
            h = bufs["h_s"]
            blk_caches: list[dict[str, Any]] = []
            for idx_b, blk in enumerate(self.blocks):
                bb = bufs["blocks"][idx_b]
                c_out = self.stages[idx_b]
                bh, bw = h.shape[2], h.shape[3]
                x_in = h

                z1 = blk["c1"].forward(x_in)
                lib.rmsnorm_lrelu_fwd_nhwc(
                    _fptr(z1), _fptr(bb["n1"]), _fptr(bb["a1"]), _fptr(bb["ir1"]),
                    B * bh * bw, c_out, 0.2, 1e-5, nt,
                )
                z2 = blk["c2"].forward(bb["a1"])
                skip_out = blk["skip"].forward(x_in) if blk["skip"] is not None else x_in
                lib.rmsnorm_add_fwd_nhwc(
                    _fptr(z2), _fptr(skip_out), _fptr(bb["n2"]), _fptr(bb["y_res"]), _fptr(bb["ir2"]),
                    B * bh * bw, c_out, 1e-5, nt,
                )

                if idx_b < len(self.blocks) - 1:
                    lib.maxpool2x2_lrelu_fwd_nhwc(
                        _fptr(bb["y_res"]), _fptr(bb["p_z"]), _fptr(bb["h_out"]), _u8ptr(bb["p_idx"]),
                        B, bh, bw, c_out, 0.2, nt,
                    )
                    h = bb["h_out"]
                    blk_caches.append({
                        "x_in": x_in, "n1": bb["n1"], "ir1": bb["ir1"], "a1": bb["a1"],
                        "n2": bb["n2"], "ir2": bb["ir2"], "p_z": bb["p_z"], "p_idx": bb["p_idx"],
                        "pooled": True, "bb": bb,
                    })
                else:
                    h = F.leaky_relu(bb["y_res"], 0.2)
                    blk_caches.append({
                        "x_in": x_in, "n1": bb["n1"], "ir1": bb["ir1"], "a1": bb["a1"],
                        "n2": bb["n2"], "ir2": bb["ir2"], "y_res": bb["y_res"],
                        "pooled": False, "bb": bb,
                    })

            gap = h.mean(dim=(2, 3))
            logits = self.fc.forward(gap)
            return logits, {
                "x_img": x, "n_s": bufs["n_s"], "ir_s": bufs["ir_s"],
                "blk_caches": blk_caches, "last_spatial": (h.shape[2], h.shape[3]), "gap": gap,
            }

        # Pure PyTorch path (NCHW or channels_last)
        z_s = self.stem.forward(x)
        n_s, ir_s = _chan_rmsnorm_fwd(z_s)
        h = F.leaky_relu(n_s, 0.2)
        blk_caches = []
        for idx_b, blk in enumerate(self.blocks):
            x_in = h
            z1 = blk["c1"].forward(x_in)
            n1, ir1 = _chan_rmsnorm_fwd(z1)
            a1 = F.leaky_relu(n1, 0.2)
            z2 = blk["c2"].forward(a1)
            n2, ir2 = _chan_rmsnorm_fwd(z2)
            skip_out = blk["skip"].forward(x_in) if blk["skip"] is not None else x_in
            y_res = skip_out + n2
            if idx_b < len(self.blocks) - 1:
                p_z, p_idx = F.max_pool2d(y_res, kernel_size=2, stride=2, return_indices=True)
                h = F.leaky_relu(p_z, 0.2)
                blk_caches.append({
                    "x_in": x_in, "n1": n1, "ir1": ir1, "a1": a1, "n2": n2, "ir2": ir2,
                    "y_shape": y_res.shape, "p_z": p_z, "p_idx": p_idx, "pooled": True,
                })
            else:
                h = F.leaky_relu(y_res, 0.2)
                blk_caches.append({
                    "x_in": x_in, "n1": n1, "ir1": ir1, "a1": a1, "n2": n2, "ir2": ir2,
                    "y_res": y_res, "pooled": False,
                })
        gap = h.mean(dim=(2, 3))
        logits = self.fc.forward(gap)
        return logits, {
            "x_img": x, "n_s": n_s, "ir_s": ir_s,
            "blk_caches": blk_caches, "last_spatial": (h.shape[2], h.shape[3]), "gap": gap,
        }

    @staticmethod
    @torch.no_grad()
    def _lrelu_gate_pt(dH: torch.Tensor, pre: torch.Tensor, dtp_eps: float) -> torch.Tensor:
        if dtp_eps <= 0.0:
            return torch.where(pre >= 0.0, dH, dH * 0.2)
        return (F.leaky_relu(pre, 0.2) - F.leaky_relu(pre - dtp_eps * dH, 0.2)) / dtp_eps

    @staticmethod
    @torch.no_grad()
    def _rms_proj_pt(dy: torch.Tensor, n: torch.Tensor, ir: torch.Tensor, rms_dtp_eps: float) -> torch.Tensor:
        if rms_dtp_eps <= 0.0:
            return _chan_rmsnorm_proj(dy, n, ir)
        t = n - rms_dtp_eps * dy
        n_tgt = t * torch.rsqrt((t * t).mean(dim=1, keepdim=True) + 1e-5)
        return ((n - n_tgt) * (1.0 / rms_dtp_eps)) * ir

    @torch.no_grad()
    def train_batch(self, x: torch.Tensor, y: torch.Tensor) -> float:
        assert not torch.is_grad_enabled(), "TurboDeepPWTPResNet must NEVER use autograd!"
        self.step_count += 1
        nt = torch.get_num_threads()
        B = x.shape[0]
        upd_sk = (self.step_count % self.sketch_every == 0) or (self.step_count <= 2)
        scale = self._lr_scale(self.step_count)
        lr_c = self.lr_conv * scale
        lr_h = self.lr_head * scale

        logits, cache = self._forward_with_cache(x, nt)
        loss_val = float(F.cross_entropy(logits, y).item())
        dLogits = F.softmax(logits, dim=-1)
        dLogits[torch.arange(B), y] -= 1.0
        dLogits.div_(float(B))

        gap = cache["gap"]
        if upd_sk:
            self.fc.wb.refresh(gap, dLogits)
        gW_fc = self.fc.wb.apply_mat(dLogits.T @ gap)
        self.rms_fcW.step(self.fc.W, gW_fc, lr_h, weight_decay=self.weight_decay)
        self.rms_fcb.step(self.fc.b, dLogits.sum(dim=0), lr_h, weight_decay=0.0)
        dGap = dLogits @ self.fc.G_T  # (B, C_last)

        H_last, W_last = cache["last_spatial"]
        if self.use_channels_last:
            # Build NHWC directly via broadcast without transpose overhead!
            dH = (
                (dGap * (1.0 / float(H_last * W_last)))
                .view(B, 1, 1, dGap.shape[1])
                .expand(B, H_last, W_last, dGap.shape[1])
                .contiguous()
                .permute(0, 3, 1, 2)
            )
        else:
            dH = (
                (dGap * (1.0 / float(H_last * W_last)))
                .unsqueeze(-1).unsqueeze(-1)
                .expand(B, dGap.shape[1], H_last, W_last)
                .contiguous()
            )

        lib = self.rust_lib
        use_rs = self.use_rust_ops and lib is not None

        for idx_b in range(len(self.blocks) - 1, -1, -1):
            blk = self.blocks[idx_b]
            c = cache["blk_caches"][idx_b]
            c_out = self.stages[idx_b]

            if use_rs:
                assert lib is not None
                bb = c["bb"]
                if c["pooled"]:
                    ho, wo = c["p_z"].shape[2], c["p_z"].shape[3]
                    lib.lrelu_maxunpool2x2_bwd_nhwc(
                        _fptr(dH), _fptr(c["p_z"]), _u8ptr(c["p_idx"]), _fptr(bb["dY_res"]),
                        B, ho, wo, c_out, 0.2, self.dtp_lrelu_eps, nt,
                    )
                    dY_res = bb["dY_res"]
                else:
                    lib.lrelu_bwd_flat(
                        _fptr(dH), _fptr(c["y_res"]), _fptr(bb["dY_res"]),
                        dH.numel(), 0.2, self.dtp_lrelu_eps, nt,
                    )
                    dY_res = bb["dY_res"]

                bh, bw = dY_res.shape[2], dY_res.shape[3]
                n_pix = B * bh * bw

                # Channel-RMSNorm proj for c2 + fused gb2
                lib.lrelu_rmsnorm_proj_bwd_nhwc(
                    _fptr(dY_res), _fptr(c["n2"]), _fptr(c["ir2"]), _fptr(bb["dZ2"]), _fptr(bb["gb2"]),
                    n_pix, c_out, 0.2, 0.0, self.dtp_rms_eps, 0, nt,
                )
                dZ2 = bb["dZ2"]
                gb2 = bb["gb2"]

                # Optional DTP-Residual nonlinear discrepancy correction on deep blocks (b2, b3)
                if self.use_dtp_block and idx_b >= 2:
                    dA1_probe = blk["c2"].compute_dx_only(dZ2)
                    a1_tgt = c["a1"] - self.dtp_block_eta * dA1_probe
                    z2_tgt = blk["c2"].forward(a1_tgt)
                    n2_tgt, _ = _chan_rmsnorm_fwd(z2_tgt)
                    dy_actual = (c["n2"] - n2_tgt) * (1.0 / self.dtp_block_eta)
                    # Local DTP discrepancy r = dY_res - dy_actual corrects non-invertibility of c2 + RMSNorm!
                    dY_c2 = (dY_res + self.dtp_block_beta * (dY_res - dy_actual)).to(memory_format=torch.channels_last)
                    lib.lrelu_rmsnorm_proj_bwd_nhwc(
                        _fptr(dY_c2), _fptr(c["n2"]), _fptr(c["ir2"]), _fptr(bb["dZ2"]), _fptr(bb["gb2"]),
                        n_pix, c_out, 0.2, 0.0, self.dtp_rms_eps, 0, nt,
                    )

                dA1 = blk["c2"].update_and_propagate(
                    c["a1"], dZ2, lr=lr_c, momentum=self.momentum, weight_decay=self.weight_decay,
                    update_sketch=upd_sk, need_dx=True, gb_precomputed=gb2,
                    rust_lib=lib, col_buf=self._col_buf, n_threads=nt,
                )
                assert dA1 is not None

                # Fused LeakyReLU + Channel-RMSNorm proj for c1 + fused gb1
                lib.lrelu_rmsnorm_proj_bwd_nhwc(
                    _fptr(dA1), _fptr(c["n1"]), _fptr(c["ir1"]), _fptr(bb["dZ1"]), _fptr(bb["gb1"]),
                    n_pix, c_out, 0.2, self.dtp_lrelu_eps, self.dtp_rms_eps, 1, nt,
                )
                dX_main = blk["c1"].update_and_propagate(
                    c["x_in"], bb["dZ1"], lr=lr_c, momentum=self.momentum, weight_decay=self.weight_decay,
                    update_sketch=upd_sk, need_dx=True, gb_precomputed=bb["gb1"],
                    rust_lib=lib, col_buf=self._col_buf, n_threads=nt,
                )
                assert dX_main is not None

                if blk["skip"] is not None:
                    dX_skip = blk["skip"].update_and_propagate(
                        c["x_in"], dY_res, lr=lr_c, momentum=self.momentum, weight_decay=self.weight_decay,
                        update_sketch=upd_sk, need_dx=True, rust_lib=lib, n_threads=nt,
                    )
                    assert dX_skip is not None
                    dX_main.add_(dX_skip)
                    dH = dX_main
                else:
                    dX_main.add_(dY_res)
                    dH = dX_main
            else:
                if c["pooled"]:
                    dP_z = self._lrelu_gate_pt(dH, c["p_z"], self.dtp_lrelu_eps)
                    dY_res = F.max_unpool2d(dP_z, c["p_idx"], kernel_size=2, stride=2, output_size=c["y_shape"])
                else:
                    dY_res = self._lrelu_gate_pt(dH, c["y_res"], self.dtp_lrelu_eps)

                dZ2 = self._rms_proj_pt(dY_res, c["n2"], c["ir2"], self.dtp_rms_eps)
                if self.use_dtp_block and idx_b >= 2:
                    dA1_probe = blk["c2"].compute_dx_only(dZ2)
                    z2_tgt = blk["c2"].forward(c["a1"] - self.dtp_block_eta * dA1_probe)
                    n2_tgt, _ = _chan_rmsnorm_fwd(z2_tgt)
                    dy_actual = (c["n2"] - n2_tgt) * (1.0 / self.dtp_block_eta)
                    dY_c2 = dY_res + self.dtp_block_beta * (dY_res - dy_actual)
                    dZ2 = self._rms_proj_pt(dY_c2, c["n2"], c["ir2"], self.dtp_rms_eps)

                dA1 = blk["c2"].update_and_propagate(
                    c["a1"], dZ2, lr=lr_c, momentum=self.momentum, weight_decay=self.weight_decay,
                    update_sketch=upd_sk, need_dx=True,
                )
                assert dA1 is not None
                dN1 = self._lrelu_gate_pt(dA1, c["n1"], self.dtp_lrelu_eps)
                dZ1 = self._rms_proj_pt(dN1, c["n1"], c["ir1"], self.dtp_rms_eps)
                dX_main = blk["c1"].update_and_propagate(
                    c["x_in"], dZ1, lr=lr_c, momentum=self.momentum, weight_decay=self.weight_decay,
                    update_sketch=upd_sk, need_dx=True,
                )
                assert dX_main is not None

                if blk["skip"] is not None:
                    dX_skip = blk["skip"].update_and_propagate(
                        c["x_in"], dY_res, lr=lr_c, momentum=self.momentum, weight_decay=self.weight_decay,
                        update_sketch=upd_sk, need_dx=True,
                    )
                    assert dX_skip is not None
                    dH = dX_main + dX_skip
                else:
                    dH = dX_main + dY_res

        # Stem Conv
        if use_rs:
            assert lib is not None
            bufs = self._bufs
            sh, sw = dH.shape[2], dH.shape[3]
            lib.lrelu_rmsnorm_proj_bwd_nhwc(
                _fptr(dH), _fptr(cache["n_s"]), _fptr(cache["ir_s"]), _fptr(bufs["dZ_s"]), _fptr(bufs["gb_s"]),
                B * sh * sw, self.stages[0], 0.2, self.dtp_lrelu_eps, self.dtp_rms_eps, 1, nt,
            )
            self.stem.update_and_propagate(
                cache["x_img"], bufs["dZ_s"], lr=lr_c, momentum=self.momentum, weight_decay=self.weight_decay,
                update_sketch=upd_sk, need_dx=False, gb_precomputed=bufs["gb_s"],
                rust_lib=lib, col_buf=self._col_buf, n_threads=nt,
            )
        else:
            dN_s = self._lrelu_gate_pt(dH, cache["n_s"], self.dtp_lrelu_eps)
            dZ_s = self._rms_proj_pt(dN_s, cache["n_s"], cache["ir_s"], self.dtp_rms_eps)
            self.stem.update_and_propagate(
                cache["x_img"], dZ_s, lr=lr_c, momentum=self.momentum, weight_decay=self.weight_decay,
                update_sketch=upd_sk, need_dx=False,
            )

        # Lookahead slow-weight interpolation (0 backprop!)
        did_lookahead = False
        if self.lookahead_k > 0 and (self.step_count % self.lookahead_k == 0):
            alpha = self.lookahead_alpha
            for p_fast, p_slow in self._slow_params:
                p_slow.lerp_(p_fast, alpha)
                p_fast.copy_(p_slow)
            self.stem.sync_weight_cl()
            for blk in self.blocks:
                blk["c1"].sync_weight_cl()
                blk["c2"].sync_weight_cl()
                if blk["skip"] is not None:
                    blk["skip"].sync_weight_cl()
            did_lookahead = True

        if (self.step_count % self.inv_refresh == 0) or (self.step_count <= 3) or did_lookahead:
            self._refresh_all_credit()

        return loss_val
