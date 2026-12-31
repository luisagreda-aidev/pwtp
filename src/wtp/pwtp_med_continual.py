"""PWTP-MedContinual v0.11.0 — Zero-Backprop Replay-Free Continual Medical Vision Engine.

Strictly 100% `@torch.no_grad()` with `requires_grad=False` on EVERY parameter
(`loss.backward()` is NEVER invoked; verified zero autograd even inside `torch.enable_grad()`).

Architectural & Mathematical Pillars:
  1. Stateless-Norm Deep Residual Medical Backbone (`PWTP-MedResNet-12M`, `11.17M` params):
     - Exact ResNet-18 topology (`21` Conv2d layers across 4 residual stages, `bias=False` before norm)
       using **Parameterless GroupNorm (`affine=False`) + Safe-Clamped SiLU** — ZERO BatchNorm running
       statistics drift across hospitals, scanners, or imaging physics (Histology, Blood Microscopy,
       Dermoscopy, Abdominal CT, Retinal OCT).
  2. Strict Non-Backprop Credit Assignment (`cos_max <= 0.960 < 0.975`):
     - Adaptive-Lambda Group-GN credit operators `G_4d` on all 21 Conv2d layers and classification heads
       (zero raw `W^T` anywhere; cuDNN `conv_transpose2d` credit flow + `conv2d_weight` inside `@torch.no_grad()`).
     - 0-Autograd Dynamic FP16 Credit Scaler (exact Inf/NaN overflow guard on Tensor Core GPUs).
  3. Subspace-Protected Polar Express (`SP-PE`) & Exact Zero-Drift Null-Space Consolidation (`Q_cons`):
     - After each clinical task `t`, streams exact patch covariance `C_l = (1/N) sum P^T P` over task `t`
       (`0` patient images stored — HIPAA/GDPR privacy-preserving!), projects into the residual null-space
       `C_perp = P_perp C_l P_perp`, extracts top orthogonal eigenvectors, and QR-appends to `Q_cons`.
     - **Theorem (formally proved in `lean/WTP_MedContinual.lean`):** Any odd-polynomial Polar Express
       iteration applied to a null-space-projected momentum `M_perp = M (I - Q Q^T)` together with
       subspace-protected decoupled weight decay `-eta * wd * W (I - Q Q^T)` strictly preserves
       `(W_new - W_old) @ Q_cons == 0` (exact zero drift on consolidated clinical subspaces) while keeping
       full second-order Polar Express convergence speed across ALL active deep conv layers!
  4. Dual Clinical Inference Modes (0 Stored Patient Images):
     - **Multi-Hospital Task-Incremental (TIL):** 5 clinical modalities (39 classes) over the shared 0-BP backbone.
     - **Task-ID-Free Class-Incremental (CIL):** Privacy-safe recursive **Woodbury Ridge Unified Head**
       storing ONLY second-order multi-scale feature statistics `(G_gram, C_sum, N_cls)` (`0` patient pixels!).
"""

from __future__ import annotations

import concurrent.futures
import copy
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pwtp_dit_gpu import _adaptive_gn_matrix, _enforce_cos_cap_matrix
from .pwtp_llm_gpu_v08 import _FusedTritonAdamW, polar_express_gpu_batched_optimal


# =============================================================================
# 1. Configuration & Byte-Identical Shared Initialization
# =============================================================================

DEFAULT_MED_MODALITIES: tuple[str, ...] = (
    "PathMNIST",
    "BloodMNIST",
    "DermaMNIST",
    "OrganAMNIST",
    "OCTMNIST",
)

DEFAULT_MED_NUM_CLASSES: tuple[int, ...] = (9, 8, 7, 11, 4)


@dataclass(frozen=True)
class MedResNetConfig:
    img_size: int = 64
    in_channels: int = 3
    channels: tuple[int, int, int, int] = (64, 128, 256, 512)
    gn_groups: int = 16
    gn_eps: float = 1e-5
    task_num_classes: tuple[int, ...] = DEFAULT_MED_NUM_CLASSES
    task_names: tuple[str, ...] = DEFAULT_MED_MODALITIES
    group_size: int = 64

    @property
    def n_tasks(self) -> int:
        return len(self.task_num_classes)

    @property
    def total_classes(self) -> int:
        return int(sum(self.task_num_classes))

    @property
    def feat_dim(self) -> int:
        return int(self.channels[-1])

    @property
    def ms_feat_dim(self) -> int:
        """Multi-scale pooled feature dim `[GAP(stage2) | GAP(stage3) | GAP(stage4)]`."""
        return int(self.channels[1] + self.channels[2] + self.channels[3])

    def groups_for(self, c: int) -> int:
        g = min(self.gn_groups, c)
        while g > 1 and (c % g) != 0:
            g -= 1
        return max(1, g)


@torch.no_grad()
def make_shared_med_init(cfg: MedResNetConfig, seed: int = 42) -> dict[str, Any]:
    """Deterministic byte-identical initialization shared by `PWTPMedResNet` and `TorchMedResNet`."""
    g = torch.Generator(device="cpu").manual_seed(seed)

    def _kaiming_conv(c_out: int, c_in: int, k: int) -> torch.Tensor:
        fan_in = c_in * k * k
        return (torch.randn((c_out, c_in, k, k), generator=g, dtype=torch.float32) * math.sqrt(2.0 / fan_in)).contiguous()

    def _linear(d_out: int, d_in: int) -> tuple[torch.Tensor, torch.Tensor]:
        W = (torch.randn((d_out, d_in), generator=g, dtype=torch.float32) * math.sqrt(1.0 / d_in)).contiguous()
        b = torch.zeros((d_out,), dtype=torch.float32)
        return W, b

    c0, c1, c2, c3 = cfg.channels
    stem = _kaiming_conv(c0, cfg.in_channels, 3)

    stages: list[list[dict[str, Any]]] = []
    in_c = c0
    for out_c in (c0, c1, c2, c3):
        # Block 0: stride=2 downsampling + 1x1 stride=2 skip projection
        b0 = {
            "conv1": _kaiming_conv(out_c, in_c, 3),
            "conv2": _kaiming_conv(out_c, out_c, 3),
            "down": _kaiming_conv(out_c, in_c, 1),
            "stride": 2,
        }
        # Block 1: stride=1 identity skip
        b1 = {
            "conv1": _kaiming_conv(out_c, out_c, 3),
            "conv2": _kaiming_conv(out_c, out_c, 3),
            "down": None,
            "stride": 1,
        }
        stages.append([b0, b1])
        in_c = out_c

    heads = []
    for nc in cfg.task_num_classes:
        W_h, b_h = _linear(nc, c3)
        heads.append({"W": W_h, "b": b_h})

    W_uni, b_uni = _linear(cfg.total_classes, c3)
    return {
        "stem": stem,
        "stages": stages,
        "heads": heads,
        "unified_head": {"W": W_uni, "b": b_uni},
    }


# =============================================================================
# 2. Stateless Parameterless GroupNorm & Safe SiLU Forward + Exact 0-BP Credit
# =============================================================================

@torch.no_grad()
def group_norm_fwd(
    x: torch.Tensor,
    num_groups: int,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stateless parameterless GroupNorm `(B, C, H, W)` -> `(y, x_hat_f32, inv_std_f32)`.

    Zero running statistics and zero learnable affine drift across hospital domains!
    """
    B, C, H, W = x.shape
    G = num_groups
    xf = x.float().view(B, G, -1)
    mean = xf.mean(dim=-1, keepdim=True)
    xc = xf - mean
    var = (xc * xc).mean(dim=-1, keepdim=True)
    inv_std = torch.rsqrt(var + eps)
    x_hat = xc * inv_std
    y = x_hat.view(B, C, H, W).to(dtype=x.dtype)
    return y, x_hat, inv_std


@torch.no_grad()
def group_norm_credit(
    dy: torch.Tensor,
    x_hat: torch.Tensor,
    inv_std: torch.Tensor,
) -> torch.Tensor:
    """Exact 0-BP Jacobian-vector product through parameterless GroupNorm:
    `dx = inv_std * (dy - mean(dy) - x_hat * mean(dy * x_hat))`.
    """
    B, C, H, W = dy.shape
    G = x_hat.shape[1]
    dyf = dy.float().view(B, G, -1)
    mean_dy = dyf.mean(dim=-1, keepdim=True)
    mean_dy_xh = (dyf * x_hat).mean(dim=-1, keepdim=True)
    dx = inv_std * (dyf - mean_dy - x_hat * mean_dy_xh)
    return dx.view(B, C, H, W).to(dtype=dy.dtype)


@torch.no_grad()
def silu_fwd(x: torch.Tensor) -> torch.Tensor:
    """Safe FP16-clamped SiLU activation (`x * sigmoid(x)`)."""
    if x.dtype == torch.float16:
        xc = x.float().clamp(-60.0, 60.0)
        return (xc * torch.sigmoid(xc)).clamp(-60000.0, 60000.0).to(dtype=torch.float16)
    return F.silu(x)


@torch.no_grad()
def silu_credit(x: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    """Exact analytic 0-BP derivative of SiLU: `s + x * s * (1 - s)`."""
    xf = x.float().clamp(-60.0, 60.0)
    s = torch.sigmoid(xf)
    deriv = s * (1.0 + xf * (1.0 - s))
    out = dy.float() * deriv
    if dy.dtype == torch.float16:
        return out.clamp(-60000.0, 60000.0).to(dtype=torch.float16)
    return out.to(dtype=dy.dtype)


# =============================================================================
# 3. 0-BP Conv2d Layer with Subspace-Protected Polar Express (`SP-PE`) & Q_cons
# =============================================================================

@torch.no_grad()
def _conv2d_weight_grad_nograd(
    x_in: torch.Tensor,
    w_shape: tuple[int, int, int, int],
    dY: torch.Tensor,
    stride: int,
    padding: int,
) -> torch.Tensor:
    """Exact cuDNN weight gradient inside `@torch.no_grad()` (zero autograd graph!)."""
    return torch.nn.grad.conv2d_weight(x_in, w_shape, dY, stride=stride, padding=padding)


@torch.no_grad()
def _conv2d_input_credit_nograd(
    dY: torch.Tensor,
    G_4d: torch.Tensor,
    x_shape: tuple[int, int, int, int],
    stride: int,
    padding: int,
) -> torch.Tensor:
    """Exact spatial shape-preserving non-backprop credit `conv_transpose2d(dY, G_4d)`."""
    _, _, H_in, W_in = x_shape
    _, _, H_out, W_out = dY.shape
    kh, kw = G_4d.shape[2], G_4d.shape[3]
    op_h = H_in - ((H_out - 1) * stride - 2 * padding + kh)
    op_w = W_in - ((W_out - 1) * stride - 2 * padding + kw)
    return F.conv_transpose2d(dY, G_4d, stride=stride, padding=padding, output_padding=(op_h, op_w))


class PWTPConvLayer:
    """Zero-backprop Conv2d layer (`bias=False`) with:
      - Adaptive-Lambda Group-GN non-backprop credit (`cos(W, G) <= cos_cap < 0.975`)
      - Exact orthonormal null-space consolidation basis `Q_cons (d_patch, r)`
      - Subspace-Protected Polar Express (`SP-PE`) preserving `(W_new - W_old) @ Q_cons == 0`!
    """

    def __init__(
        self,
        W_init: torch.Tensor,
        *,
        stride: int = 1,
        padding: int = 1,
        group_size: int = 64,
        cos_target: float = 0.940,
        cos_cap: float = 0.955,
        seed_salt: int = 17,
        device: torch.device,
        use_fp16: bool = False,
        use_bf16: bool = False,
    ) -> None:
        self.device = device
        self.use_bf16 = bool(use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
        self.use_fp16 = bool((use_fp16 and not self.use_bf16) and device.type == "cuda")
        self.use_amp = self.use_fp16 or self.use_bf16
        self.compute_dtype = torch.bfloat16 if self.use_bf16 else (torch.float16 if self.use_fp16 else torch.float32)
        self.stride = stride
        self.padding = padding
        self.group_size = group_size
        self.cos_target = cos_target
        self.cos_cap = cos_cap
        self.seed_salt = seed_salt

        self.W = W_init.detach().clone().to(device=device, dtype=torch.float32).contiguous().requires_grad_(False)
        self.c_out, self.c_in, self.kh, self.kw = self.W.shape
        self.d_patch = self.c_in * self.kh * self.kw
        self.W_h = self.W.to(dtype=self.compute_dtype).contiguous() if self.use_amp else self.W
        self.G = torch.zeros_like(self.W)
        self.G_h = self.G.to(dtype=self.compute_dtype).contiguous() if self.use_amp else self.G
        self.M = torch.zeros((self.c_out, self.d_patch), device=device, dtype=torch.float32)
        self.Q_cons: torch.Tensor | None = None
        self._log_lam: torch.Tensor | None = None
        self.frozen = False
        self.lr_mult = 1.0

        self.refresh_credit(init_bisect=True)

    @property
    def w_shape(self) -> tuple[int, int, int, int]:
        return (self.c_out, self.c_in, self.kh, self.kw)

    def rank_consolidated(self) -> int:
        return 0 if self.Q_cons is None else int(self.Q_cons.shape[1])

    def rank_fraction(self) -> float:
        return float(self.rank_consolidated()) / float(max(1, self.d_patch))

    @torch.no_grad()
    def refresh_credit(self, init_bisect: bool = False) -> None:
        W_2d = self.W.view(self.c_out, self.d_patch)
        g_eff = min(self.group_size, self.c_out, self.d_patch)
        G_2d, self._log_lam = _adaptive_gn_matrix(
            W_2d,
            self._log_lam,
            max(1, g_eff),
            self.cos_target,
            self.cos_cap,
            init_bisect=(init_bisect or self._log_lam is None),
            seed_salt=self.seed_salt,
        )
        G_2d = _enforce_cos_cap_matrix(W_2d, G_2d, self.cos_target, self.cos_cap, seed_salt=self.seed_salt + 31)
        self.G.copy_(G_2d.view_as(self.W))
        if self.use_amp:
            self.G_h.copy_(self.G)

    @torch.no_grad()
    def cos_wg(self) -> float:
        return float(F.cosine_similarity(self.W.reshape(-1), self.G.reshape(-1), dim=0).item())

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.W_h, bias=None, stride=self.stride, padding=self.padding)

    @torch.no_grad()
    def compute_grad_and_credit(
        self,
        x_in: torch.Tensor,
        dY: torch.Tensor,
        *,
        need_dx: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        gW = None
        if not self.frozen and self.lr_mult > 0.0:
            gW = _conv2d_weight_grad_nograd(x_in, self.w_shape, dY, self.stride, self.padding).float()
        dX = None
        if need_dx:
            dX = _conv2d_input_credit_nograd(dY, self.G_h, tuple(x_in.shape), self.stride, self.padding)
        return gW, dX

    @torch.no_grad()
    def project_nullspace(self, A_2d: torch.Tensor) -> torch.Tensor:
        """Project rows of `A_2d (c_out, d_patch)` strictly into `span(Q_cons)^perp`."""
        if self.Q_cons is None:
            return A_2d
        return A_2d - (A_2d @ self.Q_cons) @ self.Q_cons.T

    @torch.no_grad()
    def step_sp_pe(
        self,
        gW_4d: torch.Tensor | None,
        *,
        lr: float,
        momentum: float = 0.90,
        weight_decay: float = 1e-4,
        polar_mode: str = "pe_4ns",
        grad_clip: float = 5.0,
    ) -> None:
        """Subspace-Protected Polar Express (`SP-PE`) update.

        Guarantees mathematically `(W_new - W_old) @ Q_cons == 0` even with Polar Express
        preconditioning AND decoupled weight decay!
        """
        if self.frozen or self.lr_mult <= 0.0 or gW_4d is None:
            return
        lr_eff = lr * self.lr_mult
        g_2d = gW_4d.float().reshape(self.c_out, self.d_patch)
        # Step 1: Project raw gradient into null space
        g_p = self.project_nullspace(g_2d)
        gn = float(torch.linalg.norm(g_p).item())
        if gn < 1e-12:
            return
        if gn > grad_clip:
            g_p = g_p * (grad_clip / (gn + 1e-8))

        # Step 2: Update & re-project momentum strictly in null space
        self.M.mul_(momentum).add_(g_p)
        if self.Q_cons is not None:
            self.M.copy_(self.project_nullspace(self.M))

        upd_in = g_p + momentum * self.M
        un = float(torch.linalg.norm(upd_in).item())
        if un < 1e-12:
            return

        # Step 3: Odd-Polynomial Polar Express preserves `step_W @ Q_cons == 0`!
        if min(self.c_out, self.d_patch) >= 2:
            step_W = polar_express_gpu_batched_optimal(upd_in.unsqueeze(0), mode=polar_mode).squeeze(0)
            if self.Q_cons is not None:
                # Re-project once to wipe ~1e-7 FP32 rounding
                step_W = self.project_nullspace(step_W)
            # Scale proportionally to remaining orthogonal degrees of freedom so saturation never overshoots
            free_ratio = max(0.05, 1.0 - self.rank_fraction())
            sc = math.sqrt(max(1.0, float(self.c_out) / max(1.0, float(self.d_patch)))) * math.sqrt(free_ratio)
        else:
            step_W = upd_in / (un + 1e-8)
            sc = 1.0

        W_2d = self.W.view(self.c_out, self.d_patch)
        # Step 4: Subspace-Protected Decoupled Weight Decay (ONLY decays `W P_perp`!)
        if weight_decay > 0.0:
            wd_term = self.project_nullspace(W_2d)
            W_2d.sub_(wd_term, alpha=lr_eff * weight_decay)

        W_2d.sub_(step_W, alpha=lr_eff * sc)
        if self.use_amp:
            self.W_h.copy_(self.W)

    @torch.no_grad()
    def extract_patches(self, x_in: torch.Tensor, max_spatial: int = 32) -> torch.Tensor:
        """Extract unfolded input patches `(N_p, d_patch)` in FP32 for exact covariance consolidation."""
        if self.kh == 1 and self.kw == 1:
            xs = x_in[:, :, :: self.stride, :: self.stride]
            P = xs.permute(0, 2, 3, 1).reshape(x_in.shape[0], -1, self.c_in)
        else:
            P = F.unfold(x_in.float(), kernel_size=(self.kh, self.kw), padding=self.padding, stride=self.stride)
            P = P.transpose(1, 2)  # (B, L_sp, d_patch)
        L_sp = P.shape[1]
        if L_sp > max_spatial:
            step_sp = max(1, L_sp // max_spatial)
            P = P[:, ::step_sp, :]
        return P.reshape(-1, self.d_patch).float()

    @torch.no_grad()
    def consolidate_from_covariance(
        self,
        cov_mat: torch.Tensor,
        *,
        energy_thresh: float = 0.92,
        max_task_rank_frac: float = 0.16,
        max_total_rank_frac: float = 0.72,
    ) -> tuple[int, int]:
        """Extract exact residual orthogonal eigenvectors of `P_perp C P_perp` and QR-append to `Q_cons`.

        Zero patient images stored: uses only the transient `d_patch x d_patch` second-moment matrix.
        """
        self.M.zero_()
        if self.frozen:
            return self.d_patch, self.d_patch
        d = self.d_patch
        max_total = max(1, int(round(d * max_total_rank_frac)))
        cur = self.rank_consolidated()
        if cur >= max_total:
            return cur, d

        C = cov_mat.float()
        if self.Q_cons is not None:
            Q = self.Q_cons
            # Exact symmetric projection: C_perp = (I - Q Q^T) C (I - Q Q^T)
            C = C - Q @ (Q.T @ C)
            C = C - (C @ Q) @ Q.T
        C = 0.5 * (C + C.T)

        eigvals, eigvecs = torch.linalg.eigh(C)
        eigvals = torch.flip(eigvals, dims=[0]).clamp(min=0.0)
        eigvecs = torch.flip(eigvecs, dims=[1])

        tot = float(eigvals.sum().item())
        if tot <= 1e-10:
            return cur, d

        cum = torch.cumsum(eigvals, dim=0) / tot
        k_energy = int((cum < energy_thresh).sum().item()) + 1
        k_task_cap = max(1, int(round(d * max_task_rank_frac)))
        # Keep only strictly positive eigenvalues inside residual null-space
        k_pos = int((eigvals > 1e-7 * tot).sum().item())
        k_add = min(k_energy, k_task_cap, max_total - cur, k_pos)
        if k_add <= 0:
            return cur, d

        V_new = eigvecs[:, :k_add]
        if self.Q_cons is None:
            Q_new = torch.linalg.qr(V_new, mode="reduced")[0]
        else:
            # Double-pass orthogonalization + QR guarantees ||Q^T Q - I|| < 1e-6!
            V_new = V_new - self.Q_cons @ (self.Q_cons.T @ V_new)
            Q_new = torch.linalg.qr(torch.cat([self.Q_cons, V_new], dim=1), mode="reduced")[0]
        self.Q_cons = Q_new.contiguous()
        return int(self.Q_cons.shape[1]), d


class PWTPHeadLinear:
    """Zero-backprop linear classification head (`d_out x d_in`) with Adaptive-Lambda Group-GN credit."""

    def __init__(
        self,
        W_init: torch.Tensor,
        b_init: torch.Tensor,
        *,
        group_size: int = 64,
        cos_target: float = 0.940,
        cos_cap: float = 0.955,
        seed_salt: int = 707,
        device: torch.device,
        use_fp16: bool = False,
        use_bf16: bool = False,
    ) -> None:
        self.device = device
        self.use_bf16 = bool(use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
        self.use_fp16 = bool((use_fp16 and not self.use_bf16) and device.type == "cuda")
        self.use_amp = self.use_fp16 or self.use_bf16
        self.compute_dtype = torch.bfloat16 if self.use_bf16 else (torch.float16 if self.use_fp16 else torch.float32)
        self.group_size = group_size
        self.cos_target = cos_target
        self.cos_cap = cos_cap
        self.seed_salt = seed_salt

        self.W = W_init.detach().clone().to(device=device, dtype=torch.float32).contiguous().requires_grad_(False)
        self.b = b_init.detach().clone().to(device=device, dtype=torch.float32).contiguous().requires_grad_(False)
        self.d_out, self.d_in = self.W.shape
        self.W_h = self.W.to(dtype=self.compute_dtype).contiguous() if self.use_amp else self.W
        self.b_h = self.b.to(dtype=self.compute_dtype).contiguous() if self.use_amp else self.b
        self.G = torch.zeros_like(self.W)
        self.G_h = self.G.to(dtype=self.compute_dtype).contiguous() if self.use_amp else self.G
        self._log_lam: torch.Tensor | None = None
        self.opt_W = _FusedTritonAdamW(self.W.shape, device)
        self.opt_b = _FusedTritonAdamW(self.b.shape, device)
        self.refresh_credit(init_bisect=True)

    @torch.no_grad()
    def refresh_credit(self, init_bisect: bool = False) -> None:
        g_eff = max(1, min(self.group_size, self.d_out, self.d_in))
        G_new, self._log_lam = _adaptive_gn_matrix(
            self.W,
            self._log_lam,
            g_eff,
            self.cos_target,
            self.cos_cap,
            init_bisect=(init_bisect or self._log_lam is None),
            seed_salt=self.seed_salt,
        )
        G_new = _enforce_cos_cap_matrix(self.W, G_new, self.cos_target, self.cos_cap, seed_salt=self.seed_salt + 53)
        self.G.copy_(G_new)
        if self.use_amp:
            self.G_h.copy_(self.G)

    @torch.no_grad()
    def cos_wg(self) -> float:
        return float(F.cosine_similarity(self.W.reshape(-1), self.G.reshape(-1), dim=0).item())

    @torch.no_grad()
    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear(h, self.W_h, self.b_h)

    @torch.no_grad()
    def grad_and_credit(self, h: torch.Tensor, dL: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gW = dL.float().T @ h.float()
        gb = dL.float().sum(dim=0)
        dH = (dL.float() @ self.G).to(dtype=h.dtype)
        return gW, gb, dH

    @torch.no_grad()
    def step(self, gW: torch.Tensor, gb: torch.Tensor, lr: float, weight_decay: float = 1e-4, grad_clip: float = 5.0) -> None:
        gn = float(torch.linalg.norm(gW).item())
        if gn > grad_clip:
            s = grad_clip / (gn + 1e-8)
            gW = gW * s
            gb = gb * s
        self.opt_W.step_fused(self.W, gW, lr, param_h=(self.W_h if self.use_amp else None), use_triton=self.use_amp, weight_decay=weight_decay)
        self.opt_b.step_fused(self.b, gb, lr, param_h=(self.b_h if self.use_amp else None), use_triton=self.use_amp, weight_decay=0.0)


# =============================================================================
# 4. Full 0-BP PWTP-MedResNet-12M Continual Medical Vision Model
# =============================================================================

class PWTPMedResNet:
    """`11.17M` Zero-Backprop Continual Medical Vision ResNet-18-GN.

    Supports both:
      - Multi-Hospital Task-Incremental Learning (separate head per clinical modality, shared 0-BP backbone)
      - Task-ID-Free Class-Incremental Learning via Privacy-Safe Recursive Woodbury Ridge Head
        (stores ONLY second-order sufficient statistics `(G_gram, C_sum, N_cls)`, ZERO patient images!).
    """

    def __init__(
        self,
        cfg: MedResNetConfig,
        *,
        seed: int = 42,
        device: torch.device | str = "cpu",
        use_fp16: bool = False,
        use_bf16: bool = False,
        lr_backbone: float = 0.015,
        lr_head: float = 2e-3,
        momentum: float = 0.90,
        weight_decay: float = 1e-4,
        cos_target: float = 0.940,
        cos_cap: float = 0.955,
        polar_mode: str = "pe_4ns",
        inv_refresh: int = 12,
        freeze_stem_after_t0: bool = True,
        lam_woodbury_head: float = 0.35,
        shared_init: dict[str, Any] | None = None,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.use_bf16 = bool(use_bf16 and self.device.type == "cuda" and torch.cuda.is_bf16_supported())
        self.use_fp16 = bool((use_fp16 and not self.use_bf16) and self.device.type == "cuda")
        self.use_amp = self.use_fp16 or self.use_bf16
        self.compute_dtype = torch.bfloat16 if self.use_bf16 else (torch.float16 if self.use_fp16 else torch.float32)
        self.lr_backbone = lr_backbone
        self.lr_head = lr_head
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.cos_target = cos_target
        self.cos_cap = cos_cap
        self.polar_mode = polar_mode
        self.inv_refresh = max(1, inv_refresh)
        self.freeze_stem_after_t0 = freeze_stem_after_t0
        self.lam_woodbury_head = lam_woodbury_head

        self.step_count = 0
        self.credit_scale = 512.0 if self.use_fp16 else 1.0
        self._good_scale_steps = 0
        self.skipped_overflow_steps = 0
        self.stored_patient_images = 0  # Strictly 0 forever (HIPAA/GDPR replay-free audit!)
        self.consolidated_tasks: list[int] = []
        self.rank_history: list[dict[str, Any]] = []
        self._teacher: "PWTPMedResNet | None" = None

        init = shared_init if shared_init is not None else make_shared_med_init(cfg, seed)

        self.stem = PWTPConvLayer(
            init["stem"], stride=1, padding=1, group_size=cfg.group_size,
            cos_target=cos_target, cos_cap=cos_cap, seed_salt=101,
            device=self.device, use_fp16=self.use_fp16, use_bf16=self.use_bf16,
        )

        self.stages: list[list[dict[str, Any]]] = []
        salt = 200
        for s_idx, st_init in enumerate(init["stages"]):
            stage_blocks = []
            for b_idx, b_init in enumerate(st_init):
                stride = int(b_init["stride"])
                c1 = PWTPConvLayer(
                    b_init["conv1"], stride=stride, padding=1, group_size=cfg.group_size,
                    cos_target=cos_target, cos_cap=cos_cap, seed_salt=salt,
                    device=self.device, use_fp16=self.use_fp16, use_bf16=self.use_bf16,
                )
                salt += 13
                c2 = PWTPConvLayer(
                    b_init["conv2"], stride=1, padding=1, group_size=cfg.group_size,
                    cos_target=cos_target, cos_cap=cos_cap, seed_salt=salt,
                    device=self.device, use_fp16=self.use_fp16, use_bf16=self.use_bf16,
                )
                salt += 13
                down = None
                if b_init["down"] is not None:
                    down = PWTPConvLayer(
                        b_init["down"], stride=stride, padding=0, group_size=cfg.group_size,
                        cos_target=cos_target, cos_cap=cos_cap, seed_salt=salt,
                        device=self.device, use_fp16=self.use_fp16, use_bf16=self.use_bf16,
                    )
                    salt += 13
                stage_blocks.append({"conv1": c1, "conv2": c2, "down": down, "stride": stride})
            self.stages.append(stage_blocks)

        self.heads: list[PWTPHeadLinear] = []
        for t_idx, h_init in enumerate(init["heads"]):
            self.heads.append(
                PWTPHeadLinear(
                    h_init["W"], h_init["b"], group_size=cfg.group_size,
                    cos_target=cos_target, cos_cap=cos_cap, seed_salt=900 + 29 * t_idx,
                    device=self.device, use_fp16=self.use_fp16, use_bf16=self.use_bf16,
                )
            )
        self.unified_head = PWTPHeadLinear(
            init["unified_head"]["W"], init["unified_head"]["b"], group_size=cfg.group_size,
            cos_target=cos_target, cos_cap=cos_cap, seed_salt=1501,
            device=self.device, use_fp16=self.use_fp16, use_bf16=self.use_bf16,
        )

        # Privacy-Safe Recursive Woodbury Unified Head sufficient statistics (ZERO patient images!)
        D_ms = cfg.ms_feat_dim
        C_tot = cfg.total_classes
        self.G_woodbury = torch.zeros((D_ms, D_ms), device=self.device, dtype=torch.float32)
        self.C_woodbury = torch.zeros((D_ms, C_tot), device=self.device, dtype=torch.float32)
        self.N_woodbury = torch.zeros((C_tot,), device=self.device, dtype=torch.float32)
        self.W_woodbury: torch.Tensor | None = None

    # ------------------------------------------------------------------ inspection helpers
    def all_conv_layers(self) -> list[tuple[str, PWTPConvLayer]]:
        out: list[tuple[str, PWTPConvLayer]] = [("stem", self.stem)]
        for s_idx, blocks in enumerate(self.stages):
            for b_idx, blk in enumerate(blocks):
                out.append((f"s{s_idx}.b{b_idx}.conv1", blk["conv1"]))
                out.append((f"s{s_idx}.b{b_idx}.conv2", blk["conv2"]))
                if blk["down"] is not None:
                    out.append((f"s{s_idx}.b{b_idx}.down", blk["down"]))
        return out

    def backbone_param_count(self) -> int:
        return sum(l.W.numel() for _, l in self.all_conv_layers())

    def param_count(self) -> int:
        tot = self.backbone_param_count()
        for h in self.heads:
            tot += h.W.numel() + h.b.numel()
        return tot

    @torch.no_grad()
    def snapshot_backbone_weights(self) -> dict[str, torch.Tensor]:
        return {name: layer.W.detach().clone() for name, layer in self.all_conv_layers()}

    @torch.no_grad()
    def snapshot_all_weights(self) -> dict[str, Any]:
        return {
            "convs": self.snapshot_backbone_weights(),
            "heads": [{"W": h.W.detach().clone(), "b": h.b.detach().clone()} for h in self.heads],
            "unified_head": {"W": self.unified_head.W.detach().clone(), "b": self.unified_head.b.detach().clone()},
        }

    @torch.no_grad()
    def load_all_weights(self, snap: dict[str, Any]) -> None:
        for name, layer in self.all_conv_layers():
            layer.W.copy_(snap["convs"][name])
            if layer.use_amp:
                layer.W_h.copy_(layer.W)
        for h, hs in zip(self.heads, snap["heads"]):
            h.W.copy_(hs["W"])
            h.b.copy_(hs["b"])
            if h.use_amp:
                h.W_h.copy_(h.W)
                h.b_h.copy_(h.b)
        if "unified_head" in snap:
            self.unified_head.W.copy_(snap["unified_head"]["W"])
            self.unified_head.b.copy_(snap["unified_head"]["b"])
            if self.unified_head.use_amp:
                self.unified_head.W_h.copy_(self.unified_head.W)
                self.unified_head.b_h.copy_(self.unified_head.b)

    @torch.no_grad()
    def snapshot_q_cons(self) -> dict[str, torch.Tensor]:
        """Snapshot current consolidated orthonormal bases `Q_cons` (for exact multi-task drift audits)."""
        return {
            name: layer.Q_cons.detach().clone()
            for name, layer in self.all_conv_layers()
            if layer.Q_cons is not None
        }

    @torch.no_grad()
    def snapshot_teacher(self) -> None:
        """Freeze a lightweight weights-only 0-BP teacher snapshot for replay-free functional anchoring
        (`stored_patient_images == 0`, zero autograd, zero patient data retained!)."""
        snap = self.snapshot_all_weights()
        if self._teacher is None:
            self._teacher = PWTPMedResNet(
                self.cfg,
                device=self.device,
                use_fp16=self.use_fp16,
                use_bf16=self.use_bf16,
                cos_target=self.cos_target,
                cos_cap=self.cos_cap,
            )
        self._teacher.load_all_weights(snap)

    @torch.no_grad()
    def refresh_all_credits(self, init_bisect: bool = False) -> None:
        for _, layer in self.all_conv_layers():
            layer.refresh_credit(init_bisect=init_bisect)
        for h in self.heads:
            h.refresh_credit(init_bisect=init_bisect)
        self.unified_head.refresh_credit(init_bisect=init_bisect)

    @torch.no_grad()
    def mean_credit_cosine(self) -> dict[str, float]:
        c_convs = [layer.cos_wg() for _, layer in self.all_conv_layers()]
        c_heads = [h.cos_wg() for h in self.heads] + [self.unified_head.cos_wg()]
        return {
            "convs_mean": round(sum(c_convs) / len(c_convs), 4),
            "convs_min": round(min(c_convs), 4),
            "convs_max": round(max(c_convs), 4),
            "heads_max": round(max(c_heads), 4),
            "all_max": round(max(max(c_convs), max(c_heads)), 4),
        }

    @torch.no_grad()
    def measure_subspace_drift(
        self,
        prev_snap: dict[str, torch.Tensor],
        q_ref_map: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, float]:
        """Measure exact relative drift `||(W_now - W_prev) @ Q||_F / ||W_prev @ Q||_F`.
        When `q_ref_map` is supplied (e.g. `Q_cons` snapshotted right after H1), audits drift
        strictly on the original task's consolidated basis across arbitrarily many later tasks."""
        drifts: list[float] = []
        for name, layer in self.all_conv_layers():
            Q = q_ref_map.get(name) if q_ref_map is not None else layer.Q_cons
            if Q is None:
                continue
            Q = Q.to(device=self.device)
            W_now = layer.W.view(layer.c_out, layer.d_patch)
            W_old = prev_snap[name].to(device=self.device).view(layer.c_out, layer.d_patch)
            num = float(torch.linalg.norm((W_now - W_old) @ Q).item())
            den = float(torch.linalg.norm(W_old @ Q).item()) + 1e-12
            drifts.append(num / den)
        if not drifts:
            return {"layers_audited": 0, "max_rel_drift": 0.0, "mean_rel_drift": 0.0}
        return {
            "layers_audited": len(drifts),
            "max_rel_drift": max(drifts),
            "mean_rel_drift": sum(drifts) / len(drifts),
        }

    # ------------------------------------------------------------------ forward
    @torch.no_grad()
    def _forward_backbone(
        self,
        x: torch.Tensor,
        *,
        save_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any] | None]:
        """Returns `(feat_512, ms_feat_896, cache)` with 0 autograd."""
        x_in = x.to(device=self.device, dtype=self.compute_dtype, non_blocking=True)
        cache: dict[str, Any] | None = {"stages": []} if save_cache else None

        z_stem = self.stem.forward(x_in)
        g_stem, xh_stem, is_stem = group_norm_fwd(z_stem, self.cfg.groups_for(z_stem.shape[1]), self.cfg.gn_eps)
        h = silu_fwd(g_stem)
        if cache is not None:
            cache["stem"] = {"x_in": x_in, "xh": xh_stem, "inv_std": is_stem, "g_pre": g_stem}

        stage_gaps: list[torch.Tensor] = []
        for s_idx, blocks in enumerate(self.stages):
            st_cache = []
            for blk in blocks:
                x_b = h
                z1 = blk["conv1"].forward(x_b)
                g1, xh1, is1 = group_norm_fwd(z1, self.cfg.groups_for(z1.shape[1]), self.cfg.gn_eps)
                a1 = silu_fwd(g1)

                z2 = blk["conv2"].forward(a1)
                g2, xh2, is2 = group_norm_fwd(z2, self.cfg.groups_for(z2.shape[1]), self.cfg.gn_eps)

                if blk["down"] is not None:
                    zd = blk["down"].forward(x_b)
                    skip, xhd, isd = group_norm_fwd(zd, self.cfg.groups_for(zd.shape[1]), self.cfg.gn_eps)
                else:
                    skip, xhd, isd = x_b, None, None

                pre_out = g2 + skip
                h = silu_fwd(pre_out)
                if cache is not None:
                    st_cache.append({
                        "x_b": x_b, "xh1": xh1, "is1": is1, "g1": g1, "a1": a1,
                        "xh2": xh2, "is2": is2, "xhd": xhd, "isd": isd, "pre_out": pre_out,
                    })
            if cache is not None:
                cache["stages"].append(st_cache)
            if s_idx >= 1:
                stage_gaps.append(F.normalize(h.float().mean(dim=(-2, -1)), dim=-1))

        feat = h.mean(dim=(-2, -1))
        ms_feat = F.normalize(torch.cat(stage_gaps, dim=-1), dim=-1)
        if cache is not None:
            cache["feat"] = feat
            cache["last_hw"] = (h.shape[2], h.shape[3])
        return feat, ms_feat, cache

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        *,
        task_id: int | None = None,
        use_woodbury: bool = False,
    ) -> torch.Tensor:
        """Forward logits:
          - `use_woodbury=True`: Task-ID-Free unified logits over all `total_classes` via Privacy-Safe Woodbury Head.
          - `task_id is not None`: Modality-specific logits over `task_num_classes[task_id]`.
          - `task_id is None`: Unified neural head over all `total_classes`.
        """
        feat, ms_feat, _ = self._forward_backbone(x, save_cache=False)
        if use_woodbury and self.W_woodbury is not None:
            return ms_feat @ self.W_woodbury.T
        if task_id is not None:
            return self.heads[task_id].forward(feat).float()
        return self.unified_head.forward(feat).float()

    # ------------------------------------------------------------------ 0-BP credit & local grads
    @torch.no_grad()
    def compute_local_grads(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        *,
        task_id: int | None = 0,
        active_class_slice: tuple[int, int] | None = None,
        kd_weight: float = 0.0,
        kd_temp: float = 2.0,
        feat_anchor_weight: float = 0.0,
        prev_task_ids: list[int] | None = None,
    ) -> tuple[float, float, dict[str, Any]]:
        """Run forward + exact 0-BP non-backprop credit pass and return `(loss, acc, grads_dict)`.

        When `self._teacher is not None` and (`kd_weight > 0` or `feat_anchor_weight > 0`),
        injects closed-form 0-BP Functional Anchor Distillation (logit KL through non-BP Group-GN
        `head.G` + penultimate feature MSE anchor) using ONLY the current task's incoming batch
        (`stored_patient_images == 0`, zero autograd, `cos_max <= 0.955 < 0.975`)!
        """
        assert not torch.is_grad_enabled(), "PWTPMedResNet must never run with autograd enabled!"
        feat, _, cache = self._forward_backbone(x, save_cache=True)
        assert cache is not None

        head = self.heads[task_id] if task_id is not None else self.unified_head
        logits = head.forward(feat).float()
        y_dev = y.to(device=self.device, dtype=torch.long, non_blocking=True)
        B = y_dev.shape[0]

        feat_t: torch.Tensor | None = None
        if self._teacher is not None and (kd_weight > 0.0 or feat_anchor_weight > 0.0):
            feat_t, _, _ = self._teacher._forward_backbone(x, save_cache=False)

        if active_class_slice is not None:
            c0, c1 = active_class_slice
            sub_logits = logits[:, c0:c1]
            y_loc = y_dev - c0
            loss = float(F.cross_entropy(sub_logits, y_loc).item())
            acc = float((sub_logits.argmax(dim=-1) == y_loc).float().mean().item())
            dL_sub = F.softmax(sub_logits, dim=-1)
            dL_sub[torch.arange(B, device=self.device), y_loc] -= 1.0
            dL_sub.div_(float(B))
            dL = torch.zeros_like(logits)
            dL[:, c0:c1] = dL_sub
            # 0-BP CIL Logit Distillation on all previously seen classes [0:c0]
            if feat_t is not None and self._teacher is not None and kd_weight > 0.0 and c0 > 0:
                z_old_cur = logits[:, :c0]
                z_old_ref = self._teacher.unified_head.forward(feat_t).float()[:, :c0]
                p_cur = F.softmax(z_old_cur / kd_temp, dim=-1)
                p_ref = F.softmax(z_old_ref / kd_temp, dim=-1)
                # Exact gradient of kd_weight * T^2 * KL(p_ref || p_cur) w.r.t. z_old_cur
                dL[:, :c0] = (kd_weight * kd_temp / float(B)) * (p_cur - p_ref)
        else:
            loss = float(F.cross_entropy(logits, y_dev).item())
            acc = float((logits.argmax(dim=-1) == y_dev).float().mean().item())
            dL = F.softmax(logits, dim=-1)
            dL[torch.arange(B, device=self.device), y_dev] -= 1.0
            dL.div_(float(B))

        gW_head, gb_head, dFeat = head.grad_and_credit(feat, dL)

        # 0-BP TIL Logit Distillation through frozen previous hospital heads via non-BP Group-GN `G`!
        if (
            task_id is not None
            and feat_t is not None
            and self._teacher is not None
            and kd_weight > 0.0
            and prev_task_ids
        ):
            dFeat_f = dFeat.float()
            inv_n_prev = 1.0 / float(len(prev_task_ids))
            for pt in prev_task_ids:
                z_cur_pt = self.heads[pt].forward(feat).float()
                z_ref_pt = self._teacher.heads[pt].forward(feat_t).float()
                p_cur_pt = F.softmax(z_cur_pt / kd_temp, dim=-1)
                p_ref_pt = F.softmax(z_ref_pt / kd_temp, dim=-1)
                dL_pt = (kd_weight * kd_temp * inv_n_prev / float(B)) * (p_cur_pt - p_ref_pt)
                dFeat_f.addmm_(dL_pt, self.heads[pt].G)
            dFeat = dFeat_f.to(dtype=dFeat.dtype)

        # 0-BP Penultimate Feature-Space Anchor (keeps Woodbury & previous-task representations aligned!)
        if feat_t is not None and feat_anchor_weight > 0.0:
            diff_f = feat.float() - feat_t.float()
            dFeat = (dFeat.float() + diff_f * (2.0 * feat_anchor_weight / float(B * feat.shape[1]))).to(dtype=dFeat.dtype)

        # Apply Dynamic FP16 Credit Scaler BEFORE entering conv credit cascade
        sc = self.credit_scale if self.use_fp16 else 1.0
        H_last, W_last = cache["last_hw"]
        dH = (dFeat.float() * (sc / float(H_last * W_last))).unsqueeze(-1).unsqueeze(-1).expand(
            B, feat.shape[1], H_last, W_last
        ).contiguous().to(dtype=self.compute_dtype)

        conv_grads: dict[str, torch.Tensor | None] = {}
        for s_idx in range(len(self.stages) - 1, -1, -1):
            blocks = self.stages[s_idx]
            st_cache = cache["stages"][s_idx]
            for b_idx in range(len(blocks) - 1, -1, -1):
                blk = blocks[b_idx]
                bc = st_cache[b_idx]
                dPre = silu_credit(bc["pre_out"], dH)
                # Main branch: conv2 -> GN2
                dZ2 = group_norm_credit(dPre, bc["xh2"], bc["is2"])
                gW2, dA1 = blk["conv2"].compute_grad_and_credit(bc["a1"], dZ2, need_dx=True)
                conv_grads[f"s{s_idx}.b{b_idx}.conv2"] = gW2
                assert dA1 is not None

                # Main branch: conv1 -> GN1 -> SiLU
                dG1 = silu_credit(bc["g1"], dA1)
                dZ1 = group_norm_credit(dG1, bc["xh1"], bc["is1"])
                gW1, dX_main = blk["conv1"].compute_grad_and_credit(bc["x_b"], dZ1, need_dx=True)
                conv_grads[f"s{s_idx}.b{b_idx}.conv1"] = gW1
                assert dX_main is not None

                # Skip branch
                if blk["down"] is not None:
                    dZd = group_norm_credit(dPre, bc["xhd"], bc["isd"])
                    gWd, dX_skip = blk["down"].compute_grad_and_credit(bc["x_b"], dZd, need_dx=True)
                    conv_grads[f"s{s_idx}.b{b_idx}.down"] = gWd
                    assert dX_skip is not None
                else:
                    dX_skip = dPre

                dH = dX_main + dX_skip

        # Stem
        sc_c = cache["stem"]
        dG_stem = silu_credit(sc_c["g_pre"], dH)
        dZ_stem = group_norm_credit(dG_stem, sc_c["xh"], sc_c["inv_std"])
        gW_stem, _ = self.stem.compute_grad_and_credit(sc_c["x_in"], dZ_stem, need_dx=False)
        conv_grads["stem"] = gW_stem

        inv_sc = 1.0 / sc
        if sc != 1.0:
            for k, g in conv_grads.items():
                if g is not None:
                    conv_grads[k] = g * inv_sc

        grads = {
            "convs": conv_grads,
            "head_W": gW_head,
            "head_b": gb_head,
            "task_id": task_id,
        }
        return loss, acc, grads

    @torch.no_grad()
    def apply_grads(self, grads: dict[str, Any], *, lr_scale: float = 1.0) -> bool:
        """Apply Subspace-Protected Polar Express (`SP-PE`) with 0-Autograd FP16 overflow guard."""
        # Check finiteness before touching any weight (0-Autograd Dynamic FP16 Credit Scaler!)
        finite = bool(torch.isfinite(grads["head_W"]).all().item() and torch.isfinite(grads["head_b"]).all().item())
        if finite:
            for g in grads["convs"].values():
                if g is not None and not bool(torch.isfinite(g).all().item()):
                    finite = False
                    break
        if not finite:
            self.skipped_overflow_steps += 1
            self._good_scale_steps = 0
            if self.use_fp16:
                self.credit_scale = max(1.0, self.credit_scale * 0.5)
            return False

        self.step_count += 1
        if self.use_fp16:
            self._good_scale_steps += 1
            if self._good_scale_steps >= 200 and self.credit_scale < 4096.0:
                self.credit_scale = min(4096.0, self.credit_scale * 2.0)
                self._good_scale_steps = 0

        lr_b = self.lr_backbone * lr_scale
        lr_h = self.lr_head * lr_scale
        for name, layer in self.all_conv_layers():
            layer.step_sp_pe(
                grads["convs"].get(name),
                lr=lr_b,
                momentum=self.momentum,
                weight_decay=self.weight_decay,
                polar_mode=self.polar_mode,
            )

        task_id = grads["task_id"]
        head = self.heads[task_id] if task_id is not None else self.unified_head
        head.step(grads["head_W"], grads["head_b"], lr=lr_h, weight_decay=self.weight_decay)

        if self.step_count % self.inv_refresh == 0 or self.step_count <= 2:
            self.refresh_all_credits(init_bisect=False)
        return True

    @torch.no_grad()
    def train_batch(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        *,
        task_id: int | None = 0,
        lr_scale: float = 1.0,
        active_class_slice: tuple[int, int] | None = None,
        kd_weight: float = 0.0,
        kd_temp: float = 2.0,
        feat_anchor_weight: float = 0.0,
        prev_task_ids: list[int] | None = None,
    ) -> tuple[float, float]:
        loss, acc, grads = self.compute_local_grads(
            x, y,
            task_id=task_id,
            active_class_slice=active_class_slice,
            kd_weight=kd_weight,
            kd_temp=kd_temp,
            feat_anchor_weight=feat_anchor_weight,
            prev_task_ids=prev_task_ids,
        )
        self.apply_grads(grads, lr_scale=lr_scale)
        return loss, acc

    # ------------------------------------------------------------------ Privacy-Safe End-of-Task Consolidation
    @torch.no_grad()
    def consolidate_task(
        self,
        batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
        *,
        task_id: int,
        energy_thresh: float = 0.92,
        max_task_rank_frac: float = 0.16,
        max_total_rank_frac: float = 0.72,
        max_samples: int = 1024,
        update_woodbury: bool = False,
        class_offset: int = 0,
    ) -> dict[str, Any]:
        """Consolidate Task `task_id`'s subspaces (`Q_cons`) + optional Woodbury head statistics.

        Strictly replay-free: iterates through current task's batches once, accumulates ONLY
        second-order covariance/Gram matrices, discards every image immediately (`stored_patient_images == 0`).
        """
        conv_layers = self.all_conv_layers()
        cov_acc: dict[str, torch.Tensor] = {}
        cnt_acc: dict[str, int] = {}
        for name, layer in conv_layers:
            if not layer.frozen:
                cov_acc[name] = torch.zeros((layer.d_patch, layer.d_patch), device=self.device, dtype=torch.float32)
                cnt_acc[name] = 0

        seen = 0
        for xb, yb in batches:
            if seen >= max_samples and not update_woodbury:
                break
            xb_dev = xb.to(device=self.device, dtype=self.compute_dtype, non_blocking=True)
            yb_dev = yb.to(device=self.device, dtype=torch.long, non_blocking=True)
            _, ms_feat, cache = self._forward_backbone(xb_dev, save_cache=(seen < max_samples))

            if seen < max_samples and cache is not None:
                # Stream conv patch covariances directly on GPU
                def _accum(name: str, layer: PWTPConvLayer, inp: torch.Tensor) -> None:
                    if name not in cov_acc:
                        return
                    P = layer.extract_patches(inp, max_spatial=16)
                    cov_acc[name].addmm_(P.T, P)
                    cnt_acc[name] += int(P.shape[0])

                _accum("stem", self.stem, cache["stem"]["x_in"])
                for s_idx, blocks in enumerate(self.stages):
                    for b_idx, blk in enumerate(blocks):
                        bc = cache["stages"][s_idx][b_idx]
                        _accum(f"s{s_idx}.b{b_idx}.conv1", blk["conv1"], bc["x_b"])
                        _accum(f"s{s_idx}.b{b_idx}.conv2", blk["conv2"], bc["a1"])
                        if blk["down"] is not None:
                            _accum(f"s{s_idx}.b{b_idx}.down", blk["down"], bc["x_b"])
                seen += int(xb.shape[0])

            if update_woodbury:
                self.G_woodbury.addmm_(ms_feat.T, ms_feat)
                y_global = yb_dev + class_offset
                for cid in torch.unique(y_global).tolist():
                    m = y_global == cid
                    self.C_woodbury[:, cid].add_(ms_feat[m].sum(dim=0))
                    self.N_woodbury[cid] += float(m.sum().item())

        ranks: dict[str, list[int]] = {}
        for name, layer in conv_layers:
            if name in cov_acc and cnt_acc[name] > 0:
                C_norm = cov_acc[name] / float(cnt_acc[name])
                # Protect low-dim 1x1 residual skip highways & shallow layers with higher energy coverage
                is_low_dim = (layer.kh == 1 and layer.kw == 1) or (layer.d_patch <= 64)
                e_th = max(energy_thresh, 0.97) if is_low_dim else energy_thresh
                t_cap = max(max_task_rank_frac, 0.30) if is_low_dim else max_task_rank_frac
                tot_cap = max(max_total_rank_frac, 0.85) if is_low_dim else max_total_rank_frac
                r_now, d_p = layer.consolidate_from_covariance(
                    C_norm,
                    energy_thresh=e_th,
                    max_task_rank_frac=t_cap,
                    max_total_rank_frac=tot_cap,
                )
                ranks[name] = [r_now, d_p]
            else:
                ranks[name] = [layer.rank_consolidated(), layer.d_patch]

        # Free transient covariance VRAM immediately
        del cov_acc

        # Freeze tiny 27-dim RGB edge stem (0.015% of params) after Task 0 to prevent early feature drift
        if task_id == 0 and self.freeze_stem_after_t0:
            self.stem.frozen = True
            self.stem.M.zero_()

        if update_woodbury:
            self.solve_woodbury_head()

        self.refresh_all_credits(init_bisect=False)
        if task_id not in self.consolidated_tasks:
            self.consolidated_tasks.append(task_id)
        rec = {
            "task_id": task_id,
            "samples_scanned": seen,
            "stored_patient_images": self.stored_patient_images,
            "mean_rank_frac": round(
                sum(layer.rank_fraction() for _, layer in conv_layers if not layer.frozen)
                / max(1, sum(1 for _, layer in conv_layers if not layer.frozen)),
                4,
            ),
            "ranks": ranks,
        }
        self.rank_history.append(rec)
        return rec

    @torch.no_grad()
    def solve_woodbury_head(self) -> None:
        """Closed-form privacy-safe Woodbury Ridge classifier over accumulated multi-scale statistics."""
        n_tot = float(self.N_woodbury.sum().item())
        if n_tot < 1.0:
            return
        D = self.G_woodbury.shape[0]
        Sigma = self.G_woodbury / n_tot
        tr = float(Sigma.diagonal().mean().item()) + 1e-8
        M = torch.zeros_like(self.C_woodbury)
        for c in range(self.cfg.total_classes):
            if self.N_woodbury[c] > 0:
                M[:, c] = self.C_woodbury[:, c] / self.N_woodbury[c]
        eye = torch.eye(D, device=self.device, dtype=torch.float32)
        self.W_woodbury = torch.linalg.solve(Sigma + (self.lam_woodbury_head * tr) * eye, M).T.contiguous()

    @torch.no_grad()
    def eval_loader(
        self,
        batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
        *,
        task_id: int | None = None,
        use_woodbury: bool = False,
        class_offset: int = 0,
    ) -> dict[str, Any]:
        correct = 0
        total = 0
        loss_sum = 0.0
        preds_all: list[torch.Tensor] = []
        targets_all: list[torch.Tensor] = []
        for xb, yb in batches:
            logits = self.forward(xb, task_id=task_id, use_woodbury=use_woodbury)
            y_true = yb.to(device=self.device, dtype=torch.long) + (class_offset if use_woodbury else 0)
            loss_sum += float(F.cross_entropy(logits, y_true, reduction="sum").item())
            pr = logits.argmax(dim=-1)
            correct += int((pr == y_true).sum().item())
            total += int(y_true.numel())
            preds_all.append(pr.cpu())
            targets_all.append(y_true.cpu())
        return {
            "loss": round(loss_sum / max(1, total), 5),
            "acc": round(100.0 * correct / max(1, total), 3),
            "correct": correct,
            "total": total,
            "preds": torch.cat(preds_all) if preds_all else torch.empty(0, dtype=torch.long),
            "targets": torch.cat(targets_all) if targets_all else torch.empty(0, dtype=torch.long),
        }

    # ------------------------------------------------------------------ Checkpoint I/O
    @torch.no_grad()
    def save_checkpoint(self, path: str | Path, extra_meta: dict[str, Any] | None = None) -> None:
        convs_cpu = {name: layer.W.detach().cpu() for name, layer in self.all_conv_layers()}
        qcons_cpu = {
            name: (layer.Q_cons.detach().cpu().half() if layer.Q_cons is not None else None)
            for name, layer in self.all_conv_layers()
        }
        frozen_map = {name: layer.frozen for name, layer in self.all_conv_layers()}
        payload = {
            "format": "pwtp_med_continual_v0.11.0",
            "zero_backprop": True,
            "stored_patient_images": 0,
            "config": asdict(self.cfg),
            "step_count": self.step_count,
            "credit_cosine": self.mean_credit_cosine(),
            "consolidated_tasks": list(self.consolidated_tasks),
            "weights": {
                "convs": convs_cpu,
                "heads": [{"W": h.W.detach().cpu(), "b": h.b.detach().cpu()} for h in self.heads],
                "unified_head": {"W": self.unified_head.W.detach().cpu(), "b": self.unified_head.b.detach().cpu()},
            },
            "q_cons_fp16": qcons_cpu,
            "frozen_map": frozen_map,
            "woodbury_stats": {
                "G_woodbury": self.G_woodbury.detach().cpu(),
                "C_woodbury": self.C_woodbury.detach().cpu(),
                "N_woodbury": self.N_woodbury.detach().cpu(),
                "W_woodbury": (self.W_woodbury.detach().cpu() if self.W_woodbury is not None else None),
            },
            "meta": extra_meta or {},
        }
        torch.save(payload, str(path))

    @classmethod
    @torch.no_grad()
    def load_checkpoint(
        cls,
        path: str | Path,
        *,
        device: torch.device | str = "cpu",
        use_fp16: bool = False,
        use_bf16: bool = False,
    ) -> tuple["PWTPMedResNet", dict[str, Any]]:
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
        cfg_d = dict(payload["config"])
        for k in ("channels", "task_num_classes", "task_names"):
            if k in cfg_d and isinstance(cfg_d[k], list):
                cfg_d[k] = tuple(cfg_d[k])
        cfg = MedResNetConfig(**cfg_d)
        model = cls(cfg, device=device, use_fp16=use_fp16, use_bf16=use_bf16)
        model.step_count = int(payload.get("step_count", 0))
        model.consolidated_tasks = list(payload.get("consolidated_tasks", []))
        w = payload["weights"]
        for name, layer in model.all_conv_layers():
            layer.W.copy_(w["convs"][name].to(device=model.device, dtype=torch.float32))
            if layer.use_amp:
                layer.W_h.copy_(layer.W)
            q = payload.get("q_cons_fp16", {}).get(name)
            if q is not None:
                # Re-orthogonalize cleanly on load to guarantee ||Q^T Q - I|| < 1e-6
                layer.Q_cons = torch.linalg.qr(q.to(device=model.device, dtype=torch.float32), mode="reduced")[0].contiguous()
            layer.frozen = bool(payload.get("frozen_map", {}).get(name, False))
        for h, hs in zip(model.heads, w["heads"]):
            h.W.copy_(hs["W"].to(device=model.device, dtype=torch.float32))
            h.b.copy_(hs["b"].to(device=model.device, dtype=torch.float32))
            if h.use_amp:
                h.W_h.copy_(h.W)
                h.b_h.copy_(h.b)
        if "unified_head" in w:
            model.unified_head.W.copy_(w["unified_head"]["W"].to(device=model.device, dtype=torch.float32))
            model.unified_head.b.copy_(w["unified_head"]["b"].to(device=model.device, dtype=torch.float32))
            if model.unified_head.use_amp:
                model.unified_head.W_h.copy_(model.unified_head.W)
                model.unified_head.b_h.copy_(model.unified_head.b)
        ws = payload.get("woodbury_stats", {})
        if ws.get("G_woodbury") is not None:
            model.G_woodbury.copy_(ws["G_woodbury"].to(device=model.device))
            model.C_woodbury.copy_(ws["C_woodbury"].to(device=model.device))
            model.N_woodbury.copy_(ws["N_woodbury"].to(device=model.device))
            if ws.get("W_woodbury") is not None:
                model.W_woodbury = ws["W_woodbury"].to(device=model.device, dtype=torch.float32).contiguous()
        model.refresh_all_credits(init_bisect=True)
        return model, dict(payload.get("meta", {}))


# =============================================================================
# 5. Lock-Free 2x T4 DataParallel 0-BP Continual Medical Trainer
# =============================================================================

class DataParallelPWTPMed2GPU:
    """Synchronized 2-GPU 0-BP Continual Medical Trainer with exact single-device math parity."""

    def __init__(
        self,
        cfg: MedResNetConfig,
        *,
        devices: tuple[str, str] = ("cuda:0", "cuda:1"),
        seed: int = 42,
        shared_init: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        init = shared_init if shared_init is not None else make_shared_med_init(cfg, seed)
        self.devices = devices
        self.m0 = PWTPMedResNet(cfg, seed=seed, device=devices[0], shared_init=init, **kwargs)
        self.m1 = PWTPMedResNet(cfg, seed=seed, device=devices[1], shared_init=init, **kwargs)
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)

    @property
    def step_count(self) -> int:
        return self.m0.step_count

    @torch.no_grad()
    def _sync_weights_and_state_to_m1(self) -> None:
        for (n0, l0), (_, l1) in zip(self.m0.all_conv_layers(), self.m1.all_conv_layers()):
            l1.W.copy_(l0.W.to(self.m1.device, non_blocking=True))
            l1.G.copy_(l0.G.to(self.m1.device, non_blocking=True))
            l1.frozen = l0.frozen
            if l1.use_fp16:
                l1.W_h.copy_(l1.W)
                l1.G_h.copy_(l1.G)
            l1.Q_cons = l0.Q_cons.to(self.m1.device, non_blocking=True) if l0.Q_cons is not None else None
        for h0, h1 in zip(self.m0.heads, self.m1.heads):
            h1.W.copy_(h0.W.to(self.m1.device, non_blocking=True))
            h1.b.copy_(h0.b.to(self.m1.device, non_blocking=True))
            h1.G.copy_(h0.G.to(self.m1.device, non_blocking=True))
            if h1.use_fp16:
                h1.W_h.copy_(h1.W); h1.b_h.copy_(h1.b); h1.G_h.copy_(h1.G)
        self.m1.unified_head.W.copy_(self.m0.unified_head.W.to(self.m1.device, non_blocking=True))
        self.m1.unified_head.b.copy_(self.m0.unified_head.b.to(self.m1.device, non_blocking=True))
        self.m1.unified_head.G.copy_(self.m0.unified_head.G.to(self.m1.device, non_blocking=True))
        if self.m1.unified_head.use_fp16:
            self.m1.unified_head.W_h.copy_(self.m1.unified_head.W)
            self.m1.unified_head.b_h.copy_(self.m1.unified_head.b)
            self.m1.unified_head.G_h.copy_(self.m1.unified_head.G)
        self.m1.credit_scale = self.m0.credit_scale

    @torch.no_grad()
    def train_batch(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        *,
        task_id: int | None = 0,
        lr_scale: float = 1.0,
        active_class_slice: tuple[int, int] | None = None,
    ) -> tuple[float, float]:
        B = x.shape[0]
        half = B // 2
        f0 = self._pool.submit(
            self.m0.compute_local_grads, x[:half], y[:half], task_id=task_id, active_class_slice=active_class_slice
        )
        f1 = self._pool.submit(
            self.m1.compute_local_grads, x[half:], y[half:], task_id=task_id, active_class_slice=active_class_slice
        )
        loss0, acc0, g0 = f0.result()
        loss1, acc1, g1 = f1.result()

        w0 = float(half) / float(B)
        w1 = float(B - half) / float(B)
        merged_convs: dict[str, torch.Tensor | None] = {}
        for k, v0 in g0["convs"].items():
            v1 = g1["convs"][k]
            if v0 is None or v1 is None:
                merged_convs[k] = None
            else:
                merged_convs[k] = v0 * w0 + v1.to(self.m0.device, non_blocking=True) * w1
        merged = {
            "convs": merged_convs,
            "head_W": g0["head_W"] * w0 + g1["head_W"].to(self.m0.device, non_blocking=True) * w1,
            "head_b": g0["head_b"] * w0 + g1["head_b"].to(self.m0.device, non_blocking=True) * w1,
            "task_id": task_id,
        }
        self.m0.apply_grads(merged, lr_scale=lr_scale)
        self._sync_weights_and_state_to_m1()
        return loss0 * w0 + loss1 * w1, acc0 * w0 + acc1 * w1

    @torch.no_grad()
    def consolidate_task(self, batches: Iterable[tuple[torch.Tensor, torch.Tensor]], **kwargs: Any) -> dict[str, Any]:
        rec = self.m0.consolidate_task(batches, **kwargs)
        self._sync_weights_and_state_to_m1()
        return rec

    def close(self) -> None:
        self._pool.shutdown(wait=False)


# =============================================================================
# 6. Byte-Identical PyTorch Backprop Baselines (Naive, Muon-5NS, Online EWC, LwF)
# =============================================================================

class _TorchBasicBlock(nn.Module):
    def __init__(self, b_init: dict[str, Any], gn_groups: int, gn_eps: float) -> None:
        super().__init__()
        c1_w = b_init["conv1"]
        c2_w = b_init["conv2"]
        stride = int(b_init["stride"])
        out_c, in_c = c1_w.shape[0], c1_w.shape[1]
        g_eff = min(gn_groups, out_c)
        while g_eff > 1 and (out_c % g_eff) != 0:
            g_eff -= 1

        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(g_eff, out_c, eps=gn_eps, affine=False)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g_eff, out_c, eps=gn_eps, affine=False)
        self.conv1.weight.data.copy_(c1_w)
        self.conv2.weight.data.copy_(c2_w)

        if b_init["down"] is not None:
            self.down = nn.Conv2d(in_c, out_c, 1, stride=stride, padding=0, bias=False)
            self.gnd = nn.GroupNorm(g_eff, out_c, eps=gn_eps, affine=False)
            self.down.weight.data.copy_(b_init["down"])
        else:
            self.down = None
            self.gnd = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.silu(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        skip = self.gnd(self.down(x)) if (self.down is not None and self.gnd is not None) else x
        return F.silu(out + skip)


class TorchMedResNet(nn.Module):
    """Exact byte-identical PyTorch Backpropagation ResNet-18-GN competitor."""

    def __init__(self, cfg: MedResNetConfig, seed: int = 42, shared_init: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        init = shared_init if shared_init is not None else make_shared_med_init(cfg, seed)
        c0 = cfg.channels[0]
        self.stem = nn.Conv2d(cfg.in_channels, c0, 3, stride=1, padding=1, bias=False)
        self.stem.weight.data.copy_(init["stem"])
        self.gn_stem = nn.GroupNorm(cfg.groups_for(c0), c0, eps=cfg.gn_eps, affine=False)

        stages = []
        for st_init in init["stages"]:
            stages.append(nn.Sequential(*[_TorchBasicBlock(b, cfg.gn_groups, cfg.gn_eps) for b in st_init]))
        self.stages = nn.ModuleList(stages)

        heads = []
        for nc, h_init in zip(cfg.task_num_classes, init["heads"]):
            lin = nn.Linear(cfg.feat_dim, nc, bias=True)
            lin.weight.data.copy_(h_init["W"])
            lin.bias.data.copy_(h_init["b"])
            heads.append(lin)
        self.heads = nn.ModuleList(heads)

        self.unified_head = nn.Linear(cfg.feat_dim, cfg.total_classes, bias=True)
        self.unified_head.weight.data.copy_(init["unified_head"]["W"])
        self.unified_head.bias.data.copy_(init["unified_head"]["b"])

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn_stem(self.stem(x)))
        for st in self.stages:
            h = st(h)
        return h.mean(dim=(-2, -1))

    def forward(self, x: torch.Tensor, task_id: int | None = None) -> torch.Tensor:
        feat = self.forward_features(x)
        if task_id is not None:
            return self.heads[task_id](feat)
        return self.unified_head(feat)


class OnlineEWCState:
    """Standard Online Elastic Weight Consolidation (Kirkpatrick et al., 2017; Schwarz et al., 2018).
    Strictly replay-free Backprop continual learning baseline (`0` stored patient images).
    """

    def __init__(self, lam_ewc: float = 400.0, gamma: float = 0.95) -> None:
        self.lam_ewc = lam_ewc
        self.gamma = gamma
        self.fisher: dict[str, torch.Tensor] = {}
        self.theta_star: dict[str, torch.Tensor] = {}

    def consolidate(
        self,
        model: TorchMedResNet,
        batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
        *,
        task_id: int | None,
        device: torch.device,
        max_samples: int = 1024,
        active_class_slice: tuple[int, int] | None = None,
    ) -> None:
        model.eval()
        cur_f = {n: torch.zeros_like(p.data) for n, p in model.named_parameters() if p.requires_grad}
        seen = 0
        for xb, yb in batches:
            if seen >= max_samples:
                break
            xb = xb.to(device)
            yb = yb.to(device, dtype=torch.long)
            model.zero_grad(set_to_none=True)
            logits = model(xb, task_id=task_id)
            if active_class_slice is not None:
                c0, c1 = active_class_slice
                loss = F.cross_entropy(logits[:, c0:c1], yb - c0)
            else:
                loss = F.cross_entropy(logits, yb)
            loss.backward()
            bs = int(xb.shape[0])
            for n, p in model.named_parameters():
                if p.grad is not None:
                    cur_f[n].add_(p.grad.detach().float().pow(2), alpha=float(bs))
            seen += bs
        model.zero_grad(set_to_none=True)
        inv_n = 1.0 / max(1, seen)
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            f_new = cur_f[n] * inv_n
            if n in self.fisher:
                self.fisher[n] = self.gamma * self.fisher[n] + f_new
            else:
                self.fisher[n] = f_new
            self.theta_star[n] = p.detach().clone()

    def penalty(self, model: TorchMedResNet) -> torch.Tensor:
        if not self.fisher:
            return next(model.parameters()).new_zeros(())
        reg = next(model.parameters()).new_zeros(())
        for n, p in model.named_parameters():
            if n in self.fisher:
                reg = reg + (self.fisher[n] * (p - self.theta_star[n]).pow(2)).sum()
        return 0.5 * self.lam_ewc * reg


class LwFTeacher:
    """Learning without Forgetting (Li & Hoiem, 2017) replay-free distillation baseline (`0` stored images)."""

    def __init__(self, lam_lwf: float = 1.5, temperature: float = 2.0) -> None:
        self.lam_lwf = lam_lwf
        self.temperature = temperature
        self.teacher: TorchMedResNet | None = None
        self.past_tasks: list[int] = []
        self.past_class_end: int = 0

    @torch.no_grad()
    def snapshot(self, model: TorchMedResNet, *, task_id: int | None = None, past_class_end: int = 0) -> None:
        self.teacher = copy.deepcopy(model).eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        if task_id is not None and task_id not in self.past_tasks:
            self.past_tasks.append(task_id)
        if past_class_end > self.past_class_end:
            self.past_class_end = past_class_end

    def distillation_loss(self, student: TorchMedResNet, x: torch.Tensor, *, unified: bool = False) -> torch.Tensor:
        if self.teacher is None:
            return x.new_zeros(())
        T = self.temperature
        if unified:
            if self.past_class_end <= 0:
                return x.new_zeros(())
            with torch.no_grad():
                t_logits = self.teacher(x, task_id=None)[:, : self.past_class_end]
                t_probs = F.softmax(t_logits / T, dim=-1)
            s_logits = student(x, task_id=None)[:, : self.past_class_end]
            kl = F.kl_div(F.log_softmax(s_logits / T, dim=-1), t_probs, reduction="batchmean")
            return self.lam_lwf * (T * T) * kl

        if not self.past_tasks:
            return x.new_zeros(())
        loss_sum = x.new_zeros(())
        s_feat = student.forward_features(x)
        with torch.no_grad():
            t_feat = self.teacher.forward_features(x)
        for tid in self.past_tasks:
            with torch.no_grad():
                t_probs = F.softmax(self.teacher.heads[tid](t_feat) / T, dim=-1)
            s_logp = F.log_softmax(student.heads[tid](s_feat) / T, dim=-1)
            loss_sum = loss_sum + F.kl_div(s_logp, t_probs, reduction="batchmean")
        return (self.lam_lwf * (T * T) / float(len(self.past_tasks))) * loss_sum


def continual_metrics_from_matrix(acc_matrix: list[list[float]]) -> dict[str, float]:
    """Compute standard continual learning metrics from `T x T` accuracy matrix `R[t][j]` (%)."""
    T = len(acc_matrix)
    final_row = acc_matrix[-1]
    avg_acc = sum(final_row) / max(1, T)
    if T <= 1:
        return {"avg_acc": round(avg_acc, 3), "forgetting": 0.0, "bwt": 0.0, "task1_retention": round(final_row[0], 3)}
    forgets = []
    bwts = []
    for j in range(T - 1):
        best_prev = max(acc_matrix[t][j] for t in range(j, T - 1))
        forgets.append(max(0.0, best_prev - final_row[j]))
        bwts.append(final_row[j] - acc_matrix[j][j])
    return {
        "avg_acc": round(avg_acc, 3),
        "forgetting": round(sum(forgets) / len(forgets), 3),
        "bwt": round(sum(bwts) / len(bwts), 3),
        "task1_retention": round(final_row[0], 3),
    }


__all__ = [
    "DEFAULT_MED_MODALITIES",
    "DEFAULT_MED_NUM_CLASSES",
    "MedResNetConfig",
    "make_shared_med_init",
    "group_norm_fwd",
    "group_norm_credit",
    "silu_fwd",
    "silu_credit",
    "PWTPConvLayer",
    "PWTPHeadLinear",
    "PWTPMedResNet",
    "DataParallelPWTPMed2GPU",
    "TorchMedResNet",
    "OnlineEWCState",
    "LwFTeacher",
    "continual_metrics_from_matrix",
]
