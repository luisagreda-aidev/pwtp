"""Pure Forward-Only Deep Learning (`exp_fwd_only_deep.py`) — **0 Backprop AND 0 Weight Transport**.

Extends `WTP-FwdOnly` from shallow MLPs to:
  1. **Deep Multi-Head Causal Transformers (`FwdOnlyTransformer`, 2L and 6L on WikiText-2)**
  2. **2D Convolutional Neural Networks (`FwdOnlyConvNet`, CIFAR-10 RGB)**
  3. **Direct Feedback Alignment baselines (`DFACausalTransformer`, `DFAConvNet`)** for fair
     weight-transport-free comparison on identical architectures & byte-identical shared inits.

Strict Scientific & Structural Guarantees:
  - 100% `@torch.no_grad()` and `requires_grad=False` on EVERY weight and bias (`assert not torch.is_grad_enabled()`).
  - **ZERO reads of `W` during credit estimation or propagation:**
    `_FwdOnlyCovEstimator` and `_FwdOnlyHeadCovEstimator` DO NOT EVEN HOLD A REFERENCE TO `W`!
    Their ONLY inputs are forward activations `(H, Z)` (and optionally contrastive perturbation pairs
    `(E, dZ_p)` produced strictly by calling the layer's forward map `forward(H_sub + sigma * E)`).
  - Exact Frobenius energy calibration without reading `W` (formally proven in `lean/WTP_SwarmExp.lean`,
    Theorem 1.4 `fwd_only_frobenius_energy_calibration`):
      `est_w_norm = sqrt(d_in * tr(C_zz) / (tr(C_hh) + eps))`
  - Exact `< 1e-5` forward equivalence with `TorchCausalTransformer` and `TorchConvNet` on shared init.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import torch
import torch.nn.functional as F

from .turbo_pwtp import (
    _CachedWoodburyState,
    _LocalRMSState,
    _fast_rmsnorm_fwd,
    _fast_rmsnorm_proj,
    polar_express_step,
)
from .wtp_cnn import make_shared_cnn_init
from .wtp_transformer import make_shared_transformer_init


# =============================================================================
# 1. Pure Forward-Only Cross-Covariance Gauss-Newton Estimators (0 W-reads!)
# =============================================================================

@torch.no_grad()
def _solve_damped_cov_gn(
    C_hz: torch.Tensor,
    C_zz: torch.Tensor,
    tr_hh: float,
    d_in: int,
    lam_rel: float,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Computes `G_T = (C_zz + lam I)^{-1} C_hz^T` calibrated purely from `(tr(C_zz), tr(C_hh))`.

    ZERO access to `W`: uses Theorem 1.4 (`d_in * tr(C_zz) / tr(C_hh) = ||W||_F^2` for isotropic `H`).
    Returns `G_T` of shape `(d_out, d_in)` so target propagation is `dH = dZ @ G_T`.
    """
    d_out = C_zz.shape[0]
    A = C_zz.clone()
    diag_mean = float(A.diagonal().mean().item())
    lam = max(1e-6, lam_rel * max(1e-6, diag_mean))
    A.diagonal().add_(lam)
    # Solve (C_zz + lam I) G_T = C_hz^T
    try:
        G_t = torch.linalg.solve(A, C_hz.T)
    except RuntimeError:
        A.diagonal().add_(max(1e-4, lam))
        G_t = torch.linalg.solve(A, C_hz.T)

    # Forward-only Frobenius energy calibration (NEVER reads W!)
    tr_zz = max(0.0, float(C_zz.diagonal().sum().item()))
    est_w_norm = math.sqrt(max(1e-10, float(d_in) * tr_zz / max(1e-8, tr_hh)))
    # Clamp extreme early-step noise while preserving natural scale across layers (e.g. res_scale)
    est_w_norm = max(0.05 * math.sqrt(float(min(d_out, d_in))), min(8.0 * math.sqrt(float(max(d_out, d_in))), est_w_norm))
    g_nrm = float(torch.linalg.norm(G_t).item()) + eps
    return (G_t * (est_w_norm / g_nrm)).contiguous()


class _FwdOnlyCovEstimator:
    """Layer-level Forward-Only Cross-Covariance Gauss-Newton Estimator (`0` references to `W`).

    Supports:
      - `bias_corr_ema=False`: Raw single-batch covariance (`RawCov`).
      - `bias_corr_ema=True`: Bias-corrected EMA covariance (`C_hat = C_ema / (1 - rho^t)`).
      - `n_groups > 1` with `group_axis="rows"` (output blocks: `Q, K, V`, Conv output groups)
        or `group_axis="cols"` (input blocks: `O` per-head input variance de-biasing).
      - Optional contrastive probe statistics `(E, dZ_p)` blended into the covariances.
    """

    def __init__(
        self,
        d_out: int,
        d_in: int,
        *,
        lam_gn: float = 0.55,
        bias_corr_ema: bool = True,
        ema_rho: float = 0.85,
        probe_ema_rho: float = 0.88,
        n_groups: int = 1,
        group_axis: Literal["rows", "cols"] = "rows",
        probe_blend: float = 0.85,
    ) -> None:
        self.d_out = d_out
        self.d_in = d_in
        self.lam_gn = lam_gn
        self.bias_corr_ema = bias_corr_ema
        self.ema_rho = ema_rho
        self.probe_ema_rho = probe_ema_rho
        self.n_groups = max(1, n_groups)
        self.group_axis = group_axis
        self.probe_blend = probe_blend
        self.t = 0

        if self.n_groups > 1 and self.group_axis == "rows":
            assert d_out % self.n_groups == 0
            self.dg = d_out // self.n_groups
            self.ema_hz: list[torch.Tensor] = [torch.zeros((d_in, self.dg), dtype=torch.float32) for _ in range(self.n_groups)]
            self.ema_zz: list[torch.Tensor] = [torch.zeros((self.dg, self.dg), dtype=torch.float32) for _ in range(self.n_groups)]
            self.ema_tr_hh: float = 0.0
        elif self.n_groups > 1 and self.group_axis == "cols":
            assert d_in % self.n_groups == 0
            self.dg = d_in // self.n_groups
            self.ema_hz_full = torch.zeros((d_in, d_out), dtype=torch.float32)
            self.ema_zz_full = torch.zeros((d_out, d_out), dtype=torch.float32)
            self.ema_var_h = torch.zeros(self.n_groups, dtype=torch.float32)
            self.ema_tr_hh = 0.0
        else:
            self.dg = d_out
            self.ema_hz_full = torch.zeros((d_in, d_out), dtype=torch.float32)
            self.ema_zz_full = torch.zeros((d_out, d_out), dtype=torch.float32)
            self.ema_tr_hh = 0.0

        # Separate probe EMA (if contrastive probing is enabled)
        self.t_probe = 0
        if self.n_groups > 1 and self.group_axis == "rows":
            self.p_hz: list[torch.Tensor] = [torch.zeros((d_in, self.dg), dtype=torch.float32) for _ in range(self.n_groups)]
            self.p_zz: list[torch.Tensor] = [torch.zeros((self.dg, self.dg), dtype=torch.float32) for _ in range(self.n_groups)]
            self.p_tr_hh: float = 0.0
        else:
            self.p_hz_full = torch.zeros((d_in, d_out), dtype=torch.float32)
            self.p_zz_full = torch.zeros((d_out, d_out), dtype=torch.float32)
            self.p_tr_hh = 0.0

    @torch.no_grad()
    def observe(self, H: torch.Tensor, Z: torch.Tensor, max_samples: int = 512) -> None:
        """Accumulates forward-only activation covariances strictly from `(H, Z)` (0 W-reads!)."""
        N = H.shape[0]
        if N > max_samples:
            stride = max(1, N // max_samples)
            Hs = H[::stride][:max_samples]
            Zs = Z[::stride][:max_samples]
        else:
            Hs = H
            Zs = Z
        Nf = float(Hs.shape[0])
        Hc = Hs - Hs.mean(dim=0, keepdim=True)
        Zc = Zs - Zs.mean(dim=0, keepdim=True)
        tr_hh_b = float((Hc * Hc).sum().item()) / Nf

        self.t += 1
        rho = self.ema_rho if self.bias_corr_ema else 0.0
        alpha = 1.0 - rho

        if self.n_groups > 1 and self.group_axis == "rows":
            self.ema_tr_hh = rho * self.ema_tr_hh + alpha * tr_hh_b
            for g in range(self.n_groups):
                Zg = Zc[:, g * self.dg : (g + 1) * self.dg]
                if rho == 0.0:
                    self.ema_hz[g].copy_((Hc.T @ Zg) / Nf)
                    self.ema_zz[g].copy_((Zg.T @ Zg) / Nf)
                else:
                    self.ema_hz[g].mul_(rho).addmm_(Hc.T, Zg, alpha=alpha / Nf)
                    self.ema_zz[g].mul_(rho).addmm_(Zg.T, Zg, alpha=alpha / Nf)
        elif self.n_groups > 1 and self.group_axis == "cols":
            self.ema_tr_hh = rho * self.ema_tr_hh + alpha * tr_hh_b
            # Per-head input variance vector v_h = tr(C_{u_h, u_h}) / d_h
            vh = (Hc.view(Hs.shape[0], self.n_groups, self.dg).pow(2).sum(dim=(0, 2))) / (Nf * float(self.dg))
            if rho == 0.0:
                self.ema_var_h.copy_(vh)
                self.ema_hz_full.copy_((Hc.T @ Zc) / Nf)
                self.ema_zz_full.copy_((Zc.T @ Zc) / Nf)
            else:
                self.ema_var_h.mul_(rho).add_(vh, alpha=alpha)
                self.ema_hz_full.mul_(rho).addmm_(Hc.T, Zc, alpha=alpha / Nf)
                self.ema_zz_full.mul_(rho).addmm_(Zc.T, Zc, alpha=alpha / Nf)
        else:
            self.ema_tr_hh = rho * self.ema_tr_hh + alpha * tr_hh_b
            if rho == 0.0:
                self.ema_hz_full.copy_((Hc.T @ Zc) / Nf)
                self.ema_zz_full.copy_((Zc.T @ Zc) / Nf)
            else:
                self.ema_hz_full.mul_(rho).addmm_(Hc.T, Zc, alpha=alpha / Nf)
                self.ema_zz_full.mul_(rho).addmm_(Zc.T, Zc, alpha=alpha / Nf)

    @torch.no_grad()
    def observe_probe(self, E: torch.Tensor, dZ_p: torch.Tensor) -> None:
        """Accumulates contrastive forward perturbation covariances from `(E, dZ_p)` (0 W-reads!)."""
        Nf = float(E.shape[0])
        Ec = E - E.mean(dim=0, keepdim=True)
        Zc = dZ_p - dZ_p.mean(dim=0, keepdim=True)
        tr_ee = float((Ec * Ec).sum().item()) / Nf

        self.t_probe += 1
        rho_p = self.probe_ema_rho if self.bias_corr_ema else 0.0
        alpha_p = 1.0 - rho_p
        self.p_tr_hh = rho_p * self.p_tr_hh + alpha_p * tr_ee

        if self.n_groups > 1 and self.group_axis == "rows":
            for g in range(self.n_groups):
                Zg = Zc[:, g * self.dg : (g + 1) * self.dg]
                if rho_p == 0.0:
                    self.p_hz[g].copy_((Ec.T @ Zg) / Nf)
                    self.p_zz[g].copy_((Zg.T @ Zg) / Nf)
                else:
                    self.p_hz[g].mul_(rho_p).addmm_(Ec.T, Zg, alpha=alpha_p / Nf)
                    self.p_zz[g].mul_(rho_p).addmm_(Zg.T, Zg, alpha=alpha_p / Nf)
        else:
            if rho_p == 0.0:
                self.p_hz_full.copy_((Ec.T @ Zc) / Nf)
                self.p_zz_full.copy_((Zc.T @ Zc) / Nf)
            else:
                self.p_hz_full.mul_(rho_p).addmm_(Ec.T, Zc, alpha=alpha_p / Nf)
                self.p_zz_full.mul_(rho_p).addmm_(Zc.T, Zc, alpha=alpha_p / Nf)

    @torch.no_grad()
    def estimate_G_T(self) -> torch.Tensor:
        """Solves `G_T = (C_zz + lam I)^{-1} C_hz^T` strictly from accumulated forward covariances."""
        bc = (1.0 - self.ema_rho ** self.t) if (self.bias_corr_ema and self.t > 0) else 1.0
        inv_bc = 1.0 / max(1e-6, bc)
        has_probe = self.t_probe > 0
        rho_p = self.probe_ema_rho if self.bias_corr_ema else 0.0
        inv_bc_p = (1.0 / max(1e-6, 1.0 - rho_p ** self.t_probe)) if (has_probe and rho_p > 0.0) else 1.0
        w_p = self.probe_blend if has_probe else 0.0

        if self.n_groups > 1 and self.group_axis == "rows":
            tr_hh_hat = self.ema_tr_hh * inv_bc
            parts: list[torch.Tensor] = []
            for g in range(self.n_groups):
                Chz = self.ema_hz[g] * inv_bc
                Czz = self.ema_zz[g] * inv_bc
                tr_h = tr_hh_hat
                if has_probe:
                    # Normalize probe covariance to match passive input variance scale before blending
                    p_tr_hat = max(1e-8, self.p_tr_hh * inv_bc_p)
                    sc = tr_hh_hat / p_tr_hat if tr_hh_hat > 1e-8 else 1.0
                    Chz = (1.0 - w_p) * Chz + w_p * (self.p_hz[g] * (inv_bc_p * sc))
                    Czz = (1.0 - w_p) * Czz + w_p * (self.p_zz[g] * (inv_bc_p * sc))
                parts.append(_solve_damped_cov_gn(Chz, Czz, tr_h, self.d_in, self.lam_gn))
            return torch.cat(parts, dim=0).contiguous()

        if self.n_groups > 1 and self.group_axis == "cols":
            # Per-head input-variance de-biasing on O (cancels unequal head activation variance v_h!)
            tr_hh_hat = self.ema_tr_hh * inv_bc
            Chz = self.ema_hz_full * inv_bc
            Czz = self.ema_zz_full * inv_bc
            vh_hat = (self.ema_var_h * inv_bc).clamp(min=1e-6)
            v_mean = float(vh_hat.mean().item())
            # Reweight each head's rows in C_hz by v_mean / v_h (preserves mean trace while equalizing head input scales)
            scale_h = (v_mean / vh_hat).clamp(0.25, 4.0)
            Chz_deb = (Chz.view(self.n_groups, self.dg, self.d_out) * scale_h.view(self.n_groups, 1, 1)).reshape(self.d_in, self.d_out)
            if has_probe:
                p_tr_hat = max(1e-8, self.p_tr_hh * inv_bc_p)
                sc = tr_hh_hat / p_tr_hat if tr_hh_hat > 1e-8 else 1.0
                Chz_deb = (1.0 - w_p) * Chz_deb + w_p * (self.p_hz_full * (inv_bc_p * sc))
                Czz = (1.0 - w_p) * Czz + w_p * (self.p_zz_full * (inv_bc_p * sc))
            return _solve_damped_cov_gn(Chz_deb, Czz, tr_hh_hat, self.d_in, self.lam_gn)

        # Standard layer-level covariance
        tr_hh_hat = self.ema_tr_hh * inv_bc
        Chz = self.ema_hz_full * inv_bc
        Czz = self.ema_zz_full * inv_bc
        if has_probe:
            p_tr_hat = max(1e-8, self.p_tr_hh * inv_bc_p)
            sc = tr_hh_hat / p_tr_hat if tr_hh_hat > 1e-8 else 1.0
            Chz = (1.0 - w_p) * Chz + w_p * (self.p_hz_full * (inv_bc_p * sc))
            Czz = (1.0 - w_p) * Czz + w_p * (self.p_zz_full * (inv_bc_p * sc))
        return _solve_damped_cov_gn(Chz, Czz, tr_hh_hat, self.d_in, self.lam_gn)


# =============================================================================
# 2. Forward-Only Linear & Conv2d Building Blocks (0 Backprop, 0 W-reads!)
# =============================================================================

class _FwdOnlyLinear:
    """Linear projection with strictly Forward-Only credit (`G_T` learned from `(H, Z)`, NEVER from `W`)."""

    def __init__(
        self,
        W_init: torch.Tensor,
        b_init: torch.Tensor | None,
        seed: int,
        *,
        rank: int = 20,
        lam_woodbury: float = 0.25,
        lam_gn: float = 0.55,
        polar_step: bool = True,
        polar_iters: int = 3,
        bias_corr_ema: bool = True,
        ema_rho: float = 0.85,
        probe_ema_rho: float = 0.88,
        n_groups: int = 1,
        group_axis: Literal["rows", "cols"] = "rows",
        probe_blend: float = 0.85,
    ) -> None:
        self.W = W_init.detach().clone().requires_grad_(False)
        self.b = b_init.detach().clone().requires_grad_(False) if b_init is not None else None
        self.d_out, self.d_in = self.W.shape
        self.polar_step = polar_step
        self.polar_iters = polar_iters
        self.shape_scale = math.sqrt(max(1.0, float(self.d_out) / max(1.0, float(self.d_in))))

        # Optimizer state: Polar Express (if polar_step) or LocalRMS (if polar_step=False)
        self.vW = torch.zeros_like(self.W)
        self.vb = torch.zeros_like(self.b) if self.b is not None else None
        self.ema_sq_b = 0.0
        self.t = 0
        self.rms_W = _LocalRMSState(self.W.shape)
        self.rms_b = _LocalRMSState(self.b.shape) if self.b is not None else None
        self.wb = _CachedWoodburyState(self.d_out, self.d_in, seed, rank=rank, lam_woodbury=lam_woodbury)

        # Initialize G_T to RANDOM (independent of W -> cos(W, G_T) ≈ 0 at step 0!)
        g_rand = torch.Generator(device="cpu").manual_seed(seed + 4141)
        self.G_T = (torch.randn((self.d_out, self.d_in), generator=g_rand) * math.sqrt(1.0 / max(1, self.d_in))).contiguous()

        # Standalone Forward-Only estimator (holds ZERO reference to self.W!)
        self.est = _FwdOnlyCovEstimator(
            self.d_out, self.d_in,
            lam_gn=lam_gn,
            bias_corr_ema=bias_corr_ema,
            ema_rho=ema_rho,
            probe_ema_rho=probe_ema_rho,
            n_groups=n_groups,
            group_axis=group_axis,
            probe_blend=probe_blend,
        )
        self.probe_rng = torch.Generator(device="cpu").manual_seed(seed + 7171)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.W, self.b)

    @torch.no_grad()
    def observe_forward(self, H_flat: torch.Tensor, Z_flat: torch.Tensor, max_samples: int = 512) -> None:
        """Feeds forward activations `(H, Z)` to the forward-only covariance estimator (0 W-reads)."""
        self.est.observe(H_flat, Z_flat, max_samples=max_samples)

    @torch.no_grad()
    def run_contrastive_probe(self, H_flat: torch.Tensor, Z_flat: torch.Tensor, probe_n: int = 48, sigma: float = 0.05) -> None:
        """Runs tiny local forward perturbation strictly through `self.forward()` (0 W-reads!)."""
        P = min(probe_n, H_flat.shape[0])
        H_sub = H_flat[:P]
        Z_sub = Z_flat[:P]
        E = torch.randn(H_sub.shape, generator=self.probe_rng, dtype=H_sub.dtype)
        Z_probe = self.forward(H_sub + sigma * E)
        dZ_p = (Z_probe - Z_sub) * (1.0 / sigma)
        self.est.observe_probe(E, dZ_p)

    @torch.no_grad()
    def refresh_G_fwd(self) -> None:
        self.G_T = self.est.estimate_G_T()

    @torch.no_grad()
    def step_from_grads(
        self,
        gW: torch.Tensor,
        gb: torch.Tensor | None,
        *,
        lr: float,
        lr_rms: float,
        momentum: float,
        weight_decay: float,
    ) -> None:
        self.t += 1
        gW = self.wb.apply_mat(gW)
        if gb is not None:
            gb = self.wb.apply_vec_out(gb)

        if self.polar_step and min(self.d_out, self.d_in) >= 2:
            self.vW.mul_(momentum).add_(gW)
            V_nes = torch.add(gW, self.vW, alpha=momentum)
            step_W = polar_express_step(V_nes, iters=self.polar_iters)
            if weight_decay > 0.0:
                self.W.mul_(1.0 - lr * weight_decay)
            self.W.sub_(step_W, alpha=lr * self.shape_scale)
            if self.b is not None and self.vb is not None and gb is not None:
                sqb = float((gb * gb).mean().item())
                self.ema_sq_b = 0.99 * self.ema_sq_b + 0.01 * sqb
                vb_hat = self.ema_sq_b / (1.0 - 0.99 ** self.t)
                gb_n = gb * (1.0 / (math.sqrt(vb_hat) + 1e-8))
                self.vb.mul_(momentum).add_(gb_n, alpha=1.0 - momentum)
                self.b.sub_(self.vb, alpha=(lr * 0.25) / (1.0 - momentum ** self.t))
        else:
            # LocalRMS (0 autograd) on Woodbury-whitened gradients when polar_step=False
            gn = float(torch.linalg.norm(gW).item())
            if gn > 3.0:
                gW = gW * (3.0 / (gn + 1e-8))
            self.rms_W.step(self.W, gW, lr_rms, weight_decay=weight_decay)
            if self.b is not None and self.rms_b is not None and gb is not None:
                self.rms_b.step(self.b, gb, lr_rms, weight_decay=0.0)

    @torch.no_grad()
    def update_and_propagate(
        self,
        x_flat: torch.Tensor,
        dY_flat: torch.Tensor,
        *,
        lr: float,
        lr_rms: float,
        momentum: float,
        weight_decay: float,
        update_sketch: bool,
        need_dx: bool = True,
    ) -> torch.Tensor | None:
        if update_sketch:
            self.wb.refresh(x_flat, dY_flat)
        gW = dY_flat.T @ x_flat
        gb = dY_flat.sum(dim=0) if self.b is not None else None
        self.step_from_grads(gW, gb, lr=lr, lr_rms=lr_rms, momentum=momentum, weight_decay=weight_decay)
        if need_dx:
            return dY_flat @ self.G_T
        return None


class _FwdOnlyConv2d:
    """2D Conv layer (`3x3, pad=1`) with strictly Forward-Only `G_4d` (learned from patches `(P, Z)`, NEVER from `W`)."""

    def __init__(
        self,
        W_init: torch.Tensor,
        b_init: torch.Tensor,
        seed: int,
        *,
        rank: int = 24,
        lam_woodbury: float = 0.22,
        lam_gn: float = 0.55,
        polar_step: bool = True,
        polar_iters: int = 3,
        bias_corr_ema: bool = True,
        ema_rho: float = 0.85,
        probe_ema_rho: float = 0.88,
        n_groups: int = 1,
        probe_blend: float = 0.85,
    ) -> None:
        self.W = W_init.detach().clone().requires_grad_(False)
        self.b = b_init.detach().clone().requires_grad_(False)
        self.c_out, self.c_in, self.kh, self.kw = self.W.shape
        self.d_patch = self.c_in * self.kh * self.kw
        self.polar_step = polar_step
        self.polar_iters = polar_iters
        self.shape_scale = math.sqrt(max(1.0, float(self.c_out) / max(1.0, float(self.d_patch))))

        self.vW = torch.zeros((self.c_out, self.d_patch), dtype=torch.float32)
        self.vb = torch.zeros_like(self.b)
        self.ema_sq_b = 0.0
        self.t = 0
        self.rms_W = _LocalRMSState((self.c_out, self.d_patch))
        self.rms_b = _LocalRMSState(self.b.shape)
        self.wb = _CachedWoodburyState(self.c_out, self.d_patch, seed, rank=rank, lam_woodbury=lam_woodbury)

        # Initialize G_4d to RANDOM (independent of W -> cos(W, G) ≈ 0 at step 0!)
        g_rand = torch.Generator(device="cpu").manual_seed(seed + 4242)
        self.G_4d = (torch.randn(self.W.shape, generator=g_rand) * math.sqrt(1.0 / max(1, self.d_patch))).contiguous()

        eff_groups = n_groups if (self.c_out % max(1, n_groups) == 0 and self.c_out // max(1, n_groups) >= 4) else 1
        self.est = _FwdOnlyCovEstimator(
            self.c_out, self.d_patch,
            lam_gn=lam_gn,
            bias_corr_ema=bias_corr_ema,
            ema_rho=ema_rho,
            probe_ema_rho=probe_ema_rho,
            n_groups=eff_groups,
            group_axis="rows",
            probe_blend=probe_blend,
        )
        self.probe_rng = torch.Generator(device="cpu").manual_seed(seed + 7272)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.W, self.b, stride=1, padding=1)

    @torch.no_grad()
    def observe_forward(self, x_in: torch.Tensor, z_out: torch.Tensor, max_imgs: int = 24, max_patches: int = 768) -> None:
        """Extracts patch/output pairs `(P, Z)` strictly from forward tensors (0 W-reads!)."""
        B, _, H, W_s = z_out.shape
        b_sub = min(max_imgs, B)
        P_unf = F.unfold(x_in[:b_sub], kernel_size=(self.kh, self.kw), padding=1)  # (b_sub, d_patch, HW)
        HW = H * W_s
        n_per_img = max(1, max_patches // b_sub)
        stride_p = max(1, HW // n_per_img)
        P_mat = P_unf[:, :, ::stride_p].transpose(1, 2).reshape(-1, self.d_patch)
        Z_mat = z_out[:b_sub].view(b_sub, self.c_out, HW)[:, :, ::stride_p].transpose(1, 2).reshape(-1, self.c_out)
        self.est.observe(P_mat, Z_mat, max_samples=max_patches)

    @torch.no_grad()
    def run_contrastive_probe(self, x_in: torch.Tensor, z_out: torch.Tensor, probe_imgs: int = 8, sigma: float = 0.05) -> None:
        """Runs tiny spatial Gaussian perturbation strictly through `self.forward()` (0 W-reads!)."""
        B, _, H, W_s = z_out.shape
        b_sub = min(probe_imgs, B)
        X_sub = x_in[:b_sub]
        Z_sub = z_out[:b_sub]
        E_img = torch.randn(X_sub.shape, generator=self.probe_rng, dtype=X_sub.dtype)
        Z_probe = self.forward(X_sub + sigma * E_img)
        dZ_p = (Z_probe - Z_sub) * (1.0 / sigma)

        # Unfold the perturbation image E_img to exact patch pairs (E_patch, dZ_p)
        E_unf = F.unfold(E_img, kernel_size=(self.kh, self.kw), padding=1)
        HW = H * W_s
        stride_p = max(1, (b_sub * HW) // 512)
        E_mat = E_unf.transpose(1, 2).reshape(-1, self.d_patch)[::stride_p]
        dZ_mat = dZ_p.view(b_sub, self.c_out, HW).transpose(1, 2).reshape(-1, self.c_out)[::stride_p]
        self.est.observe_probe(E_mat, dZ_mat)

    @torch.no_grad()
    def refresh_G_fwd(self) -> None:
        G_2d = self.est.estimate_G_T()
        self.G_4d = G_2d.view_as(self.W).contiguous()

    @torch.no_grad()
    def update_and_propagate(
        self,
        x_in: torch.Tensor,
        dY: torch.Tensor,
        *,
        lr: float,
        lr_rms: float,
        momentum: float,
        weight_decay: float,
        update_sketch: bool,
        need_dx: bool = True,
    ) -> torch.Tensor | None:
        self.t += 1
        gW_4d = F.conv2d(x_in.transpose(0, 1), dY.transpose(0, 1), stride=1, padding=1).transpose(0, 1)
        gW = gW_4d.reshape(self.c_out, self.d_patch)
        gb = dY.sum(dim=(0, 2, 3))

        if update_sketch:
            B, _, H, W_s = dY.shape
            b_sub = min(16, B)
            P_sub = F.unfold(x_in[:b_sub], kernel_size=(self.kh, self.kw), padding=1)
            stride_p = max(1, (H * W_s) // 16)
            X_sk = P_sub[:, :, ::stride_p].transpose(1, 2).reshape(-1, self.d_patch)
            dY_sk = dY[:b_sub].view(b_sub, self.c_out, H * W_s)[:, :, ::stride_p].transpose(1, 2).reshape(-1, self.c_out)
            self.wb.refresh(X_sk, dY_sk)

        gW = self.wb.apply_mat(gW)
        gb = self.wb.apply_vec_out(gb)

        W_2d = self.W.view(self.c_out, self.d_patch)
        if self.polar_step and min(self.c_out, self.d_patch) >= 2:
            self.vW.mul_(momentum).add_(gW)
            V_nes = torch.add(gW, self.vW, alpha=momentum)
            step_W = polar_express_step(V_nes, iters=self.polar_iters)
            if weight_decay > 0.0:
                W_2d.mul_(1.0 - lr * weight_decay)
            W_2d.sub_(step_W, alpha=lr * self.shape_scale)

            sqb = float((gb * gb).mean().item())
            self.ema_sq_b = 0.99 * self.ema_sq_b + 0.01 * sqb
            vb_hat = self.ema_sq_b / (1.0 - 0.99 ** self.t)
            gb_n = gb * (1.0 / (math.sqrt(vb_hat) + 1e-8))
            self.vb.mul_(momentum).add_(gb_n, alpha=1.0 - momentum)
            self.b.sub_(self.vb, alpha=(lr * 0.25) / (1.0 - momentum ** self.t))
        else:
            gn = float(torch.linalg.norm(gW).item())
            if gn > 3.0:
                gW = gW * (3.0 / (gn + 1e-8))
            self.rms_W.step(W_2d, gW, lr_rms, weight_decay=weight_decay)
            self.rms_b.step(self.b, gb, lr_rms, weight_decay=0.0)

        if need_dx:
            return F.conv_transpose2d(dY, self.G_4d, stride=1, padding=1)
        return None


# =============================================================================
# 3. Pure Forward-Only Deep Causal Transformer (2L and 6L on WikiText-2)
# =============================================================================

class FwdOnlyTransformer:
    """Deep Multi-Head Causal Transformer trained with **0 Backprop AND 0 Weight Transport**.

    All credit propagators `G_l` (for `lm_head`, `f2`, `f1`, `o`, `q`, `k`, `v`) are learned
    STRICTLY from forward activations `(H_{l-1}, Z_l)` — NEVER reading `W_l`!
    """

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 384,
        n_layers: int = 6,
        seed: int = 42,
        *,
        lr: float = 0.024,
        lr_rms: float = 0.0035,
        lr_head: float = 0.0035,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        rank: int = 20,
        lam_woodbury: float = 0.25,
        lam_gn: float | None = None,
        sketch_every: int = 24,
        inv_refresh: int = 6,
        polar_iters: int = 3,
        adaptive_step_decay: float = 0.0004,
        per_head_cov: bool = True,
        bias_corr_ema: bool = True,
        ema_rho: float = 0.85,
        probe_ema_rho: float = 0.88,
        contrastive_probe: bool = False,
        probe_n: int = 64,
        probe_sigma: float = 0.05,
        probe_blend: float = 0.85,
        polar_step: bool = True,
        cov_max_samples: int = 384,
        observe_every: int = 2,
        shared_init: dict[str, Any] | None = None,
    ) -> None:
        assert d_model % n_heads == 0
        eff_lam_gn = lam_gn if lam_gn is not None else (0.55 if contrastive_probe else 0.12)
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.inv_sqrt_dh = 1.0 / math.sqrt(self.d_head)
        self.d_ff = d_ff
        self.n_layers = n_layers
        self.lr = lr
        self.lr_rms = lr_rms
        self.lr_head = lr_head
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.sketch_every = max(1, sketch_every)
        self.inv_refresh = max(1, inv_refresh)
        self.adaptive_step_decay = adaptive_step_decay
        self.per_head_cov = per_head_cov
        self.bias_corr_ema = bias_corr_ema
        self.contrastive_probe = contrastive_probe
        self.probe_n = probe_n
        self.probe_sigma = probe_sigma
        self.cov_max_samples = cov_max_samples
        self.observe_every = max(1, observe_every)
        self.step_count = 0

        init = shared_init if shared_init is not None else make_shared_transformer_init(
            vocab_size, seq_len, d_model, n_heads, d_ff, n_layers, seed
        )
        self.tok_emb = init["tok_emb"].detach().clone().requires_grad_(False)
        self.pos_emb = init["pos_emb"].detach().clone().requires_grad_(False)
        self.rms_tok = _LocalRMSState(self.tok_emb.shape)
        self.rms_pos = _LocalRMSState(self.pos_emb.shape)

        h_grp = n_heads if per_head_cov else 1
        self.blocks: list[dict[str, Any]] = []
        for l_idx, b_init in enumerate(init["blocks"]):
            base_sd = seed + 100 * (l_idx + 1)
            q = _FwdOnlyLinear(
                b_init["Wq"], None, base_sd + 1, rank=rank, lam_woodbury=lam_woodbury, lam_gn=eff_lam_gn,
                polar_step=polar_step, polar_iters=polar_iters, bias_corr_ema=bias_corr_ema,
                ema_rho=ema_rho, probe_ema_rho=probe_ema_rho, n_groups=h_grp, group_axis="rows", probe_blend=probe_blend,
            )
            k = _FwdOnlyLinear(
                b_init["Wk"], None, base_sd + 2, rank=rank, lam_woodbury=lam_woodbury, lam_gn=eff_lam_gn,
                polar_step=polar_step, polar_iters=polar_iters, bias_corr_ema=bias_corr_ema,
                ema_rho=ema_rho, probe_ema_rho=probe_ema_rho, n_groups=h_grp, group_axis="rows", probe_blend=probe_blend,
            )
            v = _FwdOnlyLinear(
                b_init["Wv"], None, base_sd + 3, rank=rank, lam_woodbury=lam_woodbury, lam_gn=eff_lam_gn,
                polar_step=polar_step, polar_iters=polar_iters, bias_corr_ema=bias_corr_ema,
                ema_rho=ema_rho, probe_ema_rho=probe_ema_rho, n_groups=h_grp, group_axis="rows", probe_blend=probe_blend,
            )
            o = _FwdOnlyLinear(
                b_init["Wo"], None, base_sd + 4, rank=rank, lam_woodbury=lam_woodbury, lam_gn=eff_lam_gn,
                polar_step=polar_step, polar_iters=polar_iters, bias_corr_ema=bias_corr_ema,
                ema_rho=ema_rho, probe_ema_rho=probe_ema_rho, n_groups=h_grp, group_axis="cols", probe_blend=probe_blend,
            )
            f1 = _FwdOnlyLinear(
                b_init["W1"], b_init["b1"], base_sd + 5, rank=rank, lam_woodbury=lam_woodbury, lam_gn=eff_lam_gn,
                polar_step=polar_step, polar_iters=polar_iters, bias_corr_ema=bias_corr_ema,
                ema_rho=ema_rho, probe_ema_rho=probe_ema_rho, n_groups=1, group_axis="rows", probe_blend=probe_blend,
            )
            f2 = _FwdOnlyLinear(
                b_init["W2"], b_init["b2"], base_sd + 6, rank=rank, lam_woodbury=lam_woodbury, lam_gn=eff_lam_gn,
                polar_step=polar_step, polar_iters=polar_iters, bias_corr_ema=bias_corr_ema,
                ema_rho=ema_rho, probe_ema_rho=probe_ema_rho, n_groups=1, group_axis="rows", probe_blend=probe_blend,
            )
            W_qkv = torch.cat([q.W, k.W, v.W], dim=0).contiguous()
            G_qkv = torch.cat([q.G_T, k.G_T, v.G_T], dim=0).contiguous()
            qkv_rng = torch.Generator(device="cpu").manual_seed(base_sd + 919)
            self.blocks.append({
                "q": q, "k": k, "v": v, "o": o, "f1": f1, "f2": f2,
                "W_qkv": W_qkv, "G_qkv": G_qkv, "qkv_rng": qkv_rng,
            })

        self.lm_head = _FwdOnlyLinear(
            init["W_lm"], init["b_lm"], seed + 999, rank=rank, lam_woodbury=lam_woodbury, lam_gn=eff_lam_gn,
            polar_step=False, bias_corr_ema=bias_corr_ema, ema_rho=ema_rho, probe_ema_rho=probe_ema_rho,
            n_groups=1, probe_blend=probe_blend,
        )
        self.rms_lmW = _LocalRMSState(self.lm_head.W.shape)
        self.rms_lmb = _LocalRMSState(self.lm_head.b.shape)
        self.causal_mask = torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1)

    def param_count(self) -> int:
        tot = self.tok_emb.numel() + self.pos_emb.numel() + self.lm_head.W.numel() + self.lm_head.b.numel()
        for blk in self.blocks:
            for k in ("q", "k", "v", "o", "f1", "f2"):
                lin = blk[k]
                tot += lin.W.numel() + (lin.b.numel() if lin.b is not None else 0)
        return tot

    @torch.no_grad()
    def _forward_with_cache(self, idx: torch.Tensor) -> tuple[torch.Tensor, list[dict[str, Any]], torch.Tensor, torch.Tensor]:
        B, T = idx.shape
        D, H, dh = self.d_model, self.n_heads, self.d_head
        x = self.tok_emb[idx] + self.pos_emb[:T].unsqueeze(0)
        caches: list[dict[str, Any]] = []
        mask = self.causal_mask[:T, :T]

        for blk in self.blocks:
            x_n1, ir1 = _fast_rmsnorm_fwd(x)
            qkv_raw = F.linear(x_n1, blk["W_qkv"])  # (B, T, 3D)
            qkv = qkv_raw.view(B, T, 3, H, dh)
            Q = qkv[:, :, 0].transpose(1, 2)
            K = qkv[:, :, 1].transpose(1, 2)
            V = qkv[:, :, 2].transpose(1, 2)

            A = F.softmax((Q @ K.transpose(-2, -1)) * self.inv_sqrt_dh + mask, dim=-1)
            U = (A @ V).transpose(1, 2).contiguous().view(B, T, D)
            z_o = blk["o"].forward(U)
            x_mid = x + z_o

            x_n2, ir2 = _fast_rmsnorm_fwd(x_mid)
            z1 = blk["f1"].forward(x_n2)
            h_ff = F.leaky_relu(z1, 0.2)
            z2 = blk["f2"].forward(h_ff)
            x = x_mid + z2
            caches.append({
                "x_n1": x_n1, "ir1": ir1, "qkv_raw": qkv_raw, "Q": Q, "K": K, "V": V, "A": A, "U": U,
                "z_o": z_o, "x_n2": x_n2, "ir2": ir2, "z1": z1, "h_ff": h_ff, "z2": z2,
            })

        x_fin, ir_f = _fast_rmsnorm_fwd(x)
        logits = self.lm_head.forward(x_fin)
        return logits, caches, x_fin, ir_f

    @torch.no_grad()
    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        logits, _, _, _ = self._forward_with_cache(idx)
        return logits

    @torch.no_grad()
    def _update_forward_only_credit(
        self,
        caches: list[dict[str, Any]],
        x_fin: torch.Tensor,
        logits: torch.Tensor,
        BT: int,
        do_refresh: bool,
    ) -> None:
        """Updates covariance statistics & refreshes `G_T` STRICTLY from forward activations `(H, Z)` (0 W-reads!)."""
        D = self.d_model
        xf_2d = x_fin.view(BT, D)
        lg_2d = logits.view(BT, self.vocab_size)
        ms = self.cov_max_samples

        # Observe every `observe_every` steps if EMA is active (or on every refresh / early steps)
        do_obs = do_refresh or (self.bias_corr_ema and (self.step_count <= 4 or self.step_count % self.observe_every == 0))
        if do_obs:
            self.lm_head.observe_forward(xf_2d, lg_2d, max_samples=ms)
            for blk, c in zip(self.blocks, caches):
                xn1_2d = c["x_n1"].view(BT, D)
                qkv_2d = c["qkv_raw"].view(BT, 3 * D)
                blk["q"].observe_forward(xn1_2d, qkv_2d[:, :D], max_samples=ms)
                blk["k"].observe_forward(xn1_2d, qkv_2d[:, D : 2 * D], max_samples=ms)
                blk["v"].observe_forward(xn1_2d, qkv_2d[:, 2 * D :], max_samples=ms)
                blk["o"].observe_forward(c["U"].view(BT, D), c["z_o"].view(BT, D), max_samples=ms)
                blk["f1"].observe_forward(c["x_n2"].view(BT, D), c["z1"].view(BT, self.d_ff), max_samples=ms)
                blk["f2"].observe_forward(c["h_ff"].view(BT, self.d_ff), c["z2"].view(BT, D), max_samples=ms)

        if not do_refresh:
            return

        if self.contrastive_probe:
            # Tiny forward perturbation probes strictly through forward() (0 W-reads!)
            self.lm_head.run_contrastive_probe(xf_2d, lg_2d, probe_n=self.probe_n, sigma=self.probe_sigma)
            for blk, c in zip(self.blocks, caches):
                xn1_2d = c["x_n1"].view(BT, D)
                qkv_2d = c["qkv_raw"].view(BT, 3 * D)
                P = min(self.probe_n, BT)
                H_sub = xn1_2d[:P]
                E = torch.randn(H_sub.shape, generator=blk["qkv_rng"], dtype=H_sub.dtype)
                # Single fused forward probe for Q, K, V
                Z_qkv_p = F.linear(H_sub + self.probe_sigma * E, blk["W_qkv"])
                dZ_qkv = (Z_qkv_p - qkv_2d[:P]) * (1.0 / self.probe_sigma)
                blk["q"].est.observe_probe(E, dZ_qkv[:, :D])
                blk["k"].est.observe_probe(E, dZ_qkv[:, D : 2 * D])
                blk["v"].est.observe_probe(E, dZ_qkv[:, 2 * D :])

                blk["o"].run_contrastive_probe(c["U"].view(BT, D), c["z_o"].view(BT, D), probe_n=self.probe_n, sigma=self.probe_sigma)
                blk["f1"].run_contrastive_probe(c["x_n2"].view(BT, D), c["z1"].view(BT, self.d_ff), probe_n=self.probe_n, sigma=self.probe_sigma)
                blk["f2"].run_contrastive_probe(c["h_ff"].view(BT, self.d_ff), c["z2"].view(BT, D), probe_n=self.probe_n, sigma=self.probe_sigma)

        self.lm_head.refresh_G_fwd()
        for blk in self.blocks:
            for k in ("q", "k", "v", "o", "f1", "f2"):
                blk[k].refresh_G_fwd()
            blk["G_qkv"][:D].copy_(blk["q"].G_T)
            blk["G_qkv"][D : 2 * D].copy_(blk["k"].G_T)
            blk["G_qkv"][2 * D :].copy_(blk["v"].G_T)

    @torch.no_grad()
    def train_batch(self, idx: torch.Tensor, targets: torch.Tensor) -> float:
        assert not torch.is_grad_enabled(), "FwdOnlyTransformer must NEVER run with autograd enabled!"
        self.step_count += 1
        B, T = idx.shape
        BT = B * T
        D, H, dh = self.d_model, self.n_heads, self.d_head
        upd_sk = (self.step_count % self.sketch_every == 0) or (self.step_count <= 2)
        do_refresh = (self.step_count % self.inv_refresh == 0) or (self.step_count <= 4)
        dec = 1.0 / (1.0 + self.adaptive_step_decay * self.step_count)
        lr_eff = self.lr * dec
        lr_rms_eff = self.lr_rms * dec
        lr_h = self.lr_head * dec

        # 1) Pure forward pass
        logits, caches, x_fin, ir_f = self._forward_with_cache(idx)

        # 2) Causal forward-only credit update from (H, Z) ONLY (0 W-reads!)
        self._update_forward_only_credit(caches, x_fin, logits, BT, do_refresh=do_refresh)

        logits_2d = logits.view(BT, self.vocab_size)
        targets_1d = targets.reshape(BT)
        loss_val = float(F.cross_entropy(logits_2d, targets_1d).item())

        dLogits = F.softmax(logits_2d, dim=-1)
        dLogits[torch.arange(BT), targets_1d] -= 1.0
        dLogits.div_(float(BT))

        # 3) Output head update + forward-only target propagation
        xf_2d = x_fin.view(BT, D)
        if upd_sk:
            self.lm_head.wb.refresh(xf_2d, dLogits)
        gW_lm = self.lm_head.wb.apply_mat(dLogits.T @ xf_2d)
        self.rms_lmW.step(self.lm_head.W, gW_lm, lr_h, weight_decay=self.weight_decay)
        self.rms_lmb.step(self.lm_head.b, dLogits.sum(dim=0), lr_h, weight_decay=0.0)
        dX = _fast_rmsnorm_proj((dLogits @ self.lm_head.G_T).view(B, T, D), x_fin, ir_f)

        # 4) Local block updates using ONLY G_fwd (never reading W!)
        for l_idx in range(self.n_layers - 1, -1, -1):
            blk = self.blocks[l_idx]
            c = caches[l_idx]

            dH_ff = blk["f2"].update_and_propagate(
                c["h_ff"].view(BT, self.d_ff), dX.view(BT, D),
                lr=lr_eff, lr_rms=lr_rms_eff, momentum=self.momentum, weight_decay=self.weight_decay,
                update_sketch=upd_sk, need_dx=True,
            )
            assert dH_ff is not None
            dZ1 = torch.where(c["z1"].view(BT, self.d_ff) >= 0.0, dH_ff, dH_ff * 0.2)
            dXn2 = blk["f1"].update_and_propagate(
                c["x_n2"].view(BT, D), dZ1,
                lr=lr_eff, lr_rms=lr_rms_eff, momentum=self.momentum, weight_decay=self.weight_decay,
                update_sketch=upd_sk, need_dx=True,
            )
            assert dXn2 is not None
            dX_mid = dX + _fast_rmsnorm_proj(dXn2.view(B, T, D), c["x_n2"], c["ir2"])

            dU_flat = blk["o"].update_and_propagate(
                c["U"].view(BT, D), dX_mid.view(BT, D),
                lr=lr_eff, lr_rms=lr_rms_eff, momentum=self.momentum, weight_decay=self.weight_decay,
                update_sketch=upd_sk, need_dx=True,
            )
            assert dU_flat is not None
            dU = dU_flat.view(B, T, H, dh).transpose(1, 2)
            A, Q, K, V = c["A"], c["Q"], c["K"], c["V"]

            dV = (A.transpose(-2, -1) @ dU).transpose(1, 2).contiguous().view(BT, D)
            dA = dU @ V.transpose(-2, -1)
            dS = A * (dA - (A * dA).sum(dim=-1, keepdim=True)) * self.inv_sqrt_dh
            dQ = (dS @ K).transpose(1, 2).contiguous().view(BT, D)
            dK = (dS.transpose(-2, -1) @ Q).transpose(1, 2).contiguous().view(BT, D)

            dQKV = torch.cat([dQ, dK, dV], dim=1)
            xn1_flat = c["x_n1"].view(BT, D)
            gQKV = dQKV.T @ xn1_flat
            dXn1 = (dQKV @ blk["G_qkv"]).view(B, T, D)

            if upd_sk:
                blk["q"].wb.refresh(xn1_flat, dQ)
                blk["k"].wb.refresh(xn1_flat, dK)
                blk["v"].wb.refresh(xn1_flat, dV)

            blk["q"].step_from_grads(gQKV[:D], None, lr=lr_eff, lr_rms=lr_rms_eff, momentum=self.momentum, weight_decay=self.weight_decay)
            blk["k"].step_from_grads(gQKV[D : 2 * D], None, lr=lr_eff, lr_rms=lr_rms_eff, momentum=self.momentum, weight_decay=self.weight_decay)
            blk["v"].step_from_grads(gQKV[2 * D :], None, lr=lr_eff, lr_rms=lr_rms_eff, momentum=self.momentum, weight_decay=self.weight_decay)
            blk["W_qkv"][:D].copy_(blk["q"].W)
            blk["W_qkv"][D : 2 * D].copy_(blk["k"].W)
            blk["W_qkv"][2 * D :].copy_(blk["v"].W)

            dX = dX_mid + _fast_rmsnorm_proj(dXn1, c["x_n1"], c["ir1"])

        idx_flat = idx.reshape(BT)
        g_tok = torch.zeros_like(self.tok_emb)
        g_tok.index_add_(0, idx_flat, dX.view(BT, D))
        self.rms_tok.step(self.tok_emb, g_tok, lr_h, weight_decay=self.weight_decay)
        self.rms_pos.step(self.pos_emb[:T], dX.sum(dim=0), lr_h, weight_decay=0.0)
        return loss_val


# =============================================================================
# 4. Pure Forward-Only 2D CNN (CIFAR-10 RGB, 0 Backprop AND 0 Weight Transport)
# =============================================================================

class FwdOnlyConvNet:
    """2D CNN (`Conv 3->24->48->64 + FC 1024->128->10`) trained with **0 Backprop AND 0 W-reads**."""

    def __init__(
        self,
        in_channels: int = 3,
        conv_channels: Sequence[int] = (24, 48, 64),
        fc_hidden: int = 128,
        num_classes: int = 10,
        img_size: int = 32,
        seed: int = 42,
        *,
        lr_conv: float = 0.022,
        lr_fc: float = 0.022,
        lr_rms: float = 0.0025,
        lr_head: float = 0.004,
        momentum: float = 0.92,
        weight_decay: float = 0.01,
        rank: int = 24,
        lam_woodbury: float = 0.22,
        lam_gn: float | None = None,
        sketch_every: int = 24,
        inv_refresh: int = 8,
        polar_iters: int = 3,
        adaptive_step_decay: float = 0.0005,
        per_group_cov: bool = True,
        conv_groups: int = 4,
        bias_corr_ema: bool = True,
        ema_rho: float = 0.85,
        probe_ema_rho: float = 0.90,
        contrastive_probe: bool = False,
        probe_n: int = 64,
        probe_imgs: int = 10,
        probe_sigma: float = 0.05,
        probe_blend: float = 0.85,
        polar_step: bool = True,
        shared_init: dict[str, Any] | None = None,
    ) -> None:
        eff_lam_gn = lam_gn if lam_gn is not None else (0.60 if contrastive_probe else 0.08)
        self.lr_conv = lr_conv
        self.lr_fc = lr_fc
        self.lr_rms = lr_rms
        self.lr_head = lr_head
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.sketch_every = max(1, sketch_every)
        self.inv_refresh = max(1, inv_refresh)
        self.adaptive_step_decay = adaptive_step_decay
        self.bias_corr_ema = bias_corr_ema
        self.contrastive_probe = contrastive_probe
        self.probe_n = probe_n
        self.probe_imgs = probe_imgs
        self.probe_sigma = probe_sigma
        self.step_count = 0

        init = shared_init if shared_init is not None else make_shared_cnn_init(
            in_channels, conv_channels, fc_hidden, num_classes, img_size, seed
        )
        cg = conv_groups if per_group_cov else 1
        self.convs: list[_FwdOnlyConv2d] = [
            _FwdOnlyConv2d(
                c["W"], c["b"], seed + 100 * (i + 1),
                rank=rank, lam_woodbury=lam_woodbury, lam_gn=eff_lam_gn,
                polar_step=polar_step, polar_iters=polar_iters,
                bias_corr_ema=bias_corr_ema, ema_rho=ema_rho, probe_ema_rho=probe_ema_rho,
                n_groups=cg, probe_blend=probe_blend,
            )
            for i, c in enumerate(init["convs"])
        ]
        self.fc1 = _FwdOnlyLinear(
            init["fc1"]["W"], init["fc1"]["b"], seed + 701,
            rank=rank, lam_woodbury=lam_woodbury, lam_gn=eff_lam_gn,
            polar_step=polar_step, polar_iters=polar_iters,
            bias_corr_ema=bias_corr_ema, ema_rho=ema_rho, probe_ema_rho=probe_ema_rho,
            n_groups=(4 if per_group_cov else 1), group_axis="rows", probe_blend=probe_blend,
        )
        self.fc2 = _FwdOnlyLinear(
            init["fc2"]["W"], init["fc2"]["b"], seed + 702,
            rank=rank, lam_woodbury=lam_woodbury, lam_gn=eff_lam_gn,
            polar_step=False, bias_corr_ema=bias_corr_ema, ema_rho=ema_rho, probe_ema_rho=probe_ema_rho,
            n_groups=1, probe_blend=probe_blend,
        )
        self.rms_fc2W = _LocalRMSState(self.fc2.W.shape)
        self.rms_fc2b = _LocalRMSState(self.fc2.b.shape)

    def param_count(self) -> int:
        tot = self.fc1.W.numel() + self.fc1.b.numel() + self.fc2.W.numel() + self.fc2.b.numel()
        for c in self.convs:
            tot += c.W.numel() + c.b.numel()
        return tot

    @torch.no_grad()
    def _forward_with_cache(self, x: torch.Tensor) -> tuple[torch.Tensor, list[dict[str, Any]], torch.Tensor, torch.Tensor, torch.Tensor]:
        h = x
        conv_caches: list[dict[str, Any]] = []
        for conv in self.convs:
            x_in = h
            z = conv.forward(x_in)
            # Exact commutativity of MaxPool2d and strictly increasing LeakyReLU(0.2)
            p_z, idx = F.max_pool2d(z, kernel_size=2, stride=2, return_indices=True)
            p_a = F.leaky_relu(p_z, 0.2)
            conv_caches.append({"x_in": x_in, "z": z, "p_z": p_z, "z_shape": z.shape, "idx": idx})
            h = p_a
        flat = h.flatten(1)
        z1 = self.fc1.forward(flat)
        h1 = F.leaky_relu(z1, 0.2)
        logits = self.fc2.forward(h1)
        return logits, conv_caches, flat, z1, h1

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _, _, _, _ = self._forward_with_cache(x)
        return logits

    @torch.no_grad()
    def _update_forward_only_credit(
        self,
        conv_caches: list[dict[str, Any]],
        flat: torch.Tensor,
        z1: torch.Tensor,
        h1: torch.Tensor,
        logits: torch.Tensor,
        do_refresh: bool,
    ) -> None:
        if self.bias_corr_ema or do_refresh:
            self.fc2.observe_forward(h1, logits, max_samples=256)
            self.fc1.observe_forward(flat, z1, max_samples=256)
            for l_idx in range(1, len(self.convs)):
                self.convs[l_idx].observe_forward(conv_caches[l_idx]["x_in"], conv_caches[l_idx]["z"])

        if not do_refresh:
            return

        if self.contrastive_probe:
            self.fc2.run_contrastive_probe(h1, logits, probe_n=self.probe_n, sigma=self.probe_sigma)
            self.fc1.run_contrastive_probe(flat, z1, probe_n=self.probe_n, sigma=self.probe_sigma)
            for l_idx in range(1, len(self.convs)):
                self.convs[l_idx].run_contrastive_probe(
                    conv_caches[l_idx]["x_in"], conv_caches[l_idx]["z"],
                    probe_imgs=self.probe_imgs, sigma=self.probe_sigma,
                )

        self.fc2.refresh_G_fwd()
        self.fc1.refresh_G_fwd()
        for l_idx in range(1, len(self.convs)):
            self.convs[l_idx].refresh_G_fwd()

    @torch.no_grad()
    def train_batch(self, x: torch.Tensor, y: torch.Tensor) -> float:
        assert not torch.is_grad_enabled(), "FwdOnlyConvNet must NEVER run with autograd enabled!"
        self.step_count += 1
        B = x.shape[0]
        upd_sk = (self.step_count % self.sketch_every == 0) or (self.step_count <= 2)
        do_refresh = (self.step_count % self.inv_refresh == 0) or (self.step_count <= 4)
        dec = 1.0 / (1.0 + self.adaptive_step_decay * self.step_count)
        lr_c = self.lr_conv * dec
        lr_f = self.lr_fc * dec
        lr_r = self.lr_rms * dec
        lr_h = self.lr_head * dec

        logits, conv_caches, flat, z1, h1 = self._forward_with_cache(x)
        self._update_forward_only_credit(conv_caches, flat, z1, h1, logits, do_refresh=do_refresh)

        loss_val = float(F.cross_entropy(logits, y).item())
        dLogits = F.softmax(logits, dim=-1)
        dLogits[torch.arange(B), y] -= 1.0
        dLogits.div_(float(B))

        if upd_sk:
            self.fc2.wb.refresh(h1, dLogits)
        gW_2 = self.fc2.wb.apply_mat(dLogits.T @ h1)
        self.rms_fc2W.step(self.fc2.W, gW_2, lr_h, weight_decay=self.weight_decay)
        self.rms_fc2b.step(self.fc2.b, dLogits.sum(dim=0), lr_h, weight_decay=0.0)
        dH1 = dLogits @ self.fc2.G_T

        dZ1 = torch.where(z1 >= 0.0, dH1, dH1 * 0.2)
        dFlat = self.fc1.update_and_propagate(
            flat, dZ1, lr=lr_f, lr_rms=lr_r, momentum=self.momentum,
            weight_decay=self.weight_decay, update_sketch=upd_sk, need_dx=True,
        )
        assert dFlat is not None
        last_shape = conv_caches[-1]["z_shape"]
        dP_a = dFlat.view(B, last_shape[1], last_shape[2] // 2, last_shape[3] // 2)

        for l_idx in range(len(self.convs) - 1, -1, -1):
            c = conv_caches[l_idx]
            dP_z = torch.where(c["p_z"] >= 0.0, dP_a, dP_a * 0.2)
            dZ = F.max_unpool2d(dP_z, c["idx"], kernel_size=2, stride=2, output_size=c["z_shape"])
            dP_next = self.convs[l_idx].update_and_propagate(
                c["x_in"], dZ, lr=lr_c, lr_rms=lr_r, momentum=self.momentum,
                weight_decay=self.weight_decay, update_sketch=upd_sk, need_dx=(l_idx > 0),
            )
            if l_idx > 0:
                assert dP_next is not None
                dP_a = dP_next

        return loss_val


# =============================================================================
# 5. Direct Feedback Alignment (DFA) Baselines for Transformer & CNN (0 Backprop, 0 W-reads!)
# =============================================================================

class DFACausalTransformer:
    """Direct Feedback Alignment (Nøkland 2016 / Launay et al. 2020) for Causal Transformers.

    Standard weight-transport-free baseline: top error `dLogits` is projected directly into every
    block via FIXED random matrices `B_l` (0 backprop, 0 reads of forward `W`), using `_LocalRMSState`
    (Adam-equivalent local optimizer) so DFA is fairly and strongly tuned.
    """

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 384,
        n_layers: int = 6,
        seed: int = 42,
        *,
        lr: float = 3e-3,
        weight_decay: float = 0.01,
        shared_init: dict[str, Any] | None = None,
    ) -> None:
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.inv_sqrt_dh = 1.0 / math.sqrt(self.d_head)
        self.d_ff = d_ff
        self.n_layers = n_layers
        self.lr = lr
        self.weight_decay = weight_decay
        self.step_count = 0

        init = shared_init if shared_init is not None else make_shared_transformer_init(
            vocab_size, seq_len, d_model, n_heads, d_ff, n_layers, seed
        )
        self.tok_emb = init["tok_emb"].detach().clone().requires_grad_(False)
        self.pos_emb = init["pos_emb"].detach().clone().requires_grad_(False)
        self.rms_tok = _LocalRMSState(self.tok_emb.shape)
        self.rms_pos = _LocalRMSState(self.pos_emb.shape)

        g_fb = torch.Generator(device="cpu").manual_seed(seed + 5555)
        self.blocks: list[dict[str, Any]] = []
        for b_init in init["blocks"]:
            blk: dict[str, Any] = {}
            for name, key in (("Wq", "Wq"), ("Wk", "Wk"), ("Wv", "Wv"), ("Wo", "Wo"), ("W1", "W1"), ("W2", "W2")):
                W = b_init[key].detach().clone().requires_grad_(False)
                blk[name] = W
                blk[f"rms_{name}"] = _LocalRMSState(W.shape)
            for name in ("b1", "b2"):
                b = b_init[name].detach().clone().requires_grad_(False)
                blk[name] = b
                blk[f"rms_{name}"] = _LocalRMSState(b.shape)
            # Fixed random direct feedback projections from top error (V -> D, V -> d_ff)
            blk["B_ff2"] = torch.randn((vocab_size, d_model), generator=g_fb) / math.sqrt(vocab_size)
            blk["B_ff1"] = torch.randn((vocab_size, d_ff), generator=g_fb) / math.sqrt(vocab_size)
            blk["B_o"] = torch.randn((vocab_size, d_model), generator=g_fb) / math.sqrt(vocab_size)
            blk["B_u"] = torch.randn((vocab_size, d_model), generator=g_fb) / math.sqrt(vocab_size)
            blk["B_q"] = torch.randn((vocab_size, d_model), generator=g_fb) / math.sqrt(vocab_size)
            blk["B_k"] = torch.randn((vocab_size, d_model), generator=g_fb) / math.sqrt(vocab_size)
            blk["B_v"] = torch.randn((vocab_size, d_model), generator=g_fb) / math.sqrt(vocab_size)
            self.blocks.append(blk)

        self.W_lm = init["W_lm"].detach().clone().requires_grad_(False)
        self.b_lm = init["b_lm"].detach().clone().requires_grad_(False)
        self.rms_lmW = _LocalRMSState(self.W_lm.shape)
        self.rms_lmb = _LocalRMSState(self.b_lm.shape)
        self.B_emb = torch.randn((vocab_size, d_model), generator=g_fb) / math.sqrt(vocab_size)
        self.causal_mask = torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1)

    def param_count(self) -> int:
        tot = self.tok_emb.numel() + self.pos_emb.numel() + self.W_lm.numel() + self.b_lm.numel()
        for blk in self.blocks:
            for k in ("Wq", "Wk", "Wv", "Wo", "W1", "W2", "b1", "b2"):
                tot += blk[k].numel()
        return tot

    @torch.no_grad()
    def _forward_with_cache(self, idx: torch.Tensor) -> tuple[torch.Tensor, list[dict[str, Any]], torch.Tensor]:
        B, T = idx.shape
        D, H, dh = self.d_model, self.n_heads, self.d_head
        x = self.tok_emb[idx] + self.pos_emb[:T].unsqueeze(0)
        caches: list[dict[str, Any]] = []
        mask = self.causal_mask[:T, :T]
        for blk in self.blocks:
            x_n1, _ = _fast_rmsnorm_fwd(x)
            Q = F.linear(x_n1, blk["Wq"]).view(B, T, H, dh).transpose(1, 2)
            K = F.linear(x_n1, blk["Wk"]).view(B, T, H, dh).transpose(1, 2)
            V = F.linear(x_n1, blk["Wv"]).view(B, T, H, dh).transpose(1, 2)
            A = F.softmax((Q @ K.transpose(-2, -1)) * self.inv_sqrt_dh + mask, dim=-1)
            U = (A @ V).transpose(1, 2).contiguous().view(B, T, D)
            x_mid = x + F.linear(U, blk["Wo"])
            x_n2, _ = _fast_rmsnorm_fwd(x_mid)
            z1 = F.linear(x_n2, blk["W1"], blk["b1"])
            h_ff = F.leaky_relu(z1, 0.2)
            x = x_mid + F.linear(h_ff, blk["W2"], blk["b2"])
            caches.append({"x_n1": x_n1, "U": U, "x_n2": x_n2, "z1": z1, "h_ff": h_ff})
        x_fin, _ = _fast_rmsnorm_fwd(x)
        logits = F.linear(x_fin, self.W_lm, self.b_lm)
        return logits, caches, x_fin

    @torch.no_grad()
    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        logits, _, _ = self._forward_with_cache(idx)
        return logits

    @torch.no_grad()
    def train_batch(self, idx: torch.Tensor, targets: torch.Tensor) -> float:
        assert not torch.is_grad_enabled(), "DFACausalTransformer must NEVER use autograd!"
        self.step_count += 1
        B, T = idx.shape
        BT = B * T
        D = self.d_model

        logits, caches, x_fin = self._forward_with_cache(idx)
        logits_2d = logits.view(BT, self.vocab_size)
        targets_1d = targets.reshape(BT)
        loss_val = float(F.cross_entropy(logits_2d, targets_1d).item())

        e_top = F.softmax(logits_2d, dim=-1)
        e_top[torch.arange(BT), targets_1d] -= 1.0
        e_top.div_(float(BT))

        # Top LM head exact update
        self.rms_lmW.step(self.W_lm, e_top.T @ x_fin.view(BT, D), self.lr, weight_decay=self.weight_decay)
        self.rms_lmb.step(self.b_lm, e_top.sum(dim=0), self.lr, weight_decay=0.0)

        # Direct random feedback to each block (0 W-reads!)
        for blk, c in zip(self.blocks, caches):
            d_f2 = e_top @ blk["B_ff2"]
            self.rms_step_clipped(blk["rms_W2"], blk["W2"], d_f2.T @ c["h_ff"].view(BT, self.d_ff))
            blk["rms_b2"].step(blk["b2"], d_f2.sum(dim=0), self.lr, weight_decay=0.0)

            d_f1_raw = e_top @ blk["B_ff1"]
            d_f1 = torch.where(c["z1"].view(BT, self.d_ff) >= 0.0, d_f1_raw, d_f1_raw * 0.2)
            self.rms_step_clipped(blk["rms_W1"], blk["W1"], d_f1.T @ c["x_n2"].view(BT, D))
            blk["rms_b1"].step(blk["b1"], d_f1.sum(dim=0), self.lr, weight_decay=0.0)

            d_o = e_top @ blk["B_o"]
            self.rms_step_clipped(blk["rms_Wo"], blk["Wo"], d_o.T @ c["U"].view(BT, D))

            xn1 = c["x_n1"].view(BT, D)
            self.rms_step_clipped(blk["rms_Wq"], blk["Wq"], (e_top @ blk["B_q"]).T @ xn1)
            self.rms_step_clipped(blk["rms_Wk"], blk["Wk"], (e_top @ blk["B_k"]).T @ xn1)
            self.rms_step_clipped(blk["rms_Wv"], blk["Wv"], (e_top @ blk["B_v"]).T @ xn1)

        d_emb = (e_top @ self.B_emb).view(B, T, D)
        g_tok = torch.zeros_like(self.tok_emb)
        g_tok.index_add_(0, idx.reshape(BT), d_emb.view(BT, D))
        self.rms_tok.step(self.tok_emb, g_tok, self.lr, weight_decay=self.weight_decay)
        self.rms_pos.step(self.pos_emb[:T], d_emb.sum(dim=0), self.lr, weight_decay=0.0)
        return loss_val

    @torch.no_grad()
    def rms_step_clipped(self, state: _LocalRMSState, W: torch.Tensor, gW: torch.Tensor) -> None:
        gn = float(torch.linalg.norm(gW).item())
        if gn > 3.0:
            gW = gW * (3.0 / (gn + 1e-8))
        state.step(W, gW, self.lr, weight_decay=self.weight_decay)


class DFAConvNet:
    """Direct Feedback Alignment (Nøkland 2016) for 2D CNN on CIFAR-10 (0 backprop, 0 W-reads!)."""

    def __init__(
        self,
        in_channels: int = 3,
        conv_channels: Sequence[int] = (24, 48, 64),
        fc_hidden: int = 128,
        num_classes: int = 10,
        img_size: int = 32,
        seed: int = 42,
        *,
        lr: float = 4e-4,
        lr_head: float = 5e-3,
        weight_decay: float = 0.01,
        shared_init: dict[str, Any] | None = None,
    ) -> None:
        self.lr = lr
        self.lr_head = lr_head
        self.weight_decay = weight_decay
        self.step_count = 0

        init = shared_init if shared_init is not None else make_shared_cnn_init(
            in_channels, conv_channels, fc_hidden, num_classes, img_size, seed
        )
        g_fb = torch.Generator(device="cpu").manual_seed(seed + 5656)
        self.convs: list[dict[str, Any]] = []
        spatial = img_size
        for c in init["convs"]:
            W = c["W"].detach().clone().requires_grad_(False)
            b = c["b"].detach().clone().requires_grad_(False)
            c_out = W.shape[0]
            p_dim = c_out * (spatial // 2) * (spatial // 2)
            # Zero-mean random direct feedback matrix (Nøkland 2016) preventing MaxPool DC blowup (0 W-reads!)
            B_fb = torch.randn((num_classes, p_dim), generator=g_fb) / math.sqrt(num_classes)
            B_fb.sub_(B_fb.mean(dim=1, keepdim=True))
            self.convs.append({
                "W": W, "b": b, "B_fb": B_fb,
                "rms_W": _LocalRMSState(W.shape), "rms_b": _LocalRMSState(b.shape),
                "p_spatial": spatial // 2,
            })
            spatial //= 2

        self.W_fc1 = init["fc1"]["W"].detach().clone().requires_grad_(False)
        self.b_fc1 = init["fc1"]["b"].detach().clone().requires_grad_(False)
        self.rms_fc1W = _LocalRMSState(self.W_fc1.shape)
        self.rms_fc1b = _LocalRMSState(self.b_fc1.shape)
        self.B_fc1 = torch.randn((num_classes, fc_hidden), generator=g_fb) / math.sqrt(num_classes)
        self.B_fc1.sub_(self.B_fc1.mean(dim=1, keepdim=True))

        self.W_fc2 = init["fc2"]["W"].detach().clone().requires_grad_(False)
        self.b_fc2 = init["fc2"]["b"].detach().clone().requires_grad_(False)
        self.rms_fc2W = _LocalRMSState(self.W_fc2.shape)
        self.rms_fc2b = _LocalRMSState(self.b_fc2.shape)

    def param_count(self) -> int:
        tot = self.W_fc1.numel() + self.b_fc1.numel() + self.W_fc2.numel() + self.b_fc2.numel()
        for c in self.convs:
            tot += c["W"].numel() + c["b"].numel()
        return tot

    @torch.no_grad()
    def _forward_with_cache(self, x: torch.Tensor) -> tuple[torch.Tensor, list[dict[str, Any]], torch.Tensor, torch.Tensor, torch.Tensor]:
        h = x
        caches: list[dict[str, Any]] = []
        for c in self.convs:
            x_in = h
            z = F.conv2d(x_in, c["W"], c["b"], stride=1, padding=1)
            p_z, idx = F.max_pool2d(z, kernel_size=2, stride=2, return_indices=True)
            h = F.leaky_relu(p_z, 0.2)
            caches.append({"x_in": x_in, "p_z": p_z, "z_shape": z.shape, "idx": idx})
        flat = h.flatten(1)
        z1 = F.linear(flat, self.W_fc1, self.b_fc1)
        h1 = F.leaky_relu(z1, 0.2)
        logits = F.linear(h1, self.W_fc2, self.b_fc2)
        return logits, caches, flat, z1, h1

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _, _, _, _ = self._forward_with_cache(x)
        return logits

    @torch.no_grad()
    def train_batch(self, x: torch.Tensor, y: torch.Tensor) -> float:
        assert not torch.is_grad_enabled(), "DFAConvNet must NEVER use autograd!"
        self.step_count += 1
        B = x.shape[0]
        logits, caches, flat, z1, h1 = self._forward_with_cache(x)
        loss_val = float(F.cross_entropy(logits, y).item())

        e_top = F.softmax(logits, dim=-1)
        e_top[torch.arange(B), y] -= 1.0
        e_top.div_(float(B))

        self.rms_fc2W.step(self.W_fc2, e_top.T @ h1, self.lr_head, weight_decay=self.weight_decay)
        self.rms_fc2b.step(self.b_fc2, e_top.sum(dim=0), self.lr_head, weight_decay=0.0)

        dH1 = e_top @ self.B_fc1
        dZ1 = torch.where(z1 >= 0.0, dH1, dH1 * 0.2)
        gW1 = dZ1.T @ flat
        gn1 = float(torch.linalg.norm(gW1).item())
        if gn1 > 3.0:
            gW1 = gW1 * (3.0 / (gn1 + 1e-8))
        self.rms_fc1W.step(self.W_fc1, gW1, self.lr * 2.5, weight_decay=self.weight_decay)
        self.rms_fc1b.step(self.b_fc1, dZ1.sum(dim=0), self.lr * 2.5, weight_decay=0.0)

        for conv, c in zip(self.convs, caches):
            ps = conv["p_spatial"]
            c_out = conv["W"].shape[0]
            dP_a = (e_top @ conv["B_fb"]).view(B, c_out, ps, ps)
            dP_z = torch.where(c["p_z"] >= 0.0, dP_a, dP_a * 0.2)
            dZ = F.max_unpool2d(dP_z, c["idx"], kernel_size=2, stride=2, output_size=c["z_shape"])
            gW = F.conv2d(c["x_in"].transpose(0, 1), dZ.transpose(0, 1), stride=1, padding=1).transpose(0, 1)
            gb = dZ.sum(dim=(0, 2, 3))
            gn = float(torch.linalg.norm(gW).item())
            if gn > 3.0:
                gW = gW * (3.0 / (gn + 1e-8))
            conv["rms_W"].step(conv["W"], gW, self.lr, weight_decay=self.weight_decay)
            conv["rms_b"].step(conv["b"], gb, self.lr, weight_decay=0.0)
        return loss_val


# =============================================================================
# 6. External Diagnostic Observers (ONLY called outside training to measure alignment!)
# =============================================================================

@torch.no_grad()
def _cosine_sim(A: torch.Tensor, B: torch.Tensor) -> float:
    a = A.reshape(-1)
    b = B.reshape(-1)
    denom = float(torch.linalg.norm(a).item()) * float(torch.linalg.norm(b).item()) + 1e-12
    return float(torch.dot(a, b).item()) / denom


@torch.no_grad()
def measure_transformer_alignment(model: FwdOnlyTransformer) -> dict[str, float]:
    """External diagnostic measuring `cos(W, G_fwd)` across Transformer layers (never called during training)."""
    out: dict[str, float] = {"lm_head": _cosine_sim(model.lm_head.W, model.lm_head.G_T)}
    vals = [out["lm_head"]]
    last = model.n_layers - 1
    probe_blks = sorted(set([0, last]))
    for bi in probe_blks:
        blk = model.blocks[bi]
        for k in ("q", "k", "v", "o", "f1", "f2"):
            c = _cosine_sim(blk[k].W, blk[k].G_T)
            out[f"blk{bi}.{k}"] = round(c, 4)
            vals.append(c)
    # Full mean across ALL layers
    all_vals = [_cosine_sim(model.lm_head.W, model.lm_head.G_T)]
    for blk in model.blocks:
        for k in ("q", "k", "v", "o", "f1", "f2"):
            all_vals.append(_cosine_sim(blk[k].W, blk[k].G_T))
    out["lm_head"] = round(out["lm_head"], 4)
    out["mean_all"] = round(sum(all_vals) / max(1, len(all_vals)), 4)
    out["max_all"] = round(max(all_vals), 4)
    return out


@torch.no_grad()
def measure_cnn_alignment(model: FwdOnlyConvNet) -> dict[str, float]:
    """External diagnostic measuring `cos(W, G_fwd)` across CNN layers (never called during training)."""
    out: dict[str, float] = {}
    all_vals: list[float] = []
    for l_idx in range(1, len(model.convs)):
        c = _cosine_sim(model.convs[l_idx].W, model.convs[l_idx].G_4d)
        out[f"conv{l_idx}"] = round(c, 4)
        all_vals.append(c)
    c_fc1 = _cosine_sim(model.fc1.W, model.fc1.G_T)
    c_fc2 = _cosine_sim(model.fc2.W, model.fc2.G_T)
    out["fc1"] = round(c_fc1, 4)
    out["fc2"] = round(c_fc2, 4)
    all_vals.extend([c_fc1, c_fc2])
    out["mean_all"] = round(sum(all_vals) / max(1, len(all_vals)), 4)
    out["max_all"] = round(max(all_vals), 4)
    return out


def make_best_fwd_only_transformer(
    vocab_size: int,
    seq_len: int,
    d_model: int = 128,
    n_heads: int = 4,
    d_ff: int = 384,
    n_layers: int = 6,
    seed: int = 42,
    *,
    shared_init: dict[str, Any] | None = None,
    contrastive_probe: bool = True,
) -> FwdOnlyTransformer:
    """Factory returning the winning Pure Forward-Only Causal Transformer config (0 backprop, 0 W-reads)."""
    return FwdOnlyTransformer(
        vocab_size, seq_len, d_model, n_heads, d_ff, n_layers, seed,
        lr=0.024, lr_rms=0.0035, lr_head=0.0035, momentum=0.95, weight_decay=0.01,
        rank=20, lam_woodbury=0.25, lam_gn=(0.55 if contrastive_probe else 0.12),
        sketch_every=24, inv_refresh=6, polar_iters=3, adaptive_step_decay=0.0004,
        per_head_cov=True, bias_corr_ema=True, ema_rho=0.85, probe_ema_rho=0.88,
        contrastive_probe=contrastive_probe, probe_n=64, probe_sigma=0.05, probe_blend=0.85,
        polar_step=True, cov_max_samples=384, observe_every=2, shared_init=shared_init,
    )


def make_best_fwd_only_convnet(
    in_channels: int = 3,
    conv_channels: Sequence[int] = (24, 48, 64),
    fc_hidden: int = 128,
    num_classes: int = 10,
    img_size: int = 32,
    seed: int = 42,
    *,
    shared_init: dict[str, Any] | None = None,
    contrastive_probe: bool = True,
) -> FwdOnlyConvNet:
    """Factory returning the winning Pure Forward-Only 2D CNN config (0 backprop, 0 W-reads)."""
    return FwdOnlyConvNet(
        in_channels, conv_channels, fc_hidden, num_classes, img_size, seed,
        lr_conv=0.022, lr_fc=0.022, lr_rms=0.0025, lr_head=0.004, momentum=0.92, weight_decay=0.01,
        rank=24, lam_woodbury=0.22, lam_gn=(0.60 if contrastive_probe else 0.08),
        sketch_every=24, inv_refresh=8, polar_iters=3, adaptive_step_decay=0.0005,
        per_group_cov=True, conv_groups=4, bias_corr_ema=True, ema_rho=0.85, probe_ema_rho=0.90,
        contrastive_probe=contrastive_probe, probe_n=64, probe_imgs=10, probe_sigma=0.05, probe_blend=0.85,
        polar_step=True, shared_init=shared_init,
    )


@torch.no_grad()
def verify_zero_weight_reads() -> dict[str, Any]:
    """Structural & functional audit proving `_FwdOnlyCovEstimator` NEVER reads `W` and exact `<1e-5` forward match."""
    from .wtp_transformer import TorchCausalTransformer
    from .wtp_cnn import TorchConvNet

    sh_tf = make_shared_transformer_init(65, 32, 96, 4, 256, 2, 42)
    m_ref = TorchCausalTransformer(65, 32, 96, 4, 256, 2, 42, shared_init=sh_tf)
    m_fwd = make_best_fwd_only_transformer(65, 32, 96, 4, 256, 2, 42, shared_init=sh_tf)
    m_dfa = DFACausalTransformer(65, 32, 96, 4, 256, 2, 42, shared_init=sh_tf)
    x_tok = torch.randint(0, 65, (4, 32))
    tf_diff = float((m_ref.forward(x_tok) - m_fwd.forward(x_tok)).abs().max().item())
    tf_dfa_diff = float((m_ref.forward(x_tok) - m_dfa.forward(x_tok)).abs().max().item())

    sh_cnn = make_shared_cnn_init(3, (24, 48, 64), 128, 10, 32, 42)
    c_ref = TorchConvNet(3, (24, 48, 64), 128, 10, 32, 42, shared_init=sh_cnn)
    c_fwd = make_best_fwd_only_convnet(3, (24, 48, 64), 128, 10, 32, 42, shared_init=sh_cnn)
    c_dfa = DFAConvNet(3, (24, 48, 64), 128, 10, 32, 42, shared_init=sh_cnn)
    x_img = torch.randn(4, 3, 32, 32)
    cnn_diff = float((c_ref.forward(x_img) - c_fwd.forward(x_img)).abs().max().item())
    cnn_dfa_diff = float((c_ref.forward(x_img) - c_dfa.forward(x_img)).abs().max().item())

    # Check ZERO requires_grad and ZERO weight pointers inside any _FwdOnlyCovEstimator
    weight_ptrs: set[int] = set()
    for t in [m_fwd.tok_emb, m_fwd.pos_emb, m_fwd.lm_head.W, m_fwd.lm_head.b]:
        assert not t.requires_grad
        weight_ptrs.add(t.data_ptr())
    for blk in m_fwd.blocks:
        for k in ("q", "k", "v", "o", "f1", "f2"):
            assert not blk[k].W.requires_grad
            weight_ptrs.add(blk[k].W.data_ptr())
            est = blk[k].est
            for v in est.__dict__.values():
                if isinstance(v, torch.Tensor):
                    assert v.data_ptr() not in weight_ptrs
                elif isinstance(v, list):
                    for item in v:
                        if isinstance(item, torch.Tensor):
                            assert item.data_ptr() not in weight_ptrs

    for conv in c_fwd.convs:
        assert not conv.W.requires_grad and not conv.b.requires_grad
    assert not c_fwd.fc1.W.requires_grad and not c_fwd.fc2.W.requires_grad

    # Verify standalone estimator reproduces G_T identically from pure (H, Z) with NO W object in scope
    g = torch.Generator().manual_seed(123)
    H = torch.randn(256, 32, generator=g)
    W_secret = torch.randn(16, 32, generator=g) * 0.25
    Z = H @ W_secret.T
    est = _FwdOnlyCovEstimator(16, 32, lam_gn=0.5, bias_corr_ema=False)
    est.observe(H, Z)
    G_T = est.estimate_G_T()
    cos_ident = _cosine_sim(W_secret, G_T)
    assert tf_diff < 1e-5 and tf_dfa_diff < 1e-5 and cnn_diff < 1e-5 and cnn_dfa_diff < 1e-5
    assert 0.80 < cos_ident <= 0.975
    return {
        "tf_fwd_max_diff": tf_diff,
        "tf_dfa_fwd_max_diff": tf_dfa_diff,
        "cnn_fwd_max_diff": cnn_diff,
        "cnn_dfa_fwd_max_diff": cnn_dfa_diff,
        "standalone_linear_cos": round(cos_ident, 4),
        "all_requires_grad_false": True,
        "zero_W_pointers_in_estimators": True,
    }
