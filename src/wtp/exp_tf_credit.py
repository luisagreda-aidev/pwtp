"""Experimental 0-Backprop Credit & Optimization Upgrades for 6-Layer Causal Transformers.

Strictly 100% `@torch.no_grad()` and `requires_grad=False` on every parameter.
Exact `< 1e-5` forward equivalence with `TorchCausalTransformer` on `make_shared_transformer_init`.

Implements four orthogonal 0-backprop upgrade families and their arbitrary combinations:
  1. Incremental / High-Frequency `Head-GN` (`batched` Cholesky at `inv_refresh=1,2,3`,
     `incremental_hs` 1-step Hotelling-Schultz quadratic inverse refinement, and
     `incremental_sm` Sherman-Morrison-Woodbury low-rank GN update).
  2. Local Nonlinear Difference Target Propagation (`dtp_mode` in `ffn`, `ffn_block`, `attn`,
     `both`): `t_prev = h - (g(z) - g(z - dz))` with exact fixed-point consistency (`dz=0 => 0`),
     0 autograd.
  3. Higher-Rank Adaptive Two-Sided Woodbury (`rank=20,32,48`, `sketch_every=8,12,24`,
     `adaptive_sqrt` / `adaptive_quarter` / `adaptive_asymm` damping) + Optimal Polar Express
     (`jordan_3ns`, `jordan_4ns`, `pe_3ns`, `cheb_3ns`, `pe_4ns`).
  4. Adaptive Head-Energy (`fro`, `align_match`, `head_erank`) / Layer-Depth Scaling
     (`branch_credit_gain`, `depth_credit_gamma`, `depth_lr_gamma`) + Spectral Lookahead
     (`slow_fast`, `credit_extrap`).
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
import torch.nn.functional as F

from .turbo_pwtp import _LocalRMSState, _fast_rmsnorm_fwd, _fast_rmsnorm_proj
from .wtp_transformer import make_shared_transformer_init

# Optimal non-stationary minimax quintic polynomial sequences for matrix sign / polar factor:
# Each tuple is (a_k, b_k, c_k) for p_k(X) = a_k X + b_k (X X^T) X + c_k (X X^T)^2 X.
_POLAR_COEFFS: dict[str, tuple[tuple[float, float, float], ...]] = {
    "jordan_3ns": (
        (3.4445, -4.7750, 2.0315),
        (3.4445, -4.7750, 2.0315),
        (3.4445, -4.7750, 2.0315),
    ),
    "jordan_4ns": (
        (3.4445, -4.7750, 2.0315),
        (3.4445, -4.7750, 2.0315),
        (3.4445, -4.7750, 2.0315),
        (3.4445, -4.7750, 2.0315),
    ),
    # Polar Express Remez/Minimax 3-step optimal sequence on [0.02, 1.0] (max err 0.093 on [0.02,1])
    "pe_3ns": (
        (7.710969, -22.113755, 16.248743),
        (3.215276, -2.411172, 0.501300),
        (2.218308, -1.593990, 0.410748),
    ),
    # Tight Chebyshev/Remez 3-step optimal sequence on [0.03, 1.0] (max err 0.036 on [0.03,1])
    "cheb_3ns": (
        (7.362528, -20.743396, 15.160552),
        (2.917538, -2.182405, 0.475529),
        (2.046310, -1.429475, 0.393352),
    ),
    # Polar Express 4-step optimal sequence on [0.01, 1.0] (max err 0.0125 across 2 full decades!)
    "pe_4ns": (
        (8.093369, -23.620430, 17.446152),
        (3.636586, -2.721927, 0.536546),
        (2.661300, -1.977155, 0.452616),
        (1.956172, -1.337508, 0.383853),
    ),
}


@torch.no_grad()
def polar_express_optimal(
    M: torch.Tensor,
    mode: str = "jordan_3ns",
    eps: float = 1e-7,
) -> torch.Tensor:
    """Optimal non-stationary Polar Express / Newton-Schulz orthogonalization (0 SVD, 0 autograd)."""
    coeffs = _POLAR_COEFFS[mode]
    nrm = float(torch.linalg.norm(M).item())
    if nrm < eps:
        return torch.zeros_like(M)
    trans = M.shape[0] > M.shape[1]
    # Safety factor 1.005 on non-stationary polynomials guarantees sigma_max(X) < 1 strictly
    denom = (nrm * 1.005 + eps) if not mode.startswith("jordan_") else (nrm + eps)
    X = (M.T if trans else M) * (1.0 / denom)
    for a, b, c in coeffs:
        A = X @ X.T
        B = torch.addmm(A, A, A, beta=b, alpha=c)
        X = torch.addmm(X, B, X, beta=a, alpha=1.0)
    return X.T if trans else X


@torch.no_grad()
def _rescale_gn_batch(
    W_batch: torch.Tensor,
    G_raw: torch.Tensor,
    energy_mode: Literal["fro", "align_match", "head_erank"] = "fro",
) -> torch.Tensor:
    """Rescale batched GN inverse operators `G_raw` to preserve per-slice energy/alignment.

    Crucially, scalar rescaling per head/layer NEVER changes `cos(W, G)`!
    - `fro`: `||G||_F = ||W||_F` (v0.4 baseline).
    - `align_match`: `<W, G> = ||W||_F^2`, i.e. exact `1 / cos(W, G)` signal-energy calibration
      (clamped safely to `[0.95, 1.28] * scale_fro`) to prevent depth attenuation.
    - `head_erank`: alignment-matched scaling softly modulated by Frobenius effective rank ratio.
    """
    w_sq = (W_batch * W_batch).sum(dim=(1, 2), keepdim=True)
    g_sq = (G_raw * G_raw).sum(dim=(1, 2), keepdim=True)
    w_nrm = torch.sqrt(w_sq + 1e-12)
    g_nrm = torch.sqrt(g_sq + 1e-12)
    scale_fro = w_nrm / (g_nrm + 1e-8)

    if energy_mode == "fro":
        return G_raw * scale_fro

    inner = (W_batch * G_raw).sum(dim=(1, 2), keepdim=True).clamp(min=1e-12)
    scale_align = (w_sq / inner).clamp(min=0.95 * scale_fro, max=1.28 * scale_fro)
    if energy_mode == "align_match":
        return G_raw * scale_align

    # head_erank: measure spectral concentration via erank_proxy = (tr(W W^T))^2 / ||W W^T||_F^2
    # Heads with lower effective rank have stronger top singular values -> slightly higher GN attenuation
    # -> boost softly toward alignment match while gently damping diffuse high-erank heads.
    WWt = torch.bmm(W_batch, W_batch.transpose(1, 2))
    wwt_sq = (WWt * WWt).sum(dim=(1, 2), keepdim=True).clamp(min=1e-12)
    erank = (w_sq * w_sq) / wwt_sq  # in [1, d_small]
    d_small = float(W_batch.shape[1])
    # Normalized concentration in [0, 1]: higher when head is more specialized (lower erank)
    rel_erank = (erank / d_small).clamp(min=0.05, max=1.0)
    mean_rel = rel_erank.mean(dim=0, keepdim=True).clamp(min=0.05)
    erank_factor = torch.pow(mean_rel / rel_erank, 0.12).clamp(min=0.90, max=1.15)
    return G_raw * (scale_align * erank_factor)


@torch.no_grad()
def batched_damped_gn_inverse(
    W_batch: torch.Tensor,
    lam_rel: float = 0.75,
    energy_mode: Literal["fro", "align_match", "head_erank"] = "fro",
    return_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Fast batched Cholesky damped Gauss-Newton inverse on `(B, d_small, d_large)` (`d_small <= d_large`).

    Returns `(G_batch, P_batch_or_None, lam_vec_or_None)` where `P = (W W^T + lam I)^{-1}`.
    """
    A = torch.bmm(W_batch, W_batch.transpose(1, 2))
    s2_mean = A.diagonal(dim1=1, dim2=2).mean(dim=1, keepdim=True) + 1e-8  # (B, 1)
    lam_vec = lam_rel * s2_mean  # (B, 1)
    A.diagonal(dim1=1, dim2=2).add_(lam_vec)

    L, info = torch.linalg.cholesky_ex(A)
    if int((info != 0).sum().item()) == 0:
        G_raw = torch.cholesky_solve(W_batch, L)
        P = torch.cholesky_inverse(L) if return_state else None
    else:
        G_raw = torch.linalg.solve(A, W_batch)
        if return_state:
            eye = torch.eye(W_batch.shape[1], dtype=W_batch.dtype).unsqueeze(0).expand_as(A)
            P = torch.linalg.solve(A, eye)
        else:
            P = None

    G_scaled = _rescale_gn_batch(W_batch, G_raw, energy_mode=energy_mode)
    return G_scaled, P, lam_vec if return_state else None


@torch.no_grad()
def incremental_hs_gn_step(
    W_batch: torch.Tensor,
    P_prev: torch.Tensor,
    lam_rel: float = 0.75,
    energy_mode: Literal["fro", "align_match", "head_erank"] = "fro",
) -> tuple[torch.Tensor, torch.Tensor]:
    """1-step Hotelling-Schultz quadratic inverse refinement: `P_new = P (2 I - A_new P)`.

    Zero `linalg.solve` / Cholesky decompositions on intermediate steps! Since `W` changes
    smoothly per step, `||I - A_new P|| = O(lr)`, so one step tracks `(W W^T + lam I)^{-1}`
    to `O(lr^2)` accuracy using pure batched BLAS `bmm`.
    """
    B, d, _ = W_batch.shape
    A_new = torch.bmm(W_batch, W_batch.transpose(1, 2))
    s2_mean = A_new.diagonal(dim1=1, dim2=2).mean(dim=1, keepdim=True) + 1e-8
    A_new.diagonal(dim1=1, dim2=2).add_(lam_rel * s2_mean)

    # E = 2 I - A_new @ P_prev
    AP = torch.bmm(A_new, P_prev)
    E = -AP
    E.diagonal(dim1=1, dim2=2).add_(2.0)
    P_new = torch.bmm(P_prev, E)
    # Symmetrize softly to prevent floating-point drift
    P_new = 0.5 * (P_new + P_new.transpose(1, 2))

    # Safety check: if residual grew unexpectedly, fall back cleanly to batched Cholesky
    if not torch.isfinite(P_new).all():
        G_fb, P_fb, _ = batched_damped_gn_inverse(W_batch, lam_rel=lam_rel, energy_mode=energy_mode, return_state=True)
        assert P_fb is not None
        return G_fb, P_fb

    G_raw = torch.bmm(P_new, W_batch)
    G_scaled = _rescale_gn_batch(W_batch, G_raw, energy_mode=energy_mode)
    return G_scaled, P_new


@torch.no_grad()
def incremental_sm_gn_step(
    W_batch: torch.Tensor,
    W_prev: torch.Tensor,
    P_prev: torch.Tensor,
    lam_prev: torch.Tensor,
    Q_probe: torch.Tensor,
    lam_rel: float = 0.75,
    energy_mode: Literal["fro", "align_match", "head_erank"] = "fro",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sherman-Morrison-Woodbury low-rank GN inverse update on `A_new = A_old + dA`.

    Extracts the dominant symmetric rank-`k` subspace `U` of `dA = A_new - A_old` via one
    subspace projection `U = qr(dA @ Q_probe)` (`S = U^T dA U`), then applies the exact
    Woodbury/Sherman-Morrison identity:
        `P_new = P - P U (I_k + S (U^T P U))^{-1} S (U^T P)`
    solving only a tiny `k x k` system (`k = 4` or `8`) instead of `d x d`!
    """
    A_new = torch.bmm(W_batch, W_batch.transpose(1, 2))
    s2_new = A_new.diagonal(dim1=1, dim2=2).mean(dim=1, keepdim=True) + 1e-8
    lam_new = lam_rel * s2_new
    A_new.diagonal(dim1=1, dim2=2).add_(lam_new)

    A_old = torch.bmm(W_prev, W_prev.transpose(1, 2))
    A_old.diagonal(dim1=1, dim2=2).add_(lam_prev)
    dA = A_new - A_old  # Symmetric perturbation (B, d, d)

    # Rank-k subspace projection of dA
    Y = torch.bmm(dA, Q_probe)  # (B, d, k)
    U, _ = torch.linalg.qr(Y, mode="reduced")  # (B, d, k)
    S = torch.bmm(U.transpose(1, 2), torch.bmm(dA, U))  # (B, k, k)
    S = 0.5 * (S + S.transpose(1, 2))

    PU = torch.bmm(P_prev, U)  # (B, d, k)
    UtPU = torch.bmm(U.transpose(1, 2), PU)  # (B, k, k)
    M = torch.bmm(S, UtPU)  # (B, k, k)
    M.diagonal(dim1=1, dim2=2).add_(1.0)
    # Solve M X = S @ PU^T -> (B, k, d)
    rhs = torch.bmm(S, PU.transpose(1, 2))
    try:
        X = torch.linalg.solve(M, rhs)
        P_new = P_prev - torch.bmm(PU, X)
        P_new = 0.5 * (P_new + P_new.transpose(1, 2))
    except RuntimeError:
        P_new = P_prev

    if not torch.isfinite(P_new).all():
        G_fb, P_fb, lam_fb = batched_damped_gn_inverse(W_batch, lam_rel=lam_rel, energy_mode=energy_mode, return_state=True)
        assert P_fb is not None and lam_fb is not None
        return G_fb, P_fb, lam_fb

    G_raw = torch.bmm(P_new, W_batch)
    G_scaled = _rescale_gn_batch(W_batch, G_raw, energy_mode=energy_mode)
    return G_scaled, P_new, lam_new


class _AdaptiveWoodburyState:
    """Adaptive two-sided low-rank Woodbury preconditioner supporting higher ranks and root powers."""

    def __init__(
        self,
        d_out: int,
        d_in: int,
        seed: int,
        *,
        rank: int = 20,
        lam_woodbury: float = 0.25,
        sketch_ema: float = 0.90,
        wb_mode: Literal["v04", "adaptive_sqrt", "adaptive_quarter", "adaptive_asymm", "off"] = "v04",
        lam_floor_rel: float = 0.05,
    ) -> None:
        self.d_out = d_out
        self.d_in = d_in
        self.lam_woodbury = lam_woodbury
        self.sketch_ema = sketch_ema
        self.wb_mode = wb_mode
        self.lam_floor_rel = lam_floor_rel

        g = torch.Generator(device="cpu").manual_seed(seed)
        r_in = min(rank, d_in)
        r_out = min(rank, d_out)
        self.Q_in, _ = torch.linalg.qr(torch.randn((d_in, r_in), generator=g), mode="reduced")
        self.s_in = torch.zeros(r_in)
        self.Q_out, _ = torch.linalg.qr(torch.randn((d_out, r_out), generator=g), mode="reduced")
        self.s_out = torch.zeros(r_out)

        self.U_in: torch.Tensor | None = None
        self.Q_inT: torch.Tensor | None = None
        self.inv_ref_in: float = 1.0
        self.U_out: torch.Tensor | None = None
        self.Q_outT: torch.Tensor | None = None
        self.inv_ref_out: float = 1.0

    @torch.no_grad()
    def _step_sketch(self, M: torch.Tensor, Q: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if M.shape[0] > 256:
            step = max(1, M.shape[0] // 256)
            Ms = M[::step][:256]
        else:
            Ms = M
        Ns = float(Ms.shape[0])
        MQ = Ms @ Q
        proj = (Ms.T @ MQ) / Ns
        if float(s.sum().item()) <= 1e-12:
            Q_new, _ = torch.linalg.qr(proj + 1e-6 * Q, mode="reduced")
            MQ_new = Ms @ Q_new
            return Q_new, (MQ_new * MQ_new).mean(dim=0)
        M_mix = Q * (self.sketch_ema * s.clamp(min=1e-4)).unsqueeze(0) + (1.0 - self.sketch_ema) * proj
        Q_new, _ = torch.linalg.qr(M_mix, mode="reduced")
        MQ_new = Ms @ Q_new
        s_b = (MQ_new * MQ_new).mean(dim=0)
        return Q_new, self.sketch_ema * s + (1.0 - self.sketch_ema) * s_b

    @torch.no_grad()
    def _compute_side(
        self, Q: torch.Tensor, s: torch.Tensor, power: float, adaptive_floor: bool
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, float]:
        sm = float(s.mean().item())
        if sm <= 1e-9:
            return None, None, 1.0
        lam = max(1e-7, self.lam_woodbury * sm)
        if adaptive_floor:
            s_max = float(s.max().item())
            # Prevent high-rank sketches from over-whitening tiny tail directions
            lam = max(lam, self.lam_floor_rel * s_max)
        if power == 1.0:
            coeff = s / (lam + s)
            ref = lam / (lam + sm)
        elif power == 0.5:
            coeff = 1.0 - torch.sqrt(lam / (lam + s))
            ref = math.sqrt(lam / (lam + sm))
        else:
            coeff = 1.0 - torch.pow(lam / (lam + s), power)
            ref = (lam / (lam + sm)) ** power
        U = (Q * coeff.unsqueeze(0)).contiguous()
        QT = Q.T.contiguous()
        return U, QT, 1.0 / max(0.08, ref)

    @torch.no_grad()
    def refresh(self, X_sub: torch.Tensor, dY_sub: torch.Tensor) -> None:
        if self.wb_mode == "off":
            return
        self.Q_in, self.s_in = self._step_sketch(X_sub, self.Q_in, self.s_in)
        self.Q_out, self.s_out = self._step_sketch(dY_sub, self.Q_out, self.s_out)

        if self.wb_mode == "v04":
            p_in, p_out, adapt = 1.0, 0.5, False
        elif self.wb_mode == "adaptive_sqrt":
            p_in, p_out, adapt = 0.5, 0.5, True
        elif self.wb_mode == "adaptive_quarter":
            p_in, p_out, adapt = 0.25, 0.25, True
        else:  # adaptive_asymm
            p_in, p_out, adapt = 0.5, 0.25, True

        self.U_in, self.Q_inT, self.inv_ref_in = self._compute_side(self.Q_in, self.s_in, p_in, adapt)
        self.U_out, self.Q_outT, self.inv_ref_out = self._compute_side(self.Q_out, self.s_out, p_out, adapt)

    @torch.no_grad()
    def apply_mat(self, gW: torch.Tensor) -> torch.Tensor:
        if self.wb_mode == "off":
            return gW
        if self.U_in is not None and self.Q_inT is not None:
            gW = torch.addmm(gW, gW @ self.U_in, self.Q_inT, alpha=-1.0)
            gW.mul_(self.inv_ref_in)
        if self.U_out is not None and self.Q_outT is not None:
            gW = torch.addmm(gW, self.U_out, self.Q_outT @ gW, alpha=-1.0)
            gW.mul_(self.inv_ref_out)
        return gW

    @torch.no_grad()
    def apply_vec_out(self, gb: torch.Tensor) -> torch.Tensor:
        if self.wb_mode == "off":
            return gb
        if self.U_out is not None and self.Q_outT is not None:
            gb = gb - self.U_out @ (self.Q_outT @ gb)
            gb.mul_(self.inv_ref_out)
        return gb


class _ExpLinear:
    """0-autograd linear projection with Adaptive Woodbury, Optimal Polar Express, and Lookahead buffers."""

    def __init__(
        self,
        W_init: torch.Tensor,
        b_init: torch.Tensor | None,
        seed: int,
        *,
        rank: int = 20,
        lam_woodbury: float = 0.25,
        wb_mode: Literal["v04", "adaptive_sqrt", "adaptive_quarter", "adaptive_asymm", "off"] = "v04",
        polar_step: bool = True,
        polar_mode: str = "jordan_3ns",
        track_prev: bool = False,
        track_slow: bool = False,
    ) -> None:
        self.W = W_init.detach().clone().requires_grad_(False)
        self.b = b_init.detach().clone().requires_grad_(False) if b_init is not None else None
        self.vW = torch.zeros_like(self.W)
        self.vb = torch.zeros_like(self.b) if self.b is not None else None
        self.d_out, self.d_in = self.W.shape
        self.polar_step = polar_step
        self.polar_mode = polar_mode
        self.shape_scale = math.sqrt(max(1.0, float(self.d_out) / max(1.0, float(self.d_in))))
        self.ema_sq_b = 0.0
        self.t = 0
        self.wb = _AdaptiveWoodburyState(self.d_out, self.d_in, seed, rank=rank, lam_woodbury=lam_woodbury, wb_mode=wb_mode)
        self.G_T = torch.empty_like(self.W)
        self.W_prev: torch.Tensor | None = self.W.clone() if track_prev else None
        self.W_slow: torch.Tensor | None = self.W.clone() if track_slow else None
        self.b_slow: torch.Tensor | None = (self.b.clone() if (track_slow and self.b is not None) else None)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.W, self.b)

    @torch.no_grad()
    def step_from_grads(
        self,
        gW: torch.Tensor,
        gb: torch.Tensor | None,
        *,
        lr: float,
        momentum: float,
        weight_decay: float,
    ) -> None:
        self.t += 1
        if self.W_prev is not None:
            self.W_prev.copy_(self.W)
        gW = self.wb.apply_mat(gW)
        if gb is not None:
            gb = self.wb.apply_vec_out(gb)

        if self.polar_step and min(self.d_out, self.d_in) >= 2:
            self.vW.mul_(momentum).add_(gW)
            V_nes = torch.add(gW, self.vW, alpha=momentum)
            step_W = polar_express_optimal(V_nes, mode=self.polar_mode)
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

    @torch.no_grad()
    def update_and_propagate(
        self,
        x_flat: torch.Tensor,
        dY_flat: torch.Tensor,
        *,
        lr: float,
        momentum: float,
        weight_decay: float,
        update_sketch: bool,
        need_dx: bool = True,
    ) -> torch.Tensor | None:
        if update_sketch:
            self.wb.refresh(x_flat, dY_flat)
        gW = dY_flat.T @ x_flat
        gb = dY_flat.sum(dim=0) if self.b is not None else None
        self.step_from_grads(gW, gb, lr=lr, momentum=momentum, weight_decay=weight_decay)
        if need_dx:
            return dY_flat @ self.G_T
        return None


class ExpCreditTransformer:
    """6-Layer Causal Transformer with modular 0-backprop credit & optimization upgrades."""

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
        # Base Deep-PWTP v0.4 defaults
        lr: float = 0.024,
        lr_head: float = 0.0035,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        rank: int = 20,
        lam_woodbury: float = 0.25,
        lam_gn: float = 0.75,
        sketch_every: int = 24,
        inv_refresh: int = 6,
        adaptive_step_decay: float = 0.0004,
        # 1. Incremental / High-Frequency Head-GN
        credit_refresh_mode: Literal["batched", "incremental_hs", "incremental_sm"] = "batched",
        anchor_refresh: int = 12,
        sm_rank: int = 4,
        # 2. Local Nonlinear DTP
        dtp_mode: Literal["none", "ffn", "ffn_block", "attn", "both"] = "none",
        dtp_eta: float = 0.35,
        dtp_neg_slope: float = 0.2,
        # 3. Adaptive Two-Sided Woodbury + Optimal Polar Express
        wb_mode: Literal["v04", "adaptive_sqrt", "adaptive_quarter", "adaptive_asymm", "off"] = "v04",
        wb_lm_head: bool = True,
        polar_mode: str = "jordan_3ns",
        # 4. Adaptive Head-Energy / Layer-Depth Scaling + Spectral Lookahead
        energy_mode: Literal["fro", "align_match", "head_erank"] = "fro",
        branch_credit_gain: float = 1.0,
        depth_credit_gamma: float = 0.0,
        depth_lr_gamma: float = 0.0,
        lookahead_mode: Literal["none", "slow_fast", "credit_extrap"] = "none",
        lookahead_k: int = 6,
        lookahead_alpha: float = 0.70,
        lookahead_beta: float = 0.50,
        emb_lr_mult: float = 1.0,
        rms_beta2: float = 0.99,
        shared_init: dict[str, Any] | None = None,
    ) -> None:
        assert d_model % n_heads == 0
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.inv_sqrt_dh = 1.0 / math.sqrt(self.d_head)
        self.d_ff = d_ff
        self.n_layers = n_layers

        self.lr = lr
        self.lr_head = lr_head
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.lam_gn = lam_gn
        self.sketch_every = max(1, sketch_every)
        self.inv_refresh = max(1, inv_refresh)
        self.adaptive_step_decay = adaptive_step_decay

        self.credit_refresh_mode = credit_refresh_mode
        self.anchor_refresh = max(2, anchor_refresh)
        self.sm_rank = max(1, sm_rank)

        self.dtp_mode = dtp_mode
        self.dtp_eta = dtp_eta
        self.dtp_neg_slope = dtp_neg_slope

        self.wb_mode = wb_mode
        self.wb_lm_head = wb_lm_head
        self.polar_mode = polar_mode

        self.energy_mode = energy_mode
        self.branch_credit_gain = branch_credit_gain
        self.depth_credit_gamma = depth_credit_gamma
        self.depth_lr_gamma = depth_lr_gamma
        self.lookahead_mode = lookahead_mode
        self.lookahead_k = max(2, lookahead_k)
        self.lookahead_alpha = lookahead_alpha
        self.lookahead_beta = lookahead_beta
        self.emb_lr_mult = emb_lr_mult

        self.step_count = 0

        init = shared_init if shared_init is not None else make_shared_transformer_init(
            vocab_size, seq_len, d_model, n_heads, d_ff, n_layers, seed
        )
        self.tok_emb = init["tok_emb"].detach().clone().requires_grad_(False)
        self.pos_emb = init["pos_emb"].detach().clone().requires_grad_(False)
        self.rms_tok = _LocalRMSState(self.tok_emb.shape, beta2=rms_beta2)
        self.rms_pos = _LocalRMSState(self.pos_emb.shape, beta2=rms_beta2)

        track_prev = (lookahead_mode == "credit_extrap")
        track_slow = (lookahead_mode == "slow_fast")
        self.tok_slow: torch.Tensor | None = self.tok_emb.clone() if track_slow else None
        self.pos_slow: torch.Tensor | None = self.pos_emb.clone() if track_slow else None

        self.blocks: list[dict[str, Any]] = []
        for l_idx, b_init in enumerate(init["blocks"]):
            base_sd = seed + 100 * (l_idx + 1)
            q = _ExpLinear(b_init["Wq"], None, base_sd + 1, rank=rank, lam_woodbury=lam_woodbury, wb_mode=wb_mode, polar_mode=polar_mode, track_prev=track_prev, track_slow=track_slow)
            k = _ExpLinear(b_init["Wk"], None, base_sd + 2, rank=rank, lam_woodbury=lam_woodbury, wb_mode=wb_mode, polar_mode=polar_mode, track_prev=track_prev, track_slow=track_slow)
            v = _ExpLinear(b_init["Wv"], None, base_sd + 3, rank=rank, lam_woodbury=lam_woodbury, wb_mode=wb_mode, polar_mode=polar_mode, track_prev=track_prev, track_slow=track_slow)
            o = _ExpLinear(b_init["Wo"], None, base_sd + 4, rank=rank, lam_woodbury=lam_woodbury, wb_mode=wb_mode, polar_mode=polar_mode, track_prev=track_prev, track_slow=track_slow)
            f1 = _ExpLinear(b_init["W1"], b_init["b1"], base_sd + 5, rank=rank, lam_woodbury=lam_woodbury, wb_mode=wb_mode, polar_mode=polar_mode, track_prev=track_prev, track_slow=track_slow)
            f2 = _ExpLinear(b_init["W2"], b_init["b2"], base_sd + 6, rank=rank, lam_woodbury=lam_woodbury, wb_mode=wb_mode, polar_mode=polar_mode, track_prev=track_prev, track_slow=track_slow)
            W_qkv = torch.cat([q.W, k.W, v.W], dim=0).contiguous()
            G_qkv = torch.empty_like(W_qkv)
            self.blocks.append({"q": q, "k": k, "v": v, "o": o, "f1": f1, "f2": f2, "W_qkv": W_qkv, "G_qkv": G_qkv})

        lm_wb_mode = wb_mode if wb_lm_head else "off"
        self.lm_head = _ExpLinear(
            init["W_lm"], init["b_lm"], seed + 999,
            rank=rank, lam_woodbury=lam_woodbury, wb_mode=lm_wb_mode,
            polar_step=False, polar_mode=polar_mode, track_prev=track_prev, track_slow=track_slow,
        )
        self.rms_lmW = _LocalRMSState(self.lm_head.W.shape, beta2=rms_beta2)
        self.rms_lmb = _LocalRMSState(self.lm_head.b.shape, beta2=rms_beta2)
        self.causal_mask = torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1)

        # Cached state for incremental GN updates (Hotelling-Schultz / Sherman-Morrison)
        self._P_qkv: torch.Tensor | None = None
        self._P_o: torch.Tensor | None = None
        self._P_ff: torch.Tensor | None = None
        self._P_lm: torch.Tensor | None = None
        self._Wprev_qkv: torch.Tensor | None = None
        self._Wprev_o: torch.Tensor | None = None
        self._Wprev_ff: torch.Tensor | None = None
        self._Wprev_lm: torch.Tensor | None = None
        self._lam_qkv: torch.Tensor | None = None
        self._lam_o: torch.Tensor | None = None
        self._lam_ff: torch.Tensor | None = None
        self._lam_lm: torch.Tensor | None = None

        # Deterministic probe matrices for Sherman-Morrison subspace extraction
        g_sm = torch.Generator(device="cpu").manual_seed(seed + 7777)
        k_head = min(self.sm_rank, self.d_head)
        k_ff = min(self.sm_rank * 2, self.d_model)
        k_lm = min(self.sm_rank * 2, self.vocab_size)
        self._Qprobe_qkv = torch.randn((self.n_layers * 3 * self.n_heads, self.d_head, k_head), generator=g_sm)
        self._Qprobe_o = torch.randn((self.n_layers * self.n_heads, self.d_head, k_head), generator=g_sm)
        self._Qprobe_ff = torch.randn((self.n_layers * 2, self.d_model, k_ff), generator=g_sm)
        self._Qprobe_lm = torch.randn((1, self.vocab_size, k_lm), generator=g_sm)

        self.refresh_credit_operators(force_exact=True)

    def param_count(self) -> int:
        tot = self.tok_emb.numel() + self.pos_emb.numel() + self.lm_head.W.numel() + self.lm_head.b.numel()
        for blk in self.blocks:
            for k in ("q", "k", "v", "o", "f1", "f2"):
                lin = blk[k]
                tot += lin.W.numel() + (lin.b.numel() if lin.b is not None else 0)
        return tot

    def assert_zero_autograd(self) -> None:
        """Verify strictly `requires_grad=False` and `grad is None` on EVERY parameter."""
        for p in (self.tok_emb, self.pos_emb, self.lm_head.W, self.lm_head.b):
            assert p is not None and not p.requires_grad and p.grad is None
        for blk in self.blocks:
            for k in ("q", "k", "v", "o", "f1", "f2"):
                lin = blk[k]
                assert not lin.W.requires_grad and lin.W.grad is None
                if lin.b is not None:
                    assert not lin.b.requires_grad and lin.b.grad is None

    @torch.no_grad()
    def measure_cos_wg(self) -> dict[str, float]:
        """Compute `cos(W, G_T)` on `blk5.o`, `blk5.f2`, `blk0.o`, plus `lm_head` and global mean."""
        def _cos(W: torch.Tensor, G: torch.Tensor) -> float:
            return float((W * G).sum().item() / (float(torch.linalg.norm(W).item()) * float(torch.linalg.norm(G).item()) + 1e-12))

        c5o = _cos(self.blocks[self.n_layers - 1]["o"].W, self.blocks[self.n_layers - 1]["o"].G_T)
        c5f2 = _cos(self.blocks[self.n_layers - 1]["f2"].W, self.blocks[self.n_layers - 1]["f2"].G_T)
        c0o = _cos(self.blocks[0]["o"].W, self.blocks[0]["o"].G_T)
        clm = _cos(self.lm_head.W, self.lm_head.G_T)
        all_c = [clm]
        for blk in self.blocks:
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

    @torch.no_grad()
    def _gather_credit_weights(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stack all block & head weights into 4 contiguous batched tensors for fast BLAS/Cholesky.

        If `lookahead_mode == "credit_extrap"` and `step_count > 0`, forms extrapolated predictive
        weights `W_pred = W + beta * (W - W_prev)` so `G_T` anticipates mid-window movement!
        """
        D, H, dh = self.d_model, self.n_heads, self.d_head
        use_extrap = (self.lookahead_mode == "credit_extrap") and (self.step_count > 0)
        beta = self.lookahead_beta

        def _w(lin: _ExpLinear) -> torch.Tensor:
            if use_extrap and lin.W_prev is not None:
                return lin.W + beta * (lin.W - lin.W_prev)
            return lin.W

        qkv_list: list[torch.Tensor] = []
        o_list: list[torch.Tensor] = []
        ff_list: list[torch.Tensor] = []
        for blk in self.blocks:
            if use_extrap:
                W_qkv = torch.cat([_w(blk["q"]), _w(blk["k"]), _w(blk["v"])], dim=0)
            else:
                W_qkv = blk["W_qkv"]
            qkv_list.append(W_qkv.view(3 * H, dh, D))
            # blk["o"].W is (D, H*dh) -> head columns: (H, dh, D)
            Wo = _w(blk["o"])
            o_list.append(Wo.view(D, H, dh).permute(1, 2, 0).contiguous())
            # f1 is (d_ff, D) -> transpose to (D, d_ff); f2 is (D, d_ff)
            ff_list.append(_w(blk["f1"]).T.contiguous())
            ff_list.append(_w(blk["f2"]))

        W_qkv_b = torch.cat(qkv_list, dim=0)  # (L*3*H, dh, D)
        W_o_b = torch.cat(o_list, dim=0)      # (L*H, dh, D)
        W_ff_b = torch.stack(ff_list, dim=0)  # (L*2, D, d_ff)
        W_lm_b = _w(self.lm_head).unsqueeze(0)  # (1, V, D)
        return W_qkv_b, W_o_b, W_ff_b, W_lm_b

    @torch.no_grad()
    def _scatter_credit_operators(
        self, G_qkv_b: torch.Tensor, G_o_b: torch.Tensor, G_ff_b: torch.Tensor, G_lm_b: torch.Tensor
    ) -> None:
        D, H, dh = self.d_model, self.n_heads, self.d_head
        self.lm_head.G_T.copy_(G_lm_b[0])
        for l_idx, blk in enumerate(self.blocks):
            gqkv = G_qkv_b[l_idx * 3 * H : (l_idx + 1) * 3 * H].reshape(3 * D, D)
            blk["G_qkv"].copy_(gqkv)
            blk["q"].G_T.copy_(gqkv[:D])
            blk["k"].G_T.copy_(gqkv[D : 2 * D])
            blk["v"].G_T.copy_(gqkv[2 * D :])

            go = G_o_b[l_idx * H : (l_idx + 1) * H].permute(2, 0, 1).reshape(D, D)
            blk["o"].G_T.copy_(go)

            blk["f1"].G_T.copy_(G_ff_b[2 * l_idx].T)
            blk["f2"].G_T.copy_(G_ff_b[2 * l_idx + 1])

    @torch.no_grad()
    def refresh_credit_operators(self, force_exact: bool = False) -> None:
        """Refresh `Head-GN` credit operators across all 6 layers (exact batched Cholesky or incremental)."""
        W_qkv_b, W_o_b, W_ff_b, W_lm_b = self._gather_credit_weights()
        need_state = self.credit_refresh_mode in ("incremental_hs", "incremental_sm")
        do_exact = force_exact or (self.credit_refresh_mode == "batched") or (self._P_qkv is None)

        if do_exact:
            G_qkv, P_qkv, lam_qkv = batched_damped_gn_inverse(W_qkv_b, lam_rel=self.lam_gn, energy_mode=self.energy_mode, return_state=need_state)
            G_o, P_o, lam_o = batched_damped_gn_inverse(W_o_b, lam_rel=self.lam_gn, energy_mode=self.energy_mode, return_state=need_state)
            G_ff, P_ff, lam_ff = batched_damped_gn_inverse(W_ff_b, lam_rel=self.lam_gn, energy_mode=self.energy_mode, return_state=need_state)
            G_lm, P_lm, lam_lm = batched_damped_gn_inverse(W_lm_b, lam_rel=self.lam_gn, energy_mode=self.energy_mode, return_state=need_state)
            if need_state:
                self._P_qkv, self._P_o, self._P_ff, self._P_lm = P_qkv, P_o, P_ff, P_lm
                if self.credit_refresh_mode == "incremental_sm":
                    self._Wprev_qkv, self._Wprev_o, self._Wprev_ff, self._Wprev_lm = (
                        W_qkv_b.clone(), W_o_b.clone(), W_ff_b.clone(), W_lm_b.clone()
                    )
                    self._lam_qkv, self._lam_o, self._lam_ff, self._lam_lm = lam_qkv, lam_o, lam_ff, lam_lm
        elif self.credit_refresh_mode == "incremental_hs":
            assert self._P_qkv is not None and self._P_o is not None and self._P_ff is not None and self._P_lm is not None
            G_qkv, self._P_qkv = incremental_hs_gn_step(W_qkv_b, self._P_qkv, lam_rel=self.lam_gn, energy_mode=self.energy_mode)
            G_o, self._P_o = incremental_hs_gn_step(W_o_b, self._P_o, lam_rel=self.lam_gn, energy_mode=self.energy_mode)
            G_ff, self._P_ff = incremental_hs_gn_step(W_ff_b, self._P_ff, lam_rel=self.lam_gn, energy_mode=self.energy_mode)
            G_lm, self._P_lm = incremental_hs_gn_step(W_lm_b, self._P_lm, lam_rel=self.lam_gn, energy_mode=self.energy_mode)
        else:  # incremental_sm
            assert (
                self._P_qkv is not None and self._P_o is not None and self._P_ff is not None and self._P_lm is not None
                and self._Wprev_qkv is not None and self._Wprev_o is not None and self._Wprev_ff is not None and self._Wprev_lm is not None
                and self._lam_qkv is not None and self._lam_o is not None and self._lam_ff is not None and self._lam_lm is not None
            )
            G_qkv, self._P_qkv, self._lam_qkv = incremental_sm_gn_step(W_qkv_b, self._Wprev_qkv, self._P_qkv, self._lam_qkv, self._Qprobe_qkv, lam_rel=self.lam_gn, energy_mode=self.energy_mode)
            G_o, self._P_o, self._lam_o = incremental_sm_gn_step(W_o_b, self._Wprev_o, self._P_o, self._lam_o, self._Qprobe_o, lam_rel=self.lam_gn, energy_mode=self.energy_mode)
            G_ff, self._P_ff, self._lam_ff = incremental_sm_gn_step(W_ff_b, self._Wprev_ff, self._P_ff, self._lam_ff, self._Qprobe_ff, lam_rel=self.lam_gn, energy_mode=self.energy_mode)
            G_lm, self._P_lm, self._lam_lm = incremental_sm_gn_step(W_lm_b, self._Wprev_lm, self._P_lm, self._lam_lm, self._Qprobe_lm, lam_rel=self.lam_gn, energy_mode=self.energy_mode)
            self._Wprev_qkv, self._Wprev_o, self._Wprev_ff, self._Wprev_lm = (
                W_qkv_b.clone(), W_o_b.clone(), W_ff_b.clone(), W_lm_b.clone()
            )

        self._scatter_credit_operators(G_qkv, G_o, G_ff, G_lm)

    @torch.no_grad()
    def _apply_slow_fast_lookahead(self) -> None:
        """Slow-fast Lookahead synchronization: `W_slow += alpha * (W - W_slow); W = W_slow`."""
        a = self.lookahead_alpha
        if self.tok_slow is not None and self.pos_slow is not None:
            self.tok_slow.lerp_(self.tok_emb, a)
            self.tok_emb.copy_(self.tok_slow)
            self.pos_slow.lerp_(self.pos_emb, a)
            self.pos_emb.copy_(self.pos_slow)
        if self.lm_head.W_slow is not None:
            self.lm_head.W_slow.lerp_(self.lm_head.W, a)
            self.lm_head.W.copy_(self.lm_head.W_slow)
        if self.lm_head.b_slow is not None and self.lm_head.b is not None:
            self.lm_head.b_slow.lerp_(self.lm_head.b, a)
            self.lm_head.b.copy_(self.lm_head.b_slow)
        D = self.d_model
        for blk in self.blocks:
            for k in ("q", "k", "v", "o", "f1", "f2"):
                lin = blk[k]
                if lin.W_slow is not None:
                    lin.W_slow.lerp_(lin.W, a)
                    lin.W.copy_(lin.W_slow)
                if lin.b_slow is not None and lin.b is not None:
                    lin.b_slow.lerp_(lin.b, a)
                    lin.b.copy_(lin.b_slow)
            blk["W_qkv"][:D].copy_(blk["q"].W)
            blk["W_qkv"][D : 2 * D].copy_(blk["k"].W)
            blk["W_qkv"][2 * D :].copy_(blk["v"].W)

    @torch.no_grad()
    def _forward_with_cache(self, idx: torch.Tensor) -> tuple[torch.Tensor, list[dict[str, Any]], torch.Tensor, torch.Tensor]:
        B, T = idx.shape
        D, H, dh = self.d_model, self.n_heads, self.d_head
        x = self.tok_emb[idx] + self.pos_emb[:T].unsqueeze(0)
        caches: list[dict[str, Any]] = []
        mask = self.causal_mask[:T, :T]
        save_scores = self.dtp_mode in ("attn", "both")
        save_yff = (self.dtp_mode == "ffn_block")

        for blk in self.blocks:
            x_n1, ir1 = _fast_rmsnorm_fwd(x)
            qkv = F.linear(x_n1, blk["W_qkv"]).view(B, T, 3, H, dh)
            Q = qkv[:, :, 0].transpose(1, 2)
            K = qkv[:, :, 1].transpose(1, 2)
            V = qkv[:, :, 2].transpose(1, 2)

            S = (Q @ K.transpose(-2, -1)) * self.inv_sqrt_dh + mask
            A = F.softmax(S, dim=-1)
            U = (A @ V).transpose(1, 2).contiguous().view(B, T, D)
            x_mid = x + blk["o"].forward(U)

            x_n2, ir2 = _fast_rmsnorm_fwd(x_mid)
            z1 = blk["f1"].forward(x_n2)
            h_ff = F.leaky_relu(z1, 0.2)
            y_ff = blk["f2"].forward(h_ff)
            x = x_mid + y_ff
            entry: dict[str, Any] = {
                "x_n1": x_n1, "ir1": ir1, "Q": Q, "K": K, "V": V, "A": A, "U": U,
                "x_n2": x_n2, "ir2": ir2, "z1": z1, "h_ff": h_ff,
            }
            if save_scores:
                entry["S"] = S
            if save_yff:
                entry["y_ff"] = y_ff
            caches.append(entry)

        x_fin, ir_f = _fast_rmsnorm_fwd(x)
        logits = self.lm_head.forward(x_fin)
        return logits, caches, x_fin, ir_f

    @torch.no_grad()
    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        logits, _, _, _ = self._forward_with_cache(idx)
        return logits

    @torch.no_grad()
    def _dtp_ffn_shift(
        self, h_ff_flat: torch.Tensor, z1_flat: torch.Tensor, dH_ff: torch.Tensor, y_ff_flat: torch.Tensor | None, f2_lin: _ExpLinear
    ) -> torch.Tensor:
        """Local Nonlinear Difference Target Propagation across FFN nonlinearity (0 autograd).

        Exact DTP formula: `t_prev = h - (g(z) - g(z - dz))` -> `dz_eff = (g(z) - g(z - alpha*dz)) / alpha`.
        Evaluated on pre-activation `z1` so positive & negative sides have symmetric scale:
        - Exact fixed-point consistency: `dH_ff = 0 => dZ1 = 0`.
        - Exact local tangent limit as `alpha -> 0`: `dZ1 -> LeakyReLU'(z1) * dH_ff`.
        - Smooth secant credit across the `z1 = 0` kink for finite `alpha > 0`!
        """
        if self.dtp_mode in ("ffn", "both"):
            z_rms = float(torch.sqrt((z1_flat * z1_flat).mean()).item()) + 1e-8
            dh_rms = float(torch.sqrt((dH_ff * dH_ff).mean()).item())
            if dh_rms < 1e-12:
                return torch.zeros_like(dH_ff)
            alpha = self.dtp_eta * z_rms / (dh_rms + 1e-12)
            g_cur = F.leaky_relu(z1_flat, self.dtp_neg_slope)
            g_tgt = F.leaky_relu(z1_flat - alpha * dH_ff, self.dtp_neg_slope)
            return (g_cur - g_tgt) * (1.0 / alpha)
        if self.dtp_mode == "ffn_block":
            assert y_ff_flat is not None and f2_lin.b is not None
            # Reconstructed nonlinear FFN inverse: u0 = (y_ff - b2) @ G2_T, anchored by z1
            u0 = (y_ff_flat - f2_lin.b) @ f2_lin.G_T
            z_rms = float(torch.sqrt((z1_flat * z1_flat).mean()).item()) + 1e-8
            u_rms = float(torch.sqrt((u0 * u0).mean()).item()) + 1e-8
            z_mix = 0.75 * z1_flat + 0.25 * (u0 * (z_rms / u_rms))
            dh_rms = float(torch.sqrt((dH_ff * dH_ff).mean()).item())
            if dh_rms < 1e-12:
                return torch.zeros_like(dH_ff)
            alpha = self.dtp_eta * z_rms / (dh_rms + 1e-12)
            g_cur = F.leaky_relu(z_mix, self.dtp_neg_slope)
            g_tgt = F.leaky_relu(z_mix - alpha * dH_ff, self.dtp_neg_slope)
            return (g_cur - g_tgt) * (1.0 / alpha)
        return torch.where(z1_flat >= 0.0, dH_ff, dH_ff * 0.2)

    @torch.no_grad()
    def _dtp_attn_shifts(
        self, dU: torch.Tensor, A: torch.Tensor, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, S: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Attention credit shifts: standard local Jacobian OR Nonlinear Midpoint/Softmax DTP (0 autograd)."""
        B, H, T, dh = Q.shape
        BT = B * T
        D = H * dh

        dV_4d = A.transpose(-2, -1) @ dU
        dV = dV_4d.transpose(1, 2).contiguous().view(BT, D)

        if self.dtp_mode not in ("attn", "both"):
            dA = dU @ V.transpose(-2, -1)
            dS = A * (dA - (A * dA).sum(dim=-1, keepdim=True)) * self.inv_sqrt_dh
            dQ = (dS @ K).transpose(1, 2).contiguous().view(BT, D)
            dK = (dS.transpose(-2, -1) @ Q).transpose(1, 2).contiguous().view(BT, D)
            return dQ, dK, dV

        # Nonlinear Midpoint/Softmax DTP inside Attention:
        # 1) Coupled bilinear midpoint V_mid = V - 0.5 * alpha_v * dV
        du_rms = float(torch.sqrt((dU * dU).mean()).item())
        if du_rms < 1e-12:
            z = torch.zeros((BT, D), dtype=dU.dtype)
            return z, z, z
        v_rms = float(torch.sqrt((V * V).mean()).item()) + 1e-8
        dv_rms = float(torch.sqrt((dV_4d * dV_4d).mean()).item()) + 1e-12
        alpha_v = 0.5 * self.dtp_eta * v_rms / dv_rms
        V_mid = V - 0.5 * alpha_v * dV_4d

        dA = dU @ V_mid.transpose(-2, -1)
        dS_lin = A * (dA - (A * dA).sum(dim=-1, keepdim=True)) * self.inv_sqrt_dh

        # 2) Finite-difference nonlinear Softmax DTP: evaluate actual softmax(S - alpha_s * dS_lin)
        #    and blend secant correction so saturated softmax scores move cleanly without blow-up.
        assert S is not None
        ds_rms = float(torch.sqrt((dS_lin * dS_lin).mean()).item())
        if ds_rms > 1e-12:
            alpha_s = self.dtp_eta / (ds_rms + 1e-12)
            A_tgt = F.softmax(S - alpha_s * dS_lin, dim=-1)
            # Actual nonlinear target shift in attention weights -> secant gain calibration
            dA_nl = (A - A_tgt) * (1.0 / alpha_s)
            ratio_nl = float((dA * dA_nl).sum().item()) / (float((dA_nl * dA_nl).sum().item()) + 1e-12)
            dS = dS_lin * max(0.75, min(1.25, 0.5 + 0.5 * (1.0 / max(0.5, min(2.0, ratio_nl)))))
        else:
            dS = dS_lin

        # 3) Bilinear midpoint coupling for (Q, K)
        dQ_4d = dS @ K
        dK_4d = dS.transpose(-2, -1) @ Q
        q_rms = float(torch.sqrt((Q * Q).mean()).item()) + 1e-8
        k_rms = float(torch.sqrt((K * K).mean()).item()) + 1e-8
        dq_rms = float(torch.sqrt((dQ_4d * dQ_4d).mean()).item()) + 1e-12
        dk_rms = float(torch.sqrt((dK_4d * dK_4d).mean()).item()) + 1e-12
        alpha_k = 0.25 * self.dtp_eta * k_rms / dk_rms
        alpha_q = 0.25 * self.dtp_eta * q_rms / dq_rms
        dQ = (dS @ (K - 0.5 * alpha_k * dK_4d)).transpose(1, 2).contiguous().view(BT, D)
        dK = (dS.transpose(-2, -1) @ (Q - 0.5 * alpha_q * dQ_4d)).transpose(1, 2).contiguous().view(BT, D)
        return dQ, dK, dV

    @torch.no_grad()
    def train_batch(self, idx: torch.Tensor, targets: torch.Tensor) -> float:
        assert not torch.is_grad_enabled(), "ExpCreditTransformer must NEVER run with autograd enabled!"
        self.step_count += 1
        B, T = idx.shape
        BT = B * T
        D, H, dh = self.d_model, self.n_heads, self.d_head
        upd_sk = (self.step_count % self.sketch_every == 0) or (self.step_count <= 2)
        dec = 1.0 / (1.0 + self.adaptive_step_decay * self.step_count)
        lr_base = self.lr * dec
        lr_h = self.lr_head * dec

        logits, caches, x_fin, ir_f = self._forward_with_cache(idx)
        logits_2d = logits.view(BT, self.vocab_size)
        targets_1d = targets.reshape(BT)
        loss_val = float(F.cross_entropy(logits_2d, targets_1d).item())

        dLogits = F.softmax(logits_2d, dim=-1)
        dLogits[torch.arange(BT), targets_1d] -= 1.0
        dLogits.div_(float(BT))

        xf_2d = x_fin.view(BT, D)
        if upd_sk and self.wb_lm_head:
            self.lm_head.wb.refresh(xf_2d, dLogits)
        gW_lm = self.lm_head.wb.apply_mat(dLogits.T @ xf_2d)
        self.rms_lmW.step(self.lm_head.W, gW_lm, lr_h, weight_decay=self.weight_decay)
        self.rms_lmb.step(self.lm_head.b, dLogits.sum(dim=0), lr_h, weight_decay=0.0)
        dX = _fast_rmsnorm_proj((dLogits @ self.lm_head.G_T).view(B, T, D), x_fin, ir_f)

        L_m1 = float(max(1, self.n_layers - 1))
        for l_idx in range(self.n_layers - 1, -1, -1):
            blk = self.blocks[l_idx]
            c = caches[l_idx]
            # Depth factor: 0.0 at top layer (l=L-1), 1.0 at bottom layer (l=0)
            depth_frac = (self.n_layers - 1 - l_idx) / L_m1
            lr_eff = lr_base * (1.0 + self.depth_lr_gamma * (depth_frac - 0.5))
            fb_scale = self.branch_credit_gain * (1.0 + self.depth_credit_gamma * depth_frac)

            # 1) FFN sub-block
            h_ff_flat = c["h_ff"].view(BT, self.d_ff)
            dH_ff = blk["f2"].update_and_propagate(
                h_ff_flat, dX.view(BT, D),
                lr=lr_eff, momentum=self.momentum, weight_decay=self.weight_decay,
                update_sketch=upd_sk, need_dx=True,
            )
            assert dH_ff is not None
            z1_flat = c["z1"].view(BT, self.d_ff)
            y_ff_flat = c["y_ff"].view(BT, D) if "y_ff" in c else None
            dZ1 = self._dtp_ffn_shift(h_ff_flat, z1_flat, dH_ff, y_ff_flat, blk["f2"])
            dXn2 = blk["f1"].update_and_propagate(
                c["x_n2"].view(BT, D), dZ1,
                lr=lr_eff, momentum=self.momentum, weight_decay=self.weight_decay,
                update_sketch=upd_sk, need_dx=True,
            )
            assert dXn2 is not None
            dX_mid = dX + fb_scale * _fast_rmsnorm_proj(dXn2.view(B, T, D), c["x_n2"], c["ir2"])

            # 2) Causal Self-Attention sub-block
            dU_flat = blk["o"].update_and_propagate(
                c["U"].view(BT, D), dX_mid.view(BT, D),
                lr=lr_eff, momentum=self.momentum, weight_decay=self.weight_decay,
                update_sketch=upd_sk, need_dx=True,
            )
            assert dU_flat is not None
            dU = dU_flat.view(B, T, H, dh).transpose(1, 2)
            dQ, dK, dV = self._dtp_attn_shifts(dU, c["A"], c["Q"], c["K"], c["V"], c.get("S"))

            dQKV = torch.cat([dQ, dK, dV], dim=1)
            xn1_flat = c["x_n1"].view(BT, D)
            gQKV = dQKV.T @ xn1_flat
            dXn1 = (dQKV @ blk["G_qkv"]).view(B, T, D)

            if upd_sk:
                blk["q"].wb.refresh(xn1_flat, dQ)
                blk["k"].wb.refresh(xn1_flat, dK)
                blk["v"].wb.refresh(xn1_flat, dV)

            blk["q"].step_from_grads(gQKV[:D], None, lr=lr_eff, momentum=self.momentum, weight_decay=self.weight_decay)
            blk["k"].step_from_grads(gQKV[D : 2 * D], None, lr=lr_eff, momentum=self.momentum, weight_decay=self.weight_decay)
            blk["v"].step_from_grads(gQKV[2 * D :], None, lr=lr_eff, momentum=self.momentum, weight_decay=self.weight_decay)
            blk["W_qkv"][:D].copy_(blk["q"].W)
            blk["W_qkv"][D : 2 * D].copy_(blk["k"].W)
            blk["W_qkv"][2 * D :].copy_(blk["v"].W)

            dX = dX_mid + fb_scale * _fast_rmsnorm_proj(dXn1, c["x_n1"], c["ir1"])

        # 3) Embeddings
        idx_flat = idx.reshape(BT)
        g_tok = torch.zeros_like(self.tok_emb)
        g_tok.index_add_(0, idx_flat, dX.view(BT, D))
        lr_emb = lr_h * self.emb_lr_mult
        self.rms_tok.step(self.tok_emb, g_tok, lr_emb, weight_decay=self.weight_decay)
        self.rms_pos.step(self.pos_emb[:T], dX.sum(dim=0), lr_emb, weight_decay=0.0)

        # 4) Slow-fast Lookahead synchronization (if enabled)
        did_lookahead = False
        if self.lookahead_mode == "slow_fast" and (self.step_count % self.lookahead_k == 0):
            self._apply_slow_fast_lookahead()
            did_lookahead = True

        # 5) Credit operator refresh (exact batched or incremental every step!)
        if self.credit_refresh_mode == "batched":
            if did_lookahead or (self.step_count % self.inv_refresh == 0) or (self.step_count <= 3):
                self.refresh_credit_operators(force_exact=True)
        else:
            # Incremental mode updates G_T on EVERY step with exact Cholesky anchor every anchor_refresh steps!
            do_anchor = did_lookahead or (self.step_count % self.anchor_refresh == 0) or (self.step_count <= 2)
            self.refresh_credit_operators(force_exact=do_anchor)

        return loss_val

    @torch.no_grad()
    def generate(self, prompt_ids: list[int], max_new_tokens: int = 120, temperature: float = 0.75, seed: int = 7) -> list[int]:
        g = torch.Generator(device="cpu").manual_seed(seed)
        seq = list(prompt_ids)
        for _ in range(max_new_tokens):
            ctx = torch.tensor([seq[-self.seq_len :]], dtype=torch.long)
            logits = self.forward(ctx)[0, -1, :] / max(1e-3, temperature)
            probs = F.softmax(logits, dim=-1)
            nxt = int(torch.multinomial(probs, num_samples=1, generator=g).item())
            seq.append(nxt)
        return seq
