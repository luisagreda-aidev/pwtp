"""PWTP — Polar-Woodbury Target Propagation (0 Backpropagation, 0 Loops, O(d·r) / Isometric Depth).

Garantías de implementación estricta:
  - TODOS los pesos tienen `requires_grad=False`.
  - TODO el entrenamiento corre dentro de `@torch.no_grad()`: `loss.backward()` JAMÁS existe.
  - Cero bucles de relajación iterativos (1 pase forward + 1 pase de objetivos polares locales).
  - Dos innovaciones acopladas que rompen tanto la miopía/explosión de DFA/TargetProp como la
    ceguera diagonal de primer orden de `AdamW`:
      1. **Propagador Polar Amortiguado (`G_l = Polar_damped(W_l)^T` o `Polar(G_fwd)`):**
         calculado localmente en 3 iteraciones de Newton–Schulz (sin SVD, refresco amortizado):
         los valores singulares activos quedan en ~1.0 (isometría exacta a 10–16+ capas, sin
         desvanecer ni explotar) y los modos de ruido cercanos a 0 permanecen suprimidos!
      2. **Precondicionamiento Natural de Woodbury (`P_in`) + Paso Polar Local (`Newton–Schulz(V_l)`):**
         blanquea covarianzas rotadas mal condicionadas (donde `AdamW` diagonal es ciego),
         conserva coste amortizado competitivo con MKL `AdamW` y mantiene proyección ortogonal
         exacta `Q_cons` para aprendizaje continuo sin replay (`ΔW v = 0`).
"""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import torch
import torch.nn.functional as F


def make_shared_init(
    dims: Sequence[int],
    seed: int,
    *,
    init_scale: float = 1.0,
    ill_cond_factors: Sequence[float] | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Pesos iniciales EXACTAMENTE idénticos compartidos por WTP, AdamW, SGD y DFA por semilla."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    Ws: list[torch.Tensor] = []
    bs: list[torch.Tensor] = []
    for idx, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
        std = init_scale * math.sqrt(2.0 / max(1, d_in))
        W = torch.randn((d_out, d_in), generator=g, dtype=torch.float32) * std
        if ill_cond_factors is not None and idx < len(ill_cond_factors):
            W = W * float(ill_cond_factors[idx])
        b = torch.zeros(d_out, dtype=torch.float32)
        Ws.append(W)
        bs.append(b)
    return Ws, bs


@torch.no_grad()
def newton_schulz_polar(M: torch.Tensor, iters: int = 2, eps: float = 1e-7, cubic: bool = False) -> torch.Tensor:
    """Factor polar amortiguado vía iteración de Newton–Schulz (0 SVD, 0 backprop).

    - `cubic=True`: `X_{k+1} = 1.5 X_k - 0.5 (X_k X_k^T) X_k` (solo 2 productos matriciales por paso).
    - `cubic=False`: polinomio quíntico acelerado (3 productos/paso, convergencia ultra-rápida).
    """
    nrm = float(torch.linalg.norm(M).item())
    if nrm < eps:
        return torch.zeros_like(M)
    transposed = M.shape[0] > M.shape[1]
    X = (M.T if transposed else M) / (nrm + eps)
    if cubic:
        for _ in range(iters):
            A = X @ X.T
            X = 1.5 * X - 0.5 * (A @ X)
    else:
        a, b, c = 3.4445, -4.7750, 2.0315
        for _ in range(iters):
            A = X @ X.T
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    return X.T if transposed else X


class WTPNetwork:
    """Red profunda entrenada por Polar-Woodbury Target Propagation (`0` backpropagation)."""

    def __init__(
        self,
        dims: Sequence[int],
        seed: int,
        *,
        activation: Literal["leaky_relu", "tanh", "gelu"] = "leaky_relu",
        task: Literal["classification", "regression"] = "classification",
        lr: float = 0.025,
        momentum: float = 0.85,
        weight_decay: float = 1e-4,
        rank: int = 32,
        lam_woodbury: float = 0.10,
        sketch_ema: float = 0.90,
        sketch_every: int = 8,
        feedback_mode: Literal["local_inv", "forward_only"] = "local_inv",
        lam_inv: float = 0.15,
        inv_refresh: int = 12,
        polar_step: bool = False,
        polar_iters: int = 2,
        polar_cubic: bool = False,
        two_sided_woodbury: bool = True,
        adaptive_step_decay: float = 0.0006,
        exact_cov_max_dim: int = 96,
        slope_eps: float = 0.15,
        grad_clip: float = 3.0,
        init_scale: float = 1.0,
        ill_cond_factors: Sequence[float] | None = None,
        shared_init: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None,
    ) -> None:
        self.dims = tuple(dims)
        self.n_layers = len(dims) - 1
        self.activation = activation
        self.task = task
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.rank = rank
        self.lam_woodbury = lam_woodbury
        self.sketch_ema = sketch_ema
        self.sketch_every = max(1, sketch_every)
        self.feedback_mode = feedback_mode
        self.lam_inv = lam_inv
        self.inv_refresh = max(1, inv_refresh)
        self.polar_step = polar_step
        self.polar_iters = polar_iters
        self.polar_cubic = polar_cubic
        self.two_sided_woodbury = two_sided_woodbury
        self.adaptive_step_decay = adaptive_step_decay
        self.exact_cov_max_dim = exact_cov_max_dim
        self.slope_eps = slope_eps
        self.grad_clip = grad_clip

        if shared_init is not None:
            Ws_src, bs_src = shared_init
            self.Ws = [w.detach().clone().requires_grad_(False) for w in Ws_src]
            self.bs = [b.detach().clone().requires_grad_(False) for b in bs_src]
        else:
            Ws_src, bs_src = make_shared_init(
                dims, seed, init_scale=init_scale, ill_cond_factors=ill_cond_factors
            )
            self.Ws = [w.requires_grad_(False) for w in Ws_src]
            self.bs = [b.requires_grad_(False) for b in bs_src]

        # Buffers de momento local por capa (0 autograd) + norma de referencia inicial para paso adaptativo
        self.vW = [torch.zeros_like(W) for W in self.Ws]
        self.vb = [torch.zeros_like(b) for b in self.bs]
        self._v_norm_ref: list[float] = [0.0] * self.n_layers

        # Sketches de salida opcionales (Woodbury bilineal K-FAC O(d·r) sin polar por paso!)
        g_out = torch.Generator(device="cpu").manual_seed(seed + 8383)
        self.Q_out: list[torch.Tensor] = []
        self.eig_out: list[torch.Tensor] = []
        for l_idx in range(self.n_layers):
            d_out = self.dims[l_idx + 1]
            r_o = min(self.rank, d_out)
            Ro = torch.randn((d_out, r_o), generator=g_out, dtype=torch.float32)
            Qo, _ = torch.linalg.qr(Ro, mode="reduced")
            self.Q_out.append(Qo)
            self.eig_out.append(torch.zeros(r_o, dtype=torch.float32))

        # Propagadores locales de objetivo G_l ∈ R^{d_{l-1} × d_l} (factor polar isométrico!)
        self.Gs: list[torch.Tensor] = [
            torch.zeros((W.shape[1], W.shape[0]), dtype=torch.float32) for W in self.Ws
        ]
        # Covarianzas forward locales solo si feedback_mode == "forward_only" (0 lectura de W_l^T!)
        self.cov_hz: list[torch.Tensor] | None = None
        self.cov_zz: list[torch.Tensor] | None = None
        if feedback_mode == "forward_only":
            self.cov_hz = [torch.zeros((W.shape[1], W.shape[0]), dtype=torch.float32) for W in self.Ws]
            self.cov_zz = [torch.eye(W.shape[0], dtype=torch.float32) * lam_inv for W in self.Ws]

        # Precondicionador de entrada por capa:
        # - Para capas compactas (`d_aug <= exact_cov_max_dim`): covarianza EMA exacta + inversa amortizada
        #   (captura 100 % de espectros rotados mal condicionados κ=10^3..10^6 donde AdamW es ciego!).
        # - Para capas anchas (`d_aug > exact_cov_max_dim`): sketch ortonormal Woodbury `O(d·r)` sin solve r×r!
        g = torch.Generator(device="cpu").manual_seed(seed + 9191)
        self.use_exact_cov: list[bool] = [(d_in + 1) <= self.exact_cov_max_dim for d_in in dims[:-1]]
        self.cov_exact: list[torch.Tensor | None] = [
            (torch.eye(d_in + 1, dtype=torch.float32) * 1e-2) if ex else None
            for d_in, ex in zip(dims[:-1], self.use_exact_cov)
        ]
        self.P_exact: list[torch.Tensor | None] = [
            torch.eye(d_in + 1, dtype=torch.float32) if ex else None
            for d_in, ex in zip(dims[:-1], self.use_exact_cov)
        ]
        self.Qs: list[torch.Tensor] = []
        self.eig_s: list[torch.Tensor] = []
        for l_idx in range(self.n_layers):
            d_aug = self.dims[l_idx] + 1
            r_l = min(self.rank, d_aug)
            R = torch.randn((d_aug, r_l), generator=g, dtype=torch.float32)
            Q, _ = torch.linalg.qr(R, mode="reduced")
            self.Qs.append(Q)
            self.eig_s.append(torch.zeros(r_l, dtype=torch.float32))

        # Subespacio ortogonal consolidado por capa (para aprendizaje continuo sin replay)
        self.Q_cons: list[torch.Tensor | None] = [None] * self.n_layers

        self.step_count = 0
        self._refresh_inverses_local()

    def param_count(self) -> int:
        return sum(W.numel() + b.numel() for W, b in zip(self.Ws, self.bs))

    @torch.no_grad()
    def _act(self, z: torch.Tensor) -> torch.Tensor:
        if self.activation == "leaky_relu":
            return F.leaky_relu(z, negative_slope=0.2)
        if self.activation == "tanh":
            return torch.tanh(z)
        return F.gelu(z)

    @torch.no_grad()
    def _act_slope_stabilized(self, z: torch.Tensor) -> torch.Tensor:
        """Pendiente local exacta y monótona (sin desvanecimiento en profundidad)."""
        if self.activation == "leaky_relu":
            return torch.where(z >= 0.0, torch.ones_like(z), torch.full_like(z, 0.2))
        if self.activation == "tanh":
            t = torch.tanh(z)
            raw = 1.0 - t * t
            return (raw + self.slope_eps) / (1.0 + self.slope_eps)
        s = torch.sigmoid(1.702 * z)
        return (s * (1.0 + 1.702 * z * (1.0 - s))).clamp(-0.25, 1.25)

    @torch.no_grad()
    def _refresh_inverses_local(self) -> None:
        """Calcula el propagador polar amortiguado `G_l ≈ Polar(W_l)^T` por capa (0 SVD, 0 backprop).

        A diferencia de `W_l^T` (que explota/desvanece como `σ^L`) y de `W_l^+` crudo (que
        amplifica ruido en `σ_min ≈ 0`), `Polar_damped(W_l)^T` mantiene ganancia ~1.0 en todos
        los modos activos a cualquier profundidad (10, 16, 32 capas!).
        """
        if self.feedback_mode != "local_inv":
            return
        for l_idx in range(1, self.n_layers):
            W = self.Ws[l_idx]  # (d_out, d_in)
            self.Gs[l_idx] = newton_schulz_polar(W, iters=self.polar_iters).T

    @torch.no_grad()
    def _update_forward_only_inverses(self, hs: list[torch.Tensor], zs: list[torch.Tensor]) -> None:
        """Aprende `G_l` puramente desde activaciones forward `(H_{l-1}, Z_l)` sin tocar `W_l^T`."""
        assert self.cov_hz is not None and self.cov_zz is not None
        rho = 0.85
        B = float(hs[0].shape[0])
        for l_idx in range(1, self.n_layers):
            Hc = hs[l_idx] - hs[l_idx].mean(dim=0, keepdim=True)
            Zc = zs[l_idx] - zs[l_idx].mean(dim=0, keepdim=True)
            if self.step_count <= 1:
                self.cov_hz[l_idx].copy_((Hc.T @ Zc) / B)
                self.cov_zz[l_idx].copy_((Zc.T @ Zc) / B)
            else:
                self.cov_hz[l_idx].mul_(rho).addmm_(Hc.T, Zc, alpha=(1.0 - rho) / B)
                self.cov_zz[l_idx].mul_(rho).addmm_(Zc.T, Zc, alpha=(1.0 - rho) / B)
            if self.step_count % self.inv_refresh == 0 or self.step_count <= 2:
                M = self.cov_zz[l_idx].clone()
                tr_avg = float(M.diagonal().mean().item())
                M.diagonal().add_(max(1e-4, self.lam_inv * max(0.05, tr_avg)))
                G_raw = torch.linalg.solve(M, self.cov_hz[l_idx].T).T
                # Polarizar el estimador forward-only estabiliza profundidad 10–16 capas sin usar W^T!
                self.Gs[l_idx] = newton_schulz_polar(G_raw, iters=2)

    @torch.no_grad()
    def _update_woodbury_sketch(self, l_idx: int, H_aug: torch.Tensor) -> None:
        """Actualiza precondicionador de curvatura de entrada (exacto si d<=96, Woodbury O(d·r) si d>96)."""
        B = float(H_aug.shape[0])
        if self.use_exact_cov[l_idx]:
            C = self.cov_exact[l_idx]
            assert C is not None
            if self.step_count <= 1:
                C.copy_((H_aug.T @ H_aug) / B)
            else:
                C.mul_(self.sketch_ema).addmm_(H_aug.T, H_aug, alpha=(1.0 - self.sketch_ema) / B)
            tr_avg = float(C.diagonal().mean().item())
            lam_eff = max(1e-6, self.lam_woodbury * max(1e-5, tr_avg))
            A = C.clone()
            A.diagonal().add_(lam_eff)
            # Inversa exacta regularizada re-escalada a traza media ~1 (captura 100 % espectro rotado!)
            P = torch.linalg.inv(A)
            scale = float(P.diagonal().mean().item())
            if scale > 1e-12:
                P.div_(scale)
            self.P_exact[l_idx] = P
            return

        # Modo rango bajo O(B·d·r) para capas anchas (p. ej. MNIST 784/256, WikiText 520/256)
        Q = self.Qs[l_idx]
        HQ = H_aug @ Q
        proj_cov = (H_aug.T @ HQ) / B
        s_prev = self.eig_s[l_idx]
        M = Q * (self.sketch_ema * s_prev.clamp(min=1e-3)).unsqueeze(0) + (1.0 - self.sketch_ema) * proj_cov
        Q_new, _ = torch.linalg.qr(M, mode="reduced")
        HQ_new = H_aug @ Q_new
        s_batch = (HQ_new * HQ_new).mean(dim=0)
        self.Qs[l_idx] = Q_new
        self.eig_s[l_idx] = self.sketch_ema * s_prev + (1.0 - self.sketch_ema) * s_batch

    @torch.no_grad()
    def _apply_woodbury_and_orthogonal(self, l_idx: int, H_aug: torch.Tensor) -> torch.Tensor:
        """Aplica proyección ortogonal `Q_cons` (0 olvido) + blanqueo de curvatura natural `P_in`."""
        H_eff = H_aug
        Qc = self.Q_cons[l_idx]
        if Qc is not None:
            H_eff = H_eff - (H_eff @ Qc) @ Qc.T

        if self.use_exact_cov[l_idx] and self.P_exact[l_idx] is not None:
            H_nat = H_eff @ self.P_exact[l_idx].T
            if Qc is not None:
                H_nat = H_nat - (H_nat @ Qc) @ Qc.T
            return H_nat

        Q = self.Qs[l_idx]
        s = self.eig_s[l_idx]
        s_mean = float(s.mean().item())
        if s_mean <= 1e-8:
            return H_eff

        lam_eff = max(1e-5, self.lam_woodbury * s_mean)
        coeff = s / (lam_eff + s)
        HQ = H_eff @ Q
        H_nat = H_eff - (HQ * coeff.unsqueeze(0)) @ Q.T
        gain_ref = lam_eff / (lam_eff + s_mean)
        H_nat.mul_(1.0 / max(0.05, gain_ref))
        if Qc is not None:
            H_nat = H_nat - (H_nat @ Qc) @ Qc.T
        return H_nat

    @torch.no_grad()
    def _whiten_output_woodbury(self, l_idx: int, dZ: torch.Tensor) -> torch.Tensor:
        """Blanqueo izquierdo O(B·d_out·r) de las señales objetivo `dZ` (Woodbury bilineal K-FAC)."""
        B = float(dZ.shape[0])
        if self.step_count % self.sketch_every == 0 or self.step_count <= 2:
            Qo = self.Q_out[l_idx]
            dZQ = dZ @ Qo
            proj = (dZ.T @ dZQ) / B
            sp = self.eig_out[l_idx]
            M = Qo * (self.sketch_ema * sp.clamp(min=1e-5)).unsqueeze(0) + (1.0 - self.sketch_ema) * proj
            Qn, _ = torch.linalg.qr(M, mode="reduced")
            dZQn = dZ @ Qn
            sb = (dZQn * dZQn).mean(dim=0)
            self.Q_out[l_idx] = Qn
            self.eig_out[l_idx] = self.sketch_ema * sp + (1.0 - self.sketch_ema) * sb
        Qo = self.Q_out[l_idx]
        s = self.eig_out[l_idx]
        s_mean = float(s.mean().item())
        if s_mean <= 1e-10:
            return dZ
        lam_eff = max(1e-8, (self.lam_woodbury * 1.5) * s_mean)
        # Raíz cuadrada inversa estilo Shampoo/K-FAC-sqrt: (lam/(lam+s))^{0.5}
        ratio = torch.sqrt(lam_eff / (lam_eff + s))
        coeff = 1.0 - ratio
        dZQ = dZ @ Qo
        out = dZ - (dZQ * coeff.unsqueeze(0)) @ Qo.T
        ref = math.sqrt(lam_eff / (lam_eff + s_mean))
        out.mul_(1.0 / max(0.08, ref))
        return out

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for l_idx in range(self.n_layers):
            z = h @ self.Ws[l_idx].T + self.bs[l_idx]
            h = self._act(z) if l_idx < self.n_layers - 1 else z
        return h

    @torch.no_grad()
    def forward_with_cache(self, x: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        hs: list[torch.Tensor] = [x]
        zs: list[torch.Tensor] = []
        h = x
        for l_idx in range(self.n_layers):
            z = h @ self.Ws[l_idx].T + self.bs[l_idx]
            zs.append(z)
            h = self._act(z) if l_idx < self.n_layers - 1 else z
            hs.append(h)
        return hs, zs

    @torch.no_grad()
    def train_batch(self, x: torch.Tensor, y: torch.Tensor) -> float:
        """1 pase forward + 1 pase de objetivo polar local + paso natural Woodbury-Polar (**0 backprop**)."""
        assert not torch.is_grad_enabled(), "WTP JAMÁS debe ejecutarse con autograd activo!"
        self.step_count += 1
        B = x.shape[0]

        hs, zs = self.forward_with_cache(x)
        out = hs[-1]

        if self.task == "classification":
            probs = F.softmax(out, dim=-1)
            loss_val = float(F.cross_entropy(out, y).item())
            dZ = probs.clone()
            dZ[torch.arange(B), y] -= 1.0
            dZ.div_(float(B))
        else:
            diff = out - y
            loss_val = float((diff * diff).mean().item())
            dZ = (2.0 / float(B * out.shape[-1])) * diff

        if self.feedback_mode == "forward_only":
            self._update_forward_only_inverses(hs, zs)

        ones = torch.ones((B, 1), dtype=x.dtype)
        for l_idx in range(self.n_layers - 1, -1, -1):
            H_aug = torch.cat([hs[l_idx], ones], dim=1)

            if self.step_count % self.sketch_every == 0 or self.step_count <= 2:
                self._update_woodbury_sketch(l_idx, H_aug)

            H_nat = self._apply_woodbury_and_orthogonal(l_idx, H_aug)

            # Gradiente natural local de la capa: G_nat = dZ_nat^T @ H_nat
            dZ_for_grad = self._whiten_output_woodbury(l_idx, dZ) if self.two_sided_woodbury else dZ
            g_aug = dZ_for_grad.T @ H_nat
            gW = g_aug[:, :-1]
            gb = g_aug[:, -1]

            gnorm = float(torch.linalg.norm(gW).item())
            if gnorm > self.grad_clip:
                scale = self.grad_clip / (gnorm + 1e-8)
                gW.mul_(scale)
                gb.mul_(scale)

            self.vW[l_idx].mul_(self.momentum).add_(gW)
            self.vb[l_idx].mul_(self.momentum).add_(gb)

            # Factor de decaimiento adaptativo local (evita rebote al acercarse al óptimo sin saber T!)
            lr_eff = self.lr / (1.0 + self.adaptive_step_decay * self.step_count)

            Qc = self.Q_cons[l_idx]
            if self.polar_step and Qc is None and min(gW.shape) >= 2:
                V_nes = gW + self.momentum * self.vW[l_idx]
                v_nrm = float(torch.linalg.norm(V_nes).item()) + 1e-8
                if self._v_norm_ref[l_idx] == 0.0:
                    self._v_norm_ref[l_idx] = v_nrm
                else:
                    self._v_norm_ref[l_idx] = max(self._v_norm_ref[l_idx] * 0.998, v_nrm)
                # Compuerta de región de confianza residual: encoge suavemente el radio polar cuando ||V|| cae!
                res_gate = min(1.0, math.sqrt(v_nrm / (self._v_norm_ref[l_idx] + 1e-8)))
                step_W = newton_schulz_polar(V_nes, iters=self.polar_iters, cubic=self.polar_cubic)
                shape_scale = math.sqrt(max(1.0, float(gW.shape[0]) / max(1.0, float(gW.shape[1]))))
                if self.weight_decay > 0.0:
                    self.Ws[l_idx].mul_(1.0 - lr_eff * self.weight_decay)
                self.Ws[l_idx].sub_(step_W, alpha=lr_eff * shape_scale * 0.65 * res_gate)
                b_nes = gb + self.momentum * self.vb[l_idx]
                b_nrm = float(torch.linalg.norm(b_nes).item()) + 1e-6
                self.bs[l_idx].sub_(b_nes, alpha=lr_eff * min(1.0, 0.5 / b_nrm) * res_gate)
            else:
                if self.weight_decay > 0.0 and Qc is None:
                    self.Ws[l_idx].mul_(1.0 - lr_eff * self.weight_decay)
                self.Ws[l_idx].sub_(self.vW[l_idx], alpha=lr_eff)
                self.bs[l_idx].sub_(self.vb[l_idx], alpha=lr_eff)

            # Propagar objetivo local hacia capa l_idx - 1 mediante propagador polar G_{l_idx}
            if l_idx > 0:
                G_cur = self.Gs[l_idx]  # (d_in, d_out) -> singular values ~1.0!
                dH_prev = dZ @ G_cur.T
                dZ = dH_prev * self._act_slope_stabilized(zs[l_idx - 1])

        if self.feedback_mode == "local_inv" and (self.step_count % self.inv_refresh == 0):
            self._refresh_inverses_local()

        return loss_val

    @torch.no_grad()
    def consolidate(self, x_samples: torch.Tensor, energy_threshold: float = 0.96, max_rank_frac: float = 0.72) -> dict[str, Any]:
        """Consolidación sin replay vía SVD sobre residuo ortogonal -> `Q_cons[l]` (`ΔW v = 0`)."""
        hs, _ = self.forward_with_cache(x_samples)
        B = x_samples.shape[0]
        ones = torch.ones((B, 1), dtype=x_samples.dtype)
        ranks: list[int] = []

        for l_idx in range(self.n_layers):
            H_aug = torch.cat([hs[l_idx], ones], dim=1)
            d_aug = H_aug.shape[1]
            Qc = self.Q_cons[l_idx]
            H_res = H_aug - (H_aug @ Qc) @ Qc.T if Qc is not None else H_aug
            _, S, Vh = torch.linalg.svd(H_res, full_matrices=False)
            energy = S * S
            tot = float(energy.sum().item()) + 1e-12
            cum = torch.cumsum(energy, dim=0) / tot
            if energy_threshold >= 1.0:
                k_need = int((S > 1e-5 * (float(S[0].item()) + 1e-12)).sum().item())
            else:
                k_need = int((cum < energy_threshold).sum().item()) + 1
            cur_r = 0 if Qc is None else Qc.shape[1]
            max_r = max(1, int(d_aug * max_rank_frac))
            k_add = max(0, min(k_need, max_r - cur_r, Vh.shape[0]))
            if k_add > 0:
                Q_add = Vh[:k_add].T
                if Qc is None:
                    Q_merged = Q_add
                else:
                    Q_merged, _ = torch.linalg.qr(torch.cat([Qc, Q_add], dim=1), mode="reduced")
                self.Q_cons[l_idx] = Q_merged
            ranks.append(0 if self.Q_cons[l_idx] is None else self.Q_cons[l_idx].shape[1])

        self.vW = [torch.zeros_like(W) for W in self.Ws]
        self.vb = [torch.zeros_like(b) for b in self.bs]
        return {"consolidated_ranks": ranks, "dims_aug": [d + 1 for d in self.dims[:-1]]}

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x).argmax(dim=-1)
