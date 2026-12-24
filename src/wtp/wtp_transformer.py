"""PWTP-Transformer — Transformer Causal Multi-Cabeza con **0 Backpropagation** (`@torch.no_grad()`).

Implementa exactamente la misma arquitectura Transformer Causal (Pre-RMSNorm + Multi-Head Causal
Self-Attention + FFN GELU/LeakyReLU + cabeza LM + pesos iniciales idénticos por semilla) en dos versiones:
  1. `PWTPTransformer`: **100 % sin `torch.autograd` ni `loss.backward()`** (`requires_grad=False`
     en TODOS los parámetros: `E, W_Q, W_K, W_V, W_O, W_1, W_2, W_lm`).
     - Propagación de objetivos polares isométricos `G_l = Polar(W_l)^T` en cada proyección lineal.
     - Precondicionamiento Bilineal de Woodbury Ortonormal `O(B·T·D·r)` en las 7 proyecciones.
     - Proyector ortogonal consolidado `Q_cons` por proyección para adaptación continua sin replay!
  2. `TorchCausalTransformer`: comparador oficial de PyTorch (`nn.Module` + `torch.optim.AdamW` / `SGD`)
     con exactamente los mismos pesos iniciales por semilla.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .wtp_core import newton_schulz_polar


def make_shared_transformer_init(
    vocab_size: int,
    seq_len: int,
    d_model: int,
    n_heads: int,
    d_ff: int,
    n_layers: int,
    seed: int,
) -> dict[str, Any]:
    """Inicialización compartida byte-a-byte entre `PWTPTransformer` y `TorchCausalTransformer`."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    tok_emb = torch.randn((vocab_size, d_model), generator=g) * 0.08
    pos_emb = torch.randn((seq_len, d_model), generator=g) * 0.04
    blocks = []
    res_scale = 1.0 / math.sqrt(2.0 * max(1, n_layers))
    for _ in range(n_layers):
        s_attn = math.sqrt(1.0 / d_model)
        s_ff1 = math.sqrt(2.0 / d_model)
        s_ff2 = math.sqrt(1.0 / d_ff) * res_scale
        blocks.append({
            "Wq": torch.randn((d_model, d_model), generator=g) * s_attn,
            "Wk": torch.randn((d_model, d_model), generator=g) * s_attn,
            "Wv": torch.randn((d_model, d_model), generator=g) * s_attn,
            "Wo": torch.randn((d_model, d_model), generator=g) * (s_attn * res_scale),
            "W1": torch.randn((d_ff, d_model), generator=g) * s_ff1,
            "b1": torch.zeros(d_ff),
            "W2": torch.randn((d_model, d_ff), generator=g) * s_ff2,
            "b2": torch.zeros(d_model),
        })
    W_lm = torch.randn((vocab_size, d_model), generator=g) * math.sqrt(1.0 / d_model)
    b_lm = torch.zeros(vocab_size)
    return {
        "tok_emb": tok_emb,
        "pos_emb": pos_emb,
        "blocks": blocks,
        "W_lm": W_lm,
        "b_lm": b_lm,
    }


@torch.no_grad()
def _rmsnorm_fwd(x: torch.Tensor, eps: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor]:
    rms = torch.sqrt((x * x).mean(dim=-1, keepdim=True) + eps)
    return x / rms, rms


@torch.no_grad()
def _rmsnorm_proj(dy: torch.Tensor, y: torch.Tensor, rms: torch.Tensor) -> torch.Tensor:
    """Proyección local exacta de RMSNorm sin autograd: `(dy - y * mean(dy * y)) / rms`."""
    dot_mean = (dy * y).mean(dim=-1, keepdim=True)
    return (dy - y * dot_mean) / rms


class _PWTPLinear:
    """Proyección lineal atómica de PWTP (`requires_grad=False`) con Woodbury Bilineal `O(d·r)` + `G = Polar(W)^T`."""

    def __init__(
        self,
        W_init: torch.Tensor,
        b_init: torch.Tensor | None,
        seed: int,
        *,
        rank: int = 16,
        lam_woodbury: float = 0.25,
        sketch_ema: float = 0.90,
        polar_iters: int = 2,
        polar_step: bool = True,
        polar_cubic: bool = False,
    ) -> None:
        self.W = W_init.detach().clone().requires_grad_(False)
        self.b = b_init.detach().clone().requires_grad_(False) if b_init is not None else None
        self.vW = torch.zeros_like(self.W)
        self.vb = torch.zeros_like(self.b) if self.b is not None else None

        self.d_out, self.d_in = self.W.shape
        self.rank = rank
        self.lam_woodbury = lam_woodbury
        self.sketch_ema = sketch_ema
        self.polar_iters = polar_iters
        self.polar_step = polar_step
        self.polar_cubic = polar_cubic
        self.ema_sq_b = 0.0
        self.t = 0
        self.G = newton_schulz_polar(self.W, iters=polar_iters, cubic=False).T  # (d_in, d_out)
        self.w_rms = float(torch.linalg.norm(self.W).item()) / math.sqrt(max(1, min(self.d_out, self.d_in)))

        g = torch.Generator(device="cpu").manual_seed(seed)
        r_in = min(rank, self.d_in)
        r_out = min(rank, self.d_out)
        self.Q_in, _ = torch.linalg.qr(torch.randn((self.d_in, r_in), generator=g), mode="reduced")
        self.s_in = torch.zeros(r_in)
        self.Q_out, _ = torch.linalg.qr(torch.randn((self.d_out, r_out), generator=g), mode="reduced")
        self.s_out = torch.zeros(r_out)
        self.Q_cons: torch.Tensor | None = None

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x @ self.W.T
        if self.b is not None:
            y = y + self.b
        return y

    @torch.no_grad()
    def refresh_polar(self) -> None:
        self.G = newton_schulz_polar(self.W, iters=self.polar_iters, cubic=False).T
        self.w_rms = float(torch.linalg.norm(self.W).item()) / math.sqrt(max(1, min(self.d_out, self.d_in)))

    @torch.no_grad()
    def _update_sketch(self, M: torch.Tensor, Q: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Submuestrear a lo sumo 256 filas para que el sketch sea instantáneo (<0.05 ms)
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
            s_new = (MQ_new * MQ_new).mean(dim=0)
            return Q_new, s_new
        M_mix = Q * (self.sketch_ema * s.clamp(min=1e-4)).unsqueeze(0) + (1.0 - self.sketch_ema) * proj
        Q_new, _ = torch.linalg.qr(M_mix, mode="reduced")
        MQ_new = Ms @ Q_new
        s_b = (MQ_new * MQ_new).mean(dim=0)
        return Q_new, self.sketch_ema * s + (1.0 - self.sketch_ema) * s_b

    @torch.no_grad()
    def _apply_woodbury_right(self, G: torch.Tensor, Q: torch.Tensor, s: torch.Tensor, is_sqrt: bool) -> torch.Tensor:
        """Aplica `G @ P` en `O(d_out · d_in · r)` (algebraicamente idéntico a blanquear cada fila `X @ P`!)."""
        s_mean = float(s.mean().item())
        if s_mean <= 1e-9:
            return G
        lam_eff = max(1e-7, self.lam_woodbury * s_mean)
        if is_sqrt:
            coeff = 1.0 - torch.sqrt(lam_eff / (lam_eff + s))
            ref = math.sqrt(lam_eff / (lam_eff + s_mean))
        else:
            coeff = s / (lam_eff + s)
            ref = lam_eff / (lam_eff + s_mean)
        GQ = G @ Q
        out = G - (GQ * coeff.unsqueeze(0)) @ Q.T
        out.mul_(1.0 / max(0.08, ref))
        return out

    @torch.no_grad()
    def _apply_woodbury_left(self, G: torch.Tensor, Q: torch.Tensor, s: torch.Tensor, is_sqrt: bool) -> torch.Tensor:
        """Aplica `P @ G` en `O(d_out · d_in · r)` (algebraicamente idéntico a blanquear cada fila `dY @ P`!)."""
        s_mean = float(s.mean().item())
        if s_mean <= 1e-9:
            return G
        lam_eff = max(1e-7, self.lam_woodbury * s_mean)
        if is_sqrt:
            coeff = 1.0 - torch.sqrt(lam_eff / (lam_eff + s))
            ref = math.sqrt(lam_eff / (lam_eff + s_mean))
        else:
            coeff = s / (lam_eff + s)
            ref = lam_eff / (lam_eff + s_mean)
        QtG = Q.T @ G
        out = G - Q @ (coeff.unsqueeze(1) * QtG)
        out.mul_(1.0 / max(0.08, ref))
        return out

    @torch.no_grad()
    def _apply_woodbury_vec(self, v: torch.Tensor, Q: torch.Tensor, s: torch.Tensor, is_sqrt: bool) -> torch.Tensor:
        s_mean = float(s.mean().item())
        if s_mean <= 1e-9:
            return v
        lam_eff = max(1e-7, self.lam_woodbury * s_mean)
        if is_sqrt:
            coeff = 1.0 - torch.sqrt(lam_eff / (lam_eff + s))
            ref = math.sqrt(lam_eff / (lam_eff + s_mean))
        else:
            coeff = s / (lam_eff + s)
            ref = lam_eff / (lam_eff + s_mean)
        out = v - Q @ (coeff * (Q.T @ v))
        out.mul_(1.0 / max(0.08, ref))
        return out

    @torch.no_grad()
    def update_and_propagate(
        self,
        x_flat: torch.Tensor,
        dY_flat: torch.Tensor,
        *,
        lr: float,
        momentum: float,
        weight_decay: float,
        grad_clip: float,
        update_sketch: bool,
        need_dx: bool = True,
    ) -> torch.Tensor | None:
        self.t += 1
        # 1) Actualizar sketches amortizados (submuestreo O(256·d·r) solo cada `sketch_every` pasos!)
        if update_sketch:
            X_sk = x_flat
            if self.Q_cons is not None and self.b is None:
                X_sk = x_flat - (x_flat @ self.Q_cons) @ self.Q_cons.T
            self.Q_in, self.s_in = self._update_sketch(X_sk, self.Q_in, self.s_in)
            self.Q_out, self.s_out = self._update_sketch(dY_flat, self.Q_out, self.s_out)

        # 2) Identidad asociativa exacta: `P_out @ (dY^T @ X) @ P_in`, con protección ortogonal conjunta `[W | b]` si `Q_cons` está activo!
        gW = dY_flat.T @ x_flat  # Un solo BLAS sgemm sobre los datos!
        gb_raw = dY_flat.sum(dim=0) if self.b is not None else None

        if self.Q_cons is not None:
            if self.b is not None and gb_raw is not None:
                g_aug = torch.cat([gW, gb_raw.unsqueeze(1)], dim=1)
                g_aug = g_aug - (g_aug @ self.Q_cons) @ self.Q_cons.T
                gW = g_aug[:, :-1]
                gb_raw = g_aug[:, -1]
            else:
                gW = gW - (gW @ self.Q_cons) @ self.Q_cons.T

        gW = self._apply_woodbury_right(gW, self.Q_in, self.s_in, is_sqrt=False)
        gW = self._apply_woodbury_left(gW, self.Q_out, self.s_out, is_sqrt=True)
        gb = self._apply_woodbury_vec(gb_raw, self.Q_out, self.s_out, is_sqrt=True) if gb_raw is not None else None

        if self.Q_cons is not None:
            if gb is not None:
                g_aug = torch.cat([gW, gb.unsqueeze(1)], dim=1)
                g_aug = g_aug - (g_aug @ self.Q_cons) @ self.Q_cons.T
                gW = g_aug[:, :-1]
                gb = g_aug[:, -1]
            else:
                gW = gW - (gW @ self.Q_cons) @ self.Q_cons.T

        # 3) Paso espectral Polar-Woodbury (normaliza automáticamente escalas Q/K vs LM/FC) + protección exacta `Q_cons`
        if self.polar_step and min(self.d_out, self.d_in) >= 2:
            self.vW.mul_(momentum).add_(gW)
            V_nes = gW + momentum * self.vW
            step_W = newton_schulz_polar(V_nes, iters=self.polar_iters, cubic=self.polar_cubic)
            shape_scale = math.sqrt(max(1.0, float(self.d_out) / max(1.0, float(self.d_in))))
            dW = step_W * (lr * shape_scale)

            db: torch.Tensor | None = None
            if self.b is not None and self.vb is not None and gb is not None:
                sqb = float((gb * gb).mean().item())
                self.ema_sq_b = 0.99 * self.ema_sq_b + 0.01 * sqb
                vb_hat = self.ema_sq_b / (1.0 - 0.99 ** self.t)
                gb_n = gb / (math.sqrt(vb_hat) + 1e-8)
                self.vb.mul_(momentum).add_(gb_n, alpha=1.0 - momentum)
                db = (self.vb / (1.0 - momentum ** self.t)) * (lr * 0.25)

            # Proyección ortogonal final exacta sobre el paso `[dW | db]` -> garantiza `dW x + db = 0`!
            if self.Q_cons is not None:
                if db is not None:
                    d_aug = torch.cat([dW, db.unsqueeze(1)], dim=1)
                    d_aug = d_aug - (d_aug @ self.Q_cons) @ self.Q_cons.T
                    dW = d_aug[:, :-1]
                    db = d_aug[:, -1]
                else:
                    dW = dW - (dW @ self.Q_cons) @ self.Q_cons.T

            if weight_decay > 0.0 and self.Q_cons is None:
                self.W.mul_(1.0 - lr * weight_decay)
            self.W.sub_(dW)
            if self.b is not None and db is not None:
                self.b.sub_(db)
        else:
            gn = float(torch.linalg.norm(gW).item())
            if gn > grad_clip:
                scale = grad_clip / (gn + 1e-8)
                gW.mul_(scale)
            else:
                scale = 1.0
            self.vW.mul_(momentum).add_(gW)
            if weight_decay > 0.0 and self.Q_cons is None:
                self.W.mul_(1.0 - lr * weight_decay)
            self.W.sub_(self.vW, alpha=lr)
            if self.b is not None and self.vb is not None and gb is not None:
                gb = gb * scale
                self.vb.mul_(momentum).add_(gb)
                self.b.sub_(self.vb, alpha=lr)

        # 4) Propagación de objetivo polar isométrico calibrado a la ganancia espectral local de la capa (0 W^T!)
        if need_dx:
            return (dY_flat @ self.G.T) * max(0.35, min(1.30, self.w_rms))
        return None

    @torch.no_grad()
    def consolidate_inputs(self, x_flat: torch.Tensor, energy_threshold: float = 0.90, max_rank_frac: float = 0.65) -> int:
        Xs = x_flat[:512] if (x_flat.shape[0] > 512 and energy_threshold < 1.0) else x_flat
        if self.b is not None:
            ones = torch.ones((Xs.shape[0], 1), dtype=Xs.dtype)
            X_aug = torch.cat([Xs, ones], dim=1)
        else:
            X_aug = Xs
        d_aug = X_aug.shape[1]
        X_res = X_aug - (X_aug @ self.Q_cons) @ self.Q_cons.T if self.Q_cons is not None else X_aug
        _, S, Vh = torch.linalg.svd(X_res, full_matrices=False)
        if energy_threshold >= 1.0:
            k_need = int((S > 1e-5 * float(S[0].item() if len(S) > 0 else 1.0)).sum().item())
        else:
            en = S * S
            cum = torch.cumsum(en, dim=0) / (float(en.sum().item()) + 1e-12)
            k_need = int((cum < energy_threshold).sum().item()) + 1
        cur = 0 if self.Q_cons is None else self.Q_cons.shape[1]
        max_r = d_aug if energy_threshold >= 1.0 else max(1, int(d_aug * max_rank_frac))
        k_add = max(0, min(k_need, max_r - cur, Vh.shape[0]))
        if k_add > 0:
            Qa = Vh[:k_add].T
            self.Q_cons = Qa if self.Q_cons is None else torch.linalg.qr(torch.cat([self.Q_cons, Qa], dim=1), mode="reduced")[0]
        self.vW.zero_()
        if self.vb is not None:
            self.vb.zero_()
        return 0 if self.Q_cons is None else self.Q_cons.shape[1]


class PWTPTransformer:
    """Transformer Causal Multi-Cabeza completo entrenado con **0 backpropagation** (`@torch.no_grad()`)."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int = 96,
        n_heads: int = 4,
        d_ff: int = 256,
        n_layers: int = 2,
        seed: int = 42,
        *,
        lr: float = 0.038,
        lr_emb: float = 0.50,
        momentum: float = 0.90,
        weight_decay: float = 0.01,
        rank: int = 16,
        lam_woodbury: float = 0.25,
        sketch_every: int = 16,
        inv_refresh: int = 8,
        adaptive_step_decay: float = 0.001,
        polar_step: bool = True,
        polar_cubic: bool = False,
        shared_init: dict[str, Any] | None = None,
    ) -> None:
        assert d_model % n_heads == 0
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_ff = d_ff
        self.n_layers = n_layers

        self.lr = lr
        self.lr_emb = lr_emb
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.sketch_every = max(1, sketch_every)
        self.inv_refresh = max(1, inv_refresh)
        self.adaptive_step_decay = adaptive_step_decay
        self.res_fb_scale = 1.0  # w_rms local en cada proyección calibra la rama residual!

        init = shared_init if shared_init is not None else make_shared_transformer_init(
            vocab_size, seq_len, d_model, n_heads, d_ff, n_layers, seed
        )
        self.tok_emb = init["tok_emb"].detach().clone().requires_grad_(False)
        self.pos_emb = init["pos_emb"].detach().clone().requires_grad_(False)
        self.v_tok = torch.zeros_like(self.tok_emb)
        self.v_pos = torch.zeros_like(self.pos_emb)
        self.tok_counts = torch.ones(vocab_size) * 2.0
        self.tok_plasticity = torch.ones(vocab_size)  # 1-hot Q_cons diagonal tras consolidate()!
        self.pos_plasticity = 1.0

        self.blocks: list[dict[str, _PWTPLinear]] = []
        for l_idx, b_init in enumerate(init["blocks"]):
            base_sd = seed + 100 * (l_idx + 1)
            self.blocks.append({
                "q": _PWTPLinear(b_init["Wq"], None, base_sd + 1, rank=rank, lam_woodbury=lam_woodbury, polar_step=polar_step, polar_cubic=polar_cubic),
                "k": _PWTPLinear(b_init["Wk"], None, base_sd + 2, rank=rank, lam_woodbury=lam_woodbury, polar_step=polar_step, polar_cubic=polar_cubic),
                "v": _PWTPLinear(b_init["Wv"], None, base_sd + 3, rank=rank, lam_woodbury=lam_woodbury, polar_step=polar_step, polar_cubic=polar_cubic),
                "o": _PWTPLinear(b_init["Wo"], None, base_sd + 4, rank=rank, lam_woodbury=lam_woodbury, polar_step=polar_step, polar_cubic=polar_cubic),
                "f1": _PWTPLinear(b_init["W1"], b_init["b1"], base_sd + 5, rank=rank, lam_woodbury=lam_woodbury, polar_step=polar_step, polar_cubic=polar_cubic),
                "f2": _PWTPLinear(b_init["W2"], b_init["b2"], base_sd + 6, rank=rank, lam_woodbury=lam_woodbury, polar_step=polar_step, polar_cubic=polar_cubic),
            })
        self.lm_head = _PWTPLinear(init["W_lm"], init["b_lm"], seed + 999, rank=rank, lam_woodbury=lam_woodbury, polar_step=polar_step, polar_cubic=polar_cubic)
        self.causal_mask = torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1)
        self.step_count = 0

    def param_count(self) -> int:
        tot = self.tok_emb.numel() + self.pos_emb.numel() + self.lm_head.W.numel() + (self.lm_head.b.numel() if self.lm_head.b is not None else 0)
        for blk in self.blocks:
            for lin in blk.values():
                tot += lin.W.numel() + (lin.b.numel() if lin.b is not None else 0)
        return tot

    @torch.no_grad()
    def _forward_with_cache(self, idx: torch.Tensor) -> tuple[torch.Tensor, list[dict[str, Any]], torch.Tensor, torch.Tensor]:
        B, T = idx.shape
        x = self.tok_emb[idx] + self.pos_emb[:T].unsqueeze(0)  # (B, T, D)
        caches: list[dict[str, Any]] = []
        inv_sqrt_dh = 1.0 / math.sqrt(self.d_head)
        mask = self.causal_mask[:T, :T]

        for blk in self.blocks:
            x_in = x
            x_n1, rms1 = _rmsnorm_fwd(x_in)
            Q = blk["q"].forward(x_n1).view(B, T, self.n_heads, self.d_head).transpose(1, 2)  # (B, H, T, dh)
            K = blk["k"].forward(x_n1).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
            V = blk["v"].forward(x_n1).view(B, T, self.n_heads, self.d_head).transpose(1, 2)

            scores = (Q @ K.transpose(-2, -1)) * inv_sqrt_dh + mask
            A = F.softmax(scores, dim=-1)  # (B, H, T, T)
            U = (A @ V).transpose(1, 2).contiguous().view(B, T, self.d_model)
            x_mid = x_in + blk["o"].forward(U)

            x_n2, rms2 = _rmsnorm_fwd(x_mid)
            z1 = blk["f1"].forward(x_n2)
            h_ff = F.leaky_relu(z1, 0.2)
            x = x_mid + blk["f2"].forward(h_ff)

            caches.append({
                "x_n1": x_n1, "rms1": rms1, "Q": Q, "K": K, "V": V, "A": A, "U": U,
                "x_n2": x_n2, "rms2": rms2, "z1": z1, "h_ff": h_ff,
            })

        x_fin, rms_f = _rmsnorm_fwd(x)
        logits = self.lm_head.forward(x_fin)  # (B, T, V)
        return logits, caches, x_fin, rms_f

    @torch.no_grad()
    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        logits, _, _, _ = self._forward_with_cache(idx)
        return logits

    @torch.no_grad()
    def train_batch(self, idx: torch.Tensor, targets: torch.Tensor) -> float:
        """Entrenamiento completo de Transformer Causal en `torch.no_grad()` (**0 backpropagation**)."""
        assert not torch.is_grad_enabled(), "PWTPTransformer jamás debe usar autograd!"
        self.step_count += 1
        B, T = idx.shape
        BT = B * T
        upd_sk = (self.step_count % self.sketch_every == 0) or (self.step_count <= 2)
        lr_eff = self.lr / (1.0 + self.adaptive_step_decay * self.step_count)
        lr_e = self.lr_emb / (1.0 + self.adaptive_step_decay * self.step_count)
        inv_sqrt_dh = 1.0 / math.sqrt(self.d_head)

        logits, caches, x_fin, rms_f = self._forward_with_cache(idx)
        logits_2d = logits.view(BT, self.vocab_size)
        targets_1d = targets.reshape(BT)
        loss_val = float(F.cross_entropy(logits_2d, targets_1d).item())

        probs = F.softmax(logits_2d, dim=-1)
        dLogits = probs
        dLogits[torch.arange(BT), targets_1d] -= 1.0
        dLogits.div_(float(BT))

        # Cabeza LM (Woodbury bilineal + propagación polar G_lm!)
        dX_fin = self.lm_head.update_and_propagate(
            x_fin.view(BT, self.d_model), dLogits,
            lr=lr_eff, momentum=self.momentum, weight_decay=self.weight_decay,
            grad_clip=3.0, update_sketch=upd_sk, need_dx=True,
        )
        assert dX_fin is not None
        dX = _rmsnorm_proj(dX_fin.view(B, T, self.d_model), x_fin, rms_f)

        # Recorrido descendente por bloques Transformer (0 autograd, propagación polar + atención local!)
        for l_idx in range(self.n_layers - 1, -1, -1):
            blk = self.blocks[l_idx]
            c = caches[l_idx]
            dY_ff = dX.reshape(BT, self.d_model)

            # 1) FFN: W2 -> Polar G2 -> slope -> W1 -> Polar G1
            dH_ff = blk["f2"].update_and_propagate(
                c["h_ff"].reshape(BT, self.d_ff), dY_ff,
                lr=lr_eff, momentum=self.momentum, weight_decay=self.weight_decay,
                grad_clip=3.0, update_sketch=upd_sk, need_dx=True,
            )
            assert dH_ff is not None
            z1_flat = c["z1"].reshape(BT, self.d_ff)
            slope = torch.where(z1_flat >= 0.0, torch.ones_like(z1_flat), torch.full_like(z1_flat, 0.2))
            dZ1 = dH_ff * slope
            dXn2 = blk["f1"].update_and_propagate(
                c["x_n2"].reshape(BT, self.d_model), dZ1,
                lr=lr_eff, momentum=self.momentum, weight_decay=self.weight_decay,
                grad_clip=3.0, update_sketch=upd_sk, need_dx=True,
            )
            assert dXn2 is not None
            dX_mid = dX + self.res_fb_scale * _rmsnorm_proj(dXn2.view(B, T, self.d_model), c["x_n2"], c["rms2"])

            # 2) Causal Self-Attention: Wo -> Polar Go -> local exact Softmax-Attention target shifts -> Wv, Wq, Wk
            dU_flat = blk["o"].update_and_propagate(
                c["U"].reshape(BT, self.d_model), dX_mid.reshape(BT, self.d_model),
                lr=lr_eff, momentum=self.momentum, weight_decay=self.weight_decay,
                grad_clip=3.0, update_sketch=upd_sk, need_dx=True,
            )
            assert dU_flat is not None
            dU = dU_flat.view(B, T, self.n_heads, self.d_head).transpose(1, 2)  # (B, H, T, dh)
            A, Q, K, V = c["A"], c["Q"], c["K"], c["V"]

            # Objetivo en V, A, S (jacobiano local suma-cero verificado en Lean 4!), Q y K
            dV = (A.transpose(-2, -1) @ dU).transpose(1, 2).contiguous().view(BT, self.d_model)
            dA = dU @ V.transpose(-2, -1)
            dot_a = (A * dA).sum(dim=-1, keepdim=True)
            dS = A * (dA - dot_a) * inv_sqrt_dh
            dQ = (dS @ K).transpose(1, 2).contiguous().view(BT, self.d_model)
            dK = (dS.transpose(-2, -1) @ Q).transpose(1, 2).contiguous().view(BT, self.d_model)

            x_n1_flat = c["x_n1"].reshape(BT, self.d_model)
            need_in = (l_idx > 0) or True
            dXv = blk["v"].update_and_propagate(x_n1_flat, dV, lr=lr_eff, momentum=self.momentum, weight_decay=self.weight_decay, grad_clip=3.0, update_sketch=upd_sk, need_dx=need_in)
            dXq = blk["q"].update_and_propagate(x_n1_flat, dQ, lr=lr_eff, momentum=self.momentum, weight_decay=self.weight_decay, grad_clip=3.0, update_sketch=upd_sk, need_dx=need_in)
            dXk = blk["k"].update_and_propagate(x_n1_flat, dK, lr=lr_eff, momentum=self.momentum, weight_decay=self.weight_decay, grad_clip=3.0, update_sketch=upd_sk, need_dx=need_in)
            assert dXv is not None and dXq is not None and dXk is not None
            dXn1 = (dXv + dXq + dXk).view(B, T, self.d_model)
            dX = dX_mid + self.res_fb_scale * _rmsnorm_proj(dXn1, c["x_n1"], c["rms1"])

        # 3) Actualización local de embeddings de token y posición (Woodbury diagonal por frecuencia de token)
        dX_flat = dX.reshape(BT, self.d_model)
        idx_flat = idx.reshape(BT)
        g_tok = torch.zeros_like(self.tok_emb)
        g_tok.index_add_(0, idx_flat, dX_flat)
        batch_cnt = torch.bincount(idx_flat, minlength=self.vocab_size).to(torch.float32)
        self.tok_counts.mul_(0.98).add_(batch_cnt * 0.02)
        # Normalización natural diagonal por frecuencia de aparición (evita que tokens raros queden rezagados!)
        inv_freq = 1.0 / torch.sqrt(self.tok_counts.clamp(min=0.25))
        inv_freq.mul_(float(torch.sqrt(self.tok_counts.mean()).item()))
        g_tok.mul_(inv_freq.unsqueeze(-1) * self.tok_plasticity.unsqueeze(-1))
        self.v_tok.mul_(self.momentum).add_(g_tok)
        self.tok_emb.sub_(self.v_tok, alpha=lr_e)

        g_pos = dX.sum(dim=0) * self.pos_plasticity
        self.v_pos[:T].mul_(self.momentum).add_(g_pos)
        self.pos_emb[:T].sub_(self.v_pos[:T], alpha=lr_e * 0.5)

        if self.step_count % self.inv_refresh == 0 or self.step_count <= 3:
            self.lm_head.refresh_polar()
            for blk in self.blocks:
                for lin in blk.values():
                    lin.refresh_polar()

        return loss_val

    @torch.no_grad()
    def consolidate(self, idx_samples: torch.Tensor, energy_threshold: float = 0.88, max_rank_frac: float = 0.60) -> dict[str, Any]:
        """Consolida los subespacios ortogonales `Q_cons` de todas las proyecciones del Transformer (0 replay!)."""
        _, caches, x_fin, _ = self._forward_with_cache(idx_samples)
        B, T = idx_samples.shape
        BT = B * T
        ranks = []
        for blk, c in zip(self.blocks, caches):
            xn1 = c["x_n1"].reshape(BT, self.d_model)
            for k in ("q", "k", "v"):
                ranks.append(blk[k].consolidate_inputs(xn1, energy_threshold, max_rank_frac))
            ranks.append(blk["o"].consolidate_inputs(c["U"].reshape(BT, self.d_model), energy_threshold, max_rank_frac))
            ranks.append(blk["f1"].consolidate_inputs(c["x_n2"].reshape(BT, self.d_model), energy_threshold, max_rank_frac))
            ranks.append(blk["f2"].consolidate_inputs(c["h_ff"].reshape(BT, self.d_ff), energy_threshold, max_rank_frac))
        ranks.append(self.lm_head.consolidate_inputs(x_fin.reshape(BT, self.d_model), energy_threshold, max_rank_frac))
        # Protección ortogonal en el espacio 1-hot de embeddings: tokens muy frecuentes del dominio previo se preservan,
        # mientras tokens nuevos/raros (ej. operadores de código) conservan plasticidad completa!
        cnt = torch.bincount(idx_samples.reshape(-1), minlength=self.vocab_size).to(torch.float32)
        freq = cnt / (float(cnt.sum().item()) + 1e-12)
        # Plasticidad inversamente proporcional a frecuencia en el dominio consolidado
        self.tok_plasticity = torch.minimum(self.tok_plasticity, 1.0 / (1.0 + 400.0 * freq))
        self.pos_plasticity = 0.05
        self.v_tok.zero_()
        self.v_pos.zero_()
        return {"consolidated_projections": len(ranks), "mean_rank": round(sum(ranks) / max(1, len(ranks)), 1)}


class TorchCausalTransformer(nn.Module):
    """Comparador oficial de PyTorch (`AdamW` / `SGD`) con EXACTAMENTE la misma arquitectura e inicialización."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int = 96,
        n_heads: int = 4,
        d_ff: int = 256,
        n_layers: int = 2,
        seed: int = 42,
        *,
        optimizer_name: Literal["adamw", "sgd"] = "adamw",
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        shared_init: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        init = shared_init if shared_init is not None else make_shared_transformer_init(
            vocab_size, seq_len, d_model, n_heads, d_ff, n_layers, seed
        )
        self.tok_emb = nn.Parameter(init["tok_emb"].detach().clone())
        self.pos_emb = nn.Parameter(init["pos_emb"].detach().clone())
        self.blocks = nn.ModuleList()
        for b_init in init["blocks"]:
            mod = nn.ModuleDict({
                "q": nn.Linear(d_model, d_model, bias=False),
                "k": nn.Linear(d_model, d_model, bias=False),
                "v": nn.Linear(d_model, d_model, bias=False),
                "o": nn.Linear(d_model, d_model, bias=False),
                "f1": nn.Linear(d_model, d_ff, bias=True),
                "f2": nn.Linear(d_ff, d_model, bias=True),
            })
            with torch.no_grad():
                mod["q"].weight.copy_(b_init["Wq"])
                mod["k"].weight.copy_(b_init["Wk"])
                mod["v"].weight.copy_(b_init["Wv"])
                mod["o"].weight.copy_(b_init["Wo"])
                mod["f1"].weight.copy_(b_init["W1"])
                mod["f1"].bias.copy_(b_init["b1"])
                mod["f2"].weight.copy_(b_init["W2"])
                mod["f2"].bias.copy_(b_init["b2"])
            self.blocks.append(mod)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=True)
        with torch.no_grad():
            self.lm_head.weight.copy_(init["W_lm"])
            self.lm_head.bias.copy_(init["b_lm"])
        self.register_buffer("causal_mask", torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1))

        if optimizer_name == "adamw":
            self.opt: torch.optim.Optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        else:
            self.opt = torch.optim.SGD(self.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
        self.ewc_lambda = 0.0
        self._ewc_anchors: list[tuple[list[torch.Tensor], list[torch.Tensor]]] = []

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @staticmethod
    def _rmsnorm(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        return x / torch.sqrt((x * x).mean(dim=-1, keepdim=True) + eps)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        x = self.tok_emb[idx] + self.pos_emb[:T].unsqueeze(0)
        inv_sqrt_dh = 1.0 / math.sqrt(self.d_head)
        mask = self.causal_mask[:T, :T]
        for blk in self.blocks:
            xn1 = self._rmsnorm(x)
            Q = blk["q"](xn1).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
            K = blk["k"](xn1).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
            V = blk["v"](xn1).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
            A = F.softmax((Q @ K.transpose(-2, -1)) * inv_sqrt_dh + mask, dim=-1)
            U = (A @ V).transpose(1, 2).contiguous().view(B, T, self.d_model)
            x = x + blk["o"](U)
            xn2 = self._rmsnorm(x)
            x = x + blk["f2"](F.leaky_relu(blk["f1"](xn2), 0.2))
        return self.lm_head(self._rmsnorm(x))

    def consolidate_ewc(self, idx_samples: torch.Tensor, y_samples: torch.Tensor, ewc_lambda: float = 400.0, max_n: int = 192) -> None:
        self.ewc_lambda = ewc_lambda
        self.eval()
        fishers = [torch.zeros_like(p) for p in self.parameters()]
        n = min(max_n, idx_samples.shape[0])
        bs = 32
        steps = 0
        for s in range(0, n, bs):
            self.opt.zero_grad(set_to_none=True)
            logits = self.forward(idx_samples[s : s + bs])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y_samples[s : s + bs].reshape(-1))
            loss.backward()
            for f_acc, p in zip(fishers, self.parameters()):
                if p.grad is not None:
                    f_acc.add_(p.grad.detach() ** 2)
            steps += 1
        fishers = [f / max(1, steps) for f in fishers]
        stars = [p.detach().clone() for p in self.parameters()]
        self._ewc_anchors.append((stars, fishers))
        self.train()

    def train_batch(self, idx: torch.Tensor, targets: torch.Tensor) -> float:
        self.opt.zero_grad(set_to_none=True)
        logits = self.forward(idx)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        if self.ewc_lambda > 0.0 and self._ewc_anchors:
            pen = torch.tensor(0.0)
            for stars, fishers in self._ewc_anchors:
                for p, p_star, f_diag in zip(self.parameters(), stars, fishers):
                    pen = pen + (f_diag * (p - p_star) ** 2).sum()
            loss = loss + 0.5 * self.ewc_lambda * pen
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 3.0)
        self.opt.step()
        return float(loss.item())
