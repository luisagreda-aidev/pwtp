"""Deep-PWTP (`v0.4`) — Arquitecturas Profundas Modernas sin Backpropagation (`0` autograd).

Extiende Turbo-PWTP a profundidad real:
  1. **`DeepPWTPTransformer` (`L = 6..12` capas, `T = 64+`, `> 1,2 M` parámetros):**
     - Propagación de objetivos **Gauss–Newton Amortiguado por Cabeza (`Head-GN`)**:
       para cada cabeza de atención `h = 1..H`, calcula su inversa amortiguada local
       `G_h = (W_h W_h^T + λ_h I)^{-1} W_h` preservando la energía escalar `||W_h||_F` de cada
       cabeza (mantiene especialización entre cabezas + condicionamiento estrictamente acotado en
       profundidad, sin usar `W^T` crudo ni `loss.backward()`!).
     - Woodbury Bilineal Pre-Cacheado `addmm` + Polar Express (`3` iteraciones quínticas) en bloques
       + `LocalRMS` (0 autograd) en embeddings y cabeza LM + muestreo autoregresivo `generate()`.
  2. **`DeepPWTPResNet` (ResNet-8 real de 9 capas `Conv2d` + 3 atajos residuales `1x1` + Channel-RMSNorm
     + Global Average Pooling, `~570 K` parámetros, 0 backpropagation):**
     - Gradiente espacial de pesos vía kernel MKL `F.conv2d(X.transpose(0,1), dY.transpose(0,1))`
       (0 `F.unfold`, 0 `bmm`, 0 autograd!).
     - Crédito de bloque residual por Gauss–Newton Amortiguado local `G_4d` (o Polar) +
       Channel-RMSNorm local exacto + Global Average Pooling sin autograd.
  3. **`TorchResNet8` y `TorchMuonResNet8`:** comparadores oficiales de PyTorch (`AdamW`, `SGD-Mom`
     y `Muon-5NS`) con EXACTAMENTE la misma arquitectura ResNet-8 e inicialización byte-a-byte.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .muon_baseline import OfficialMuonOptimizer
from .turbo_pwtp import (
    _CachedWoodburyState,
    _LocalRMSState,
    _TurboConv2d,
    _TurboLinear,
    _fast_rmsnorm_fwd,
    _fast_rmsnorm_proj,
    polar_express_step,
)
from .wtp_core import newton_schulz_polar
from .wtp_transformer import make_shared_transformer_init


@torch.no_grad()
def damped_gn_inverse(W: torch.Tensor, lam_rel: float = 0.75) -> torch.Tensor:
    """Inversa local amortiguada de Gauss–Newton (Target Propagation de Meulemans, NO `W^T`):
    `G_T = (W W^T + λ I)^{-1} W` re-escalada a la energía Frobenius de `W`.
    Mapeo singular: `f(σ) = c · σ / (σ^2 + λ)` -> suprime ruido `σ→0` y acota modos activos.
    """
    d_out, d_in = W.shape
    if d_out <= d_in:
        A = W @ W.T
        s2_mean = float(A.diagonal().mean().item()) + 1e-8
        A.diagonal().add_(lam_rel * s2_mean)
        G_t = torch.linalg.solve(A, W)
    else:
        A = W.T @ W
        s2_mean = float(A.diagonal().mean().item()) + 1e-8
        A.diagonal().add_(lam_rel * s2_mean)
        G_t = torch.linalg.solve(A, W.T).T
    nrm_w = float(torch.linalg.norm(W).item())
    nrm_g = float(torch.linalg.norm(G_t).item()) + 1e-8
    return (G_t * (nrm_w / nrm_g)).contiguous()


@torch.no_grad()
def head_aware_gn_inverse(W: torch.Tensor, n_heads: int, axis: Literal["rows", "cols"], lam_rel: float = 0.75) -> torch.Tensor:
    """Inversa Gauss–Newton amortiguada POR CABEZA de atención: conserva la energía relativa `||W_h||_F`
    de cada cabeza mientras acota el condicionamiento intra-cabeza a cualquier profundidad `L`!"""
    D = W.shape[0] if axis == "rows" else W.shape[1]
    dh = D // n_heads
    parts: list[torch.Tensor] = []
    for h in range(n_heads):
        Wh = W[h * dh : (h + 1) * dh, :] if axis == "rows" else W[:, h * dh : (h + 1) * dh]
        parts.append(damped_gn_inverse(Wh, lam_rel=lam_rel))
    return torch.cat(parts, dim=0 if axis == "rows" else 1).contiguous()


# =============================================================================
# 1. Deep-PWTP Causal Transformer (`L = 6..12`, Head-GN + Woodbury + 3NS)
# =============================================================================

class DeepPWTPTransformer:
    """Transformer Causal Profundo (`L = 6..12`, `> 1,2 M` params) con **0 Backpropagation** (`@torch.no_grad()`)."""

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
        lr: float = 0.025,
        lr_head: float = 0.0035,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        rank: int = 20,
        lam_woodbury: float = 0.25,
        lam_gn: float = 0.75,
        sketch_every: int = 24,
        inv_refresh: int = 6,
        polar_iters: int = 3,
        adaptive_step_decay: float = 0.0004,
        credit_mode: Literal["head_gn", "polar"] = "head_gn",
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
        self.credit_mode = credit_mode
        self.step_count = 0

        init = shared_init if shared_init is not None else make_shared_transformer_init(
            vocab_size, seq_len, d_model, n_heads, d_ff, n_layers, seed
        )
        self.tok_emb = init["tok_emb"].detach().clone().requires_grad_(False)
        self.pos_emb = init["pos_emb"].detach().clone().requires_grad_(False)
        self.rms_tok = _LocalRMSState(self.tok_emb.shape)
        self.rms_pos = _LocalRMSState(self.pos_emb.shape)

        self.blocks: list[dict[str, Any]] = []
        for l_idx, b_init in enumerate(init["blocks"]):
            base_sd = seed + 100 * (l_idx + 1)
            q = _TurboLinear(b_init["Wq"], None, base_sd + 1, rank=rank, lam_woodbury=lam_woodbury, polar_iters=polar_iters)
            k = _TurboLinear(b_init["Wk"], None, base_sd + 2, rank=rank, lam_woodbury=lam_woodbury, polar_iters=polar_iters)
            v = _TurboLinear(b_init["Wv"], None, base_sd + 3, rank=rank, lam_woodbury=lam_woodbury, polar_iters=polar_iters)
            o = _TurboLinear(b_init["Wo"], None, base_sd + 4, rank=rank, lam_woodbury=lam_woodbury, polar_iters=polar_iters)
            f1 = _TurboLinear(b_init["W1"], b_init["b1"], base_sd + 5, rank=rank, lam_woodbury=lam_woodbury, polar_iters=polar_iters)
            f2 = _TurboLinear(b_init["W2"], b_init["b2"], base_sd + 6, rank=rank, lam_woodbury=lam_woodbury, polar_iters=polar_iters)
            W_qkv = torch.cat([q.W, k.W, v.W], dim=0).contiguous()
            G_qkv = torch.empty_like(W_qkv)
            self.blocks.append({"q": q, "k": k, "v": v, "o": o, "f1": f1, "f2": f2, "W_qkv": W_qkv, "G_qkv": G_qkv})

        self.lm_head = _TurboLinear(init["W_lm"], init["b_lm"], seed + 999, rank=rank, lam_woodbury=lam_woodbury, polar_step=False)
        self.rms_lmW = _LocalRMSState(self.lm_head.W.shape)
        self.rms_lmb = _LocalRMSState(self.lm_head.b.shape)
        self.causal_mask = torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1)
        self.refresh_credit_operators()

    def param_count(self) -> int:
        tot = self.tok_emb.numel() + self.pos_emb.numel() + self.lm_head.W.numel() + self.lm_head.b.numel()
        for blk in self.blocks:
            for k in ("q", "k", "v", "o", "f1", "f2"):
                lin = blk[k]
                tot += lin.W.numel() + (lin.b.numel() if lin.b is not None else 0)
        return tot

    @torch.no_grad()
    def refresh_credit_operators(self) -> None:
        D = self.d_model
        if self.credit_mode == "head_gn":
            self.lm_head.G_T = damped_gn_inverse(self.lm_head.W, lam_rel=self.lam_gn)
            for blk in self.blocks:
                for k in ("q", "k", "v"):
                    blk[k].G_T = head_aware_gn_inverse(blk[k].W, self.n_heads, "rows", lam_rel=self.lam_gn)
                blk["o"].G_T = head_aware_gn_inverse(blk["o"].W, self.n_heads, "cols", lam_rel=self.lam_gn)
                blk["f1"].G_T = damped_gn_inverse(blk["f1"].W, lam_rel=self.lam_gn)
                blk["f2"].G_T = damped_gn_inverse(blk["f2"].W, lam_rel=self.lam_gn)
                blk["G_qkv"][:D].copy_(blk["q"].G_T)
                blk["G_qkv"][D : 2 * D].copy_(blk["k"].G_T)
                blk["G_qkv"][2 * D :].copy_(blk["v"].G_T)
        else:
            self.lm_head.refresh_polar()
            for blk in self.blocks:
                for k in ("q", "k", "v", "o", "f1", "f2"):
                    blk[k].refresh_polar()
                blk["G_qkv"][:D].copy_(blk["q"].G_T)
                blk["G_qkv"][D : 2 * D].copy_(blk["k"].G_T)
                blk["G_qkv"][2 * D :].copy_(blk["v"].G_T)

    @torch.no_grad()
    def _forward_with_cache(self, idx: torch.Tensor) -> tuple[torch.Tensor, list[dict[str, Any]], torch.Tensor, torch.Tensor]:
        B, T = idx.shape
        D, H, dh = self.d_model, self.n_heads, self.d_head
        x = self.tok_emb[idx] + self.pos_emb[:T].unsqueeze(0)
        caches: list[dict[str, Any]] = []
        mask = self.causal_mask[:T, :T]

        for blk in self.blocks:
            x_n1, ir1 = _fast_rmsnorm_fwd(x)
            qkv = F.linear(x_n1, blk["W_qkv"]).view(B, T, 3, H, dh)
            Q = qkv[:, :, 0].transpose(1, 2)
            K = qkv[:, :, 1].transpose(1, 2)
            V = qkv[:, :, 2].transpose(1, 2)

            A = F.softmax((Q @ K.transpose(-2, -1)) * self.inv_sqrt_dh + mask, dim=-1)
            U = (A @ V).transpose(1, 2).contiguous().view(B, T, D)
            x_mid = x + blk["o"].forward(U)

            x_n2, ir2 = _fast_rmsnorm_fwd(x_mid)
            z1 = blk["f1"].forward(x_n2)
            h_ff = F.leaky_relu(z1, 0.2)
            x = x_mid + blk["f2"].forward(h_ff)
            caches.append({
                "x_n1": x_n1, "ir1": ir1, "Q": Q, "K": K, "V": V, "A": A, "U": U,
                "x_n2": x_n2, "ir2": ir2, "z1": z1, "h_ff": h_ff,
            })

        x_fin, ir_f = _fast_rmsnorm_fwd(x)
        logits = self.lm_head.forward(x_fin)
        return logits, caches, x_fin, ir_f

    @torch.no_grad()
    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        logits, _, _, _ = self._forward_with_cache(idx)
        return logits

    @torch.no_grad()
    def train_batch(self, idx: torch.Tensor, targets: torch.Tensor) -> float:
        assert not torch.is_grad_enabled(), "DeepPWTPTransformer jamás debe usar autograd!"
        self.step_count += 1
        B, T = idx.shape
        BT = B * T
        D, H, dh = self.d_model, self.n_heads, self.d_head
        upd_sk = (self.step_count % self.sketch_every == 0) or (self.step_count <= 2)
        dec = 1.0 / (1.0 + self.adaptive_step_decay * self.step_count)
        lr_eff = self.lr * dec
        lr_h = self.lr_head * dec

        logits, caches, x_fin, ir_f = self._forward_with_cache(idx)
        logits_2d = logits.view(BT, self.vocab_size)
        targets_1d = targets.reshape(BT)
        loss_val = float(F.cross_entropy(logits_2d, targets_1d).item())

        dLogits = F.softmax(logits_2d, dim=-1)
        dLogits[torch.arange(BT), targets_1d] -= 1.0
        dLogits.div_(float(BT))

        xf_2d = x_fin.view(BT, D)
        if upd_sk:
            self.lm_head.wb.refresh(xf_2d, dLogits)
        gW_lm = self.lm_head.wb.apply_mat(dLogits.T @ xf_2d)
        self.rms_lmW.step(self.lm_head.W, gW_lm, lr_h, weight_decay=self.weight_decay)
        self.rms_lmb.step(self.lm_head.b, dLogits.sum(dim=0), lr_h, weight_decay=0.0)
        dX = _fast_rmsnorm_proj((dLogits @ self.lm_head.G_T).view(B, T, D), x_fin, ir_f)

        for l_idx in range(self.n_layers - 1, -1, -1):
            blk = self.blocks[l_idx]
            c = caches[l_idx]

            dH_ff = blk["f2"].update_and_propagate(
                c["h_ff"].view(BT, self.d_ff), dX.view(BT, D),
                lr=lr_eff, momentum=self.momentum, weight_decay=self.weight_decay,
                update_sketch=upd_sk, need_dx=True,
            )
            assert dH_ff is not None
            dZ1 = torch.where(c["z1"].view(BT, self.d_ff) >= 0.0, dH_ff, dH_ff * 0.2)
            dXn2 = blk["f1"].update_and_propagate(
                c["x_n2"].view(BT, D), dZ1,
                lr=lr_eff, momentum=self.momentum, weight_decay=self.weight_decay,
                update_sketch=upd_sk, need_dx=True,
            )
            assert dXn2 is not None
            dX_mid = dX + _fast_rmsnorm_proj(dXn2.view(B, T, D), c["x_n2"], c["ir2"])

            dU_flat = blk["o"].update_and_propagate(
                c["U"].view(BT, D), dX_mid.view(BT, D),
                lr=lr_eff, momentum=self.momentum, weight_decay=self.weight_decay,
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

            blk["q"].step_from_grads(gQKV[:D], None, lr=lr_eff, momentum=self.momentum, weight_decay=self.weight_decay)
            blk["k"].step_from_grads(gQKV[D : 2 * D], None, lr=lr_eff, momentum=self.momentum, weight_decay=self.weight_decay)
            blk["v"].step_from_grads(gQKV[2 * D :], None, lr=lr_eff, momentum=self.momentum, weight_decay=self.weight_decay)
            blk["W_qkv"][:D].copy_(blk["q"].W)
            blk["W_qkv"][D : 2 * D].copy_(blk["k"].W)
            blk["W_qkv"][2 * D :].copy_(blk["v"].W)

            dX = dX_mid + _fast_rmsnorm_proj(dXn1, c["x_n1"], c["ir1"])

        idx_flat = idx.reshape(BT)
        g_tok = torch.zeros_like(self.tok_emb)
        g_tok.index_add_(0, idx_flat, dX.view(BT, D))
        self.rms_tok.step(self.tok_emb, g_tok, lr_h, weight_decay=self.weight_decay)
        self.rms_pos.step(self.pos_emb[:T], dX.sum(dim=0), lr_h, weight_decay=0.0)

        if self.step_count % self.inv_refresh == 0 or self.step_count <= 3:
            self.refresh_credit_operators()
        return loss_val

    @torch.no_grad()
    def generate(self, prompt_ids: list[int], max_new_tokens: int = 120, temperature: float = 0.75, seed: int = 7) -> list[int]:
        """Generación autoregresiva de texto desde el Transformer entrenado con 0 backprop."""
        g = torch.Generator(device="cpu").manual_seed(seed)
        seq = list(prompt_ids)
        for _ in range(max_new_tokens):
            ctx = torch.tensor([seq[-self.seq_len :]], dtype=torch.long)
            logits = self.forward(ctx)[0, -1, :] / max(1e-3, temperature)
            probs = F.softmax(logits, dim=-1)
            nxt = int(torch.multinomial(probs, num_samples=1, generator=g).item())
            seq.append(nxt)
        return seq


# =============================================================================
# 2. Deep-PWTP ResNet-8 (9 Conv2d + 3 Skip 1x1 + Channel-RMSNorm + GAP, 0 Backprop)
# =============================================================================

def make_shared_resnet8_init(
    in_channels: int = 3,
    stages: Sequence[int] = (32, 64, 96, 128),
    num_classes: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Inicialización compartida byte-a-byte entre `DeepPWTPResNet`, `TorchResNet8` y `TorchMuonResNet8`."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    c0 = stages[0]
    stem_W = torch.randn((c0, in_channels, 3, 3), generator=g) * math.sqrt(2.0 / (in_channels * 9))
    stem_b = torch.zeros(c0)

    blocks_init: list[dict[str, Any]] = []
    res_scale = 1.0 / math.sqrt(2.0 * len(stages))
    c_prev = c0
    for c_out in stages:
        w1 = torch.randn((c_out, c_prev, 3, 3), generator=g) * math.sqrt(2.0 / (c_prev * 9))
        b1 = torch.zeros(c_out)
        w2 = torch.randn((c_out, c_out, 3, 3), generator=g) * (math.sqrt(2.0 / (c_out * 9)) * res_scale)
        b2 = torch.zeros(c_out)
        skip = None
        if c_out != c_prev:
            ws = torch.randn((c_out, c_prev, 1, 1), generator=g) * math.sqrt(1.0 / c_prev)
            bs = torch.zeros(c_out)
            skip = {"W": ws, "b": bs}
        blocks_init.append({"c1": {"W": w1, "b": b1}, "c2": {"W": w2, "b": b2}, "skip": skip})
        c_prev = c_out

    fc_W = torch.randn((num_classes, c_prev), generator=g) * math.sqrt(1.0 / c_prev)
    fc_b = torch.zeros(num_classes)
    return {"stem": {"W": stem_W, "b": stem_b}, "blocks": blocks_init, "fc": {"W": fc_W, "b": fc_b}}


@torch.no_grad()
def _chan_rmsnorm_fwd(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """RMSNorm por píxel sobre dimensión de canales `C`: `x ∈ (B, C, H, W)` (0 estadísticas de batch!)."""
    inv_rms = torch.rsqrt((x * x).mean(dim=1, keepdim=True) + 1e-5)
    return x * inv_rms, inv_rms


@torch.no_grad()
def _chan_rmsnorm_proj(dy: torch.Tensor, y: torch.Tensor, inv_rms: torch.Tensor) -> torch.Tensor:
    dot_m = (dy * y).mean(dim=1, keepdim=True)
    return (dy - y * dot_m) * inv_rms


class _DeepConvLayer(_TurboConv2d):
    """Extensión de `_TurboConv2d` con soporte para kernel `1x1` (atajos residuales) y crédito Gauss–Newton amortiguado."""

    def __init__(
        self,
        W_init: torch.Tensor,
        b_init: torch.Tensor,
        seed: int,
        *,
        rank: int = 24,
        lam_woodbury: float = 0.22,
        lam_gn: float = 0.75,
        polar_iters: int = 3,
        credit_mode: Literal["gn", "polar"] = "gn",
    ) -> None:
        self.pad = 1 if W_init.shape[2] == 3 else 0
        self.lam_gn = lam_gn
        self.credit_mode = credit_mode
        super().__init__(W_init, b_init, seed, rank=rank, lam_woodbury=lam_woodbury, polar_step=True, polar_iters=polar_iters)

    @torch.no_grad()
    def refresh_polar(self) -> None:
        W_2d = self.W.view(self.c_out, self.d_patch)
        if self.credit_mode == "gn":
            G_2d = damped_gn_inverse(W_2d, lam_rel=self.lam_gn)
        else:
            w_rms = float(torch.linalg.norm(W_2d).item()) / math.sqrt(max(1, min(self.c_out, self.d_patch)))
            G_2d = newton_schulz_polar(W_2d, iters=2, cubic=False) * max(0.35, min(1.40, w_rms))
        self.G_4d = G_2d.view_as(self.W).contiguous()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.W, self.b, stride=1, padding=self.pad)

    @torch.no_grad()
    def update_and_propagate(
        self, x_in: torch.Tensor, dY: torch.Tensor, *, lr: float, momentum: float, weight_decay: float, update_sketch: bool, need_dx: bool = True
    ) -> torch.Tensor | None:
        self.t += 1
        lr_use = lr * self.lr_mult
        if self.kh == 1 and self.kw == 1:
            # Proyección residual 1x1: un solo matmul (C_out, BHW) @ (BHW, C_in) -> instantáneo!
            B, _, H, W_s = dY.shape
            dY_2d = dY.permute(1, 0, 2, 3).reshape(self.c_out, B * H * W_s)
            X_2d = x_in.permute(0, 2, 3, 1).reshape(B * H * W_s, self.c_in)
            gW = dY_2d @ X_2d
            gb = dY_2d.sum(dim=1)
            if update_sketch:
                step_s = max(1, (B * H * W_s) // 256)
                self.wb.refresh(X_2d[::step_s][:256], dY_2d.T[::step_s][:256])
        else:
            gW_4d = F.conv2d(x_in.transpose(0, 1), dY.transpose(0, 1), stride=1, padding=self.pad).transpose(0, 1)
            gW = gW_4d.reshape(self.c_out, self.d_patch)
            gb = dY.sum(dim=(0, 2, 3))
            if update_sketch:
                B, _, H, W_s = dY.shape
                b_sub = min(16, B)
                P_sub = F.unfold(x_in[:b_sub], kernel_size=(self.kh, self.kw), padding=self.pad)
                stride_p = max(1, (H * W_s) // 16)
                X_sk = P_sub[:, :, ::stride_p].transpose(1, 2).reshape(-1, self.d_patch)
                dY_sk = dY[:b_sub].view(b_sub, self.c_out, H * W_s)[:, :, ::stride_p].transpose(1, 2).reshape(-1, self.c_out)
                self.wb.refresh(X_sk, dY_sk)

        gW = self.wb.apply_mat(gW)
        gb = self.wb.apply_vec_out(gb)

        W_2d = self.W.view(self.c_out, self.d_patch)
        self.vW.mul_(momentum).add_(gW)
        V_nes = torch.add(gW, self.vW, alpha=momentum)
        step_W = polar_express_step(V_nes, iters=self.polar_iters)
        if weight_decay > 0.0:
            W_2d.mul_(1.0 - lr_use * weight_decay)
        W_2d.sub_(step_W, alpha=lr_use * self.shape_scale)

        sqb = float((gb * gb).mean().item())
        self.ema_sq_b = 0.99 * self.ema_sq_b + 0.01 * sqb
        vb_hat = self.ema_sq_b / (1.0 - 0.99 ** self.t)
        gb_n = gb * (1.0 / (math.sqrt(vb_hat) + 1e-8))
        self.vb.mul_(momentum).add_(gb_n, alpha=1.0 - momentum)
        self.b.sub_(self.vb, alpha=(lr_use * 0.25) / (1.0 - momentum ** self.t))

        if need_dx:
            if self.kh == 1 and self.kw == 1:
                return F.conv2d(dY, self.G_4d.transpose(0, 1).contiguous(), stride=1, padding=0)
            return F.conv_transpose2d(dY, self.G_4d, stride=1, padding=self.pad)
        return None


class DeepPWTPResNet:
    """ResNet-8 profunda (9 `Conv2d` + 3 atajos `1x1` + Channel-RMSNorm + GAP) con **0 Backpropagation**."""

    def __init__(
        self,
        in_channels: int = 3,
        stages: Sequence[int] = (32, 64, 96, 128),
        num_classes: int = 10,
        seed: int = 42,
        *,
        lr_conv: float = 0.020,
        lr_head: float = 0.004,
        momentum: float = 0.93,
        weight_decay: float = 0.01,
        rank: int = 24,
        lam_woodbury: float = 0.22,
        lam_gn: float = 0.75,
        sketch_every: int = 24,
        inv_refresh: int = 8,
        polar_iters: int = 3,
        adaptive_step_decay: float = 0.0005,
        credit_mode: Literal["gn", "polar"] = "gn",
        shared_init: dict[str, Any] | None = None,
    ) -> None:
        self.lr_conv = lr_conv
        self.lr_head = lr_head
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.lam_gn = lam_gn
        self.sketch_every = max(1, sketch_every)
        self.inv_refresh = max(1, inv_refresh)
        self.adaptive_step_decay = adaptive_step_decay
        self.credit_mode = credit_mode
        self.step_count = 0

        init = shared_init if shared_init is not None else make_shared_resnet8_init(in_channels, stages, num_classes, seed)
        self.stem = _DeepConvLayer(init["stem"]["W"], init["stem"]["b"], seed + 11, rank=rank, lam_woodbury=lam_woodbury, lam_gn=lam_gn, polar_iters=polar_iters, credit_mode=credit_mode)
        self.blocks: list[dict[str, Any]] = []
        for idx_b, b_init in enumerate(init["blocks"]):
            sd_b = seed + 100 * (idx_b + 1)
            c1 = _DeepConvLayer(b_init["c1"]["W"], b_init["c1"]["b"], sd_b + 1, rank=rank, lam_woodbury=lam_woodbury, lam_gn=lam_gn, polar_iters=polar_iters, credit_mode=credit_mode)
            c2 = _DeepConvLayer(b_init["c2"]["W"], b_init["c2"]["b"], sd_b + 2, rank=rank, lam_woodbury=lam_woodbury, lam_gn=lam_gn, polar_iters=polar_iters, credit_mode=credit_mode)
            sk = (
                _DeepConvLayer(b_init["skip"]["W"], b_init["skip"]["b"], sd_b + 3, rank=rank, lam_woodbury=lam_woodbury, lam_gn=lam_gn, polar_iters=polar_iters, credit_mode=credit_mode)
                if b_init["skip"] is not None
                else None
            )
            self.blocks.append({"c1": c1, "c2": c2, "skip": sk})

        self.fc = _TurboLinear(init["fc"]["W"], init["fc"]["b"], seed + 999, rank=rank, lam_woodbury=lam_woodbury, polar_step=False)
        self.fc.G_T = damped_gn_inverse(self.fc.W, lam_rel=lam_gn) if credit_mode == "gn" else self.fc.G_T
        self.rms_fcW = _LocalRMSState(self.fc.W.shape)
        self.rms_fcb = _LocalRMSState(self.fc.b.shape)

    def param_count(self) -> int:
        tot = self.stem.W.numel() + self.stem.b.numel() + self.fc.W.numel() + self.fc.b.numel()
        for blk in self.blocks:
            tot += blk["c1"].W.numel() + blk["c1"].b.numel() + blk["c2"].W.numel() + blk["c2"].b.numel()
            if blk["skip"] is not None:
                tot += blk["skip"].W.numel() + blk["skip"].b.numel()
        return tot

    @torch.no_grad()
    def _forward_with_cache(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
        z_s = self.stem.forward(x)
        n_s, ir_s = _chan_rmsnorm_fwd(z_s)
        h = F.leaky_relu(n_s, 0.2)

        blk_caches: list[dict[str, Any]] = []
        for idx_b, blk in enumerate(self.blocks):
            x_in = h
            z1 = blk["c1"].forward(x_in)
            n1, ir1 = _chan_rmsnorm_fwd(z1)
            a1 = F.leaky_relu(n1, 0.2)
            z2 = blk["c2"].forward(a1)
            n2, ir2 = _chan_rmsnorm_fwd(z2)
            skip_out = blk["skip"].forward(x_in) if blk["skip"] is not None else x_in
            y_res = skip_out + n2
            # Pooling en etapas 0, 1, 2 (32->16->8->4); etapa 3 va a Global Avg Pool!
            if idx_b < len(self.blocks) - 1:
                p_z, p_idx = F.max_pool2d(y_res, kernel_size=2, stride=2, return_indices=True)
                h = F.leaky_relu(p_z, 0.2)
                blk_caches.append({
                    "x_in": x_in, "n1": n1, "ir1": ir1, "a1": a1, "n2": n2, "ir2": ir2,
                    "y_shape": y_res.shape, "p_z": p_z, "p_idx": p_idx, "pooled": True,
                })
            else:
                h_act = F.leaky_relu(y_res, 0.2)
                h = h_act
                blk_caches.append({
                    "x_in": x_in, "n1": n1, "ir1": ir1, "a1": a1, "n2": n2, "ir2": ir2,
                    "y_res": y_res, "pooled": False,
                })

        gap = h.mean(dim=(2, 3))  # Global Average Pooling (B, C_last)
        logits = self.fc.forward(gap)
        return logits, {
            "x_img": x, "n_s": n_s, "ir_s": ir_s, "blk_caches": blk_caches,
            "last_spatial": (h.shape[2], h.shape[3]), "gap": gap,
        }

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self._forward_with_cache(x)
        return logits

    @torch.no_grad()
    def train_batch(self, x: torch.Tensor, y: torch.Tensor) -> float:
        assert not torch.is_grad_enabled(), "DeepPWTPResNet jamás debe usar autograd!"
        self.step_count += 1
        B = x.shape[0]
        upd_sk = (self.step_count % self.sketch_every == 0) or (self.step_count <= 2)
        dec = 1.0 / (1.0 + self.adaptive_step_decay * self.step_count)
        lr_c = self.lr_conv * dec
        lr_h = self.lr_head * dec

        logits, cache = self._forward_with_cache(x)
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
        # Conservación exacta de crédito en Global Average Pooling (verificado en `WTP_Deep.lean`!)
        dH = (dGap * (1.0 / float(H_last * W_last))).unsqueeze(-1).unsqueeze(-1).expand(B, dGap.shape[1], H_last, W_last).contiguous()

        for idx_b in range(len(self.blocks) - 1, -1, -1):
            blk = self.blocks[idx_b]
            c = cache["blk_caches"][idx_b]
            if c["pooled"]:
                dP_z = torch.where(c["p_z"] >= 0.0, dH, dH * 0.2)
                dY_res = F.max_unpool2d(dP_z, c["p_idx"], kernel_size=2, stride=2, output_size=c["y_shape"])
            else:
                dY_res = torch.where(c["y_res"] >= 0.0, dH, dH * 0.2)

            # Rama principal residual: c2 -> Channel-RMSNorm -> LeakyReLU -> c1 -> Channel-RMSNorm
            dZ2 = _chan_rmsnorm_proj(dY_res, c["n2"], c["ir2"])
            dA1 = blk["c2"].update_and_propagate(
                c["a1"], dZ2, lr=lr_c, momentum=self.momentum, weight_decay=self.weight_decay,
                update_sketch=upd_sk, need_dx=True,
            )
            assert dA1 is not None
            dN1 = torch.where(c["n1"] >= 0.0, dA1, dA1 * 0.2)
            dZ1 = _chan_rmsnorm_proj(dN1, c["n1"], c["ir1"])
            dX_main = blk["c1"].update_and_propagate(
                c["x_in"], dZ1, lr=lr_c, momentum=self.momentum, weight_decay=self.weight_decay,
                update_sketch=upd_sk, need_dx=True,
            )
            assert dX_main is not None

            # Rama de atajo residual (identidad o Conv 1x1)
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
        dN_s = torch.where(cache["n_s"] >= 0.0, dH, dH * 0.2)
        dZ_s = _chan_rmsnorm_proj(dN_s, cache["n_s"], cache["ir_s"])
        self.stem.update_and_propagate(
            cache["x_img"], dZ_s, lr=lr_c, momentum=self.momentum, weight_decay=self.weight_decay,
            update_sketch=upd_sk, need_dx=False,
        )

        if self.step_count % self.inv_refresh == 0 or self.step_count <= 3:
            self.fc.G_T = damped_gn_inverse(self.fc.W, lam_rel=self.lam_gn) if self.credit_mode == "gn" else newton_schulz_polar(self.fc.W, iters=2)
            self.stem.refresh_polar()
            for blk in self.blocks:
                blk["c1"].refresh_polar()
                blk["c2"].refresh_polar()
                if blk["skip"] is not None:
                    blk["skip"].refresh_polar()
        return loss_val


class TorchResNet8(nn.Module):
    """Comparador oficial PyTorch (`AdamW` / `SGD-Mom`) con EXACTAMENTE la misma arquitectura ResNet-8 e inicialización."""

    def __init__(
        self,
        in_channels: int = 3,
        stages: Sequence[int] = (32, 64, 96, 128),
        num_classes: int = 10,
        seed: int = 42,
        *,
        optimizer_name: Literal["adamw", "sgd"] = "adamw",
        lr: float = 2e-3,
        weight_decay: float = 1e-2,
        shared_init: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        init = shared_init if shared_init is not None else make_shared_resnet8_init(in_channels, stages, num_classes, seed)
        self.stem = nn.Conv2d(in_channels, stages[0], kernel_size=3, stride=1, padding=1)
        with torch.no_grad():
            self.stem.weight.copy_(init["stem"]["W"])
            self.stem.bias.copy_(init["stem"]["b"])

        self.blocks = nn.ModuleList()
        c_prev = stages[0]
        for c_out, b_init in zip(stages, init["blocks"]):
            md = nn.ModuleDict({
                "c1": nn.Conv2d(c_prev, c_out, kernel_size=3, stride=1, padding=1),
                "c2": nn.Conv2d(c_out, c_out, kernel_size=3, stride=1, padding=1),
            })
            with torch.no_grad():
                md["c1"].weight.copy_(b_init["c1"]["W"])
                md["c1"].bias.copy_(b_init["c1"]["b"])
                md["c2"].weight.copy_(b_init["c2"]["W"])
                md["c2"].bias.copy_(b_init["c2"]["b"])
            if b_init["skip"] is not None:
                sk = nn.Conv2d(c_prev, c_out, kernel_size=1, stride=1, padding=0)
                with torch.no_grad():
                    sk.weight.copy_(b_init["skip"]["W"])
                    sk.bias.copy_(b_init["skip"]["b"])
                md["skip"] = sk
            self.blocks.append(md)
            c_prev = c_out

        self.fc = nn.Linear(c_prev, num_classes)
        with torch.no_grad():
            self.fc.weight.copy_(init["fc"]["W"])
            self.fc.bias.copy_(init["fc"]["b"])

        if optimizer_name == "adamw":
            self.opt: torch.optim.Optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        else:
            self.opt = torch.optim.SGD(self.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @staticmethod
    def _chan_rmsnorm(x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt((x * x).mean(dim=1, keepdim=True) + 1e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.leaky_relu(self._chan_rmsnorm(self.stem(x)), 0.2)
        for idx_b, blk in enumerate(self.blocks):
            a1 = F.leaky_relu(self._chan_rmsnorm(blk["c1"](h)), 0.2)
            n2 = self._chan_rmsnorm(blk["c2"](a1))
            sk = blk["skip"](h) if "skip" in blk else h
            y_res = sk + n2
            if idx_b < len(self.blocks) - 1:
                h = F.leaky_relu(F.max_pool2d(y_res, kernel_size=2, stride=2), 0.2)
            else:
                h = F.leaky_relu(y_res, 0.2)
        return self.fc(h.mean(dim=(2, 3)))

    def train_batch(self, x: torch.Tensor, y: torch.Tensor) -> float:
        self.opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(self.forward(x), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 3.0)
        self.opt.step()
        return float(loss.item())


class TorchMuonResNet8(TorchResNet8):
    """Comparador oficial `Muon-5NS` sobre ResNet-8 (Backprop + 5-iter NS en todas las Conv2d + AdamW en sesgos/FC)."""

    def __init__(
        self,
        in_channels: int = 3,
        stages: Sequence[int] = (32, 64, 96, 128),
        num_classes: int = 10,
        seed: int = 42,
        *,
        lr_muon: float = 0.020,
        lr_adam: float = 3e-3,
        weight_decay: float = 0.01,
        ns_iters: int = 5,
        shared_init: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(in_channels, stages, num_classes, seed, optimizer_name="adamw", lr=lr_adam, weight_decay=weight_decay, shared_init=shared_init)
        muon_p: list[nn.Parameter] = [self.stem.weight]
        adam_p: list[nn.Parameter] = [self.stem.bias, self.fc.weight, self.fc.bias]
        for blk in self.blocks:
            muon_p.extend([blk["c1"].weight, blk["c2"].weight])
            adam_p.extend([blk["c1"].bias, blk["c2"].bias])
            if "skip" in blk:
                muon_p.append(blk["skip"].weight)
                adam_p.append(blk["skip"].bias)
        self.muon_opt = OfficialMuonOptimizer(muon_p, adam_p, lr_muon=lr_muon, lr_adam=lr_adam, weight_decay=weight_decay, ns_iters=ns_iters)

    def train_batch(self, x: torch.Tensor, y: torch.Tensor) -> float:
        self.muon_opt.zero_grad()
        loss = F.cross_entropy(self.forward(x), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 3.0)
        self.muon_opt.step()
        return float(loss.item())
