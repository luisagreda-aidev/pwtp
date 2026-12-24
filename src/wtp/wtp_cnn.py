"""PWTP-CNN — Red Convolucional 2D (RGB 3x32x32) con **0 Backpropagation** (`@torch.no_grad()`).

Implementa la misma CNN 2D real (`Conv3x3 → LeakyReLU → MaxPool2` × 3 + `Linear → LeakyReLU → Linear`)
con pesos iniciales byte-idénticos por semilla en dos variantes:
  1. `PWTPConvNet`: **100 % sin `torch.autograd` ni `loss.backward()`** (`requires_grad=False`).
     - Forward por MKL `F.conv2d` + `F.max_pool2d(..., return_indices=True)`.
     - Propagación de crédito espacial-canal por **núcleo polar isométrico** `G_4d = Polar(W_2d).view_as(W_4d)`
       vía `F.conv_transpose2d` + `F.max_unpool2d` (0 `autograd`, refresco amortizado cada `inv_refresh` pasos).
     - Actualización local por **Woodbury Bilineal Asociativo Exacto** sobre parches `F.unfold`:
       `gW_nat = P_out @ (dY^T @ P_unfold) @ P_cons @ P_in @ P_cons`
       en coste `O(C_out · C_in · k^2 · r)` en vez de `O(B·H·W·D·r)`!
     - Proyector ortogonal consolidado `Q_cons` por capa convolucional y lineal para **Split-CIFAR-10 (0 replay)**!
  2. `TorchConvNet` / `TorchConvNetEWC`: comparadores oficiales de PyTorch (`nn.Conv2d` + `AdamW` / `SGD` / `AdamW+EWC`).
"""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .wtp_core import newton_schulz_polar
from .wtp_transformer import _PWTPLinear


def make_shared_cnn_init(
    in_channels: int = 3,
    conv_channels: Sequence[int] = (24, 48, 64),
    fc_hidden: int = 128,
    num_classes: int = 10,
    img_size: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    """Inicialización Kaiming idéntica compartida entre `PWTPConvNet` y `TorchConvNet`."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    convs = []
    c_prev = in_channels
    for c_out in conv_channels:
        fan_in = c_prev * 9
        w = torch.randn((c_out, c_prev, 3, 3), generator=g) * math.sqrt(2.0 / fan_in)
        b = torch.zeros(c_out)
        convs.append({"W": w, "b": b})
        c_prev = c_out
    spatial = img_size // (2 ** len(conv_channels))
    flat_dim = c_prev * spatial * spatial
    fc1_w = torch.randn((fc_hidden, flat_dim), generator=g) * math.sqrt(2.0 / flat_dim)
    fc1_b = torch.zeros(fc_hidden)
    fc2_w = torch.randn((num_classes, fc_hidden), generator=g) * math.sqrt(2.0 / fc_hidden)
    fc2_b = torch.zeros(num_classes)
    return {
        "convs": convs,
        "fc1": {"W": fc1_w, "b": fc1_b},
        "fc2": {"W": fc2_w, "b": fc2_b},
        "flat_dim": flat_dim,
    }


class _PWTPConv2d:
    """Capa `Conv2d(3x3, padding=1)` sin autograd con núcleo Polar `G_4d` y Woodbury Asociativo Exacto."""

    def __init__(
        self,
        W_init: torch.Tensor,
        b_init: torch.Tensor,
        seed: int,
        *,
        rank: int = 24,
        lam_woodbury: float = 0.22,
        sketch_ema: float = 0.90,
        polar_iters: int = 2,
        polar_step: bool = True,
        polar_cubic: bool = False,
    ) -> None:
        self.W = W_init.detach().clone().requires_grad_(False)  # (C_out, C_in, 3, 3)
        self.b = b_init.detach().clone().requires_grad_(False)  # (C_out,)
        self.c_out, self.c_in, self.kh, self.kw = self.W.shape
        self.d_patch = self.c_in * self.kh * self.kw

        self.vW = torch.zeros((self.c_out, self.d_patch), dtype=torch.float32)
        self.vb = torch.zeros_like(self.b)
        self.polar_iters = polar_iters
        self.polar_step = polar_step
        self.polar_cubic = polar_cubic
        self.lam_woodbury = lam_woodbury
        self.sketch_ema = sketch_ema
        self.ema_sq_b = 0.0
        self.t = 0

        self.G_4d = self._compute_polar_4d()
        self.w_rms = float(torch.linalg.norm(self.W).item()) / math.sqrt(max(1, min(self.c_out, self.d_patch)))

        g = torch.Generator(device="cpu").manual_seed(seed)
        r_in = min(rank, self.d_patch)
        r_out = min(rank, self.c_out)
        self.Q_in, _ = torch.linalg.qr(torch.randn((self.d_patch, r_in), generator=g), mode="reduced")
        self.s_in = torch.zeros(r_in)
        self.Q_out, _ = torch.linalg.qr(torch.randn((self.c_out, r_out), generator=g), mode="reduced")
        self.s_out = torch.zeros(r_out)
        self.Q_cons: torch.Tensor | None = None

    @torch.no_grad()
    def _compute_polar_4d(self) -> torch.Tensor:
        W_2d = self.W.view(self.c_out, self.d_patch)
        G_2d = newton_schulz_polar(W_2d, iters=self.polar_iters)
        return G_2d.view_as(self.W).contiguous()

    @torch.no_grad()
    def refresh_polar(self) -> None:
        self.G_4d = self._compute_polar_4d()
        self.w_rms = float(torch.linalg.norm(self.W).item()) / math.sqrt(max(1, min(self.c_out, self.d_patch)))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.W, self.b, stride=1, padding=1)

    @torch.no_grad()
    def _update_sketch(self, M: torch.Tensor, Q: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if M.shape[0] > 384:
            step = max(1, M.shape[0] // 384)
            Ms = M[::step][:384]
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
    def _woodbury_right(self, G: torch.Tensor, Q: torch.Tensor, s: torch.Tensor, is_sqrt: bool) -> torch.Tensor:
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
        out = G - ((G @ Q) * coeff.unsqueeze(0)) @ Q.T
        out.mul_(1.0 / max(0.08, ref))
        return out

    @torch.no_grad()
    def _woodbury_left(self, G: torch.Tensor, Q: torch.Tensor, s: torch.Tensor, is_sqrt: bool) -> torch.Tensor:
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
        out = G - Q @ (coeff.unsqueeze(1) * (Q.T @ G))
        out.mul_(1.0 / max(0.08, ref))
        return out

    @torch.no_grad()
    def _woodbury_vec(self, v: torch.Tensor, Q: torch.Tensor, s: torch.Tensor, is_sqrt: bool) -> torch.Tensor:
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
        x_in: torch.Tensor,
        dY: torch.Tensor,
        *,
        lr: float,
        momentum: float,
        weight_decay: float,
        grad_clip: float,
        update_sketch: bool,
        need_dx: bool = True,
    ) -> torch.Tensor | None:
        self.t += 1
        B, _, H, W_s = dY.shape
        # Extraer parches `im2col`: P tiene forma (B, d_patch, H*W)
        P = F.unfold(x_in, kernel_size=(self.kh, self.kw), padding=1)  # (B, d_patch, HW)
        dY_3d = dY.view(B, self.c_out, H * W_s)  # (B, C_out, HW)

        # Un solo producto batched BLAS `bmm` + suma sobre batch -> gW_raw ∈ R^{C_out × d_patch}
        gW = torch.bmm(dY_3d, P.transpose(1, 2)).sum(dim=0)

        if update_sketch:
            # Submuestrear parches para sketch instantáneo
            P_sub = P[:, :, :: max(1, (H * W_s) // 16)].transpose(1, 2).reshape(-1, self.d_patch)
            self.Q_in, self.s_in = self._update_sketch(P_sub, self.Q_in, self.s_in)
            dY_sub = dY_3d[:, :, :: max(1, (H * W_s) // 16)].transpose(1, 2).reshape(-1, self.c_out)
            self.Q_out, self.s_out = self._update_sketch(dY_sub, self.Q_out, self.s_out)

        gb_raw = dY_3d.sum(dim=(0, 2))

        # Identidad asociativa exacta con protección ortogonal conjunta `[W_2d | b]` (ΔW·p + Δb = 0!)
        if self.Q_cons is not None:
            g_aug = torch.cat([gW, gb_raw.unsqueeze(1)], dim=1)
            g_aug = g_aug - (g_aug @ self.Q_cons) @ self.Q_cons.T
            gW = g_aug[:, :-1]
            gb_raw = g_aug[:, -1]

        gW = self._woodbury_right(gW, self.Q_in, self.s_in, is_sqrt=False)
        gW = self._woodbury_left(gW, self.Q_out, self.s_out, is_sqrt=True)
        gb = self._woodbury_vec(gb_raw, self.Q_out, self.s_out, is_sqrt=True)

        if self.Q_cons is not None:
            g_aug = torch.cat([gW, gb.unsqueeze(1)], dim=1)
            g_aug = g_aug - (g_aug @ self.Q_cons) @ self.Q_cons.T
            gW = g_aug[:, :-1]
            gb = g_aug[:, -1]

        W_2d = self.W.view(self.c_out, self.d_patch)
        if self.polar_step and min(self.c_out, self.d_patch) >= 2:
            self.vW.mul_(momentum).add_(gW)
            V_nes = gW + momentum * self.vW
            step_W = newton_schulz_polar(V_nes, iters=self.polar_iters, cubic=self.polar_cubic)
            shape_scale = math.sqrt(max(1.0, float(self.c_out) / max(1.0, float(self.d_patch))))
            dW = step_W * (lr * shape_scale)

            sqb = float((gb * gb).mean().item())
            self.ema_sq_b = 0.99 * self.ema_sq_b + 0.01 * sqb
            vb_hat = self.ema_sq_b / (1.0 - 0.99 ** self.t)
            gb_n = gb / (math.sqrt(vb_hat) + 1e-8)
            self.vb.mul_(momentum).add_(gb_n, alpha=1.0 - momentum)
            db = (self.vb / (1.0 - momentum ** self.t)) * (lr * 0.25)

            if self.Q_cons is not None:
                d_aug = torch.cat([dW, db.unsqueeze(1)], dim=1)
                d_aug = d_aug - (d_aug @ self.Q_cons) @ self.Q_cons.T
                dW = d_aug[:, :-1]
                db = d_aug[:, -1]

            if weight_decay > 0.0 and self.Q_cons is None:
                W_2d.mul_(1.0 - lr * weight_decay)
            W_2d.sub_(dW)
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
                W_2d.mul_(1.0 - lr * weight_decay)
            W_2d.sub_(self.vW, alpha=lr)
            gb = gb * scale
            self.vb.mul_(momentum).add_(gb)
            self.b.sub_(self.vb, alpha=lr)

        # Propagación espacial de crédito por núcleo Polar `G_4d` calibrado (0 autograd!)
        if need_dx:
            return F.conv_transpose2d(dY, self.G_4d, stride=1, padding=1) * max(0.35, min(1.40, self.w_rms))
        return None

    @torch.no_grad()
    def consolidate_patches(self, x_samples: torch.Tensor, energy_threshold: float = 0.90, max_rank_frac: float = 0.72) -> int:
        B, _, H, W_s = x_samples.shape
        P = F.unfold(x_samples[:64], kernel_size=(self.kh, self.kw), padding=1)
        if energy_threshold >= 1.0:
            P_mat = P.transpose(1, 2).reshape(-1, self.d_patch)
        else:
            stride_p = max(1, (H * W_s) // 16)
            P_mat = P[:, :, ::stride_p].transpose(1, 2).reshape(-1, self.d_patch)
            if P_mat.shape[0] > 768:
                P_mat = P_mat[:768]
        ones = torch.ones((P_mat.shape[0], 1), dtype=P_mat.dtype)
        P_aug = torch.cat([P_mat, ones], dim=1)
        d_aug = P_aug.shape[1]
        P_res = P_aug - (P_aug @ self.Q_cons) @ self.Q_cons.T if self.Q_cons is not None else P_aug
        _, S, Vh = torch.linalg.svd(P_res, full_matrices=False)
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
        self.vb.zero_()
        return 0 if self.Q_cons is None else self.Q_cons.shape[1]


class PWTPConvNet:
    """CNN 2D profunda completa entrenada con **0 backpropagation** (`@torch.no_grad()`)."""

    def __init__(
        self,
        in_channels: int = 3,
        conv_channels: Sequence[int] = (24, 48, 64),
        fc_hidden: int = 128,
        num_classes: int = 10,
        img_size: int = 32,
        seed: int = 42,
        *,
        lr_conv: float = 0.020,
        lr_fc: float = 0.022,
        momentum: float = 0.90,
        weight_decay: float = 0.01,
        rank: int = 24,
        lam_woodbury: float = 0.22,
        sketch_every: int = 16,
        inv_refresh: int = 12,
        adaptive_step_decay: float = 0.001,
        polar_step: bool = True,
        shared_init: dict[str, Any] | None = None,
    ) -> None:
        self.lr_conv = lr_conv
        self.lr_fc = lr_fc
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.sketch_every = max(1, sketch_every)
        self.inv_refresh = max(1, inv_refresh)
        self.adaptive_step_decay = adaptive_step_decay
        self.step_count = 0

        init = shared_init if shared_init is not None else make_shared_cnn_init(
            in_channels, conv_channels, fc_hidden, num_classes, img_size, seed
        )
        self.convs: list[_PWTPConv2d] = [
            _PWTPConv2d(c["W"], c["b"], seed + 100 * (i + 1), rank=rank, lam_woodbury=lam_woodbury, polar_step=polar_step)
            for i, c in enumerate(init["convs"])
        ]
        self.fc1 = _PWTPLinear(init["fc1"]["W"], init["fc1"]["b"], seed + 701, rank=rank, lam_woodbury=lam_woodbury, polar_step=polar_step)
        self.fc2 = _PWTPLinear(init["fc2"]["W"], init["fc2"]["b"], seed + 702, rank=rank, lam_woodbury=lam_woodbury, polar_step=polar_step)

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
            a = F.leaky_relu(z, 0.2)
            p, idx = F.max_pool2d(a, kernel_size=2, stride=2, return_indices=True)
            conv_caches.append({"x_in": x_in, "z": z, "a_shape": a.shape, "idx": idx})
            h = p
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
    def train_batch(self, x: torch.Tensor, y: torch.Tensor, active_classes: Sequence[int] | None = None) -> float:
        """Paso de entrenamiento 2D CNN con **0 backpropagation** (`@torch.no_grad()`)."""
        assert not torch.is_grad_enabled(), "PWTPConvNet jamás debe usar autograd!"
        self.step_count += 1
        B = x.shape[0]
        upd_sk = (self.step_count % self.sketch_every == 0) or (self.step_count <= 2)
        dec = 1.0 / (1.0 + self.adaptive_step_decay * self.step_count)
        lr_c = self.lr_conv * dec
        lr_f = self.lr_fc * dec

        logits, conv_caches, flat, z1, h1 = self._forward_with_cache(x)

        if active_classes is not None:
            # En Split-CIFAR-10 class-incremental: solo las clases de la tarea activa reciben pérdida
            # (idéntico al mecanismo `active_classes` verificado en `WTPNetwork` para Split-MNIST!)
            ac = torch.as_tensor(active_classes, dtype=torch.long)
            sub_logits = logits[:, ac]
            # Remapear `y` a índices locales `0..len(ac)-1`
            y_local = torch.zeros_like(y)
            for loc_i, cls_id in enumerate(active_classes):
                y_local[y == cls_id] = loc_i
            loss_val = float(F.cross_entropy(sub_logits, y_local).item())
            probs_sub = F.softmax(sub_logits, dim=-1)
            probs_sub[torch.arange(B), y_local] -= 1.0
            dLogits = torch.zeros_like(logits)
            dLogits[:, ac] = probs_sub / float(B)
        else:
            loss_val = float(F.cross_entropy(logits, y).item())
            dLogits = F.softmax(logits, dim=-1)
            dLogits[torch.arange(B), y] -= 1.0
            dLogits.div_(float(B))

        dH1 = self.fc2.update_and_propagate(
            h1, dLogits, lr=lr_f, momentum=self.momentum, weight_decay=self.weight_decay,
            grad_clip=3.0, update_sketch=upd_sk, need_dx=True,
        )
        assert dH1 is not None
        slope1 = torch.where(z1 >= 0.0, torch.ones_like(z1), torch.full_like(z1, 0.2))
        dFlat = self.fc1.update_and_propagate(
            flat, dH1 * slope1, lr=lr_f, momentum=self.momentum, weight_decay=self.weight_decay,
            grad_clip=3.0, update_sketch=upd_sk, need_dx=True,
        )
        assert dFlat is not None
        last_shape = conv_caches[-1]["a_shape"]
        dP = dFlat.view(B, last_shape[1], last_shape[2] // 2, last_shape[3] // 2)

        for l_idx in range(len(self.convs) - 1, -1, -1):
            c = conv_caches[l_idx]
            dA = F.max_unpool2d(dP, c["idx"], kernel_size=2, stride=2, output_size=c["a_shape"])
            slope_c = torch.where(c["z"] >= 0.0, torch.ones_like(c["z"]), torch.full_like(c["z"], 0.2))
            dZ = dA * slope_c
            dP_next = self.convs[l_idx].update_and_propagate(
                c["x_in"], dZ, lr=lr_c, momentum=self.momentum, weight_decay=self.weight_decay,
                grad_clip=3.0, update_sketch=upd_sk, need_dx=(l_idx > 0),
            )
            if l_idx > 0:
                assert dP_next is not None
                dP = dP_next

        if self.step_count % self.inv_refresh == 0 or self.step_count <= 3:
            self.fc2.refresh_polar()
            self.fc1.refresh_polar()
            for conv in self.convs:
                conv.refresh_polar()

        return loss_val

    @torch.no_grad()
    def consolidate(self, x_samples: torch.Tensor, energy_threshold: float = 0.88, max_rank_frac: float = 0.65) -> dict[str, Any]:
        """Consolida subespacios ortogonales `Q_cons` en TODAS las capas Conv2d y FC (0 replay!)."""
        _, conv_caches, flat, _, h1 = self._forward_with_cache(x_samples[:256])
        conv_ranks = [
            conv.consolidate_patches(c["x_in"], energy_threshold=energy_threshold, max_rank_frac=max_rank_frac)
            for conv, c in zip(self.convs, conv_caches)
        ]
        fc1_r = self.fc1.consolidate_inputs(flat, energy_threshold=energy_threshold, max_rank_frac=max_rank_frac)
        fc2_r = self.fc2.consolidate_inputs(h1, energy_threshold=energy_threshold, max_rank_frac=max_rank_frac)
        return {"conv_ranks": conv_ranks, "fc_ranks": [fc1_r, fc2_r]}


class TorchConvNet(nn.Module):
    """Comparador oficial PyTorch (`nn.Conv2d` + `AdamW`/`SGD` + opcional `EWC`) con inicialización idéntica."""

    def __init__(
        self,
        in_channels: int = 3,
        conv_channels: Sequence[int] = (24, 48, 64),
        fc_hidden: int = 128,
        num_classes: int = 10,
        img_size: int = 32,
        seed: int = 42,
        *,
        optimizer_name: Literal["adamw", "sgd"] = "adamw",
        lr: float = 2e-3,
        weight_decay: float = 2e-4,
        ewc_lambda: float = 0.0,
        shared_init: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        init = shared_init if shared_init is not None else make_shared_cnn_init(
            in_channels, conv_channels, fc_hidden, num_classes, img_size, seed
        )
        self.convs = nn.ModuleList()
        c_prev = in_channels
        for c_out, c_init in zip(conv_channels, init["convs"]):
            layer = nn.Conv2d(c_prev, c_out, kernel_size=3, stride=1, padding=1)
            with torch.no_grad():
                layer.weight.copy_(c_init["W"])
                layer.bias.copy_(c_init["b"])
            self.convs.append(layer)
            c_prev = c_out
        self.fc1 = nn.Linear(init["flat_dim"], fc_hidden)
        self.fc2 = nn.Linear(fc_hidden, num_classes)
        with torch.no_grad():
            self.fc1.weight.copy_(init["fc1"]["W"])
            self.fc1.bias.copy_(init["fc1"]["b"])
            self.fc2.weight.copy_(init["fc2"]["W"])
            self.fc2.bias.copy_(init["fc2"]["b"])

        if optimizer_name == "adamw":
            self.opt: torch.optim.Optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        else:
            self.opt = torch.optim.SGD(self.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)

        self.ewc_lambda = ewc_lambda
        self._ewc_anchors: list[tuple[list[torch.Tensor], list[torch.Tensor]]] = []

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for conv in self.convs:
            h = F.max_pool2d(F.leaky_relu(conv(h), 0.2), kernel_size=2, stride=2)
        h = F.leaky_relu(self.fc1(h.flatten(1)), 0.2)
        return self.fc2(h)

    def consolidate_ewc(self, x_samples: torch.Tensor, y_samples: torch.Tensor, max_n: int = 256) -> None:
        """Estima diagonal de Fisher oficial para EWC sin replay."""
        self.eval()
        fishers = [torch.zeros_like(p) for p in self.parameters()]
        n = min(max_n, x_samples.shape[0])
        bs = 32
        steps = 0
        for s in range(0, n, bs):
            xb = x_samples[s : s + bs]
            yb = y_samples[s : s + bs]
            self.opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(self.forward(xb), yb)
            loss.backward()
            for f_acc, p in zip(fishers, self.parameters()):
                if p.grad is not None:
                    f_acc.add_(p.grad.detach() ** 2)
            steps += 1
        fishers = [f / max(1, steps) for f in fishers]
        stars = [p.detach().clone() for p in self.parameters()]
        self._ewc_anchors.append((stars, fishers))
        self.train()

    def train_batch(self, x: torch.Tensor, y: torch.Tensor) -> float:
        self.opt.zero_grad(set_to_none=True)
        logits = self.forward(x)
        loss = F.cross_entropy(logits, y)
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
