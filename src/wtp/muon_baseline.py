"""Comparador oficial `Muon` (Backpropagation + Nesterov + 5 iteraciones Newton–Schulz Polar + AdamW auxiliar).

Implementa fielmente el optimizador estado del arte `Muon` (Keller Jordan et al., 2024/2025):
  - Usa `loss.backward()` oficial de PyTorch (Backpropagation completo!).
  - Para TODOS los tensores 2D ocultos (`Wq, Wk, Wv, Wo, W1, W2`, capas ocultas MLP y `Conv2d`
    remodelado a 2D `(C_out, C_in*k*k)`): momento Nesterov (`mu = 0.95`) + ortogonalización
    espectral mediante **5 iteraciones de Newton–Schulz quíntico** (`a=3.4445, b=-4.7750, c=2.0315`)
    + escalado por relación de aspecto `sqrt(max(1, d_out / d_in))` + weight decay desacoplado.
  - Para parámetros 1D (sesgos), embeddings (`tok_emb, pos_emb`) y cabeza de salida (`lm_head`,
    `fc2`, última capa MLP): `torch.optim.AdamW` oficial, exactamente según la receta oficial de Muon.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .wtp_core import make_shared_init, newton_schulz_polar
from .wtp_transformer import TorchCausalTransformer
from .wtp_cnn import TorchConvNet


class OfficialMuonOptimizer:
    """Optimizador oficial híbrido `Muon (2D hidden, 5-iter NS) + AdamW (1D/emb/head)` sobre Backprop."""

    def __init__(
        self,
        muon_params: list[nn.Parameter],
        adam_params: list[nn.Parameter],
        *,
        lr_muon: float = 0.02,
        momentum: float = 0.95,
        ns_iters: int = 5,
        lr_adam: float = 3e-3,
        weight_decay: float = 0.01,
    ) -> None:
        self.muon_params = muon_params
        self.lr_muon = lr_muon
        self.momentum = momentum
        self.ns_iters = ns_iters
        self.weight_decay = weight_decay
        self.bufs = [torch.zeros_like(p.data) for p in muon_params]
        self.adam = torch.optim.AdamW(adam_params, lr=lr_adam, weight_decay=weight_decay) if adam_params else None

    def zero_grad(self) -> None:
        for p in self.muon_params:
            p.grad = None
        if self.adam is not None:
            self.adam.zero_grad(set_to_none=True)

    @torch.no_grad()
    def step(self) -> None:
        for p, buf in zip(self.muon_params, self.bufs):
            if p.grad is None:
                continue
            g = p.grad
            buf.mul_(self.momentum).add_(g)
            u = g + self.momentum * buf
            u_2d = u.view(u.shape[0], -1) if u.ndim > 2 else u
            orth = newton_schulz_polar(u_2d, iters=self.ns_iters, cubic=False)
            scale = math.sqrt(max(1.0, float(u_2d.shape[0]) / max(1.0, float(u_2d.shape[1]))))
            if self.weight_decay > 0.0:
                p.data.mul_(1.0 - self.lr_muon * self.weight_decay)
            p.data.sub_(orth.view_as(p.data), alpha=self.lr_muon * scale)
        if self.adam is not None:
            self.adam.step()


class TorchMuonMLP(nn.Module):
    """MLP estándar entrenado con Backpropagation + Muon oficial."""

    def __init__(
        self,
        dims: Sequence[int],
        seed: int,
        *,
        lr_muon: float = 0.025,
        lr_adam: float = 2e-3,
        weight_decay: float = 0.01,
        ns_iters: int = 5,
        shared_init: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None,
    ) -> None:
        super().__init__()
        Ws, bs = shared_init if shared_init is not None else make_shared_init(dims, seed)
        self.layers = nn.ModuleList()
        for W, b in zip(Ws, bs):
            lin = nn.Linear(W.shape[1], W.shape[0])
            with torch.no_grad():
                lin.weight.copy_(W)
                lin.bias.copy_(b)
            self.layers.append(lin)

        muon_p: list[nn.Parameter] = []
        adam_p: list[nn.Parameter] = []
        for idx, lin in enumerate(self.layers):
            if idx < len(self.layers) - 1:
                muon_p.append(lin.weight)
                adam_p.append(lin.bias)
            else:
                adam_p.append(lin.weight)
                adam_p.append(lin.bias)
        self.opt = OfficialMuonOptimizer(muon_p, adam_p, lr_muon=lr_muon, lr_adam=lr_adam, weight_decay=weight_decay, ns_iters=ns_iters)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for idx, lin in enumerate(self.layers):
            h = lin(h)
            if idx < len(self.layers) - 1:
                h = F.leaky_relu(h, 0.2)
        return h

    def train_batch(self, x: torch.Tensor, y: torch.Tensor) -> float:
        self.opt.zero_grad()
        loss = F.cross_entropy(self.forward(x), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 3.0)
        self.opt.step()
        return float(loss.item())


class TorchMuonTransformer(TorchCausalTransformer):
    """Transformer Causal oficial entrenado con Backpropagation + Muon oficial (5-iter NS en bloques + AdamW en emb/head)."""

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
        lr_muon: float = 0.025,
        lr_adam: float = 3e-3,
        weight_decay: float = 0.01,
        ns_iters: int = 5,
        shared_init: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            vocab_size, seq_len, d_model, n_heads, d_ff, n_layers, seed,
            optimizer_name="adamw", lr=lr_adam, weight_decay=weight_decay, shared_init=shared_init,
        )
        muon_p: list[nn.Parameter] = []
        adam_p: list[nn.Parameter] = [self.tok_emb, self.pos_emb, self.lm_head.weight, self.lm_head.bias]
        for blk in self.blocks:
            for k in ("q", "k", "v", "o", "f1", "f2"):
                muon_p.append(blk[k].weight)
                if blk[k].bias is not None:
                    adam_p.append(blk[k].bias)
        self.muon_opt = OfficialMuonOptimizer(muon_p, adam_p, lr_muon=lr_muon, lr_adam=lr_adam, weight_decay=weight_decay, ns_iters=ns_iters)

    def train_batch(self, idx: torch.Tensor, targets: torch.Tensor) -> float:
        self.muon_opt.zero_grad()
        logits = self.forward(idx)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 3.0)
        self.muon_opt.step()
        return float(loss.item())


class TorchMuonConvNet(TorchConvNet):
    """CNN 2D oficial entrenada con Backpropagation + Muon oficial (5-iter NS en Conv2d/FC1 + AdamW en sesgos/FC2)."""

    def __init__(
        self,
        in_channels: int = 3,
        conv_channels: Sequence[int] = (24, 48, 64),
        fc_hidden: int = 128,
        num_classes: int = 10,
        img_size: int = 32,
        seed: int = 42,
        *,
        lr_muon: float = 0.020,
        lr_adam: float = 3e-3,
        weight_decay: float = 0.01,
        ns_iters: int = 5,
        shared_init: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            in_channels, conv_channels, fc_hidden, num_classes, img_size, seed,
            optimizer_name="adamw", lr=lr_adam, weight_decay=weight_decay, shared_init=shared_init,
        )
        muon_p: list[nn.Parameter] = [c.weight for c in self.convs] + [self.fc1.weight]
        adam_p: list[nn.Parameter] = [c.bias for c in self.convs] + [self.fc1.bias, self.fc2.weight, self.fc2.bias]
        self.muon_opt = OfficialMuonOptimizer(muon_p, adam_p, lr_muon=lr_muon, lr_adam=lr_adam, weight_decay=weight_decay, ns_iters=ns_iters)

    def train_batch(self, x: torch.Tensor, y: torch.Tensor) -> float:
        self.muon_opt.zero_grad()
        logits = self.forward(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 3.0)
        self.muon_opt.step()
        return float(loss.item())
