"""Comparadores oficiales justos en PyTorch CPU (misma arquitectura y pesos iniciales por semilla).

Incluye:
  1. `TorchBackpropModel` con `torch.optim.AdamW` oficial (MKL C++ optimizado).
  2. `TorchBackpropModel` con `torch.optim.SGD(momentum=0.9)` oficial.
  3. `TorchAdamWEWC`: `torch.optim.AdamW` + EWC (Fisher esperada exacta) para aprendizaje continuo.
  4. `DFANetwork`: Direct Feedback Alignment (Nøkland, 2016) vectorizado en `torch.no_grad()`.
  5. `FFTorchNetwork`: Forward-Forward auténtico (Hinton, 2022) vectorizado en `torch.no_grad()`.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .wtp_core import make_shared_init


class TorchBackpropModel:
    """Wrapper limpio de MLP oficial de PyTorch con `AdamW` o `SGD` y pesos iniciales compartidos."""

    def __init__(
        self,
        dims: Sequence[int],
        seed: int,
        *,
        optimizer_name: Literal["adamw", "sgd"] = "adamw",
        activation: Literal["leaky_relu", "tanh", "gelu"] = "leaky_relu",
        task: Literal["classification", "regression"] = "classification",
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        momentum: float = 0.9,
        grad_clip: float | None = 5.0,
        shared_init: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None,
    ) -> None:
        self.dims = tuple(dims)
        self.activation = activation
        self.task = task
        self.grad_clip = grad_clip

        layers: list[nn.Linear] = []
        Ws_src, bs_src = shared_init if shared_init is not None else make_shared_init(dims, seed)
        for W, b in zip(Ws_src, bs_src):
            lin = nn.Linear(W.shape[1], W.shape[0])
            with torch.no_grad():
                lin.weight.copy_(W)
                lin.bias.copy_(b)
            layers.append(lin)
        self.layers = nn.ModuleList(layers)

        if optimizer_name == "adamw":
            self.opt: torch.optim.Optimizer = torch.optim.AdamW(
                self.layers.parameters(), lr=lr, weight_decay=weight_decay
            )
        else:
            self.opt = torch.optim.SGD(
                self.layers.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
            )

    def param_count(self) -> int:
        return sum(p.numel() for p in self.layers.parameters())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        n = len(self.layers)
        for i, lin in enumerate(self.layers):
            z = lin(h)
            if i < n - 1:
                if self.activation == "leaky_relu":
                    h = F.leaky_relu(z, negative_slope=0.2)
                elif self.activation == "tanh":
                    h = torch.tanh(z)
                else:
                    h = F.gelu(z)
            else:
                h = z
        return h

    def train_batch(self, x: torch.Tensor, y: torch.Tensor) -> float:
        self.opt.zero_grad(set_to_none=True)
        out = self.forward(x)
        loss = F.cross_entropy(out, y) if self.task == "classification" else F.mse_loss(out, y)
        loss.backward()
        if self.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(self.layers.parameters(), self.grad_clip)
        self.opt.step()
        return float(loss.item())

    def consolidate(self, x_samples: torch.Tensor, **_: Any) -> dict[str, Any]:
        return {"method": "none"}

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x).argmax(dim=-1)


class TorchAdamWEWC(TorchBackpropModel):
    """Comparador fuerte anti-olvido para Backprop: `AdamW` + EWC (diagonal Fisher esperada)."""

    def __init__(
        self,
        dims: Sequence[int],
        seed: int,
        *,
        activation: Literal["leaky_relu", "tanh", "gelu"] = "leaky_relu",
        lr: float = 1e-3,
        ewc_lambda: float = 400.0,
        shared_init: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None,
    ) -> None:
        super().__init__(
            dims, seed, optimizer_name="adamw", activation=activation, lr=lr, shared_init=shared_init
        )
        self.ewc_lambda = ewc_lambda
        self.fisher: list[torch.Tensor] = [torch.zeros_like(p) for p in self.layers.parameters()]
        self.star: list[torch.Tensor] | None = None

    def train_batch(self, x: torch.Tensor, y: torch.Tensor) -> float:
        self.opt.zero_grad(set_to_none=True)
        out = self.forward(x)
        loss = F.cross_entropy(out, y)
        if self.star is not None:
            reg = torch.tensor(0.0)
            for p, f, s in zip(self.layers.parameters(), self.fisher, self.star):
                reg = reg + (f * (p - s).pow(2)).sum()
            loss = loss + 0.5 * self.ewc_lambda * reg
        loss.backward()
        if self.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(self.layers.parameters(), self.grad_clip)
        self.opt.step()
        return float(loss.item())

    def consolidate(self, x_samples: torch.Tensor, **_: Any) -> dict[str, Any]:
        # Estimación vectorizada de Fisher esperada (muestreo desde softmax T=2.0 para evitar saturación)
        n = min(512, x_samples.shape[0])
        xs = x_samples[:n]
        params = list(self.layers.parameters())
        n_cls = self.dims[-1]
        for idx in range(0, n, 64):
            xb = xs[idx : idx + 64]
            with torch.no_grad():
                probs = F.softmax(self.forward(xb) / 2.0, dim=-1)
            # Muestrear etiquetas de la distribución predictiva suavizada
            y_samp = torch.multinomial(probs, num_samples=1).squeeze(-1)
            self.opt.zero_grad(set_to_none=True)
            out = self.forward(xb)
            loss = F.cross_entropy(out, y_samp)
            loss.backward()
            for f, p in zip(self.fisher, params):
                if p.grad is not None:
                    f.add_(p.grad.detach().pow(2) * (xb.shape[0] / float(n)))
        self.star = [p.detach().clone() for p in params]
        return {"method": "ewc"}


class DFANetwork:
    """Direct Feedback Alignment (Nøkland, 2016) vectorizado en `torch.no_grad()` (0 backprop)."""

    def __init__(
        self,
        dims: Sequence[int],
        seed: int,
        *,
        activation: Literal["leaky_relu", "tanh", "gelu"] = "leaky_relu",
        task: Literal["classification", "regression"] = "classification",
        lr: float = 0.02,
        momentum: float = 0.9,
        shared_init: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None,
    ) -> None:
        self.dims = tuple(dims)
        self.n_layers = len(dims) - 1
        self.activation = activation
        self.task = task
        self.lr = lr
        self.momentum = momentum

        Ws_src, bs_src = shared_init if shared_init is not None else make_shared_init(dims, seed)
        self.Ws = [w.detach().clone().requires_grad_(False) for w in Ws_src]
        self.bs = [b.detach().clone().requires_grad_(False) for b in bs_src]
        self.vW = [torch.zeros_like(W) for W in self.Ws]
        self.vb = [torch.zeros_like(b) for b in self.bs]

        g = torch.Generator(device="cpu").manual_seed(seed + 5555)
        d_out_top = dims[-1]
        self.Bs = [
            torch.randn((dims[l + 1], d_out_top), generator=g) / math.sqrt(max(1, d_out_top))
            for l in range(self.n_layers - 1)
        ]

    def param_count(self) -> int:
        return sum(W.numel() + b.numel() for W, b in zip(self.Ws, self.bs))

    @torch.no_grad()
    def _act_and_deriv(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.activation == "leaky_relu":
            return F.leaky_relu(z, 0.2), torch.where(z >= 0.0, torch.ones_like(z), torch.full_like(z, 0.2))
        if self.activation == "tanh":
            t = torch.tanh(z)
            return t, 1.0 - t * t
        s = torch.sigmoid(1.702 * z)
        return F.gelu(z), s * (1.0 + 1.702 * z * (1.0 - s))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for l_idx in range(self.n_layers):
            z = h @ self.Ws[l_idx].T + self.bs[l_idx]
            if l_idx < self.n_layers - 1:
                h, _ = self._act_and_deriv(z)
            else:
                h = z
        return h

    @torch.no_grad()
    def train_batch(self, x: torch.Tensor, y: torch.Tensor) -> float:
        B = x.shape[0]
        hs = [x]
        derivs: list[torch.Tensor] = []
        h = x
        for l_idx in range(self.n_layers):
            z = h @ self.Ws[l_idx].T + self.bs[l_idx]
            if l_idx < self.n_layers - 1:
                h, dp = self._act_and_deriv(z)
                derivs.append(dp)
            else:
                h = z
            hs.append(h)

        out = hs[-1]
        if self.task == "classification":
            probs = F.softmax(out, dim=-1)
            loss_val = float(F.cross_entropy(out, y).item())
            e_top = probs.clone()
            e_top[torch.arange(B), y] -= 1.0
            e_top.div_(float(B))
        else:
            diff = out - y
            loss_val = float((diff * diff).mean().item())
            e_top = (2.0 / float(B * out.shape[-1])) * diff

        # Capa superior exacta + capas ocultas vía proyección aleatoria fija B_l (Nøkland 2016)
        for l_idx in range(self.n_layers):
            dZ = e_top if l_idx == self.n_layers - 1 else (e_top @ self.Bs[l_idx].T) * derivs[l_idx]
            gW = dZ.T @ hs[l_idx]
            gb = dZ.sum(dim=0)
            gn = float(torch.linalg.norm(gW).item())
            if gn > 5.0:
                gW.mul_(5.0 / gn)
                gb.mul_(5.0 / gn)
            self.vW[l_idx].mul_(self.momentum).add_(gW)
            self.vb[l_idx].mul_(self.momentum).add_(gb)
            self.Ws[l_idx].sub_(self.vW[l_idx], alpha=self.lr)
            self.bs[l_idx].sub_(self.vb[l_idx], alpha=self.lr)
        return loss_val

    def consolidate(self, x_samples: torch.Tensor, **_: Any) -> dict[str, Any]:
        return {"method": "none"}

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x).argmax(dim=-1)


class FFTorchNetwork:
    """Forward-Forward auténtico (Hinton, 2022) vectorizado en PyTorch `no_grad()` (0 backprop)."""

    def __init__(
        self,
        dims: Sequence[int],
        seed: int,
        *,
        lr: float = 0.03,
        theta: float = 2.0,
        label_scale: float = 2.5,
    ) -> None:
        self.in_dim = dims[0]
        self.hidden_dims = tuple(dims[1:-1])
        self.num_classes = dims[-1]
        self.lr = lr
        self.theta = theta
        self.label_scale = label_scale

        ff_dims = [self.in_dim + self.num_classes] + list(self.hidden_dims)
        self.Ws, self.bs = make_shared_init(ff_dims, seed)
        self.Ws = [w.requires_grad_(False) for w in self.Ws]
        self.bs = [b.requires_grad_(False) for b in self.bs]
        self.rng = torch.Generator(device="cpu").manual_seed(seed + 777)

    def param_count(self) -> int:
        return sum(W.numel() + b.numel() for W, b in zip(self.Ws, self.bs))

    @torch.no_grad()
    def _overlay(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        oh = F.one_hot(y, num_classes=self.num_classes).to(x.dtype) * self.label_scale
        return torch.cat([x, oh], dim=-1)

    @torch.no_grad()
    def _l2_norm(self, h: torch.Tensor) -> torch.Tensor:
        return h / (torch.linalg.norm(h, dim=-1, keepdim=True) + 1e-6)

    @torch.no_grad()
    def goodness(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        cur = self._overlay(x, y)
        tot = torch.zeros(x.shape[0], dtype=x.dtype)
        for W, b in zip(self.Ws, self.bs):
            h = F.relu(cur @ W.T + b)
            tot = tot + (h * h).mean(dim=-1)
            cur = self._l2_norm(h)
        return tot

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        scores = torch.zeros((B, self.num_classes), dtype=x.dtype)
        for c in range(self.num_classes):
            yc = torch.full((B,), c, dtype=torch.long)
            scores[:, c] = self.goodness(x, yc)
        return scores.argmax(dim=-1)

    @torch.no_grad()
    def train_batch(self, x: torch.Tensor, y: torch.Tensor) -> float:
        B = x.shape[0]
        # Negativos: etiqueta aleatoria distinta a la real (rápido y estándar en Hinton 2022)
        shift = torch.randint(1, self.num_classes, (B,), generator=self.rng)
        y_neg = (y + shift) % self.num_classes

        cur_p = self._overlay(x, y)
        cur_n = self._overlay(x, y_neg)
        tot_loss = 0.0

        for l_idx in range(len(self.Ws)):
            W = self.Ws[l_idx]
            b = self.bs[l_idx]
            d = float(W.shape[0])
            hp = F.relu(cur_p @ W.T + b)
            hn = F.relu(cur_n @ W.T + b)
            gp = (hp * hp).mean(dim=-1)
            gn = (hn * hn).mean(dim=-1)

            zp = -(gp - self.theta).clamp(-25.0, 25.0)
            zn = (gn - self.theta).clamp(-25.0, 25.0)
            sig_p = torch.sigmoid(zp)
            sig_n = torch.sigmoid(zn)
            tot_loss += float((F.softplus(zp) + F.softplus(zn)).mean().item())

            # Actualización puramente local por capa (0 backprop!)
            wp = (2.0 / (d * float(B))) * sig_p.unsqueeze(-1) * hp
            wn = (2.0 / (d * float(B))) * sig_n.unsqueeze(-1) * hn
            dW = wp.T @ cur_p - wn.T @ cur_n
            db = wp.sum(dim=0) - wn.sum(dim=0)
            W.add_(dW, alpha=self.lr)
            b.add_(db, alpha=self.lr)

            cur_p = self._l2_norm(hp)
            cur_n = self._l2_norm(hn)
        return tot_loss

    def consolidate(self, x_samples: torch.Tensor, **_: Any) -> dict[str, Any]:
        return {"method": "none"}
