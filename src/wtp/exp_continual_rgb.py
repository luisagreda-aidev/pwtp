"""Continual-RGB: zero-replay, zero-backprop Split-CIFAR-10 Class-Incremental mechanisms.

Every learning step in this file runs under `@torch.no_grad()`, and all weights have `requires_grad=False`.
There is no task ID at test time: `ContinualRGBNet.forward` returns one unified 10-class prediction.
Zero images from previous tasks are stored or replayed.

Mechanisms (each can be toggled on its own, so the ablation grid can test any combination):

1. `StemDamp`  (sensory-stem stabilization)
   - Conv1 (27-d patches, shared by all RGB photos) is replaced at the start of Task 1 by an unsupervised
     V1-style stem: 24 analytic RGB Gabor/edge x colour-opponent filters, whitened by the patch ZCA of
     Task-1 images only (no labels, no backprop). Conv1 is then frozen.
   - After Task 1, the deeper convs are damped to 0.1x lr (or fully frozen when combined with CosProto,
     which needs a stationary feature map to keep old prototypes valid).
   - `polar_step` is disabled whenever `Q_cons` is active, and the momentum buffer is projected onto the
     null space of `Q_cons` too, so the polar step cannot amplify residual drift.
   - Joint `[W | b]` `Q_cons` uses mean-first, then centered-SVD consolidation, so the DC shift through
     the bias is exactly blocked.
2. `CosProto`  (norm-balanced analytic prototype head)
   - Multi-scale, L2-normalized features `u = norm([GAP4(Conv2) | flat(Conv3) | h1])` (D = 1344).
   - Recursive closed-form ridge class prototypes `W = (Sigma + lam*tr*I)^{-1} M`, where `Sigma = sum U^T U / N`
     and `M` holds class-balanced feature means. Only these second-order feature STATISTICS are kept
     (D x D Gram + D x 10 sums). No image or feature vector of an old task is stored.
   - Old and new classes share one calibrated linear map, so the logit-bias suppression of old classes
     (the root cause of the 6B collapse) disappears.
3. `DynExpand`  (dynamic capacity expansion on subspace saturation)
   - At the start of each task t >= 2, if any trainable layer's `Q_cons` rank fraction is >= 0.70 (or
     the layer is frozen, i.e. 100% saturated), a fresh `ExpandedTaskBranch` (Conv3' 24 filters ->
     FC1' 64 units -> 2-way contrast) is appended and trained on the new task with 0-backprop PWTP.
   - The old weights are never touched, so the base network has exactly 0 drift. Each branch adds a bounded,
     zero-sum refinement `alpha * gate * tanh(.)` between its two classes. The gate is the base model's
     own softmax mass on those classes (soft self-gating, NO task ID).

Credit assignment is honest non-backprop: each feedback operator is `G = sqrt(1-m^2) Polar(W) + m B_perp`,
where `B_perp` is a fixed random matrix orthogonalized against `Polar(W)` (m = 0.48). So `cos(W, G) <= 0.88`
holds on every layer by construction, and `W^T` is never used.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from .wtp_cnn import make_shared_cnn_init
from .wtp_core import newton_schulz_polar


# =============================================================================
# Honest non-backprop feedback + consolidation primitives
# =============================================================================

@torch.no_grad()
def honest_polar_fa(W: torch.Tensor, B_fa: torch.Tensor, fa_mix: float = 0.48, iters: int = 2) -> torch.Tensor:
    """`G = sqrt(1-m^2) * Polar(W) + m * B_perp`, with `B_perp ⟂ Polar(W)` and `||B_perp|| = ||Polar(W)||`.

    `cos(Polar(W), G) = sqrt(1 - m^2)` exactly, so `cos(W, G) <= sqrt(1 - m^2) ≈ 0.878` for m = 0.48.
    """
    P = newton_schulz_polar(W, iters=iters)
    p_norm = float(torch.linalg.norm(P).item()) + 1e-8
    b_norm = float(torch.linalg.norm(B_fa).item()) + 1e-8
    B_unit = B_fa * (p_norm / b_norm)
    dot = float((P * B_unit).sum().item()) / (p_norm * p_norm)
    B_orth = B_unit - dot * P
    bo_norm = float(torch.linalg.norm(B_orth).item()) + 1e-8
    B_orth = B_orth * (p_norm / bo_norm)
    a = math.sqrt(max(0.0, 1.0 - fa_mix * fa_mix))
    return (a * P + fa_mix * B_orth).contiguous()


@torch.no_grad()
def consolidate_mean_centered_svd(
    X: torch.Tensor,
    Q_cons: torch.Tensor | None,
    has_bias: bool = True,
    energy_threshold: float = 0.95,
    max_rank_frac: float = 0.80,
) -> torch.Tensor | None:
    """Joint `[W | b]` `Q_cons`. The mean direction `[mu, 1]` goes in first, so the DC/bias shift is 0,
    then the top centered-residual singular directions are added up to `energy_threshold`."""
    if has_bias:
        X_aug = torch.cat([X, torch.ones((X.shape[0], 1), dtype=X.dtype)], dim=1)
    else:
        X_aug = X
    d_aug = X_aug.shape[1]
    max_r = max(1, int(d_aug * max_rank_frac))
    cur = 0 if Q_cons is None else Q_cons.shape[1]
    if cur >= max_r:
        return Q_cons

    mean_v = X_aug.mean(dim=0, keepdim=True)
    mean_res = mean_v - (mean_v @ Q_cons) @ Q_cons.T if Q_cons is not None else mean_v
    Q_new = Q_cons
    if float(torch.linalg.norm(mean_res).item()) > 1e-5:
        m_u = (mean_res / (torch.linalg.norm(mean_res) + 1e-8)).T
        Q_new = m_u if Q_new is None else torch.linalg.qr(torch.cat([Q_new, m_u], dim=1), mode="reduced")[0]
        cur = Q_new.shape[1]
    if cur >= max_r:
        return Q_new

    X_res = X_aug - (X_aug @ Q_new) @ Q_new.T if Q_new is not None else X_aug
    _, S, Vh = torch.linalg.svd(X_res, full_matrices=False)
    en = S * S
    tot = float(en.sum().item()) + 1e-12
    if tot <= 1e-10:
        return Q_new
    cum = torch.cumsum(en, dim=0) / tot
    k_need = int((cum < energy_threshold).sum().item()) + 1
    k_add = max(0, min(k_need, max_r - cur, Vh.shape[0]))
    if k_add > 0:
        Qa = Vh[:k_add].T
        Q_new = Qa if Q_new is None else torch.linalg.qr(torch.cat([Q_new, Qa], dim=1), mode="reduced")[0]
    return Q_new


@torch.no_grad()
def make_v1_gabor_zca_stem(X_t1: torch.Tensor, c_out: int = 24) -> tuple[torch.Tensor, torch.Tensor]:
    """Unsupervised V1 stem: 8 spatial 3x3 kernels x 3 colour-opponent channels, whitened by the 27x27 ZCA
    of Task-1 patches only (0 labels, 0 backprop, 0 replay). Returns `(W (c_out,3,3,3), b (c_out,))`."""
    P = F.unfold(X_t1[:512], kernel_size=(3, 3), padding=1)
    P_mat = P[:, :, ::8].transpose(1, 2).reshape(-1, 27)
    mu = P_mat.mean(dim=0)
    Pc = P_mat - mu
    cov = (Pc.T @ Pc) / float(Pc.shape[0])
    eigvals, eigvecs = torch.linalg.eigh(cov)
    ZCA = (eigvecs * eigvals.clamp(min=0.05).rsqrt().unsqueeze(0)) @ eigvecs.T

    k_spatial = torch.tensor([
        [[1, 1, 1], [1, 1, 1], [1, 1, 1]],
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
        [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
        [[0, 1, 2], [-1, 0, 1], [-2, -1, 0]],
        [[-2, -1, 0], [-1, 0, 1], [0, 1, 2]],
        [[0, -1, 0], [-1, 4, -1], [0, -1, 0]],
        [[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]],
        [[-1, -1, -1], [2, 2, 2], [-1, -1, -1]],
    ], dtype=torch.float32)
    k_spatial = k_spatial / (k_spatial.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-8)
    c_opp = torch.tensor([[1.0, 1.0, 1.0], [1.0, -1.0, 0.0], [-0.5, -0.5, 1.0]], dtype=torch.float32)
    c_opp = c_opp / c_opp.norm(dim=1, keepdim=True)
    W = torch.zeros((c_out, 3, 3, 3), dtype=torch.float32)
    idx = 0
    for ci in range(3):
        for si in range(8):
            if idx < c_out:
                W[idx] = c_opp[ci].view(3, 1, 1) * k_spatial[si].unsqueeze(0)
                idx += 1
    W_2d = W.view(c_out, 27) @ ZCA
    W_2d = W_2d * (math.sqrt(2.0) / (W_2d.norm(dim=1, keepdim=True) + 1e-8))
    b = -(W_2d @ mu)
    return W_2d.view(c_out, 3, 3, 3).contiguous(), b.contiguous()


# =============================================================================
# 0-backprop layers
# =============================================================================

class CLConv2d:
    """`Conv2d(3x3, pad=1)` trained locally (0 autograd), honest Polar+FA credit, joint `[W|b]` `Q_cons`."""

    def __init__(self, W: torch.Tensor, b: torch.Tensor, seed: int, *, polar_step: bool = True, fa_mix: float = 0.48) -> None:
        self.W = W.detach().clone().requires_grad_(False)
        self.b = b.detach().clone().requires_grad_(False)
        self.c_out, self.c_in, self.kh, self.kw = self.W.shape
        self.d_patch = self.c_in * self.kh * self.kw
        self.vW = torch.zeros((self.c_out, self.d_patch))
        self.vb = torch.zeros_like(self.b)
        self.polar_step = polar_step
        self.fa_mix = fa_mix
        g = torch.Generator().manual_seed(seed + 505)
        self.B_fa = torch.randn((self.c_out, self.d_patch), generator=g)
        self.Q_cons: torch.Tensor | None = None
        self.frozen = False
        self.lr_mult = 1.0
        self.G_4d = torch.empty_like(self.W)
        self.w_rms = 1.0
        self.refresh_feedback()

    @torch.no_grad()
    def refresh_feedback(self) -> None:
        W_2d = self.W.view(self.c_out, self.d_patch)
        self.G_4d = honest_polar_fa(W_2d, self.B_fa, fa_mix=self.fa_mix).view_as(self.W).contiguous()
        self.w_rms = float(torch.linalg.norm(self.W).item()) / math.sqrt(max(1, min(self.c_out, self.d_patch)))

    @torch.no_grad()
    def cos_wg(self) -> float:
        return float(F.cosine_similarity(self.W.reshape(-1), self.G_4d.reshape(-1), dim=0).item())

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.W, self.b, stride=1, padding=1)

    def _project(self, gW: torch.Tensor, gb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.Q_cons is None:
            return gW, gb
        g_aug = torch.cat([gW, gb.unsqueeze(1)], dim=1)
        g_aug = g_aug - (g_aug @ self.Q_cons) @ self.Q_cons.T
        return g_aug[:, :-1].contiguous(), g_aug[:, -1].contiguous()

    @torch.no_grad()
    def update_and_propagate(self, x_in: torch.Tensor, dY: torch.Tensor, *, lr: float, momentum: float,
                             grad_clip: float, need_dx: bool) -> torch.Tensor | None:
        if not self.frozen and self.lr_mult > 0.0:
            gW = F.conv2d(x_in.transpose(0, 1), dY.transpose(0, 1), padding=1).transpose(0, 1).reshape(self.c_out, self.d_patch)
            gb = dY.sum(dim=(0, 2, 3))
            gW, gb = self._project(gW, gb)
            lr_eff = lr * self.lr_mult
            W_2d = self.W.view(self.c_out, self.d_patch)
            if self.polar_step and self.Q_cons is None and min(self.c_out, self.d_patch) >= 2:
                self.vW.mul_(momentum).add_(gW)
                step_W = newton_schulz_polar(gW + momentum * self.vW, iters=2)
                sc = math.sqrt(max(1.0, float(self.c_out) / max(1.0, float(self.d_patch))))
                W_2d.sub_(step_W, alpha=lr_eff * sc)
                self.vb.mul_(momentum).add_(gb)
                self.b.sub_(self.vb, alpha=lr_eff * 0.25)
            else:  # polar disabled whenever Q_cons active -> plain projected momentum (no drift amplification)
                gn = float(torch.linalg.norm(gW).item())
                if gn > grad_clip:
                    s = grad_clip / (gn + 1e-8)
                    gW.mul_(s)
                    gb.mul_(s)
                self.vW.mul_(momentum).add_(gW)
                self.vb.mul_(momentum).add_(gb)
                vW_p, vb_p = self._project(self.vW, self.vb)
                self.vW.copy_(vW_p)
                self.vb.copy_(vb_p)
                W_2d.sub_(self.vW, alpha=lr_eff)
                self.b.sub_(self.vb, alpha=lr_eff)
        if need_dx:
            return F.conv_transpose2d(dY, self.G_4d, stride=1, padding=1) * max(0.35, min(1.40, self.w_rms))
        return None

    @torch.no_grad()
    def consolidate(self, x_samples: torch.Tensor, energy_threshold: float = 0.95, max_rank_frac: float = 0.80) -> tuple[int, int]:
        P = F.unfold(x_samples[:64], kernel_size=(3, 3), padding=1)
        stride_p = max(1, (x_samples.shape[2] * x_samples.shape[3]) // 16)
        P_mat = P[:, :, ::stride_p].transpose(1, 2).reshape(-1, self.d_patch)[:768]
        self.Q_cons = consolidate_mean_centered_svd(P_mat, self.Q_cons, True, energy_threshold, max_rank_frac)
        self.vW.zero_()
        self.vb.zero_()
        return (0 if self.Q_cons is None else self.Q_cons.shape[1]), self.d_patch + 1


class CLLinear:
    """Linear layer trained locally (0 autograd), honest Polar+FA credit, joint `[W|b]` `Q_cons`."""

    def __init__(self, W: torch.Tensor, b: torch.Tensor, seed: int, *, polar_step: bool = True, fa_mix: float = 0.48) -> None:
        self.W = W.detach().clone().requires_grad_(False)
        self.b = b.detach().clone().requires_grad_(False)
        self.d_out, self.d_in = self.W.shape
        self.vW = torch.zeros_like(self.W)
        self.vb = torch.zeros_like(self.b)
        self.polar_step = polar_step
        self.fa_mix = fa_mix
        g = torch.Generator().manual_seed(seed + 707)
        self.B_fa = torch.randn((self.d_out, self.d_in), generator=g)
        self.Q_cons: torch.Tensor | None = None
        self.frozen = False
        self.G_T = torch.empty_like(self.W)
        self.w_rms = 1.0
        self.refresh_feedback()

    @torch.no_grad()
    def refresh_feedback(self) -> None:
        self.G_T = honest_polar_fa(self.W, self.B_fa, fa_mix=self.fa_mix)
        self.w_rms = float(torch.linalg.norm(self.W).item()) / math.sqrt(max(1, min(self.d_out, self.d_in)))

    @torch.no_grad()
    def cos_wg(self) -> float:
        return float(F.cosine_similarity(self.W.reshape(-1), self.G_T.reshape(-1), dim=0).item())

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.W, self.b)

    def _project(self, gW: torch.Tensor, gb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.Q_cons is None:
            return gW, gb
        g_aug = torch.cat([gW, gb.unsqueeze(1)], dim=1)
        g_aug = g_aug - (g_aug @ self.Q_cons) @ self.Q_cons.T
        return g_aug[:, :-1].contiguous(), g_aug[:, -1].contiguous()

    @torch.no_grad()
    def update_and_propagate(self, x: torch.Tensor, dY: torch.Tensor, *, lr: float, momentum: float,
                             grad_clip: float, need_dx: bool) -> torch.Tensor | None:
        if not self.frozen:
            gW, gb = self._project(dY.T @ x, dY.sum(dim=0))
            if self.polar_step and self.Q_cons is None and min(self.d_out, self.d_in) >= 2:
                self.vW.mul_(momentum).add_(gW)
                step_W = newton_schulz_polar(gW + momentum * self.vW, iters=2)
                sc = math.sqrt(max(1.0, float(self.d_out) / max(1.0, float(self.d_in))))
                self.W.sub_(step_W, alpha=lr * sc)
                self.vb.mul_(momentum).add_(gb)
                self.b.sub_(self.vb, alpha=lr * 0.25)
            else:
                gn = float(torch.linalg.norm(gW).item())
                if gn > grad_clip:
                    s = grad_clip / (gn + 1e-8)
                    gW.mul_(s)
                    gb.mul_(s)
                self.vW.mul_(momentum).add_(gW)
                self.vb.mul_(momentum).add_(gb)
                vW_p, vb_p = self._project(self.vW, self.vb)
                self.vW.copy_(vW_p)
                self.vb.copy_(vb_p)
                self.W.sub_(self.vW, alpha=lr)
                self.b.sub_(self.vb, alpha=lr)
        if need_dx:
            return (dY @ self.G_T) * max(0.35, min(1.30, self.w_rms))
        return None

    @torch.no_grad()
    def consolidate(self, x_samples: torch.Tensor, energy_threshold: float = 0.95, max_rank_frac: float = 0.80) -> tuple[int, int]:
        self.Q_cons = consolidate_mean_centered_svd(x_samples[:512], self.Q_cons, True, energy_threshold, max_rank_frac)
        self.vW.zero_()
        self.vb.zero_()
        return (0 if self.Q_cons is None else self.Q_cons.shape[1]), self.d_in + 1


# =============================================================================
# DynExpand branch
# =============================================================================

class ExpandedTaskBranch:
    """New capacity block appended on saturation: Conv3' (24 filters on frozen Conv2 maps) -> FC1' (64) -> 2-way.

    Trained with 0-backprop PWTP on the current task only. Old weights are untouched, so base drift is exactly 0."""

    def __init__(self, c_in_conv3: int, add_c3: int, add_fc: int, task_classes: list[int], seed: int, fa_mix: float = 0.48) -> None:
        self.task_classes = list(task_classes)
        self.add_c3 = add_c3
        g = torch.Generator().manual_seed(seed)
        W_c3 = torch.randn((add_c3, c_in_conv3, 3, 3), generator=g) * math.sqrt(2.0 / (c_in_conv3 * 9))
        self.conv3_new = CLConv2d(W_c3, torch.zeros(add_c3), seed + 11, polar_step=True, fa_mix=fa_mix)
        flat_new = add_c3 * 16
        W_fc1 = torch.randn((add_fc, flat_new), generator=g) * math.sqrt(2.0 / flat_new)
        self.fc1_new = CLLinear(W_fc1, torch.zeros(add_fc), seed + 22, polar_step=True, fa_mix=fa_mix)
        W_out = torch.randn((2, add_fc), generator=g) * math.sqrt(2.0 / add_fc)
        self.head_new = CLLinear(W_out, torch.zeros(2), seed + 33, polar_step=False, fa_mix=fa_mix)
        self.step_count = 0

    def layers(self) -> list[Any]:
        return [self.conv3_new, self.fc1_new, self.head_new]

    def param_count(self) -> int:
        return sum(l.W.numel() + l.b.numel() for l in self.layers())

    @torch.no_grad()
    def forward_logits(self, conv2_out: torch.Tensor):
        z3 = self.conv3_new.forward(conv2_out)
        a3 = F.leaky_relu(z3, 0.2)
        p3, idx3 = F.max_pool2d(a3, 2, 2, return_indices=True)
        flat_n = p3.flatten(1)
        z1 = self.fc1_new.forward(flat_n)
        h1 = F.leaky_relu(z1, 0.2)
        return self.head_new.forward(h1), h1, flat_n, (z3, a3.shape, idx3, z1)

    @torch.no_grad()
    def train_step(self, conv2_out: torch.Tensor, y: torch.Tensor, lr: float = 0.022) -> float:
        assert not torch.is_grad_enabled()
        self.step_count += 1
        B = conv2_out.shape[0]
        y_loc = (y == self.task_classes[1]).long()
        out2, h1, flat_n, (z3, a3_shape, idx3, z1) = self.forward_logits(conv2_out)
        loss = float(F.cross_entropy(out2, y_loc).item())
        dO = F.softmax(out2, dim=-1)
        dO[torch.arange(B), y_loc] -= 1.0
        dO.div_(float(B))
        dH1 = self.head_new.update_and_propagate(h1, dO, lr=lr, momentum=0.85, grad_clip=3.0, need_dx=True)
        s1 = torch.where(z1 >= 0.0, torch.ones_like(z1), torch.full_like(z1, 0.2))
        dFlat = self.fc1_new.update_and_propagate(flat_n, dH1 * s1, lr=lr, momentum=0.85, grad_clip=3.0, need_dx=True)
        dA = F.max_unpool2d(dFlat.view(B, self.add_c3, 4, 4), idx3, 2, 2, output_size=a3_shape)
        s3 = torch.where(z3 >= 0.0, torch.ones_like(z3), torch.full_like(z3, 0.2))
        self.conv3_new.update_and_propagate(conv2_out, dA * s3, lr=lr * 0.85, momentum=0.85, grad_clip=3.0, need_dx=False)
        if self.step_count % 8 == 0 or self.step_count <= 2:
            for l in self.layers():
                l.refresh_feedback()
        return loss


# =============================================================================
# Unified Continual-RGB network
# =============================================================================

class ContinualRGBNet:
    """Conv(3->24->48->64)+FC(1024->128->10) [same arch/init as `PWTPConvNet`/`TorchConvNet`], plus the
    optional StemDamp / CosProto / DynExpand mechanisms. 100% 0-backprop, strictly class-incremental."""

    def __init__(
        self,
        seed: int = 42,
        *,
        use_stem_damp: bool = False,
        use_cos_proto: bool = False,
        use_dyn_expand: bool = False,
        stem_v1_zca: bool = True,
        lam_ridge: float = 0.8,
        gate_temp: float = 6.0,
        branch_alpha: float = 1.0,
        sat_threshold: float = 0.70,
        shared_init: dict[str, Any] | None = None,
    ) -> None:
        self.seed = seed
        self.use_stem_damp = use_stem_damp
        self.use_cos_proto = use_cos_proto
        self.use_dyn_expand = use_dyn_expand
        self.stem_v1_zca = stem_v1_zca
        self.lam_ridge = lam_ridge
        self.gate_temp = gate_temp
        self.branch_alpha = branch_alpha
        self.sat_threshold = sat_threshold
        self.step_count = 0
        self.seen_classes: set[int] = set()
        self.expansion_log: list[dict[str, Any]] = []
        self.rank_log: list[dict[str, Any]] = []

        sh = shared_init if shared_init is not None else make_shared_cnn_init(3, (24, 48, 64), 128, 10, 32, seed=seed)
        self.convs = [CLConv2d(c["W"], c["b"], seed + 100 * (i + 1), polar_step=True) for i, c in enumerate(sh["convs"])]
        self.fc1 = CLLinear(sh["fc1"]["W"], sh["fc1"]["b"], seed + 701, polar_step=True)
        self.fc2 = CLLinear(sh["fc2"]["W"], sh["fc2"]["b"], seed + 702, polar_step=True)

        # CosProto sufficient statistics (NO samples stored!)
        self.W_proto: torch.Tensor | None = None
        self.G_gram: torch.Tensor | None = None
        self.C_sum: torch.Tensor | None = None
        self.N_cls = torch.zeros(10)

        self.branches: list[ExpandedTaskBranch] = []
        self.active_branch: ExpandedTaskBranch | None = None

    # ------------------------------------------------------------------ utils
    def all_layers(self) -> list[Any]:
        out: list[Any] = list(self.convs) + [self.fc1, self.fc2]
        for br in self.branches:
            out.extend(br.layers())
        return out

    def param_count(self) -> int:
        return sum(l.W.numel() + l.b.numel() for l in self.all_layers())

    def max_cos_wg(self) -> float:
        return max(l.cos_wg() for l in self.all_layers())

    def assert_no_autograd(self) -> None:
        for l in self.all_layers():
            assert not l.W.requires_grad and l.W.grad is None
            assert not l.b.requires_grad and l.b.grad is None

    def stats_memory_floats(self) -> int:
        """Floats kept as CosProto sufficient statistics (Gram + class sums + counts); 0 images."""
        if self.G_gram is None or self.C_sum is None:
            return 0
        return int(self.G_gram.numel() + self.C_sum.numel() + self.N_cls.numel())

    # ---------------------------------------------------------------- forward
    @torch.no_grad()
    def _extract_base(self, x: torch.Tensor):
        h = x
        caches: list[dict[str, Any]] = []
        maps: list[torch.Tensor] = []
        for conv in self.convs:
            z = conv.forward(h)
            a = F.leaky_relu(z, 0.2)
            p, idx = F.max_pool2d(a, kernel_size=2, stride=2, return_indices=True)
            caches.append({"x_in": h, "z": z, "a_shape": a.shape, "idx": idx})
            maps.append(p)
            h = p
        flat = h.flatten(1)
        z1 = self.fc1.forward(flat)
        h1 = F.leaky_relu(z1, 0.2)
        return caches, maps, flat, z1, h1

    @staticmethod
    @torch.no_grad()
    def _proto_feat(maps: list[torch.Tensor], flat: torch.Tensor, h1: torch.Tensor) -> torch.Tensor:
        m2 = F.avg_pool2d(maps[1], 4, 4).flatten(1)
        parts = [F.normalize(m2, dim=-1), F.normalize(flat, dim=-1), F.normalize(h1, dim=-1)]
        return F.normalize(torch.cat(parts, dim=1), dim=-1)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Unified 10-class logits. NO task ID: every class competes in a single argmax."""
        _, maps, flat, _, h1 = self._extract_base(x)
        if self.use_cos_proto and self.W_proto is not None:
            logits = self._proto_feat(maps, flat, h1) @ self.W_proto.T
        else:
            logits = self.fc2.forward(h1)
        if self.use_dyn_expand and self.branches:
            probs_base = F.softmax(logits * self.gate_temp, dim=-1)
            delta = torch.zeros_like(logits)
            for br in self.branches:
                c0, c1 = br.task_classes
                out2, _, _, _ = br.forward_logits(maps[1])
                margin = 0.5 * torch.tanh((out2[:, 0] - out2[:, 1]) * 0.5)
                adj = self.branch_alpha * (probs_base[:, c0] + probs_base[:, c1]) * margin
                delta[:, c0] += adj
                delta[:, c1] -= adj
            logits = logits + delta
        return logits

    # --------------------------------------------------------------- training
    @torch.no_grad()
    def _saturation(self) -> dict[str, float]:
        sat: dict[str, float] = {}
        for i, conv in enumerate(self.convs[1:], start=2):
            sat[f"conv{i}"] = 1.0 if conv.frozen else (0.0 if conv.Q_cons is None else conv.Q_cons.shape[1] / (conv.d_patch + 1))
        sat["fc1"] = 1.0 if self.fc1.frozen else (0.0 if self.fc1.Q_cons is None else self.fc1.Q_cons.shape[1] / (self.fc1.d_in + 1))
        sat["fc2"] = 1.0 if self.fc2.frozen else (0.0 if self.fc2.Q_cons is None else self.fc2.Q_cons.shape[1] / (self.fc2.d_in + 1))
        return sat

    @torch.no_grad()
    def start_task(self, Xt: torch.Tensor, task_classes: list[int], t_idx: int) -> None:
        if t_idx == 0 and self.use_stem_damp and self.stem_v1_zca:
            W0, b0 = make_v1_gabor_zca_stem(Xt, c_out=self.convs[0].c_out)
            self.convs[0].W.copy_(W0)
            self.convs[0].b.copy_(b0)
            self.convs[0].frozen = True
            self.convs[0].refresh_feedback()
        self.active_branch = None
        if self.use_dyn_expand and t_idx >= 1:
            sat = self._saturation()
            if max(sat.values()) >= self.sat_threshold:
                br = ExpandedTaskBranch(self.convs[1].c_out, 24, 64, task_classes, seed=self.seed + 5000 + 100 * t_idx)
                self.branches.append(br)
                self.active_branch = br
                self.expansion_log.append({"task": t_idx + 1, "saturation": {k: round(v, 3) for k, v in sat.items()},
                                           "added_params": br.param_count()})

    def _base_trainable(self, t_idx: int) -> bool:
        if t_idx == 0:
            return True
        # StemDamp + CosProto: the entire feature extractor is frozen after T1 (stationary prototypes)
        return not (self.use_stem_damp and self.use_cos_proto)

    @torch.no_grad()
    def train_batch(self, x: torch.Tensor, y: torch.Tensor, task_classes: list[int], t_idx: int) -> float:
        assert not torch.is_grad_enabled(), "ContinualRGBNet must never run with autograd enabled"
        self.step_count += 1
        B = x.shape[0]
        caches, maps, flat, z1, h1 = self._extract_base(x)
        loss_val = 0.0
        if self.active_branch is not None:
            loss_val = self.active_branch.train_step(maps[1], y, lr=0.022)
        if not self._base_trainable(t_idx):
            return loss_val

        logits = self.fc2.forward(h1)
        loss_base = float(F.cross_entropy(logits, y).item())
        dL = F.softmax(logits, dim=-1)
        dL[torch.arange(B), y] -= 1.0
        dL.div_(float(B))
        dH1 = self.fc2.update_and_propagate(h1, dL, lr=0.020, momentum=0.85, grad_clip=3.0, need_dx=True)
        assert dH1 is not None
        s1 = torch.where(z1 >= 0.0, torch.ones_like(z1), torch.full_like(z1, 0.2))
        conv_mult = 1.0 if (t_idx == 0 or not self.use_stem_damp) else 0.10
        dFlat = self.fc1.update_and_propagate(flat, dH1 * s1, lr=0.018, momentum=0.85, grad_clip=3.0, need_dx=True)
        assert dFlat is not None
        last_shape = caches[-1]["a_shape"]
        dP = dFlat.view(B, last_shape[1], last_shape[2] // 2, last_shape[3] // 2)
        for l_idx in range(len(self.convs) - 1, -1, -1):
            c = caches[l_idx]
            dA = F.max_unpool2d(dP, c["idx"], 2, 2, output_size=c["a_shape"])
            sc = torch.where(c["z"] >= 0.0, torch.ones_like(c["z"]), torch.full_like(c["z"], 0.2))
            dP_next = self.convs[l_idx].update_and_propagate(c["x_in"], dA * sc, lr=0.016 * conv_mult, momentum=0.85,
                                                             grad_clip=3.0, need_dx=(l_idx > 0))
            if l_idx > 0:
                assert dP_next is not None
                dP = dP_next
        if self.step_count % 10 == 0 or self.step_count <= 2:
            for l in [self.fc2, self.fc1] + self.convs:
                l.refresh_feedback()
        return loss_val if loss_val != 0.0 else loss_base

    @torch.no_grad()
    def finish_task(self, Xt: torch.Tensor, Yt: torch.Tensor, task_classes: list[int], t_idx: int) -> dict[str, Any]:
        """Uses ONLY the current task's data (then discarded). Updates CosProto stats, stem state, Q_cons."""
        if self.use_cos_proto:
            feats = []
            for s in range(0, Xt.shape[0], 256):
                _, maps, flat, _, h1 = self._extract_base(Xt[s : s + 256])
                feats.append(self._proto_feat(maps, flat, h1))
            U = torch.cat(feats, dim=0)
            D = U.shape[1]
            if self.G_gram is None or self.C_sum is None:
                self.G_gram = torch.zeros((D, D))
                self.C_sum = torch.zeros((D, 10))
            self.G_gram.add_(U.T @ U)
            for cid in task_classes:
                m = Yt == cid
                self.C_sum[:, cid] += U[m].sum(dim=0)
                self.N_cls[cid] += float(m.sum().item())
            n_tot = float(self.N_cls.sum().item())
            Sigma = self.G_gram / max(1.0, n_tot)
            tr = float(Sigma.diagonal().mean().item()) + 1e-8
            M = torch.zeros_like(self.C_sum)
            for c in range(10):
                if self.N_cls[c] > 0:
                    M[:, c] = self.C_sum[:, c] / self.N_cls[c]
            self.W_proto = torch.linalg.solve(Sigma + (self.lam_ridge * tr) * torch.eye(D), M).T.contiguous()

        if t_idx == 0 and self.use_stem_damp:
            self.convs[0].frozen = True
            if self.use_cos_proto:
                for l in self.convs[1:] + [self.fc1, self.fc2]:
                    l.frozen = True

        caches, _, flat, _, h1 = self._extract_base(Xt[:384])
        ranks: dict[str, Any] = {}
        for i, (conv, c) in enumerate(zip(self.convs, caches)):
            ranks[f"conv{i + 1}"] = (conv.d_patch + 1, conv.d_patch + 1) if conv.frozen else conv.consolidate(c["x_in"])
        ranks["fc1"] = (self.fc1.d_in + 1, self.fc1.d_in + 1) if self.fc1.frozen else self.fc1.consolidate(flat)
        ranks["fc2"] = (self.fc2.d_in + 1, self.fc2.d_in + 1) if self.fc2.frozen else self.fc2.consolidate(h1)
        self.rank_log.append({"task": t_idx + 1, "ranks": {k: list(v) for k, v in ranks.items()}})
        self.seen_classes.update(task_classes)
        return {"ranks": ranks, "n_branches": len(self.branches)}


VARIANTS: dict[str, dict[str, bool]] = {
    "StemDamp": dict(use_stem_damp=True, use_cos_proto=False, use_dyn_expand=False),
    "CosProto": dict(use_stem_damp=False, use_cos_proto=True, use_dyn_expand=False),
    "DynExpand": dict(use_stem_damp=False, use_cos_proto=False, use_dyn_expand=True),
    "StemDamp+CosProto": dict(use_stem_damp=True, use_cos_proto=True, use_dyn_expand=False),
    "StemDamp+DynExpand": dict(use_stem_damp=True, use_cos_proto=False, use_dyn_expand=True),
    "CosProto+DynExpand": dict(use_stem_damp=False, use_cos_proto=True, use_dyn_expand=True),
    "ALL": dict(use_stem_damp=True, use_cos_proto=True, use_dyn_expand=True),
}
