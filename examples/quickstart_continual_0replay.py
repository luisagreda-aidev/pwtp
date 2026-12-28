"""Example 2: Zero-Replay Continual Learning Without Backpropagation (`Q_cons` Joint [W|b]).

Demonstrates sequential Task A -> consolidate(Q_cons) -> Task B training inside `@torch.no_grad()`
with zero stored raw data from Task A, verifying orthogonal null-space protection and zero autograd.
"""

from __future__ import annotations

import torch
import pwtp


def make_task_data(seed: int, label_offset: int, shift: float, n: int = 256, d: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    c0 = torch.randn(d, generator=g) + shift
    c1 = -c0 + 0.5 * torch.randn(d, generator=g)
    x0 = c0 + 0.45 * torch.randn(n // 2, d, generator=g)
    x1 = c1 + 0.45 * torch.randn(n // 2, d, generator=g)
    x = torch.cat([x0, x1], dim=0)
    y = torch.cat([torch.full((n // 2,), label_offset), torch.full((n // 2,), label_offset + 1)])
    perm = torch.randperm(n, generator=g)
    return x[perm], y[perm]


def main() -> None:
    x_a, y_a = make_task_data(seed=42, label_offset=0, shift=1.2)
    x_b, y_b = make_task_data(seed=77, label_offset=2, shift=-1.2)

    net = pwtp.WTPNetwork(
        dims=[32, 64, 64, 4],
        seed=42,
        lr=0.03,
        rank=16,
        polar_step=False,
    )
    assert pwtp.verify_zero_autograd(net)["zero_autograd_verified"]

    # Train Task A (classes 0, 1)
    for _ in range(40):
        net.train_batch(x_a, y_a)
    acc_a_before = float((net.predict(x_a) == y_a).float().mean().item())

    # Consolidate Task A subspace via SVD (stores ONLY orthogonal basis Q_cons, 0 raw samples!)
    info = net.consolidate(x_a, energy_threshold=0.96, max_rank_frac=0.72)

    # Train Task B (classes 2, 3) with zero replay of Task A
    for _ in range(40):
        net.train_batch(x_b, y_b)
    acc_a_after = float((net.predict(x_a) == y_a).float().mean().item())
    acc_b_after = float((net.predict(x_b) == y_b).float().mean().item())

    assert pwtp.verify_zero_autograd(net)["zero_autograd_verified"]
    print(f"Consolidated ranks (joint [W|b]): {info['consolidated_ranks']} / {info['dims_aug']}")
    print(f"Task A accuracy: {acc_a_before * 100:.1f}% -> {acc_a_after * 100:.1f}% (0 replay, single 4-class head)")
    print(f"Task B accuracy: {acc_b_after * 100:.1f}% | Mean CIL accuracy: {50.0 * (acc_a_after + acc_b_after):.1f}%")


if __name__ == "__main__":
    main()
