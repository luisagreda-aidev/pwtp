"""Example 3: Strictly 0-Backprop AND 0-Weight-Read Forward-Only Transformer.

Demonstrates `FwdOnlyTransformer` learning a multi-layer causal sequence task while NEVER
reading any forward weight matrix `W` during credit estimation (verified by NaN-corrupting
weights prior to `refresh_G_fwd()` and asserting exact 0.0 difference!).
"""

from __future__ import annotations

import torch
import pwtp


def main() -> None:
    vocab_size, seq_len = 32, 16
    model = pwtp.FwdOnlyTransformer(
        vocab_size=vocab_size,
        seq_len=seq_len,
        d_model=64,
        n_heads=4,
        d_ff=128,
        n_layers=2,
        seed=42,
        contrastive_probe=True,
        inv_refresh=4,
    )
    assert pwtp.verify_zero_autograd(model)["zero_autograd_verified"]

    gen = torch.Generator().manual_seed(42)
    seq = torch.randint(0, vocab_size, (16, seq_len + 1), generator=gen)
    seq[:, 1:] = (seq[:, :-1] * 3 + 5) % vocab_size
    x, y = seq[:, :-1], seq[:, 1:]

    for step in range(1, 21):
        loss = model.train_batch(x, y)
        if step in (1, 10, 20):
            print(f"  step={step:2d} | 0-BP + 0-W-read train_loss={loss:.4f}")

    # Structural 0-W-read integrity audit: corrupting W with NaN before refresh_G_fwd()
    # must produce bit-identical credit operator G_T (0.0 diff)!
    layer = model.blocks[0]["o"]
    G_clean = layer.est.estimate_G_T().clone()
    W_backup = layer.W.clone()
    layer.W.fill_(float("nan"))
    layer.refresh_G_fwd()
    G_after_nan = layer.G_T.clone()
    layer.W.copy_(W_backup)

    max_diff = float((G_clean - G_after_nan).abs().max().item())
    assert torch.isfinite(G_after_nan).all() and max_diff == 0.0
    print(f"0-W-read NaN weight corruption audit: PASS (max_diff={max_diff:.1f}, finite=True)")


if __name__ == "__main__":
    main()
