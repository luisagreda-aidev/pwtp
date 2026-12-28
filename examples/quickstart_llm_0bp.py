"""Example 1: Training a Modern RoPE+SwiGLU Causal LLM Without Backpropagation (PWTP-LLM v0.8.0).

Runs on either CUDA GPU (activating FP16 Tensor Cores + 7 Triton kernels) or CPU.
Strictly zero `loss.backward()` calls (`requires_grad=False`, `@torch.no_grad()` globally).
"""

from __future__ import annotations

import torch
import pwtp


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_cuda = device == "cuda"

    cfg = pwtp.ModernLLMConfig(
        vocab_size=256,
        seq_len=64,
        d_model=128,
        n_heads=4,
        n_kv_heads=4,
        d_ff=256,
        n_layers=4,
        tie_embeddings=True,
        group_size=64,
    )

    model = pwtp.PWTPModernLLMv08(
        cfg,
        seed=42,
        device=device,
        use_fp16=use_cuda,
        use_triton=use_cuda,
        use_flash_attn=(use_cuda and cfg.seq_len >= 512),
        cos_target=0.940,
        cos_cap=0.955,
        cos_target_lm=0.945,
        polar_mode="pe_4ns",
    )

    print(f"Initialized PWTPModernLLMv08 ({model.param_count():,} params) on {device}")
    print("Zero-autograd audit:", pwtp.verify_zero_autograd(model))

    # Structured synthetic token corpus (modular recurrence) for fast verifiable convergence
    gen = torch.Generator().manual_seed(42)
    data = torch.randint(0, cfg.vocab_size, (8, cfg.seq_len + 1), generator=gen)
    for t in range(1, cfg.seq_len + 1):
        data[:, t] = (data[:, t - 1] * 5 + 13) % cfg.vocab_size
    x, y = data[:, :-1].to(device), data[:, 1:].to(device)

    for step in range(1, 26):
        loss = model.train_batch(x, y, lr_scale=1.0)
        if step in (1, 5, 10, 25):
            val_loss, val_acc = model.eval_loss(x, y)
            cos = model.mean_credit_cosine()
            print(
                f"  step={step:2d} | train_loss={loss.item():.4f} | val_loss={val_loss:.4f} | "
                f"acc={val_acc * 100:5.1f}% | cos_mean={cos['blocks_mean']:.4f} | cos_max={cos['all_max']:.4f}"
            )

    assert pwtp.verify_zero_autograd(model)["zero_autograd_verified"]
    generated = model.generate(x[:1, :8], max_new_tokens=8, temperature=0.0)
    print("Prompt + greedy continuation:", generated[0].tolist())


if __name__ == "__main__":
    main()
