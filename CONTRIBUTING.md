# Contributing to PWTP

Contributions that preserve the scientific rigor, reproducibility, and zero-autograd invariants of **Polar-Woodbury Target Propagation (PWTP)** are welcome!

## Non-Negotiable Scientific Invariants

Any pull request modifying core training engines, kernels, or benchmarks must uphold:

1. **Strict Zero-Autograd Execution:**
   - Every trainable parameter tensor must be created with `requires_grad=False`.
   - Every forward, credit propagation, and optimizer step must run inside `@torch.no_grad()` and assert `not torch.is_grad_enabled()`.
   - `loss.backward()` and `torch.autograd.grad()` must never be invoked in any PWTP path (verified even when wrapped in `torch.enable_grad()`).
2. **Strict Non-Backprop Credit Separation:**
   - Measure and report per-layer and max credit cosine similarity $\cos(W_\ell, G_\ell)$ across all layers (including `lm_head`).
   - Do not allow hidden or output layers to collapse to exact symmetric weight transport ($\cos_{\max} \le 0.975$ cap).
3. **Fair Parity Benchmarking:**
   - Share byte-identical per-seed initialization across PWTP and PyTorch backpropagation baselines.
   - Grant backpropagation baselines (`Muon`, `AdamW`, `SGD`) matched learning-rate schedules, Lookahead, fused optimizers, and SDPA/FlashAttention kernels.
   - Report both equal-step and equal wall-clock numbers candidly, including negative results.
4. **Formal Proof Integrity (Lean 4):**
   - All theorems in `lean/` must compile with standalone Lean `4.36.0` (`0 Mathlib`, `0 sorryAx`, `0 native_decide`, `0 warnings`) and include explicit `#print axioms` checks plus corresponding negative control files (`NegControl*.lean`) verified to fail with `exit != 0`.

## Running the Full Verification Suite

```bash
pip install -e ".[dev]"
python -B scripts/verify_all.py
```

## Reporting Issues & Discussions

Please open a GitHub issue with:
- Hardware/software details (`pwtp info`),
- Exact command and random seed,
- Full error log or benchmark JSON output.
