# PWTP Architecture & Mathematical Design (`v0.1–v0.8.0`)

**Polar-Woodbury Target Propagation (PWTP)** replaces reverse-mode automatic differentiation (`loss.backward()`, symmetric weight transport $W^\top$, and autograd tape retention) with local, algebraically verified credit propagation, low-rank bilinear curvature preconditioning, and minimax spectral orthogonalization.

## 1. Zero-Autograd Execution Contract

Every PWTP model (`WTPNetwork`, `TurboPWTP*`, `DeepPWTP*`, `ExpCreditTransformer`, `TurboDeepPWTPResNet`, `FwdOnly*`, `ContinualRGBNet`, `PWTPModernLLM`, `PWTPModernLLMv07`, `PWTPModernLLMv08`) enforces:

- Every trainable weight tensor is created with `requires_grad=False`.
- Every training step runs inside `@torch.no_grad()` and executes `assert not torch.is_grad_enabled()`.
- Even when wrapped inside `with torch.enable_grad():`, zero autograd graphs are constructed and `loss.backward()` is never called.

## 2. Core Algorithmic Pillars

### 2.1 Head-Aware & Adaptive-$\lambda$ Group Gauss–Newton Credit
Rather than transporting $W_\ell^\top$ (backpropagation) or flattening all singular values to unity (global polar), PWTP partitions matrices into attention heads (`Head-GN`) or balanced channel groups (`Group-GN`, $O(d g^2)$ linear in width $d$):

$$G_b^\top(\lambda_b) = c_b \bigl(W_b W_b^\top + \lambda_b I_g\bigr)^{-1} W_b$$

In **`PWTP-LLM v0.8.0 Apex-GPU`**, fixed $\lambda_{\text{gn}}$ is replaced by **Adaptive-$\lambda$ Group-GN** using the exact Gram-only cosine identity (proven in `lean/WTP_Adaptive.lean`, zero extra $W$-space matmuls):

$$\cos\bigl(W_b, G_b(\lambda_b)\bigr) = \frac{\operatorname{tr}(P_b A_b)}{\sqrt{\operatorname{tr}(A_b)\,\operatorname{tr}(P_b A_b P_b)}}, \qquad A_b = W_b W_b^\top,\quad P_b = (A_b + \lambda_b I_g)^{-1}$$

- **Strict Monotonicity:** Proven in Lean 4 (`adaptive_cos_sq_deriv_strict_pos`, `adaptive_cos_sq_two_point_strict_mono`) — $\cos^2(\lambda)$ strictly increases with $\lambda$ whenever $A_b$ is non-isotropic, and stays strictly $< 1$ for every finite $\lambda > 0$ (`adaptive_strict_non_bp_separation`).
- **Practical Impact:** On `lm_head` ($50{,}257 \times d$), a 7-step monotone bisection over $K \in \{3..6\}$ tiny $128 \times 128$ Gram blocks ($< 0.2\text{ ms}$) eliminates the `v0.6.2`/`v0.7.0` Zipf cosine drop (`0.8001` $\to$ `0.9438–0.9450`), while a contractive log-$\lambda$ servo keeps every hidden block locked in `[0.935, 0.948]`, strictly respecting the non-BP cap $\cos_{\max} \le 0.975$.

### 2.2 Scale-Invariant Associative Woodbury Curvature + Minimax Polar Express
- **Two-Sided Associative Woodbury:** Pre-cached rank-$r$ sketches $(Q_{\text{in}}, s_{\text{in}})$ and $(Q_{\text{out}}, s_{\text{out}})$ precondition $g_W = dY^\top X$ via $P_{\text{out}}(dY^\top X)P_{\text{in}}$ in two BLAS `addmm` calls of $O(d_{\text{out}} d_{\text{in}} r)$. Normalizing $\lambda_{\text{adapt}} = \lambda_{\text{rel}}\mu_{\text{tr}}$ guarantees exact invariance under $1024\times$ FP16 credit scaling (`lean/WTP_GPU.lean`).
- **Non-Stationary Minimax Polar Express (`pe_4ns`, Amsel et al. 2025):** Replaces stationary Jordan Newton–Schulz polynomials with optimal per-iteration quintic polynomials on 3D-stacked shape groups (`qkv`, `o`, `gu`, `d`) in FP16 pure `bmm`.

### 2.3 Seven Zero-Autograd Triton GPU Kernels (`v0.7.0`–`v0.8.0`)
Verified on NVIDIA Tesla T4 (`sm_75`, CUDA 13.0, Triton 3.6.0):
1. **Fused Chunked Cross-Entropy + Analytic Credit** (`7.18×` faster than PyTorch, `0.0` loss diff).
2. **Fused SwiGLU Forward & Analytic Credit**.
3. **Fused Causal Softmax Forward & Zero-Sum Credit** (fast path for $T \le 256$).
4. **Fused Pre-RMSNorm Forward & Credit**.
5. **FP32-Verified Fused RoPE Forward & Exact Inverse $R(-\theta)$ Credit** (`1.95e-3` vs FP32 — more accurate than double-rounded PyTorch FP16 `3.38e-3`).
6. **Fused Triton `AdamW + FP16 Shadow Copy`** (`3.07×` faster than eager PyTorch, `p_diff = 7.45e-9`) running concurrently on a dedicated CUDA stream with zero-copy tied embedding accumulation.
7. **Zero-Autograd Triton Flash-Credit Causal Attention** (`O(T)` VRAM, zero $T \times T$ HBM materialization, computing $(U, \text{LSE})$ and exact $\Delta_i = \langle U_i, dU_i \rangle$ contraction in SRAM; unlocks `123.55M` GPT-2 Small at $T=512, B=16$ where `Backprop AdamW+SDPA` hits CUDA OOM).

### 2.4 Seven Multi-Threaded Rust NHWC C-ABI CPU Kernels
`src/wtp/exp_rust_ops/resnet_ops.rs` (852 lines, zero external crates, persistent `Condvar` thread pool) accelerates end-to-end `channels_last` Deep ResNet-8 by `1.41×` over PyTorch `Muon-5NS` on consumer CPUs.

### 2.5 Pure 0-$W$-Read Forward-Only Deep & Zero-Replay Continual Learning
- **`FwdOnlyTransformer` / `FwdOnlyConvNet`:** Hold zero references to $W$ (audited via `NaN` weight corruption prior to refresh $\to$ `0.0` diff), estimating damped Gauss–Newton credit solely from forward activations and contrastive forward probes with exact Frobenius norm calibration (`lean/WTP_SwarmExp.lean`).
- **`ContinualRGBNet` & LLM $Q_{\text{cons}}$:** Joint $[W \mid b]$ null-space projection (`lean/WTP_GPU.lean`: zero drift + exact Pythagorean conservation) combined with unsupervised Task-1 V1 Gabor-ZCA stem, multi-scale RLS prototypes ($D=1344$), and zero-drift self-gated branches.
