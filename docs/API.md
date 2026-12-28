# PWTP Public API & CLI Reference (`v0.8.0`)

Install in editable or standard mode:

```bash
pip install -e .
```

Both `import pwtp` (recommended public facade) and `import wtp` (internal research namespace preserved for backward compatibility with all benchmarks) are supported.

## 1. Modern Causal LLM Training Without Backpropagation (`PWTPModernLLMv08`)

```python
import torch
from pwtp import ModernLLMConfig, PWTPModernLLMv08, verify_zero_autograd

cfg = ModernLLMConfig(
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

device = "cuda" if torch.cuda.is_available() else "cpu"
model = PWTPModernLLMv08(
    cfg,
    seed=42,
    device=device,
    use_fp16=(device == "cuda"),
    use_triton=(device == "cuda"),
    use_flash_attn=(device == "cuda" and cfg.seq_len >= 512),
    cos_target=0.940,
    cos_cap=0.955,
    cos_target_lm=0.945,
    polar_mode="pe_4ns",
)

# Verify strictly zero autograd
audit = verify_zero_autograd(model)
assert audit["zero_autograd_verified"]

x = torch.randint(0, cfg.vocab_size, (4, cfg.seq_len), device=device)
y = torch.randint(0, cfg.vocab_size, (4, cfg.seq_len), device=device)
loss = model.train_batch(x, y, lr_scale=1.0)
cos_stats = model.mean_credit_cosine()  # blocks_mean, lm_head, all_max <= 0.975
```

### Multi-GPU 2× T4 Wrapper (`DataParallelPWTP2GPUv08`)

```python
from pwtp import DataParallelPWTP2GPUv08

dp = DataParallelPWTP2GPUv08(model, secondary_device="cuda:1")
loss = dp.train_batch(x_global, y_global, lr_scale=1.0)
dp.close()
```

## 2. CPU Deep Transformers, Rust-Accelerated ResNet-8, 0-$W$ Forward-Only & ContinualRGB

| Class | Module | Capabilities |
|---|---|---|
| `ExpCreditTransformer` | `pwtp` / `wtp.exp_tf_credit` | 6L Causal Transformer (`Head-GN`, `align_match`, `Woodbury`, `Polar Express`, Lookahead) |
| `TurboDeepPWTPResNet` | `pwtp` / `wtp.exp_resnet_turbo` | 9-Conv Deep ResNet-8 with 7 multi-threaded Rust NHWC C-ABI kernels |
| `FwdOnlyTransformer` / `FwdOnlyConvNet` | `pwtp` / `wtp.exp_fwd_only_deep` | Strictly **0-BP AND 0-$W$-read** online covariance credit probes |
| `ContinualRGBNet` | `pwtp` / `wtp.exp_continual_rgb` | Zero-replay Class-Incremental learning (`StemDamp`, `CosProto`, `DynExpand`, joint `[W|b]` `Q_cons`) |
| `WTPNetwork` / `TurboPWTP*` | `pwtp` / `wtp.wtp_core`, `wtp.turbo_pwtp` | Fast MLPs, 2D CNNs, and 2L Transformers (`Q_cons` continual consolidation) |

## 3. Command-Line Interface (`pwtp`)

```bash
pwtp info                           # Hardware, PyTorch, Triton, Rust, Lean 4, DOI summary
pwtp quickstart --steps 10          # Live 0-BP PWTPModernLLMv08 demo + zero-autograd certificate
pwtp verify                         # Run all Python unit test suites
pwtp verify --lean                  # Run Python tests + all 136 Lean 4 proofs & 20/20 neg controls
pwtp build-rust                     # Compile src/wtp/exp_rust_ops/resnet_ops.rs locally
```
