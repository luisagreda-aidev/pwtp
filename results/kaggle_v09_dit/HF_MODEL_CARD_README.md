---
license: mit
library_name: pwtp
tags:
  - diffusion-transformer
  - rectified-flow
  - flow-matching
  - zero-backpropagation
  - backprop-free
  - pwtp
  - dit
  - cifar10
  - image-generation
  - triton
datasets:
  - uoft-cs/cifar10
metrics:
  - fid
  - inception_score
---

# PWTP-DiT-S/2 (32.4M) — Zero-Backpropagation Rectified Flow / Diffusion Transformer on CIFAR-10

**Author:** Luis Eduardo Agreda Gonzalez (Independent Researcher, Caracas, Venezuela · ORCID: [0009-0005-0761-9337](https://orcid.org/0009-0005-0761-9337))
**Framework:** [PWTP — Polar-Woodbury Target Propagation](https://github.com/luisagreda-aidev/pwtp) (`v0.9.0`)
**Preprint Concept DOI:** [10.5281/zenodo.25641480](https://doi.org/10.5281/zenodo.25641480)

> **100% Zero-Backpropagation Generative Vision Model:** Every single parameter has `requires_grad=False`, `loss.backward()` is **never** called anywhere during training or sampling, and non-backprop credit separation is strictly enforced across every linear projection (`max cos(W, G) = 0.9407 <= 0.975`, zero raw `W^T` weight transport).

## Model Summary

| Property | Value |
|---|---|
| Architecture | `PWTP-DiT-S/2` (`L=12, D=384, H=6, D_ff=1024, patch=2, N=256`) |
| Parameters | `32,434,188` (`32.4M`) |
| Positional Encoding | 2D Axial RoPE (exact orthogonal adjoint `R(-theta_y, -theta_x)` in Triton) |
| Conditioning & Norm | AdaLN-Zero parameterless RMSNorm (fused Triton SRAM) + SwiGLU FFN |
| Training Objective | Class-conditional Rectified Flow (SD3 logit-normal `t`, CFG `p_drop=0.10`, EMA `0.995`) |
| Training Algorithm | **0-BP PWTP v0.9.0** (Adaptive-$\lambda$ Group-GN + 3D Woodbury + Minimax `pe_4ns` + Fused Triton AdamW) |
| Hardware & Budget | `2× NVIDIA Tesla T4 (15.64 GB)` · `720 s` (12 min) · `2,437` steps (`B_global=128`, `6.24` epochs) |
| Max Credit Cosine | `0.9407` (`<= 0.975` across all blocks & AdaLN/output heads; `0` skipped FP16 steps) |
| Checkpoint File | `pwtp_dit_s2_cifar10_0bp.pt` (`259.5 MB`) |
| Checkpoint SHA-256 | `37DAD7D8CCF171B5B32DBA35D092818A77CE5A7303A73AE926B6596B13237123` |

## Equal Wall-Clock Showdown on `2× NVIDIA T4` (`720 s`, Identical Init, Heun-30 + CFG `1.5`)

| Method | Steps (`720 s`) | `2× T4` Throughput (Scaling) | GPU0 Peak VRAM | Inception-v3 **FID-5K** (↓) | **Inception Score** (↑) | Max `cos(W,G)` |
|---|---:|---:|---:|---:|---:|---:|
| **`0-BP PWTP-DiT v0.9.0` (`0 loss.backward()`)** | **`2,437`** | **`448.7 img/s` (`1.99×`)** | **`4,613 MB`** | **`43.76`** | **`3.944` (#1)** | **`0.9407`** |
| `Backprop Muon-5NS (Batched + PyTorch SDPA)` | `1,628` | `292.4 img/s` (`1.81×`) | `4,901 MB` | **`33.86`** | `3.910` | `1.000` (`W^T`) |
| `Backprop AdamW (Fused + PyTorch SDPA)` | `1,706` | `305.6 img/s` (`1.76×`) | `4,990 MB` | `56.73` | `3.587` | `1.000` (`W^T`) |

*Inception-v3 calibration reference: Real-vs-Real CIFAR-10 FID-5K = `10.09`, Real IS = `9.80`. All three arms start from byte-identical AdaLN-Zero weights (`seed=42`) and evaluate 5,000 class-balanced samples (500/class) using identical noise seeds.*

### Unedited Visual Samples (`12 min` Equal Wall-Clock, Identical Noise Seeds)

| `0-BP PWTP-DiT v0.9.0` (`FID-5K = 43.76`, `0 loss.backward()`) | `Backprop AdamW (Fused+SDPA)` (`FID-5K = 56.73`) |
|---|---|
| ![0-BP PWTP-DiT CIFAR-10](cifar10_0bp_pwtp_grid.png) | ![Backprop AdamW CIFAR-10](cifar10_bp_adamw_grid.png) |

![PWTP-DiT v0.9.0 Benchmark Summary](pwtp_v09_dit_summary.png)

### Key Takeaways (Honest Scientific Scope)
- **Decisively beats `Backprop AdamW (Fused + PyTorch SDPA)`** across every metric simultaneously: **`-12.96` better FID-5K** (`43.76` vs `56.73`), **`+0.357` higher Inception Score** (`3.944` vs `3.587`), **`1.47×` higher `2× T4` throughput** (`448.7` vs `305.6 img/s`), and **`-377 MB` lower VRAM** (`4,613` vs `4,990 MB`).
- **Versus `Backprop Muon-5NS (Batched + PyTorch SDPA)`:** `0-BP PWTP-DiT` is **`1.53×` faster**, uses **`-288 MB` less VRAM**, and ranks **#1 in Inception Score** (`3.944` vs `3.910`), while `Backprop Muon-5NS` achieves lower FID-5K (`33.86` vs `43.76`) by using exact `W^T` gradients on the `10.6M` AdaLN-Zero conditioning layers.
- **High-Resolution Long-Sequence VRAM (`128×128`, `N=1,024` tokens, `1× T4`):** `0-BP PWTP-DiT (Bidirectional Triton Flash-Credit O(N))` reduces peak VRAM by **`-14.1%` to `-22.7%`** versus `Backprop AdamW + PyTorch SDPA` (`12.04 GB` vs `14.02 GB` at `B=48`, `49,152` tokens/step), with an explicit latency trade-off (`~5.6×` slower on Turing `sm_75` at `N=1,024` due to two-pass Triton recomputation).

## Quickstart Inference (CPU or GPU, `0` Backprop Dependencies)

```bash
pip install git+https://github.com/luisagreda-aidev/pwtp.git
pwtp sample-dit \
  --checkpoint pwtp_dit_s2_cifar10_0bp.pt \
  --classes 0,1,2,3,4,5,6,7,8,9 \
  --n-samples 20 --nrow 10 --steps 30 --cfg 1.5 --seed 42 \
  --out cifar10_samples.png
```

### Python API

```python
import torch, pwtp

model, meta = pwtp.PWTPDiT.load_checkpoint("pwtp_dit_s2_cifar10_0bp.pt", device="cuda")
assert pwtp.verify_zero_autograd(model)["zero_autograd_verified"]

classes = torch.arange(10)  # 0=airplane ... 9=truck
imgs = model.sample_ode(10, classes, steps=30, cfg_scale=1.5, method="heun", use_ema=True, seed=42)
# imgs shape: (10, 3, 32, 32) in [-1, 1]
```

## Formal Verification
Core DiT invariants (2D Axial RoPE exact adjointness/norm preservation, parameterless RMSNorm radial projection orthogonality, AdaLN-Zero residual identity, bidirectional Softmax zero-sum credit, Rectified Flow straight-line secant, Heun 2nd-order exactness, and CFG linear interpolation) are formally verified in Lean 4.36.0 (`lean/WTP_DiT.lean`: `20/20` proofs, `0 sorryAx`, `0 native_decide`, `3/3` negative controls rejected — part of the framework's `156` verified theorems).

## Limitations
- Trained for `12 minutes` (`6.24` CIFAR-10 epochs) as an equal-wall-clock scientific comparison; longer training (`50–200` epochs) lowers FID further.
- Output resolution of this checkpoint is `32×32` (CIFAR-10 classes only).

## Citation

```bibtex
@misc{agreda2026pwtp,
  author       = {Agreda Gonzalez, Luis Eduardo},
  title        = {Polar-Woodbury Target Propagation (PWTP): Competitive Deep Training Without Backpropagation},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25641480},
  url          = {https://github.com/luisagreda-aidev/pwtp}
}
```
