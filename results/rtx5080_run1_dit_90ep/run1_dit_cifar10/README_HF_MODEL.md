---
license: mit
library_name: pytorch
tags:
  - zero-backpropagation
  - backpropagation-free
  - diffusion-transformer
  - rectified-flow
  - flow-matching
  - cifar-10
  - pwtp
  - lean4-verified
  - triton
  - bfloat16
datasets:
  - uoft-cs/cifar10
metrics:
  - fid
---

# PWTP-DiT-S/2 (`32.4M`) — Zero-Backpropagation Rectified Flow CIFAR-10 (`v0.9.1` · Official `FID-10K = 13.37`)

**Strictly `0 loss.backward()` · `100% @torch.no_grad()` · `requires_grad=False` on all 129 tensors · `cos_max = 0.9441 <= 0.975` · `0` skipped overflow steps across 35,000 updates.**

Created by **Luis Eduardo Agreda Gonzalez** (Independent Researcher, Caracas, Venezuela · ORCID: `0009-0005-0761-9337`).
- **Open-Source Framework & Lean 4 Proofs (196 Theorems):** https://github.com/luisagreda-aidev/pwtp
- **Zenodo Preprint (Concept DOI):** https://doi.org/10.5281/zenodo.25641480
- **Zero-Backprop Model Zoo Collection:** https://huggingface.co/collections/luisagreda-aidev/pwtp-zero-backprop-model-zoo-6b349ae6f19900f10d7a675d

---

## Flagship `v0.9.1` Samples (`0` Backpropagation, 90 Epochs, Heun-50 CFG=2.0)

![PWTP-DiT-S/2 0-BP Flagship 10x10 CIFAR-10 Grid (FID-10K = 13.37)](cifar10_0bp_flagship_10x10.png)

### Rectified Flow ODE Denoising Trajectory (`t = 0.0 → 1.0`, Pure Gaussian Noise to Sharp Class-Conditional Samples)

![0-BP ODE Denoising Trajectory](cifar10_0bp_ode_trajectory.png)

---

## Verified Benchmarks & Full Scientific Transparency

### 1. Flagship 90-Epoch Convergence (`v0.9.1`, `1× NVIDIA RTX 5080 Blackwell`, Native `BF16` + 5/5 Custom Zero-Autograd Triton Kernels)
- **Architecture:** `DiT-S/2` (`12` layers, `D=384`, `H=6`, `D_ff=1024`, `patch=2`, `N=256`, 2D Axial RoPE, AdaLN-Zero, SwiGLU, `32,434,188` params)
- **Training:** `35,000` steps (`B=128`, `89.6` full CIFAR-10 epochs), `0 loss.backward()`, `0` overflow skips, `cos_max = 0.9441 <= 0.975`
- **Inception-v3 Calibration (Real Test 10K vs Real Train 10K):** `FID-10K = 5.06`, `Real IS-10K = 10.02`

| Milestone (0 Backprop) | Steps | Epochs | Val Flow MSE | Inception-v3 FID-5K (Heun-30) | Notes |
|---|---:|---:|---:|---:|---|
| Early (`Exp 1A`) | `5,054` | `12.9` | `0.14630` | `51.59` | EMA `0.999` warmup lag |
| Mid | `15,000` | `38.4` | `0.14119` | `32.04` | Passes T4 Muon 12-min FID |
| Late | `25,000` | `64.0` | `0.13779` | `23.13` | Sharp object structures |
| Final 90-ep | `35,000` | `89.6` | `0.13685` | `19.04` | `skips = 0`, `cos_max = 0.9406` |
| **Final Heun-50 (`CFG=2.0`)** | **`35,000`** | **`89.6`** | **`0.13685`** | **`18.03` (FID-5K) / `13.37` (Official FID-10K)** | **Flagship checkpoint `pwtp_dit_s2_cifar10_90ep_bf16_0bp.pt`** |

### 2. Equal-Wall-Clock Comparisons vs Backpropagation (100% Honest Reporting Across Hardware & Precision)

| Benchmark | Method | Hardware / Precision | Throughput | Peak VRAM | FID-5K | IS |
|---|---|---|---:|---:|---:|---:|
| **12 min (`2× T4`, `v0.9.0`)** | **0-BP PWTP-DiT-S/2** | `2× T4` (`FP16`, 10-bit mantissa) | **`448.7 img/s`** (`1.47×`) | **`4,613 MB`** | **`43.76`** *(beats AdamW)* | **`3.944`** |
| 12 min (`2× T4`, `v0.9.0`) | Backprop AdamW (Fused+SDPA) | `2× T4` (`FP16` AMP) | `305.6 img/s` | `4,990 MB` | `56.73` | `3.587` |
| 12 min (`2× T4`, `v0.9.0`) | Backprop Muon-5NS (Batched+SDPA) | `2× T4` (`FP16` AMP) | `292.4 img/s` | `4,897 MB` | `33.86` | `3.920` |
| **10 min (`1× RTX 5080`, `v0.9.1`)** | **0-BP PWTP-DiT-S/2** | `1× RTX 5080` (`BF16`, 7-bit mantissa) | **`1,078.1 img/s`** (`1.45×`) | **`8,082 MB`** (`-9.6%`) | `51.59` *(see precision note)* | **`3.896`** |
| 10 min (`1× RTX 5080`, `v0.9.1`) | Backprop AdamW (Fused+SDPA) | `1× RTX 5080` (`BF16` AMP, FP32 grads) | `757.4 img/s` | `8,943 MB` | `33.69` | `3.670` |
| 10 min (`1× RTX 5080`, `v0.9.1`) | Backprop Muon-5NS (Batched+SDPA) | `1× RTX 5080` (`BF16` AMP, FP32 grads) | `743.0 img/s` | `8,859 MB` | `28.05` | `3.824` |

> **Honest Precision Finding:** On `RTX 5080`, native `BF16` (`7`-bit mantissa) completely eliminates `FP16` overflow (`0` skips across `35,000` steps) while delivering **`1.45×` higher throughput** and **`-9.6%` lower VRAM** than fast SDPA Backprop — and scales smoothly to **`Official FID-10K = 13.37`** at 90 epochs. However, in the short 10-minute equal-wall-clock window, propagating local 0-BP credit through 12 layers in 7-bit `BF16` (plus slower EMA `0.999` warmup) lags PyTorch AMP Backprop (which accumulates master gradients in FP32), whereas 10-bit `FP16` on `2× T4` beat `Backprop AdamW` (`43.76` vs `56.73`).

![Run 1 Summary](run1_dit_cifar10_summary.png)

---

## Checkpoints Included
- **`pwtp_dit_s2_cifar10_90ep_bf16_0bp.pt` (`247.47 MiB`, RECOMMENDED FLAGSHIP `v0.9.1`)** — 90 epochs, **Official `FID-10K = 13.37`**, `0` backprop, SHA-256: `65689F81276D9359EE5D13BDE42BEB9417A44895A870688B6011FA5D07B0AC1A`
- **`pwtp_dit_s2_cifar10_0bp.pt` (`247.5 MiB`, archive `v0.9.0`)** — original 12-minute `2× T4` `FP16` equal-wall-clock checkpoint (`FID-5K = 43.76`).

## Quickstart Inference (CPU or GPU, Zero Autograd)
```python
import torch
from huggingface_hub import hf_hub_download
from wtp.pwtp_dit_gpu import PWTPDiT

ckpt = hf_hub_download("luisagreda-aidev/pwtp-dit-s2-cifar10-0bp", "pwtp_dit_s2_cifar10_90ep_bf16_0bp.pt")
device = "cuda" if torch.cuda.is_available() else "cpu"
model, meta = PWTPDiT.load_checkpoint(ckpt, device=device, use_bf16=(device == "cuda"))
# Generate 10 class-conditional CIFAR-10 images (one per class: airplane..truck)
y = torch.arange(10, dtype=torch.long)
imgs = model.sample_ode(10, y, steps=50, cfg_scale=2.0, method="heun", use_ema=True, seed=42)
print("Generated:", imgs.shape, "| Official FID-10K:", meta.get("fid_10k"))
```
