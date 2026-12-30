---
license: mit
library_name: pwtp
tags:
  - medical-imaging
  - continual-learning
  - zero-backpropagation
  - backprop-free
  - replay-free
  - privacy-preserving
  - pwtp
  - medmnist
  - resnet
datasets:
  - medmnist/pathmnist
  - medmnist/bloodmnist
  - medmnist/dermamnist
  - medmnist/organamnist
  - medmnist/octmnist
metrics:
  - accuracy
---

# PWTP-MedContinual v0.11.0 (`11.2M`) — Zero-Backpropagation Replay-Free Continual Medical Vision Across 5 Clinical Modalities

**Author:** Luis Eduardo Agreda Gonzalez (Independent Researcher, Caracas, Venezuela · ORCID: [0009-0005-0761-9337](https://orcid.org/0009-0005-0761-9337))
**Framework:** [PWTP — Polar-Woodbury Target Propagation](https://github.com/luisagreda-aidev/pwtp) (`v0.11.0`)
**Preprint Concept DOI:** [10.5281/zenodo.25641480](https://doi.org/10.5281/zenodo.25641480)

> **Research-Only Prototype — NOT for Clinical Diagnosis.**
> **100% Zero-Backpropagation & Zero-Replay:** Every single one of the `11,183,335` parameters has `requires_grad=False`, `loss.backward()` is **never** invoked (`max cos(W, G) = 0.9406 <= 0.975`, `0` skipped FP16 steps), and **`stored_patient_images = 0`** (only compact orthonormal subspace bases `Q_cons` and second-order Woodbury sufficient statistics cross hospital boundaries).

## Model Summary

| Property | Value |
|---|---|
| Architecture | `PWTP-MedResNet-12M` (`11.18M` ResNet-18 with **Stateless Parameterless GroupNorm `affine=False`** + Safe SiLU, `21` Conv2d layers, ZERO BatchNorm drift) |
| Training Algorithm | **0-BP PWTP v0.11.0** — Adaptive-$\lambda$ Group-GN Credit + **Subspace-Protected Polar Express (`SP-PE`)** + Orthogonal Null-Space Consolidation (`Q_cons`) + Privacy-Safe Woodbury Ridge Head |
| Clinical Stream (Exp 1) | 5 Official `MedMNIST v2` Modalities (`64×64` RGB, `39` classes, `31,384` unseen official test images): `PathMNIST (9)` → `BloodMNIST (8)` → `DermaMNIST/HAM10000 (7)` → `OrganAMNIST (11)` → `OCTMNIST (4)` |
| Hardware & Budget | `2× NVIDIA Tesla T4 (15.64 GB)` · `750` steps/modality (`B_global=128`) · `549.8 img/s` (#1 fastest continual arm on `2× T4`) |
| Stored Patient Images | **`0`** (HIPAA/GDPR replay-free design) |
| Max Credit Cosine | `0.9406` (`<= 0.975` across all 21 conv layers & heads; `0` skipped FP16 overflow steps) |
| Checkpoint 1 (5-Hospital) | `pwtp_medcontinual_11m_5mod_0bp.pt` (`189.4 MB`) · SHA-256: `3E630462A40BBD68F3D7DA69AAB72738F9DB50890536C9B13F09EB1F7AF2EDC6` |
| Checkpoint 2 (`Split-PathMNIST` CIL) | `pwtp_medcontinual_splitpath_0bp.pt` (`174.3 MB`) · SHA-256: `A7F5B1226661010071A6C961A489AB570924825EC3EC9DEA040C6AAF0A5E50F6` |

## 1. 5-Hospital Multi-Modality Continual Learning Showdown (`2× T4`, ZERO Replay, `31,384` Unseen Test Scans)

All arms share the exact byte-identical `11.18M` ResNet-18-GN initialization (`seed=42`) and see the exact same `750` batches per clinical modality (`0` stored past patient images, except the privacy-violating `Joint Oracle` upper bound):

| Method | `2× T4` Throughput | GPU0 Peak VRAM | **Final 5-Hospital Avg Acc** (↑) | **Avg Forgetting** (↓) | H1 Path | H2 Blood | H3 Derma | H4 OrganCT | H5 OCT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Backprop AdamW Joint Oracle*` *(pools all 66,966 images)* | `511.6 img/s` | `959 MB` | `83.76%` | `0.00%` | `83.4%` | `97.0%` | `74.8%` | `88.6%` | `75.0%` |
| `Backprop AdamW + LwF` *(keeps frozen teacher, 0-Replay)* | `342.0 img/s` | `2,205 MB` | **`53.22%`** | **`40.55%`** | `33.0%` | `20.3%` | `67.0%` | `64.4%` | `81.4%` |
| **`0-BP PWTP-MedContinual v0.11.0` (`0` backprop, 0-Replay)** | **`549.8 img/s` (#1)** | **`1,817 MB`** | **`48.12%`** | **`48.20%`** | `18.2%` | **`47.2%` (#1)** | `62.4%` | `34.9%` | `77.9%` |
| `Backprop AdamW` *(Naive Sequential, 0-Replay)* | `511.9 img/s` | `2,565 MB` | `40.16%` | `57.92%` | `10.2%` | `16.9%` | `63.2%` | `26.4%` | `84.1%` |
| `Backprop AdamW + Online EWC` *(Fisher, 0-Replay)* | `501.5 img/s` | `1,012 MB` | `39.09%` | `58.24%` | `15.9%` | `26.3%` | `55.6%` | `16.8%` | `80.9%` |
| `Backprop Muon-5NS` *(Naive Sequential, 0-Replay)* | `435.3 img/s` | `924 MB` | `38.21%` | `62.95%` | `17.0%` | `16.9%` | `39.5%` | `33.8%` | `83.8%` |

- **Immediate Single-Modality Learning (Diagonal Accuracy, `0 loss.backward()`):** `PathMNIST 88.18%` (beats `AdamW 83.82%` & `EWC 84.62%`), **`BloodMNIST 98.07%` (#1 overall)**, **`DermaMNIST 78.30%` (#1 overall)**, `OrganAMNIST 90.94%`, `OCTMNIST 77.90%`.
- **Beats `Backprop + Online EWC` (`+9.03 pp`), `Backprop AdamW` (`+7.96 pp`), and `Backprop Muon-5NS` (`+9.91 pp`)** while running **`1.61×` faster than `LwF`** (`549.8` vs `342.0 img/s`) and using **`-29.2%` less GPU0 VRAM than `Backprop AdamW`**.
- **Honest Scientific Scope (Gap vs `LwF`):** `Backprop + LwF` retained `+5.10 pp` higher final average accuracy (`53.22%` vs `48.12%`). Per-layer energy threshold `0.92` leaves `8%` variance unprotected per layer across 20 residual layers (`0.92^20 = 18.9%` theoretical survival vs `18.2%` observed on H1 `PathMNIST`), whereas `H2 BloodMNIST` retained **`47.2%`** (more than double `LwF`'s `20.3%`). Raising `energy_thresh` to `0.985–0.99` is the clear next step for `v0.11.1`.

## 2. Hard Task-ID-Free Class-Incremental `Split-PathMNIST` (`3 × 3 = 9` Classes, Single Unified Head, `0` Replay)

| Method (`7,180` unseen colon pathology test patches, NO Task ID at inference) | **Unified 9-Class Acc** (↑) | Phase 1 (`0–2`) | Phase 2 (`3–5`) | Phase 3 (`6–8`) |
|---|---:|---:|---:|---:|
| `Backprop AdamW Joint Oracle*` *(all 9 classes pooled)* | `87.31%` | `96.8%` | `81.6%` | `82.7%` |
| `Backprop AdamW + LwF` *(teacher distillation, 0-Replay)* | **`48.93%`** | `77.7%` | `45.0%` | `22.4%` |
| **`0-BP PWTP-MedContinual + Privacy-Safe Woodbury` (`0` backprop, 0-Replay)** | **`37.51%`** | `11.3%` | `7.6%` | **`93.4%`** |
| `Backprop AdamW` *(Naive CIL, 0-Replay)* | `31.06%` | `0.0%` | `0.0%` | `93.1%` |
| `Backprop AdamW + Online EWC` *(0-Replay)* | `30.59%` | `0.0%` | `0.0%` | `91.7%` |

`0-BP PWTP-MedContinual + Woodbury` beats `Backprop AdamW` (`+6.45 pp`) and `Backprop + Online EWC` (`+6.92 pp`) — the only non-distillation method to avoid total `0.0% / 0.0%` collapse on Phases 1 & 2 — while `Backprop + LwF` leads by `+11.42 pp`.

### Verified Continual Learning Diagnostics & Unseen Clinical Predictions

![PWTP-MedContinual 5-Hospital & Split-PathMNIST Summary](pwtp_v011_med_continual_summary.png)

![Q_cons Orthogonal Subspace Utilization Across 21 Conv2d Layers](pwtp_v011_subspace_rank_and_drift.png)

![Unseen Clinical Test Predictions After All 5 Hospitals](pwtp_v011_med_sample_predictions.png)

## Quickstart Inference (CPU or GPU, `0` Backprop)

```bash
pip install git+https://github.com/luisagreda-aidev/pwtp.git

# Modality-specific inference (task-id: 0=Path, 1=Blood, 2=Derma, 3=OrganCT, 4=OCT)
pwtp diagnose-med \
  --checkpoint pwtp_medcontinual_11m_5mod_0bp.pt \
  --image sample_scan.png --task-id 1 --top-k 3

# Task-ID-Free Unified 39-class Privacy-Safe Woodbury Head
pwtp diagnose-med \
  --checkpoint pwtp_medcontinual_11m_5mod_0bp.pt \
  --image sample_scan.png --woodbury --top-k 3
```

## Formal Verification
`lean/WTP_MedContinual.lean` formally proves `20/20` standalone Lean 4.36.0 theorems (`0 Mathlib`, `0 sorryAx`, `0 native_decide`, `3/3` negative controls rejected — total framework **`196` theorems & `29/29` negative controls**), including **Subspace-Protected Polar Express (`SP-PE`) k-step Null-Space Invariance**, **Subspace-Protected Decoupled Weight Decay Zero-Drift**, **Streaming Covariance Orthogonality `Q^T (P_perp C P_perp) = 0`**, **Stateless GroupNorm Zero-Sum Credit**, and **Privacy-Safe Woodbury Gram Additivity**.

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
