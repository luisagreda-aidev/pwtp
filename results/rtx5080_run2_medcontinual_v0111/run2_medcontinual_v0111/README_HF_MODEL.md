---
license: mit
library_name: pytorch
tags:
  - zero-backpropagation
  - backpropagation-free
  - continual-learning
  - replay-free
  - medical-imaging
  - medmnist
  - hipaa-safe
  - pwtp
  - lean4-verified
  - bfloat16
metrics:
  - accuracy
---

# PWTP-MedContinual (`11.18M`, `v0.11.1`) — Zero-Backprop, Replay-Free Continual Medical Vision

**Strictly `0 loss.backward()` · `100% @torch.no_grad()` · `stored_patient_images = 0` (HIPAA/GDPR replay-free) · `cos_max = 0.9400 <= 0.975` · Exact `H1→H5` `Q_cons_H1` subspace drift = `9.74e-05`.**

Created by **Luis Eduardo Agreda Gonzalez** (Independent Researcher, Caracas, Venezuela · ORCID: `0009-0005-0761-9337`).
- **Open-Source Framework & Lean 4 Proofs (196 Theorems, incl. `WTP_MedContinual.lean`):** https://github.com/luisagreda-aidev/pwtp
- **Zenodo Preprint (Concept DOI):** https://doi.org/10.5281/zenodo.25641480
- **Zero-Backprop Model Zoo Collection:** https://huggingface.co/collections/luisagreda-aidev/pwtp-zero-backprop-model-zoo-6b349ae6f19900f10d7a675d

---

## Major `v0.11.1` Breakthrough: `0-BP PWTP` Beats EVERY Backprop Continual Method — Including `Backprop + LwF` by `+26.57` Points!

![PWTP-MedContinual v0.11.1 RTX 5080 BF16 Summary](run2_medcontinual_v0111_summary.png)

### Exp 1 · 5-Hospital Multi-Modality Clinical Stream (`MedMNIST v2` `64×64` RGB, 39 Classes, `31,384` Unseen Official Test Scans, `0` Replay, `1× NVIDIA RTX 5080` Native `BF16`)

Sequential clinical stream: **H1 `PathMNIST`** (Colon Histology) → **H2 `BloodMNIST`** (Peripheral Blood Microscopy) → **H3 `DermaMNIST`** (Skin Cancer Dermoscopy) → **H4 `OrganAMNIST`** (Abdominal CT) → **H5 `OCTMNIST`** (Retinal OCT).

| Rank | Method (`0` Stored Patient Images) | Final 5-Hosp Avg | Mean Forgetting (`F`) | H1 (`PathMNIST`) Retained | `H1→H5` `Q_cons_H1` Drift | Throughput |
|---:|---|---:|---:|---:|---:|---:|
| 🥇 **#1** | **`0-BP PWTP v0.11.1` (`SP-PE 0.985 + 0-BP KD`)** | **`78.65%`** | **`7.91%`** | **`78.56%`** | **`9.74e-05`** | `2146.7 img/s` |
| 🥈 **#2** | **`0-BP Pure SP-PE 0.985` (0 Teacher ablation)** | **`54.21%`** | **`40.77%`** | **`40.33%`** | **`8.95e-05`** | `2455.1 img/s` |
| 🥉 #3 | `Backprop AdamW + LwF` (0-Replay) | `52.08%` | `43.44%` | `17.88%` | — | `3319.4 img/s` |
| #4 | `Backprop AdamW + Online EWC` (0-Replay) | `42.38%` | `55.95%` | `22.73%` | — | `6432.0 img/s` |
| #5 | `Backprop AdamW` (Naive Sequential) | `41.18%` | `57.33%` | `14.99%` | — | `6769.4 img/s` |
| #6 | `Backprop Muon-5NS` (Naive Sequential) | `32.83%` | `69.86%` | `4.72%` | — | `5553.5 img/s` |
| *Ceiling* | *Joint Oracle (HIPAA-Violating Pooled Data)* | *`84.75%`* | *—* | *`83.20%`* | *—* | *—* |

- **Per-hospital final accuracy of `0-BP PWTP v0.11.1` after all 5 hospitals:** PathMNIST `78.56%`, BloodMNIST `89.53%`, DermaMNIST `72.47%`, OrganAMNIST `81.70%`, OCTMNIST `71.00%`.
- **Both #1 AND #2 are strictly `0 loss.backward()`!** Even the teacher-free `Pure SP-PE 0.985` ablation (`54.21%`) beats every Backprop method including `Backprop + LwF` (`52.08%`), and combining `SP-PE 0.985` with `0-BP` Group-GN Functional Anchor Distillation surges to **`78.65%`** (within `6.10` pts of the HIPAA-violating Joint Oracle!).

### Exp 2 · Hard Task-ID-Free Class-Incremental `Split-PathMNIST` (`3×3 = 9` Classes, `0` Replay, `0` Task ID)

| Rank | Method (`0` Replay, `0` Task ID) | Final 9-Class Accuracy | Per-Phase Accuracy `[P1, P2, P3]` |
|---:|---|---:|---|
| 🥇 **#1** | **`0-BP PWTP v0.11.1` (Privacy-Safe Woodbury Ridge Head)** | **`68.13%`** | `[75.99, 36.709, 89.52]` |
| 🥈 #2 | `Backprop AdamW + LwF` | `49.07%` | `[61.054, 43.653, 41.545]` |
| #3 | `0-BP PWTP v0.11.1` (Neural Unified Head) | `44.61%` | `[94.731, 34.675, 1.169]` |
| #4 | `Backprop AdamW + Online EWC` | `36.78%` | `[2.021, 22.247, 87.14]` |
| #5 | `Backprop AdamW` | `36.78%` | `[1.941, 28.66, 81.169]` |
| *Ceiling* | *Joint Oracle (Pooled)* | *`86.63%`* | *`[97.544, 80.982, 80.459]`* |

- **Even in strict Task-ID-Free CIL (`0` Replay, `0` Task ID), `0-BP PWTP v0.11.1` (Woodbury Ridge Head) beats `Backprop + LwF` by `+19.07` points (`68.13%` vs `49.07%`) and crushes `EWC` & `AdamW` by `+31.35` points!**

---

## Checkpoints Included
- **`pwtp_medcontinual_v0111_5mod_0bp.pt` (`200.3 MiB`, RECOMMENDED `v0.11.1`)** — 5-Hospital `78.65%` TIL (`F=7.91%`, `0` backprop, `0` replay), SHA-256: `5B66D0B0BAE4C8F39CEF4CAE3A97454301BFD7C8E5A30136F2383ED3A7388F02`
- **`pwtp_medcontinual_v0111_splitpath_0bp.pt` (`197.9 MiB`, RECOMMENDED `v0.11.1`)** — Task-ID-Free `Split-PathMNIST` CIL (`0` backprop, `0` replay), SHA-256: `E0AD6173E5E82BA375D7F23334178BC11B07BC6BE9937D5AF29CB8AA0A30BC06`
- *(Previous `v0.11.0` `2× T4` checkpoints retained for citation reproducibility.)*
