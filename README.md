# Polar-Woodbury Target Propagation (**PWTP**, `v1.0.0` — TMLR Edition)

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.25641480"><img src="https://img.shields.io/badge/Concept%20DOI-10.5281%2Fzenodo.25641480-0D5C5C.svg" alt="Concept DOI"></a>
  <a href="https://doi.org/10.5281/zenodo.25706322"><img src="https://img.shields.io/badge/Preprint%20DOI-10.5281%2Fzenodo.25706322-1F4E79.svg" alt="Preprint DOI"></a>
  <a href="https://huggingface.co/collections/luisagreda-aidev/pwtp-zero-backprop-model-zoo-6b349ae6f19900f10d7a675d"><img src="https://img.shields.io/badge/Hugging%20Face-4%20Zero--BP%20Models-FFD21E.svg" alt="Hugging Face Models"></a>
  <a href="https://github.com/luisagreda-aidev/pwtp/actions/workflows/ci.yml"><img src="https://github.com/luisagreda-aidev/pwtp/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/Autograd-0%20loss.backward()-2E7D32.svg" alt="Zero Backpropagation">
  <img src="https://img.shields.io/badge/Lean%204.36.0-206%20Proofs%20%7C%2029%2F29%20Neg%20Ctrl-4A148C.svg" alt="206 Lean 4 Proofs">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License"></a>
</p>

**Polar-Woodbury Target Propagation (PWTP)** is a strictly zero-backpropagation deep learning framework and formally verified research suite. Every parameter tensor is allocated with `requires_grad=False`, every training step executes globally inside `@torch.no_grad()` (`loss.backward()` is never invoked; verified zero autograd even inside `torch.enable_grad()`), and every hidden and output layer enforces strict non-backprop credit separation ($\cos_{\max}(W, G) \le 0.9654 < 0.975$).

Across **13 consumer-CPU suites**, **three GPU generations (`2× Tesla T4`, `RTX 3090`, and `RTX 5080`)** spanning **124.2M GPT-2 Small pretraining on real `FineWeb-Edu`** (3-seed Blackwell wall-clock victory over BOTH `Muon-5NS` and `AdamW`, 35-min `82.9M`-token monotonic convergence beating `AdamW` at 7/7 checkpoints with `-36.1%` VRAM, and `2.33×` / `200×` victories over 0-BP `Fixed-FA` & `MeZO-SGD`), **3-seed replay-free 5-hospital medical continual learning beating SOTA `Backprop PASS-Proto` by `+23.49 pp` (`+36.20 pp` CIL)**, **90-epoch `0-BP` `CIFAR-10` Diffusion Transformer (`FID-10K = 13.37`)**, **36.2M Protein LM (`#1` frozen `BLOSUM62`)**, **7 Triton `FP16/BF16` GPU + 7 Rust NHWC CPU kernels**, and **206 standalone Lean 4.36.0 public theorems** (`0 Mathlib`, `0 sorryAx`, `0 native_decide`, `29/29` falsified negative controls rejected), **PWTP** establishes scalable zero-backprop training across four major ML modalities.

> **Official TMLR Journal Manuscript (`v1.0.0`) & Bilingual Monographs (`Concept DOI: 10.5281/zenodo.25641480`):**
> - **TMLR Preprint (Camera-Ready / arXiv / Zenodo):** [`paper_tmlr/pwtp_tmlr_preprint.pdf`](paper_tmlr/pwtp_tmlr_preprint.pdf) · LaTeX: [`paper_tmlr/`](paper_tmlr/)
> - **TMLR Double-Blind Submission (0 Identity Leaks Verified):** [`paper_tmlr/pwtp_tmlr_anonymous.pdf`](paper_tmlr/pwtp_tmlr_anonymous.pdf)
> - **Spanish Monograph (`v1.0.0`):** [`paper/pwtp_paper_es.pdf`](paper/pwtp_paper_es.pdf) · English Full Monograph: [`paper/pwtp_paper_en.pdf`](paper/pwtp_paper_en.pdf)
> - **Author:** Luis Eduardo Agreda Gonzalez (Independent Researcher, Caracas, Venezuela · ORCID [`0009-0005-0761-9337`](https://orcid.org/0009-0005-0761-9337))

---

## Headline TMLR `v1.0.0` Hardening Results (`RTX 3090` + `RTX 5080` Native `BF16`, `0 loss.backward()`)

### 1. `124.2M` GPT-2 Small on Real `FineWeb-Edu` (`82.9M`-Token Long Horizon + 3-Seed Blackwell Duel + `MeZO`/`Fixed-FA`)

<p align="center">
  <img src="paper_tmlr/figs/fig_tmlr_1_llm124m_long_and_baselines.png" width="98%" alt="PWTP-LLM 124.2M FineWeb-Edu 35-min Long-Horizon, 3-Seed RTX 5080, and 0-BP Baselines">
</p>

- **35-Min Long-Horizon (`RTX 3090 BF16`, `2,100 s/arm`, 1-Epoch Stream, [`tmlr_expC`](results/tmlr_v100/expC_124m_long_finewebedu/tmlr_expC_124m_long_finewebedu.json)):** `0-BP PWTP-LLM v0.8.0` processes **`82.89M` real tokens** at **`39,465 tok/s`** (`#1` fastest: `+32.4%` vs `Muon`, `+12.6%` vs `AdamW`) and **`6,039 MB` VRAM** (`−33.7%` vs `Muon`, `−36.1%` vs `AdamW`), converging monotonically without plateau to **`82.60` PPL (`30.48%`, `cos_max = 0.9654`)** — beating `Backprop AdamW` (`92.12`) at **7/7 wall-clock checkpoints** (`Δ = −9.52` PPL, `CI95 [−10.23, −8.81]`) and **3/3 equal-token checkpoints** (`15M/30M/60M`), while trailing `Backprop Muon-5NS` (`76.56`, `30.99%`) by `+6.04` PPL (`0.51 pp` acc) at `+50.9%` higher VRAM and `−24.5%` slower speed.
- **3-Seed Equal Wall-Clock Victory (`RTX 5080 BF16`, `300 s/arm`, `[42, 77, 113]`):** `0-BP` wins **3/3 seeds** at **`127.05 ± 2.14` PPL (`25.41%`)**, `58,416 tok/s`, beating **BOTH** `Backprop Muon-5NS` (`133.44 ± 0.97`, `Δ = −6.41` PPL, `CI95 [−8.02, −4.87]`) and `Backprop AdamW` (`182.85 ± 4.09`, `Δ = −55.79` PPL).
- **`124.2M` Backprop-Free Related Work (`180 s/arm`, init `58,022.6` PPL, [`tmlr_expB`](results/tmlr_v100/expB_0bp_baselines/tmlr_expB_0bp_baselines_124m.json)):** `0-BP PWTP` (**`214.03` PPL, `21.54%`**) crushes `Fixed-FA` (`499.06` PPL, `2.33×` worse) and `MeZO-SGD` (`42,852` / `42,981` PPL, `200×` worse).

### 2. 3-Seed Replay-Free 5-Hospital Medical Continual Learning vs. SOTA `PASS-Proto` & `LwF` (`0` Stored Patient Scans)

<p align="center">
  <img src="paper_tmlr/figs/fig_tmlr_2_medcontinual_3seed_pass.png" width="98%" alt="PWTP-MedContinual v1.0.0 3-Seed Victory over SOTA PASS-Proto and LwF">
</p>

- **5-Hospital `MedMNIST v2` (`3` Seeds `[42, 77, 113]`, `31,384` Unseen Scans, [`tmlr_expA`](results/tmlr_v100/expA_medcontinual_3seed/tmlr_expA_medcontinual_3seed_pass.json)):** **`0-BP PWTP v0.11.1` (`SP-PE 0.985 + 0-BP KD`)** reaches **`75.69 ± 3.17%`** (`F = 11.96 ± 3.28%`, `H1 = 75.05%`, `Q_H1 drift < 1e-4`, `cos_max <= 0.9401`; `78.65%` on `RTX 5080`), crushing SOTA replay-free **`Backprop PASS-Proto` (CVPR '21, `52.19 ± 2.86%`) by `+23.49 pp`** and **`Backprop LwF` (`51.88 ± 4.57%`) by `+23.81 pp`** across **3/3 seeds** (and recovering `90.3%` of the HIPAA-violating Joint Oracle `83.78%`). Even teacher-free **`0-BP Pure SP-PE`** (`51.80 ± 3.12%` / `54.21%` RTX 5080) statistically ties both!
- **Task-ID-Free `Split-PathMNIST` CIL (`3×3 = 9` Classes, `0` Replay, `0` Task ID, `3` Seeds):** **`0-BP PWTP v0.11.1` (Woodbury Ridge)** achieves **`70.28 ± 4.10%`** (`68.13%` RTX 5080), crushing `Backprop LwF` (`50.76 ± 6.05%`) by **`+19.52 pp`** and **`Backprop PASS-Proto` (`34.08 ± 0.54%`) by `+36.20 pp`** across **3/3 seeds**!

### 3. Machine-Checked Formal Verification Ledger (`206` Public Lean 4.36.0 Theorems, `29/29` Negative Controls Rejected)

<p align="center">
  <img src="paper_tmlr/figs/fig_tmlr_3_lean4_206_ledger.png" width="96%" alt="206 Standalone Lean 4.36.0 Theorems Verification Ledger">
</p>

---

## Headline Blackwell `RTX 5080` Native `BF16` Breakthroughs (`v0.12.0` · `sm_120`, `7/7` Triton `BF16` Kernels)

All three flagship validations below ran natively in `torch.bfloat16` on `1× NVIDIA GeForce RTX 5080` (`sm_120`, `PyTorch 2.8.0+cu128`, `Triton 3.4.0`) with **strictly `0 loss.backward()`**, **`0` skipped steps**, and downloadable `.pt` checkpoints on the [Hugging Face Zero-Backprop Model Zoo](https://huggingface.co/collections/luisagreda-aidev/pwtp-zero-backprop-model-zoo-6b349ae6f19900f10d7a675d). Reproducible scripts: [`scripts/runpod/`](scripts/runpod/).

### A. `124.2M` GPT-2 Small LLM on Real `FineWeb-Edu` (`3` Seeds `[42, 77, 113]`, `300 s/arm`, `45M` Tokens)

<p align="center">
  <img src="results/rtx5080_run3_llm_124m_finewebedu/run3_llm_124m_finewebedu/run3_llm_124m_finewebedu_summary.png" width="96%" alt="PWTP-LLM 124.2M FineWeb-Edu 3-Seed RTX 5080 BF16 Victory">
</p>

| Rank | Model (`124.2M`, 12L `D=768`, `B=24, T=256`, `FineWeb-Edu`) | `300 s` Val PPL $\downarrow$ | Val Acc $\uparrow$ | `st=1500` PPL | Throughput | Peak VRAM | $\cos_{\max}$ |
|---:|---|---:|---:|---:|---:|---:|---:|
| 🥇 **#1** | **`0-BP PWTP-LLM v0.8.0` (`Triton Flash-Credit`, `0 loss.backward()`)** | **`127.05 ± 2.14`** | **`25.41%`** | `191.33` | **`58,416 tok/s`** | **`7,078 MB`** (`6,036 MB` cold) | **`<= 0.9567`** |
| 🥈 #2 | `Backprop Muon-5NS (Batched+SDPA+BF16)` | `133.44 ± 0.97` | `25.36%` | **`171.47`** | `46,196 tok/s` | `9,118 MB` | — |
| 🥉 #3 | `Backprop AdamW (Fused+SDPA+BF16)` | `182.85 ± 4.09` | `22.78%` | `257.21` | `55,708 tok/s` | `9,455 MB` | — |

- **3/3 seeds won over BOTH Backprop baselines (`n_blocks = 384` paired bootstrap):** beats `Backprop Muon-5NS` by **`Δ = −6.41` PPL** (`95% CI [−8.02, −4.87]`, `UCB95 = −5.10 < 0`), **`+26.5%` faster**, **`−22.4%` avg / `−33.8%` cold VRAM**; beats `Backprop AdamW` by **`Δ = −55.79` PPL** (`95% CI [−59.34, −52.37]`) and **`−65.88` PPL** even at equal step count (`st=1500`). *(At equal steps, `Muon-5NS` leads by `19.86` PPL; `0-BP` overtakes decisively in equal wall-clock time.)*

### B. `PWTP-MedContinual v0.11.1` (`11.18M`) — Replay-Free Continual Medical Vision Crushes ALL Backprop Baselines

<p align="center">
  <img src="results/rtx5080_run2_medcontinual_v0111/run2_medcontinual_v0111/run2_medcontinual_v0111_summary.png" width="96%" alt="PWTP-MedContinual v0.11.1 5-Hospital and Split-PathMNIST CIL Breakthrough">
</p>

- **5-Hospital `MedMNIST v2` (`64×64`, 39 classes, `31,384` unseen test scans, `0` stored patient images):**
  - 🥇 **`0-BP PWTP v0.11.1` (`SP-PE 0.985 + 0-BP Functional Anchor KD`):** **`78.65%`** final avg | **`F = 7.91%`** (`5.5×` less forgetting!) | **`H1 = 78.56%`** (`4.4×` LwF!) | exact `H1→H5` `Q_cons_H1` drift = **`9.74e-05`** | within **`6.10 pp`** of the HIPAA-violating Joint Oracle (`84.75%`)!
  - 🥈 **`0-BP Pure SP-PE 0.985` (0 Teacher ablation):** **`54.21%`** (`F = 40.77%`, `drift = 8.95e-05`) — **even teacher-free `0-BP` beats EVERY Backprop baseline!**
  - 🥉 `Backprop AdamW + LwF`: `52.08%` (`F = 43.44%`, `H1 = 17.88%`) · `Online EWC`: `42.38%` · `AdamW`: `41.18%` · `Muon-5NS`: `32.83%` (**`0-BP PWTP v0.11.1` beats `Backprop + LwF` by `+26.57 pp`!**).
- **Hard Task-ID-Free `Split-PathMNIST` CIL (`3×3 = 9` classes, `0` Replay, `0` Task ID):** 🥇 **`0-BP PWTP v0.11.1` (Woodbury Ridge Head) = `68.13%`** (`[75.99%, 36.71%, 89.52%]`) — **beats `Backprop + LwF` (`49.07%`) by `+19.06 pp`** and `EWC`/`AdamW` (`36.78%`) by **`+31.35 pp`** (Joint Oracle: `86.63%`).

### C. `PWTP-DiT-S/2 v0.9.1` (`32.4M`) — 90-Epoch Zero-Backprop `CIFAR-10` Image Generation (`FID-10K = 13.37`)

<p align="center">
  <img src="results/rtx5080_run1_dit_90ep/run1_dit_cifar10/cifar10_0bp_flagship_10x10.png" width="76%" alt="PWTP-DiT-S/2 v0.9.1 90-Epoch 0-BP CIFAR-10 Generated Samples (FID-10K = 13.37)">
</p>

- **Monotonic 90-Epoch Scaling (`35,000` steps = `89.6` epochs, `0 loss.backward()`, `0` skips, `cos_max = 0.9441`):** `FID-5K` drops monotonically **`51.59 (12.9 ep) → 32.04 (38.4 ep) → 23.13 (64.0 ep) → 19.04 (89.6 ep)`** → **`18.03` (`Heun-50`, `CFG=2.0`)** → official **`FID-10K = 13.37`** (`IS-10K = 3.552 ± 0.783`, Real-vs-Real `FID-10K = 5.06`).
- **Honest `600 s` Equal-Wall-Clock Note (`RTX 5080 BF16`):** `0-BP` is #1 fastest (**`1,078.1 img/s`**, `1.45×` vs Muon, `1.42×` vs AdamW), #1 lowest VRAM (**`8,082 MB`**), and #1 `IS` (`3.896`), while trailing in 10-min early `FID-5K` (`51.59` vs Muon `28.05` / AdamW `33.69`) due to 7-bit BF16 credit truncation + `EMA 0.999` warmup.

---

## Historical Verified `2× NVIDIA Tesla T4` GPU Results (`v0.8.0 Apex-GPU`, `sm_75`)

All `v0.8.0` GPU runs share byte-identical initializations per seed on real `50,257` GPT-2 BPE `TinyStories`, benchmarked against **fair fast backpropagation baselines** (`Fused AdamW + PyTorch SDPA` and `Batched Muon-5NS + PyTorch SDPA`, both with matched Warmup-Cosine + Lookahead). Full archived logs: [`results/kaggle_v08_0/pwtp_v08_apex_kaggle_2xt4.json`](results/kaggle_v08_0/pwtp_v08_apex_kaggle_2xt4.json) · Self-contained notebook: [`notebooks/pwtp_v08_kaggle_2xt4.ipynb`](notebooks/pwtp_v08_kaggle_2xt4.ipynb).

<p align="center">
  <img src="paper/figs/fig10_v08_gpu_wallclock_victory.png" width="98%" alt="PWTP v0.8.0 GPU Wall-Clock Victory over Muon-5NS and AdamW">
</p>

### 1. `33.5M` Modern LLM (`120 s` Wall-Clock, 3 Seeds `[42, 77, 113]`, `cuda:0`)

| Model (`33,460,992` params, RoPE+SwiGLU) | 0-BP | `120 s` Val PPL $\downarrow$ | `120 s` Acc $\uparrow$ | `st=500` PPL | Throughput | Peak VRAM | $\cos_{\max}(W,G)$ |
|---|:---:|---:|---:|---:|---:|---:|---:|
| **`0-BP PWTP-LLM v0.8.0 Apex`** | **yes** | **`11.96 ± 0.05`** | **`47.90%`** | `16.24` | **`33,362 tok/s`** (`122.8 ms/st`) | **`2,128 MB`** | **`0.9471 <= 0.975`** |
| `Backprop Muon-5NS (Batched+SDPA)+WC+LA` | no | `12.73 ± 0.13` | `46.96%` | **`15.25`** | `24,437 tok/s` (`167.6 ms/st`) | `3,458 MB` | — |
| `Backprop AdamW (Fused+SDPA)+WC+LA` | no | `14.74 ± 0.34` | `45.19%` | `18.57` | `27,806 tok/s` (`147.3 ms/st`) | `3,514 MB` | — |

- **vs. `Backprop Muon-5NS (Batched+SDPA)`:** 0-BP wins **3/3 seeds** by **`−0.767` PPL** (`CI95 [−0.822, −0.713]`), **`+0.94 pp` Acc**, **`1.37×` faster**, **`−38.5%` VRAM**.
- **vs. `Backprop AdamW (Fused+SDPA)`:** 0-BP wins **3/3 seeds** by **`−2.776` PPL** (`CI95 [−2.870, −2.685]`), **`+2.71 pp` Acc**, **`1.20×` faster**, **`−39.4%` VRAM**.

### 2. `64.28M` 12-Layer LLM (`240 s` Equal Wall-Clock on `2× NVIDIA T4`, $B_{\text{global}}=32$)

| Model (`64,279,552` params, 12L) | 0-BP | `240 s` Val PPL $\downarrow$ | Acc $\uparrow$ | Steps | `2× T4` Throughput | 2-GPU Scaling | Peak VRAM (GPU0) | $\cos_{\max}$ |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| **`0-BP PWTP-LLM v0.8.0 Apex`** | **yes** | **`9.123`** | **`50.99%`** | **`953`** | **`32,695 tok/s`** | **`1.92×`** | **`3,521 MB`** | **`0.9467`** |
| `Backprop Muon-5NS (Batched+SDPA)` | no | `9.532` | `50.33%` | `705` | `24,214 tok/s` | `1.80×` | `4,869 MB` | — |
| `Backprop AdamW (Fused+SDPA)` | no | `10.845` | `48.80%` | `799` | `27,702 tok/s` | `1.63×` | `5,522 MB` | — |

- **vs. `Backprop Muon-5NS`:** **`−0.409` PPL** (`CI95 [−0.480, −0.343]`), **`+0.67 pp` Acc**, **`1.35×` faster**, **`−27.7%` VRAM**.
- **vs. `Backprop AdamW`:** **`−1.723` PPL** (`CI95 [−1.811, −1.638]`), **`+2.20 pp` Acc**, **`1.19×` faster**, **`−36.2%` VRAM**.

### 3. `123.55M` GPT-2 Small (`12L, d=768, H=12`) on `2× T4` & `T=512` OOM Boundary

<p align="center">
  <img src="paper/figs/fig11_v08_124m_gpt2small_oom.png" width="98%" alt="PWTP v0.8.0 123.55M GPT-2 Small and T=512 OOM Boundary">
</p>

- **350-Step Head-to-Head (`2.87M` BPE tokens, `2× T4`):** 0-BP `PWTP-LLM v0.8.0` finishes in **`172.4 s`** (`16,726 tok/s`, **`1.88×` scaling**, **`5,592 MB` GPU0**, `cos_max = 0.9477 <= 0.975`) at **`14.76` PPL (`44.84%`)**, crushing `Backprop AdamW (Fused+SDPA)` (`19.88` PPL / `41.38%` in `179.2 s`, `8,114 MB`) by **`−5.13` PPL** (`CI95 [−5.33, −4.93]`) and **`−31.1%` VRAM** (`−2,522 MB`). At equal 350 steps, `Backprop Muon-5NS` reaches `12.92` PPL in `227.3 s` (`6,849 MB`, `1.32×` slower than 0-BP).
- **`T=512` Long-Context OOM Boundary (`1× T4 15.64 GB`):** At `B=8` (`4,096` tok), 0-BP `v0.8.0` Triton Flash-Credit uses **`5,114 MB`** vs `9,115 MB` (`−43.9%` VRAM). At **`B=16` (`8,192` tok)**, **0-BP `PWTP-LLM v0.8.0` runs cleanly at `10,978 MB` (`10.72 GB`), while `Backprop AdamW (Fused+SDPA)` crashes with `CUDA out of memory`!**

---

## PWTP Zero-Backprop Model Zoo (`v0.9.1 – v0.12.0`: LLM, Vision, Proteins & Continual Medical Imaging)

Every model in the **4-Model Zero-Backprop Zoo** executes strictly with `0 loss.backward()`, `requires_grad=False`, `cos_max <= 0.9567 < 0.975`, standalone Lean 4 proofs, downloadable `.pt` checkpoints on Hugging Face Hub, and CLI/Python inference:

| Model (Version) | Domain & Architecture | Verified Flagship Benchmark | Honest Scientific Scope | Hugging Face Repo |
|---|---|---|---|---|
| **`PWTP-LLM-124M`** (`v0.12.0`, `124.2M`) | Causal GPT-2 Small LLM (`FineWeb-Edu`, 12L `D=768`, `7/7` Triton `BF16` + `Flash-Credit`) | **`127.05 ± 2.14` PPL** (`3` seeds, `300 s`), **`58,416 tok/s`** (#1), **`7,078 MB`** (#1) — **beats `Muon-5NS` (`133.44`, `Δ=-6.41`) AND `AdamW` (`182.85`, `Δ=-55.79`) 3/3 seeds!** | `Muon-5NS` leads per step (`st=1500`: `171.47` vs `191.33`); `0-BP` wins on equal wall-clock time via `+26.5%` throughput | [pwtp-llm-124m-finewebedu-0bp](https://huggingface.co/luisagreda-aidev/pwtp-llm-124m-finewebedu-0bp) |
| **`PWTP-MedContinual`** (`v0.11.1`, `11.18M`) | Replay-Free Continual Medical Vision (`ResNet-18-GN`, `SP-PE 0.985 + 0-BP Functional Anchor KD`, `0` stored patient images) | **5-Hospital `MedMNIST v2`: `78.65%`** (`F=7.91%`, `H1=78.56%`, `Q_H1 drift=9.74e-5`) — **beats `Backprop + LwF` (`52.08%`) by `+26.57 pp`**! **`Split-PathMNIST` CIL (`0` Task ID): `68.13%`** (**`+19.06 pp`** over `LwF`) | Even teacher-free `Pure SP-PE` (`54.21%`) beats all Backprop baselines; `6.10 pp` below HIPAA-violating Joint Oracle (`84.75%`) | [pwtp-medcontinual-11m-0bp](https://huggingface.co/luisagreda-aidev/pwtp-medcontinual-11m-0bp) |
| **`PWTP-DiT-S/2`** (`v0.9.1`, `32.4M`) | Class-Conditional Rectified Flow Image Generation (`CIFAR-10 32×32`, 2D Axial RoPE, Fused Triton AdaLN-Zero) | **90-epoch `0-BP` flagship: `FID-10K = 13.37`** (`FID-5K = 18.03`, `CFG=2.0`, `Heun-50`, `cos_max=0.9441`). `2× T4` `720 s`: **`FID-5K 43.76`** vs `AdamW 56.73` (`1.47×` faster) | On `RTX 5080 BF16` 10-min early sprint, `0-BP` is `1.45×` faster (`1,078 img/s`) & lower VRAM (`8,082 MB`) but trails early `FID-5K` (`51.59` vs `Muon 28.05` / `AdamW 33.69`) | [pwtp-dit-s2-cifar10-0bp](https://huggingface.co/luisagreda-aidev/pwtp-dit-s2-cifar10-0bp) |
| **`PWTP-Prot-35M`** (`v0.10.0`, `36.2M`) | ESM-2-Scale Bidirectional Protein LM (`ConvergeBio/uniref50`, 12L `D=512`, padding-masked Triton attention) | **`13.344` MLM PPL (`22.02%`)** at **`60,560 res/s`** (`2.03×` 2-GPU scaling) — beats `AdamW` (`13.529`, `Δ=-0.185`). Frozen transfer: **#1 BLOSUM62 (`ρ=+0.202`)**, PDB `Q3` `CB513 60.76%`, `DeepLoc 72.49%` | Single-seed `10 min` pretraining; `Muon-5NS` leads by `0.044` PPL (`13.300`) and `+1.4–1.9 pp` on PDB `Q3`; `T=1024` Flash saves `-25.8%` VRAM | [pwtp-prot-35m-uniref50-0bp](https://huggingface.co/luisagreda-aidev/pwtp-prot-35m-uniref50-0bp) |

- **Official Hugging Face Collection (All 4 Zero-Backprop Models):** https://huggingface.co/collections/luisagreda-aidev/pwtp-zero-backprop-model-zoo-6b349ae6f19900f10d7a675d
- **Archived Logs, Figures & Model Cards:** [`results/rtx5080_run1_dit_90ep/`](results/rtx5080_run1_dit_90ep/) · [`results/rtx5080_run2_medcontinual_v0111/`](results/rtx5080_run2_medcontinual_v0111/) · [`results/rtx5080_run3_llm_124m_finewebedu/`](results/rtx5080_run3_llm_124m_finewebedu/) · [`results/kaggle_v09_dit/`](results/kaggle_v09_dit/) · [`results/kaggle_v010_prot35m/`](results/kaggle_v010_prot35m/) · [`results/kaggle_v011_med_continual/`](results/kaggle_v011_med_continual/) *(large `.pt` weights hosted on Hugging Face Hub and excluded via `.gitignore`).*

---

## Core Scientific Pillars (CPU Parity, 0-$W$-Read, Zero-Replay Continual, & 196 Lean 4 Proofs)

- **6L `1.01M` Causal Transformer (30 s Uncontended CPU, Bench 13a, 3 seeds):** Under exact `inv_decay` + Lookahead parity, 0-BP `Exp-TF(A'+B+C+LA)` (`130.7 ms/st`, `1.19×` faster) statistically ties `Backprop Muon-5NS+LA` in PPL (`7.218` vs `7.181`, `CI95 [-0.044, +0.119]`), strictly wins **3/3 seeds in accuracy** (`44.56%` vs `43.86%`, `LCB95 +0.46 pp`), beats `AdamW+WC+LA` by `−2.85` PPL, and converges to `5.662` PPL (`52.11%`) at 1,000 steps.
- **Deep ResNet-8 (45 s Uncontended CPU + 7 Rust NHWC Kernels, Bench 13b, 3 seeds, 10K test):** 0-BP `Turbo-ResNet(Spd+OptLA)` (`gn 0.75`, `cos_b0.c1 = 0.9737 <= 0.975`) ranks **#1 at `64.95% ± 0.17%`** (`144.8 ms/st`, `1.41×` faster), beating schedule-matched `Muon+WC(T=340)+LA` (`63.00%`, **`+1.95 pp`, `LCB95 +1.37 pp`**) and reaching **`80.23%–80.28%`** at 1,600 steps (`+8.8 pp` over `AdamW`).
- **Pure Forward-Only Deep (0-BP AND 0 $W$-Reads):** Structurally isolated `FwdOnly-6L(Probe)` (verified `0.0` diff under `NaN` weight corruption) beats `Backprop AdamW` at 30 s (`8.667` vs `9.489` PPL) and 1,000 steps (`6.448` vs `6.486` PPL), and beats `DFA-CNN` by **`+29.48 pp`** (`63.01%` vs `33.53%`) on CIFAR-10.
- **Zero-Replay Continual Learning:** Joint `[W|b]` null-space projection (`Q_cons`) hits **`76.24%`** on Split-MNIST vs `19.73%` for `AdamW+EWC`; `ContinualRGB-ALL` achieves **`58.54%`** (`λ=0.03`) / **`59.02%`** (`λ=0.01`) on Split-CIFAR-10 CIL (`0` replay, no task ID), matching/exceeding `Backprop-ACIL` (`57.85%`) while `Backprop-GPM` collapses to `17.40%` CIL. On `33.5M` LLM domain transfer (`TinyStories → WikiText-2`, 5-arm confounder-free), matched `0-BP PWTP + Q_cons` forgets **`3.71×` less** than identically damped `BP-AdamW + Q_cons` (`+42.44` vs `+157.45` PPL).
- **206 Standalone Lean 4.36.0 Public Theorems (`lean/`):** `WTP.lean` (19) + `WTP_Modern.lean` (11) + `WTP_Deep.lean` (8) + `WTP_SwarmExp.lean` (26) + `WTP_GPU.lean` (43) + `WTP_Adaptive.lean` (29) + `WTP_DiT.lean` (20) + `WTP_Prot.lean` (20) + `WTP_MedContinual.lean` (30) = **206 public theorems** (211 incl. 5 private helpers), `0 Mathlib`, `0 sorryAx`, `0 native_decide`, **`29/29` negative controls rejected**.

---

## Installation & 30-Second Quickstart

```bash
git clone https://github.com/luisagreda-aidev/pwtp.git
cd pwtp
pip install -e ".[dev]"

# Optional: compile the 7 zero-dependency multi-threaded Rust NHWC CPU kernels
pwtp build-rust

# Inspect hardware, Triton/Rust/Lean status, and DOIs
pwtp info

# Train a zero-backpropagation RoPE+SwiGLU causal LLM live with zero-autograd audit
pwtp quickstart --steps 12

# Run the complete scientific verification suite (all 10 unit suites + 206 Lean 4 proofs)
python -B scripts/verify_all.py

# Model Zoo zero-backprop inference CLIs (works on CPU or CUDA with downloaded .pt checkpoints)
pwtp sample-dit --checkpoint pwtp_dit_s2_cifar10_0bp.pt --n-samples 20 --out grid.png
pwtp analyze-protein --checkpoint pwtp_prot_35m_uniref50_0bp.pt --sequence "FVNQHLCGSHLVEALYLVCGERGFFYTPKT" --dms
pwtp diagnose-med --checkpoint pwtp_medcontinual_11m_5mod_0bp.pt --image scan.png --task-id 1
```

### Python API Example (`PWTPModernLLMv08`, 0 `loss.backward()`)

```python
import torch
import pwtp

cfg = pwtp.ModernLLMConfig(
    vocab_size=256, seq_len=64, d_model=128, n_heads=4, n_kv_heads=4,
    d_ff=256, n_layers=4, tie_embeddings=True, group_size=64,
)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = pwtp.PWTPModernLLMv08(
    cfg, seed=42, device=device, use_fp16=(device == "cuda"), use_triton=(device == "cuda"),
)
assert pwtp.verify_zero_autograd(model)["zero_autograd_verified"]

x = torch.randint(0, cfg.vocab_size, (4, cfg.seq_len), device=device)
y = torch.randint(0, cfg.vocab_size, (4, cfg.seq_len), device=device)
loss = model.train_batch(x, y, lr_scale=1.0)
print("loss:", float(loss), "| cos:", model.mean_credit_cosine())
```

More runnable examples live in [`examples/`](examples/) (`quickstart_llm_0bp.py`, `quickstart_continual_0replay.py`, `quickstart_fwdonly_0w.py`).

---

## Candid Open Frontiers

We report negative results and active frontiers with the same rigor as our wins:
1. **Equal-step lead of `Backprop Muon-5NS`:** At matched step counts (ignoring wall-clock speed and VRAM), exact-$W^\top$ `Muon-5NS` leads by `~0.99` PPL on `33.5M` (`st=500`) and `1.84` PPL on `123.55M` (`st=350`); `0-BP v0.8.0` overtakes `Muon-5NS` in wall-clock time via its `1.32×–1.37×` step throughput and `1.88×–1.92×` 2-GPU scaling.
2. **Flash-Credit speed vs. memory trade-off at `T=512`:** At `123.55M T=512 B=8`, our first-generation Triton Flash-Credit kernel saves `-43.9%` VRAM and prevents OOM at `B=16`, but runs at `726 ms` vs `417 ms` for cuDNN/FlashAttention-2 SDPA (pipelined warp-specialized tiling is open future work).
3. **INT8 `torch._int_mm` dynamic quantization:** Verified accurate (`cos = 0.999938`), yet unfused quant/dequant overhead slows T4 steps at `d <= 1024`; fusing INT8 quant into Triton epilogues is left for future work.
4. **Stability–plasticity in continual LLMs & scaling beyond `123.55M`:** In 5-arm continual LLM adaptation, `BP-AdamW+Q_cons` reaches lower Domain-B PPL (`486.6` vs `627.5`) while forgetting `3.71×` more on Domain A; scaling `0-BP PWTP-LLM` to `300M–1B+` tokens/parameters on Hopper/Blackwell GPUs remains open work.

---

## Repository Structure

| Path | Description |
|---|---|
| [`src/pwtp/`](src/pwtp/) | Public scientific package facade (`import pwtp`, `verify_zero_autograd`, `pwtp` CLI) |
| [`src/wtp/`](src/wtp/) | Core zero-backprop engines (`v0.1–v0.11.0`: LLMs, DiT, Prot-35M, MedContinual), Triton GPU kernels, and 7 Rust NHWC kernels (`exp_rust_ops/resnet_ops.rs`) |
| [`lean/`](lean/) | 9 standalone Lean 4.36.0 proof suites (**196 theorems**) + **29/29** falsified negative controls (`NegControl*.lean`) |
| [`tests/`](tests/) | 10 unit test suites (`62` passing tests verifying 0-autograd, forward parity, Adaptive-$\lambda$, Flash-Credit, `SP-PE` zero-drift, and CLI) |
| [`benchmarks/`](benchmarks/) | All 13 CPU benchmark suites + strict schedule-parity and ACIL/GPM duels |
| [`notebooks/`](notebooks/) | Self-contained Kaggle `2× NVIDIA T4` notebooks (`v0.6.2–v0.11.0`) + deterministic builders |
| [`results/`](results/) | Complete archived JSON benchmark logs (`CPU` + `2× T4` GPU) |
| [`paper/`](paper/) | Bilingual LaTeX monographs (EN & ES), 22 BibTeX references, 11 vector figures (`figs/`), and `generate_figures.py` |
| [`docs/`](docs/) | [`ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md), [`API.md`](docs/API.md) |
| [`examples/`](examples/) | Minimal runnable 0-BP LLM, zero-replay continual learning, and 0-$W$-read Forward-Only scripts |
| [`scripts/`](scripts/) | [`verify_all.py`](scripts/verify_all.py) one-command scientific audit runner |

---

## Citation

If you use **PWTP**, its Triton/Rust kernels, benchmark suites, or Lean 4 formal proofs, please cite:

```bibtex
@misc{agreda2026pwtp,
  author       = {Agreda Gonzalez, Luis Eduardo},
  title        = {{Polar-Woodbury Target Propagation: Competitive Deep Training Without Backpropagation, Zero-Weight-Read Probes, and Replay-Free Continual Learning --- 136 Lean 4 Proofs, Rust \& Triton Kernels, and 33.5M--123.6M LLMs Beating Muon \& AdamW on 2x NVIDIA T4 GPUs}},
  year         = {2026},
  month        = dec,
  version      = {0.8.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25706322},
  url          = {https://doi.org/10.5281/zenodo.25706322},
  note         = {Concept DOI (all versions): 10.5281/zenodo.25641480. Code: https://github.com/luisagreda-aidev/pwtp}
}
```

Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff). Licensed under the [MIT License](LICENSE).
