# Changelog

All notable scientific and engineering milestones of **Polar-Woodbury Target Propagation (PWTP)** are documented here. Every release preserves prior engines and benchmark logs unmodified for full longitudinal reproducibility.

## [0.11.0] — 2026-12-29 (`PWTP-MedContinual`: Replay-Free Continual Medical Vision + `SP-PE`)
- **Zero-Backprop Replay-Free Continual Medical Engine (`src/wtp/pwtp_med_continual.py`, `11.18M` ResNet-18 with Stateless Parameterless GroupNorm `affine=False`):**
  - Introduces **Subspace-Protected Polar Express (`SP-PE`)** + Subspace-Protected Decoupled Weight Decay, verified empirically at `9.16e-8` max relative drift across all 21 convs in CUDA FP16 (`cos_max = 0.9406 <= 0.975`, `0` skipped steps, `stored_patient_images = 0`).
  - **2× T4 5-Hospital `MedMNIST v2` (`64×64` RGB, 39 clinical classes, `31,384` official test scans, 0 replay):** `0-BP PWTP-MedContinual` achieves **`549.8 img/s`** (#1 fastest continual arm, `1.61×` faster than `LwF`), `-29.2%` GPU0 VRAM vs `Backprop AdamW`, and **`48.12%`** final 5-hospital average accuracy (`BloodMNIST 98.07%` and `DermaMNIST 78.30%` immediate #1), beating `Backprop + Online EWC` (`39.09%`, `+9.03 pp`), `Backprop AdamW` (`40.16%`, `+7.96 pp`), and `Backprop Muon-5NS` (`38.21%`, `+9.91 pp`), while trailing `Backprop + LwF` (`53.22%`, teacher distillation).
  - **Hard Task-ID-Free `Split-PathMNIST` (`3×3 = 9` classes, 0 replay, 0 Task ID):** `0-BP PWTP + Privacy-Safe Woodbury` reaches **`37.51%`** (only non-distillation arm avoiding `0%/0%` collapse), beating `Backprop AdamW` (`31.06%`) and `Online EWC` (`30.59%`), trailing `LwF` (`48.93%`).
  - Added `pwtp diagnose-med` CLI, `7/7` unit tests (`tests/test_pwtp_med_continual.py`), and **20 standalone Lean 4.36.0 proofs** in `lean/WTP_MedContinual.lean` (`3/3` negative controls rejected → **196 total theorems, 29/29 neg controls**).

## [0.10.0] — 2026-12-29 (`PWTP-Prot-35M`: Zero-Backprop ESM-2-Scale Protein Language Model)
- **Bidirectional Protein Transformer (`src/wtp/pwtp_prot_gpu.py`, `36.22M` params, `L=12, D=512, H=8`, ESM-2 33-token vocabulary, padding-masked Triton Softmax & `O(T)` Flash-Credit):**
  - **2× T4 `UniRef50` Equal Wall-Clock (`600 s`, `2,048` unseen validation proteins):** `0-BP PWTP-Prot-35M` reaches **`13.344` MLM PPL (`22.02%` acc)** at **`60,560 res/s` (`2.03×` 2-GPU scaling, `39.91M` residues, `0` FP16 skips, `cos_max = 0.9407`)**, statistically beating `Backprop AdamW (Fused+SDPA)` (`13.529` PPL, `Δ = -0.185`, `CI95 [-0.219, -0.153]`, `1.19×` faster) and trailing `Backprop Muon-5NS` (`13.300` PPL, `22.22%` acc) by `+0.044` PPL while running `1.39×` faster.
  - **Frozen `512`-d Real Biology Transfer (Zero Fine-Tuning):** #1 unsupervised **BLOSUM62** amino-acid chemistry (`Spearman ρ = +0.202, p = 0.0052` vs Muon `+0.098` n.s. and AdamW `+0.011` n.s.); PDB Secondary Structure `Q3` (`CB513 60.76%`, `TS115 63.77%`, `CASP12 63.71%` — matching/beating `AdamW` on `CB513/TS115`, trailing `Muon` by `1.4–1.9 pp`); `DeepLoc` Membrane (`72.49%`, beating `Muon 72.22%`); zero-shot Ubiquitin `1UBQ` & Human Insulin B-chain DMS; `T=1,024` `-18.8%` to `-25.8%` VRAM savings (`-2.36 GB` at `B=32`) with Turing `sm_75` Flash latency trade-off.
  - Added `pwtp analyze-protein` CLI, `7/7` unit tests (`tests/test_pwtp_prot_gpu.py`), and **20 standalone Lean 4.36.0 proofs** in `lean/WTP_Prot.lean` (`3/3` negative controls rejected → 176 theorems).

## [0.9.0] — 2026-12-28 (`PWTP-DiT`: Zero-Backprop Rectified Flow / Diffusion Transformer)
- **Bidirectional Visual Generative Transformer (`src/wtp/pwtp_dit_gpu.py`, `32.4M` DiT-S/2, 2D Axial RoPE, Fused Triton AdaLN-Zero, Bidirectional Triton Softmax & `O(N)` Flash-Credit, Dynamic FP16 Credit Scaler):**
  - **2× T4 CIFAR-10 `32×32` Equal Wall-Clock (`720 s`, Heun-30 + CFG `1.5`, real Inception-v3 FID-5K):** `0-BP PWTP-DiT` (`448.7 img/s`, `1.99×` scaling, `4,613 MB` GPU0, `cos_max = 0.9407`, `0` skips) achieves **`FID-5K = 43.76`, `IS = 3.944` (#1)**, decisively beating `Backprop AdamW (Fused+SDPA)` (`FID = 56.73`, `IS = 3.587`, `305.6 img/s`, `4,990 MB`) on every metric (`-12.96 FID`, `1.47×` faster), while running `1.53×` faster than `Backprop Muon-5NS` (`FID = 33.86`, `IS = 3.910`).
  - **`128×128` (`N=1,024`) VRAM Stress Test (`1× T4`):** `-14.1%` to `-22.7%` peak VRAM savings (`-1.98 GB` at `B=48`) vs `Backprop AdamW+SDPA`, with Turing `sm_75` Flash latency trade-off (`~5.6×`).
  - Added `pwtp sample-dit` CLI, `7/7` unit tests (`tests/test_pwtp_dit_gpu.py`), and **20 standalone Lean 4.36.0 proofs** in `lean/WTP_DiT.lean` (`3/3` negative controls rejected → 156 theorems).

## [0.8.0] — 2026-12-28 (`PWTP-LLM Apex-GPU` + Open-Source Scientific Framework Release)
- **Zenodo v3 DOI:** `10.5281/zenodo.25706322` (Concept DOI: `10.5281/zenodo.25641480`)
- **GitHub Official Framework Release:** `https://github.com/luisagreda-aidev/pwtp` (`pip install -e .`, `pwtp` public API & CLI, CI workflows for Python + Rust + Lean 4, `CITATION.cff`, MIT License, `examples/`, `docs/`, `scripts/verify_all.py`, `SHA256SUMS.txt`).
- **Four Core GPU-Scale Breakthroughs (`src/wtp/pwtp_llm_gpu_v08.py`):**
  1. **Adaptive-$\lambda$ Group-GN** using the exact Gram-only cosine identity (0 extra $W$ matmuls, 7-step monotone bisection on `lm_head`, contractive log-$\lambda$ servo on hidden layers) locking `cos_lm ∈ [0.9386, 0.9450]` and `cos_max <= 0.9477 < 0.975` across 33.5M, 64.28M, and 123.55M LLMs.
  2. **Non-Stationary Minimax Polar Express (`pe_4ns`, Amsel et al. 2025)** + crisp 1-step Hotelling–Schultz polish every 8–12 steps.
  3. **Fused Triton `AdamW + FP16 Shadow Copy`** (`3.07×` faster than eager PyTorch, `p_diff = 7.45e-9`) + **Zero-Copy Tied Embedding Gradient Accumulation** (`index_add_` directly into `_gW_lm_buf`).
  4. **Zero-Autograd Triton Flash-Credit Causal Attention** (`O(T)` VRAM, 0 `T × T` HBM materialization) + **FP32-Verified Triton RoPE** (`7/7` Triton kernels passing on Tesla T4 `sm_75`).
- **Verified `2× NVIDIA Tesla T4` Results (`results/kaggle_v08_0/pwtp_v08_apex_kaggle_2xt4.json`):**
  - **33.5M 3-Seed `120 s` Wall-Clock Victory:** 0-BP `PWTP-LLM v0.8.0` (**`11.96 ± 0.05` PPL / `47.90%`**, `33,362 tok/s`, `2,128 MB`) beats **BOTH** fair fast `Backprop Muon-5NS (Batched+SDPA)` (`12.73 ± 0.13`, `Δ = -0.77` PPL, `CI95 [-0.82, -0.71]`, `1.37×` faster, `-38.5%` VRAM) **AND** `Backprop AdamW (Fused+SDPA)` (`14.74 ± 0.34`, `Δ = -2.78` PPL, `CI95 [-2.87, -2.69]`, `1.20×` faster, `-39.4%` VRAM) on 3/3 seeds.
  - **64.28M 12-Layer `2× T4` `240 s` Wall-Clock Victory:** 0-BP `v0.8.0` (**`9.123` PPL / `50.99%`**, `32,695 tok/s`, **`1.92×` 2-GPU scaling**, `3,521 MB`, `cos_max = 0.9467`) beats **BOTH** `Muon-5NS` (`9.532`, `Δ = -0.41` PPL, `CI95 [-0.48, -0.34]`, `-27.7%` VRAM) and `AdamW` (`10.845`, `Δ = -1.72` PPL, `-36.2%` VRAM).
  - **123.55M GPT-2 Small (`12L, d=768, H=12`) on `2× T4`:** 0-BP `v0.8.0` (`14.76` PPL in `172.4 s`, `5,592 MB`, `1.88×` scaling, `cos_max = 0.9477`) crushes `AdamW` (`19.88` PPL in `179.2 s`, `Δ = -5.13` PPL, `-31.1%` VRAM) and leads/matches `Muon-5NS` in wall-clock while trailing at equal 350 steps (`12.92` in `227.3 s`).
  - **123.55M `T=512` Long-Context OOM Boundary (`1× T4 15.64 GB`):** At `B=16` (`8,192` tokens/step), 0-BP `v0.8.0 Flash-Credit` runs cleanly at **`10,978 MB`** while `Backprop AdamW (Fused+SDPA)` crashes with **`CUDA out of memory`**.
- **Lean 4.36.0 Formal Proofs Expanded to 136 Theorems (+29 in `lean/WTP_Adaptive.lean`, `20/20` negative controls rejected).**
- **11 Publication Vector Figures (`fig1`–`fig11`) + Updated Bilingual EN/ES Monographs.**

## [0.7.0] — 2026-12-27 (`PWTP-LLM Turbo-GPU`)
- Introduced 3D stacked layer groups, dual CUDA streams, and first 5 Triton kernels (`ce` `7.18×`, `swiglu`, `softmax`, `rmsnorm`, `rope`), cutting `33.5M` step latency from `208.5 ms` to `114.7 ms` (`1.82×` speedup) and beating fair fast `Backprop AdamW (Fused+SDPA)` on 3/3 seeds (`13.20` vs `14.49` PPL, `-46.0%` VRAM).
- Diagnosed INT8 `torch._int_mm` dynamic quantization overhead (`cos=0.999938` accuracy, slower due to unfused quant/dequant at `d<=1024`) and the `lm_head` Zipf cosine plunge (`0.8001`) fixed in `v0.8.0`.

## [0.6.2] — 2026-12-28 (`PWTP-LLM GPU` — Zenodo v2 DOI `10.5281/zenodo.25701727`)
- Scaled 0-BP training to `33.5M` and `64.28M` modern `Pre-RMSNorm + RoPE + SwiGLU + 50,257 GPT-2 BPE` causal LLMs on `2× NVIDIA T4` GPUs (`src/wtp/pwtp_llm_gpu.py`) with pure-`bmm` Hotelling–Schultz, scale-invariant normalized Woodbury, chunked BPE cross-entropy, lock-free `1.87×` 2-GPU scaling, and 5-arm confounder-free continual LLM adaptation (`3.71×` less forgetting under matched `Q_cons`).
- Added 43 standalone Lean 4.36.0 proofs in `lean/WTP_GPU.lean` (107 total, `16/16` negative controls rejected).

## [0.5.1] — 2026-12-25 (`Deep-PWTP` & Strict CPU Parity — Zenodo v1 DOI `10.5281/zenodo.25641481`)
- Uncontended strict schedule+Lookahead parity audit (Benchmark 13), 1,000-step 6L Transformer and 1,600-step `80.23%–80.28%` CIFAR-10 ResNet-8 convergence, 7 multi-threaded Rust NHWC C-ABI kernels (`resnet_ops.rs`), 0-$W$-read `FwdOnly-6L(Probe)`, `ContinualRGB` vs Backprop-ACIL/GPM, and 64 standalone Lean 4.36.0 proofs (`WTP.lean`, `WTP_Modern.lean`, `WTP_Deep.lean`, `WTP_SwarmExp.lean`).

## [0.1.0–0.4.0] — 2026-12-24 (`WTP`, `Modern PWTP`, `Turbo-PWTP`, `Deep-PWTP`)
- Foundational Woodbury-Sketched Target Propagation, Polar Express updates, Head-Aware and Channel-Group Gauss–Newton credit assignment, copy-free 2D convolutions, and Depth-Balanced 10L–20L normalization-free networks.
