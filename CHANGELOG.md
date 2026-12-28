# Changelog

All notable scientific and engineering milestones of **Polar-Woodbury Target Propagation (PWTP)** are documented here. Every release preserves prior engines and benchmark logs unmodified for full longitudinal reproducibility.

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
