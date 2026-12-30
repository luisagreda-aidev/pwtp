# Polar-Woodbury Target Propagation (**PWTP**, `v0.11.0`)

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.25641480"><img src="https://img.shields.io/badge/Concept%20DOI-10.5281%2Fzenodo.25641480-0D5C5C.svg" alt="Concept DOI"></a>
  <a href="https://doi.org/10.5281/zenodo.25706322"><img src="https://img.shields.io/badge/Preprint%20DOI-10.5281%2Fzenodo.25706322-1F4E79.svg" alt="Preprint DOI"></a>
  <a href="https://huggingface.co/collections/luisagreda-aidev/pwtp-zero-backprop-model-zoo-6b349ae6f19900f10d7a675d"><img src="https://img.shields.io/badge/Hugging%20Face-3%20Zero--BP%20Models-FFD21E.svg" alt="Hugging Face Models"></a>
  <a href="https://github.com/luisagreda-aidev/pwtp/actions/workflows/ci.yml"><img src="https://github.com/luisagreda-aidev/pwtp/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/Autograd-0%20loss.backward()-2E7D32.svg" alt="Zero Backpropagation">
  <img src="https://img.shields.io/badge/Lean%204.36.0-196%20Proofs%20%7C%2029%2F29%20Neg%20Ctrl-4A148C.svg" alt="196 Lean 4 Proofs">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License"></a>
</p>

**Polar-Woodbury Target Propagation (PWTP)** is a strictly zero-backpropagation deep learning framework and formally verified research suite. Every parameter tensor is allocated with `requires_grad=False`, every training step executes globally inside `@torch.no_grad()` (`loss.backward()` is never invoked; verified zero autograd even inside `torch.enable_grad()`), and every hidden and output layer enforces strict non-backprop credit separation ($\cos_{\max}(W, G) \le 0.9477 < 0.975$).

Across **13 consumer-CPU suites**, **multi-GPU `2× NVIDIA Tesla T4` suites spanning `33.5M–123.55M` LLMs, `32.4M` Rectified Flow Diffusion Transformers (`PWTP-DiT`), `36.2M` Bidirectional Protein Language Models (`PWTP-Prot-35M`), and `11.2M` Replay-Free Continual Medical Vision (`PWTP-MedContinual`)**, **custom zero-autograd Triton GPU & Rust NHWC CPU kernels**, and **196 standalone Lean 4.36.0 theorems** (`0 Mathlib`, `0 sorryAx`, `0 native_decide`, `29/29` falsified negative controls rejected), **PWTP** demonstrates practical zero-backprop training across text, visual generation, structural biology, and privacy-preserving medical continual learning.

> **Bilingual Scientific Monograph (Zenodo v0.8.0 · DOI `10.5281/zenodo.25706322` · Concept DOI `10.5281/zenodo.25641480`):**
> - **English PDF:** [`paper/pwtp_paper_en.pdf`](paper/pwtp_paper_en.pdf) · LaTeX: [`paper/pwtp_paper_en.tex`](paper/pwtp_paper_en.tex)
> - **Spanish PDF:** [`paper/pwtp_paper_es.pdf`](paper/pwtp_paper_es.pdf) · LaTeX: [`paper/pwtp_paper_es.tex`](paper/pwtp_paper_es.tex)
> - **Author:** Luis Eduardo Agreda Gonzalez (Independent Researcher, Caracas, Venezuela · ORCID [`0009-0005-0761-9337`](https://orcid.org/0009-0005-0761-9337))

<p align="center">
  <img src="paper/figs/fig1_architecture_overview.png" width="98%" alt="PWTP Unified Architecture Overview">
</p>

---

## Headline Verified GPU Results (`v0.8.0 Apex-GPU` · `2× NVIDIA Tesla T4`, `sm_75`)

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

## PWTP Zero-Backprop Model Zoo (`v0.9.0 – v0.11.0`: Vision, Proteins & Continual Medical Imaging)

Beyond causal LLMs, PWTP now spans three additional real-world scientific domains on `2× NVIDIA T4` — every model strictly `0 loss.backward()`, `cos_max <= 0.945 < 0.975`, with standalone Lean 4 proofs, Hugging Face Model Cards (`results/kaggle_v0*/HF_MODEL_CARD_README.md`), and CLI inference commands:

| Model (Version) | Domain & Architecture | `2× T4` Showdown (Equal Budget, Identical Init) | Honest Scientific Scope | CLI Command |
|---|---|---|---|---|
| **`PWTP-DiT-S/2`** (`v0.9.0`, `32.4M`) | Class-Conditional Rectified Flow Image Generation (`CIFAR-10 32×32`, 2D Axial RoPE, Fused Triton AdaLN-Zero) | **`FID-5K = 43.76`, `IS = 3.944` (#1)** at **`448.7 img/s`** (`1.99×` scaling, `4,613 MB` GPU0, `720 s`) — **beats `Backprop AdamW (Fused+SDPA)`** (`FID 56.73`, `IS 3.587`, `305.6 img/s`, `4,990 MB`) on every metric (`-12.96 FID`, `1.47×` faster) | `Backprop Muon-5NS` achieves lower FID (`33.86`, `292.4 img/s`); `12 min` (`6.2` ep) samples are early-stage; `128×128 N=1024` Flash-Credit saves `-14.1%` to `-22.7%` VRAM (`~5.6×` slower on Turing `sm_75`) | `pwtp sample-dit` |
| **`PWTP-Prot-35M`** (`v0.10.0`, `36.2M`) | ESM-2-Scale Bidirectional Protein LM (`ConvergeBio/uniref50`, 12L, `D=512`, padding-masked Triton attention) | **`13.344` MLM PPL (`22.02%`)** at **`60,560 res/s` (`2.03×` scaling, `39.9M` residues, `600 s`)** — **statistically beats `Backprop AdamW`** (`13.529`, `Δ=-0.185` PPL, `CI95 [-0.219, -0.153]`, `1.19×` faster). Frozen `512`-d transfer: **#1 unsupervised BLOSUM62 (`ρ=+0.202, p=0.0052`)**, PDB `Q3` `CB513 60.76%` / `TS115 63.77%`, `DeepLoc` Membrane `72.49%` (beats `Muon 72.22%`) | Single-seed `10 min` pretraining; `Backprop Muon-5NS` leads by `0.044` PPL (`13.300`) and `+1.4–1.9 pp` on PDB `Q3` (`CB513 62.25%`); `T=1024` saves `-18.8%` to `-25.8%` VRAM (`-2.36 GB` at `B=32`) at `~5.0×` Flash latency | `pwtp analyze-protein` |
| **`PWTP-MedContinual`** (`v0.11.0`, `11.2M`) | Replay-Free Continual Medical Vision (`ResNet-18-GN`, stateless GroupNorm, **Subspace-Protected Polar Express `SP-PE`**, `0` stored patient images) | 5-Hospital `MedMNIST v2` (`64×64`, 39 classes, `31,384` test scans): **`549.8 img/s` (#1 fastest)**, `-29.2%` VRAM vs `AdamW`, **`48.12%`** final avg (`Blood 98.1%`, `Derma 78.3%` immediate #1) — **beats `Backprop + Online EWC` (`39.09%`, `+9.03 pp`), `AdamW` (`40.16%`), `Muon-5NS` (`38.21%`)**. Task-ID-Free `Split-PathMNIST` CIL: **`37.51%`** vs `AdamW 31.06%` & `EWC 30.59%` | `Backprop + LwF` (extra frozen teacher model in VRAM, `342 img/s`) leads at `53.22%` (5-Hospital) and `48.93%` (`Split-PathMNIST`); `v0.11.0` used `energy_thresh=0.92` (`0.92^20=18.9%` survival), motivating `0.985–0.99` in `v0.11.1` | `pwtp diagnose-med` |

- **Downloadable Zero-Backprop Checkpoints on Hugging Face Hub** ([Official Model Zoo Collection](https://huggingface.co/collections/luisagreda-aidev/pwtp-zero-backprop-model-zoo-6b349ae6f19900f10d7a675d)):
  - **Model #1 (`PWTP-DiT-S/2`, `32.4M` CIFAR-10):** https://huggingface.co/luisagreda-aidev/pwtp-dit-s2-cifar10-0bp
  - **Model #2 (`PWTP-Prot-35M`, `36.2M` UniRef50):** https://huggingface.co/luisagreda-aidev/pwtp-prot-35m-uniref50-0bp
  - **Model #3 (`PWTP-MedContinual`, `11.2M` 5-Hospital + Split-PathMNIST):** https://huggingface.co/luisagreda-aidev/pwtp-medcontinual-11m-0bp
- **Archived Logs & Model Cards:** [`results/kaggle_v09_dit/`](results/kaggle_v09_dit/) · [`results/kaggle_v010_prot35m/`](results/kaggle_v010_prot35m/) · [`results/kaggle_v011_med_continual/`](results/kaggle_v011_med_continual/) *(large `.pt` weights hosted on Hugging Face Hub and excluded via `.gitignore`).*

---

## Core Scientific Pillars (CPU Parity, 0-$W$-Read, Zero-Replay Continual, & 196 Lean 4 Proofs)

- **6L `1.01M` Causal Transformer (30 s Uncontended CPU, Bench 13a, 3 seeds):** Under exact `inv_decay` + Lookahead parity, 0-BP `Exp-TF(A'+B+C+LA)` (`130.7 ms/st`, `1.19×` faster) statistically ties `Backprop Muon-5NS+LA` in PPL (`7.218` vs `7.181`, `CI95 [-0.044, +0.119]`), strictly wins **3/3 seeds in accuracy** (`44.56%` vs `43.86%`, `LCB95 +0.46 pp`), beats `AdamW+WC+LA` by `−2.85` PPL, and converges to `5.662` PPL (`52.11%`) at 1,000 steps.
- **Deep ResNet-8 (45 s Uncontended CPU + 7 Rust NHWC Kernels, Bench 13b, 3 seeds, 10K test):** 0-BP `Turbo-ResNet(Spd+OptLA)` (`gn 0.75`, `cos_b0.c1 = 0.9737 <= 0.975`) ranks **#1 at `64.95% ± 0.17%`** (`144.8 ms/st`, `1.41×` faster), beating schedule-matched `Muon+WC(T=340)+LA` (`63.00%`, **`+1.95 pp`, `LCB95 +1.37 pp`**) and reaching **`80.23%–80.28%`** at 1,600 steps (`+8.8 pp` over `AdamW`).
- **Pure Forward-Only Deep (0-BP AND 0 $W$-Reads):** Structurally isolated `FwdOnly-6L(Probe)` (verified `0.0` diff under `NaN` weight corruption) beats `Backprop AdamW` at 30 s (`8.667` vs `9.489` PPL) and 1,000 steps (`6.448` vs `6.486` PPL), and beats `DFA-CNN` by **`+29.48 pp`** (`63.01%` vs `33.53%`) on CIFAR-10.
- **Zero-Replay Continual Learning:** Joint `[W|b]` null-space projection (`Q_cons`) hits **`76.24%`** on Split-MNIST vs `19.73%` for `AdamW+EWC`; `ContinualRGB-ALL` achieves **`58.54%`** (`λ=0.03`) / **`59.02%`** (`λ=0.01`) on Split-CIFAR-10 CIL (`0` replay, no task ID), matching/exceeding `Backprop-ACIL` (`57.85%`) while `Backprop-GPM` collapses to `17.40%` CIL. On `33.5M` LLM domain transfer (`TinyStories → WikiText-2`, 5-arm confounder-free), matched `0-BP PWTP + Q_cons` forgets **`3.71×` less** than identically damped `BP-AdamW + Q_cons` (`+42.44` vs `+157.45` PPL).
- **196 Standalone Lean 4.36.0 Formal Proofs (`lean/`):** `WTP.lean` (19) + `WTP_Modern.lean` (11) + `WTP_Deep.lean` (8) + `WTP_SwarmExp.lean` (26) + `WTP_GPU.lean` (43) + `WTP_Adaptive.lean` (29) + `WTP_DiT.lean` (20) + `WTP_Prot.lean` (20) + `WTP_MedContinual.lean` (20) = **196 verified declarations**, `0 Mathlib`, `0 sorryAx`, `0 native_decide`, **`29/29` negative controls rejected**.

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

# Run the complete scientific verification suite (all 10 unit suites + 196 Lean 4 proofs)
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
