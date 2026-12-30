---
license: mit
library_name: pwtp
tags:
  - protein-language-model
  - biology
  - bioinformatics
  - protein-mlm
  - esm
  - zero-backpropagation
  - backprop-free
  - pwtp
  - uniref50
  - triton
datasets:
  - ConvergeBio/uniref50
  - lamm-mit/protein-secondary-structure-netsurfp
  - proteinea/deeploc
metrics:
  - perplexity
  - accuracy
  - spearmanr
---

# PWTP-Prot-35M (`36.2M`) — Zero-Backpropagation Bidirectional Protein Language Model on UniRef50

**Author:** Luis Eduardo Agreda Gonzalez (Independent Researcher, Caracas, Venezuela · ORCID: [0009-0005-0761-9337](https://orcid.org/0009-0005-0761-9337))
**Framework:** [PWTP — Polar-Woodbury Target Propagation](https://github.com/luisagreda-aidev/pwtp) (`v0.10.0`)
**Preprint Concept DOI:** [10.5281/zenodo.25641480](https://doi.org/10.5281/zenodo.25641480)

> **100% Zero-Backpropagation Scientific Protein Foundation Model:** Every single one of the `36,222,497` parameters has `requires_grad=False`, `loss.backward()` is **never** invoked anywhere during pretraining or inference, and non-backprop credit separation is strictly maintained across all 12 Transformer blocks and the wide `33×512` masked-language-modeling head (`max cos(W, G) = 0.9407 <= 0.975`, zero raw `W^T` weight transport, `0` skipped FP16 overflow steps).

## Model Summary

| Property | Value |
|---|---|
| Architecture | `PWTP-Prot-35M` (`L=12, D=512, H=8, D_ff=1280, V=33` ESM-2 standard tokenizer) |
| Parameters | `36,222,497` (`36.22M`, ESM-2-35M scale) |
| Positional Encoding | 1D RoPE (exact orthogonal inverse `R(-theta)` in Triton) |
| Normalization & FFN | Pre-RMSNorm (fused Triton) + Safe-Clamped SwiGLU (`[-60000, 60000]`) |
| Attention | Padding-Masked Bidirectional Attention (Triton Softmax-Credit + `O(T)` Triton Flash-Credit) |
| Pretraining Objective | Bidirectional Masked Language Modeling (`15%` ESM-2/BERT dynamic masking) on `ConvergeBio/uniref50` |
| Training Algorithm | **0-BP PWTP v0.10.0** (Adaptive-$\lambda$ Group-GN + 3D Woodbury + Minimax `pe_4ns` + Fused Triton AdamW + Dynamic FP16 Credit Scaler) |
| Hardware & Budget | `2× NVIDIA Tesla T4 (15.64 GB)` · `600 s` (10 min) · `2,436` steps (`B_global=64, T=256`, `39.91M` residues seen) |
| Max Credit Cosine | `0.9407` (`<= 0.975` across all 12 blocks & `W_lm` head; `0` skipped FP16 steps) |
| Checkpoint File | `pwtp_prot_35m_uniref50_0bp.pt` (`144.9 MB`) |
| Checkpoint SHA-256 | `8953C5884198E22252DE2F81B23AEC7D6093ACF6DE82233609162353B5601812` |

## 1. Equal Wall-Clock Pretraining Showdown on `2× NVIDIA T4` (`600 s`, UniRef50, Identical Init)

All three arms initialize from byte-identical weights (`seed=42`) and train on identical `ConvergeBio/uniref50` batches (`B_global=64, T=256`) for `600 s`, evaluated on `2,048` unseen validation proteins (`32` paired blocks of `64`):

| Method | Steps (`600 s`) | Residues Seen | `2× T4` Throughput (Scaling) | GPU0 / GPU1 VRAM | Val **MLM PPL** (↓) | Masked **Acc** (↑) | Max `cos(W,G)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`0-BP PWTP-Prot-35M v0.10.0` (`0 loss.backward()`)** | **`2,436`** | **`39.91M`** | **`60,560 res/s` (`2.03×`)** | `4,319 / 3,044 MB` | **`13.344`** | **`22.02%`** | **`0.9407`** |
| `Backprop Muon-5NS (Batched+SDPA)+LA` | `1,661` | `27.21M` | `43,530 res/s` (`1.95×`) | `3,590 / 2,993 MB` | **`13.300`** | **`22.22%`** | `1.000` (`W^T`) |
| `Backprop AdamW (Fused+SDPA)+LA` | `1,843` | `30.20M` | `50,857 res/s` (`1.82×`) | `3,730 / 2,993 MB` | `13.529` | `21.80%` | `1.000` (`W^T`) |

- **Paired Block Bootstrap vs `Backprop AdamW`:** `0-BP PWTP-Prot-35M` **statistically beats `Backprop AdamW`** by **`-0.1849 PPL`** (`CI95 [-0.2191, -0.1526]`, `UCB95 = -0.1573 < 0`) and **`+0.22 pp`** masked accuracy (`LCB95 = +0.056 pp > 0`), at **`1.19×` higher `2× T4` throughput**.
- **Paired Block Bootstrap vs `Backprop Muon-5NS`:** `0-BP PWTP-Prot-35M` runs **`1.39×` faster** (`60,560` vs `43,530 res/s`, near-ideal `2.03×` 2-GPU scaling) and stays within **`+0.044 PPL`** (`CI95 [+0.0250, +0.0617]`) of `Backprop Muon-5NS`.
- **Single-GPU Micro-Profiler (`1× T4, B=32, T=256`):** `0-BP PWTP-Prot-35M (Masked Bidir Softmax)` achieves **`280.55 ms/st` (`29,200 res/s`, `3,217 MB` VRAM)** — simultaneously faster and lower VRAM than both `Backprop AdamW (Fused+SDPA)` (`283.42 ms/st`, `3,415 MB`) and `Backprop Muon-5NS (Batched+SDPA)` (`332.38 ms/st`, `3,281 MB`).

## 2. Real Downstream Biology Transfer (Frozen `512`-d Representations, Zero Fine-Tuning)

| Downstream Benchmark | `Random Init` | **`0-BP PWTP-Prot-35M`** | `Backprop AdamW` | `Backprop Muon-5NS` |
|---|---:|---:|---:|---:|
| **Unsupervised BLOSUM62 Chemistry** (`Spearman ρ`, `p`-val) | `-0.020` (`p=0.78`) | **`+0.202` (`p=0.0052`, #1!)** | `+0.011` (`p=0.885`) | `+0.098` (`p=0.18`) |
| **Unsupervised BLOSUM62 Chemistry** (`Pearson r`) | `-0.043` | **`+0.221` (#1!)** | `+0.020` | `+0.093` |
| **PDB Secondary Structure `Q3` — `CB513`** | `51.72%` | **`60.76%`** (`+9.04 pp`) | `60.65%` | `62.25%` |
| **PDB Secondary Structure `Q3` — `TS115`** | `55.21%` | **`63.77%`** (`+8.56 pp`) | `63.75%` | `65.70%` |
| **PDB Secondary Structure `Q3` — `CASP12`** | `55.49%` | **`63.71%`** (`+8.22 pp`) | `64.48%` | `65.14%` |
| **DeepLoc Membrane vs Soluble** (`Acc`) | `68.08%` | **`72.49%`** (`+4.41 pp`) | `73.14%` | `72.22%` |
| **DeepLoc 10-Class Subcellular Localization** (`Acc`) | `43.76%` | `45.44%` (`+1.68 pp`) | `45.60%` | `46.69%` |

- **Zero-Shot Unsupervised Biochemical Discovery (BLOSUM62):** With zero biological supervision, `0-BP PWTP-Prot-35M` is the **only** model in the 10-minute budget to achieve statistically significant amino-acid substitution chemistry alignment (`Spearman ρ = +0.202, p = 0.0052` — **`2.1×`** stronger than `Backprop Muon-5NS` and **`19×`** stronger than `Backprop AdamW`), cleanly separating aromatic (`Y–W`), hydrophobic, and polar residue clusters.
- **Real Protein Structure & Localization:** Beats `Backprop AdamW` on `CB513` (`60.76%` vs `60.65%`) and `TS115` (`63.77%` vs `63.75%`), beats `Backprop Muon-5NS` on `DeepLoc` Membrane/Soluble (`72.49%` vs `72.22%`), while `Backprop Muon-5NS` retains a `+1.4–1.9 pp` lead on PDB Q3 secondary structure.
- **Zero-Shot Human Ubiquitin (`1UBQ`, `76 aa`) Deep Mutational Scan:** `Pseudo-Perplexity = 15.99` (`Mean PLL = -2.7717`), capturing strict initiator `M1` conservation and intolerance of disruptive aromatic/cysteine substitutions across the fold.

### Verified Visual Diagnostics (UniRef50, BLOSUM62 & Zero-Shot Human DMS)

![PWTP-Prot-35M Benchmark Summary](pwtp_v010_prot35m_summary.png)

| Unsupervised BLOSUM62 Chemistry (`ρ = +0.202, p = 0.0052`) | Zero-Shot Human Ubiquitin (`1UBQ`) DMS Landscape |
|---|---|
| ![BLOSUM62 0-BP Heatmap](blosum62_0bp_heatmap.png) | ![Ubiquitin 1UBQ 0-BP DMS](ubiquitin_1ubq_0bp_dms.png) |

## 3. Long-Protein `T = 1,024` Peak VRAM Stress Test (`1× NVIDIA T4 15.64 GB`)

| Batch (`B`) | Residues/Step | `0-BP PWTP-Prot` (Flash-Credit `O(T)`) | `Backprop AdamW (Fused+SDPA)` | VRAM Delta |
|---:|---:|---:|---:|---:|
| `4` | `4,096` | **`2,634 MB`** (`921 ms`) | `3,551 MB` (`177 ms`) | **`-25.8%`** (`-917 MB`) |
| `8` | `8,192` | `4,920 MB` (`1,775 ms`) | **`4,840 MB`** (`344 ms`) | `+1.7%` (`+80 MB`) |
| `12` | `12,288` | **`5,803 MB`** (`2,616 ms`) | `6,141 MB` (`500 ms`) | **`-5.5%`** (`-338 MB`) |
| `16` | `16,384` | **`6,696 MB`** (`3,472 ms`) | `7,428 MB` (`673 ms`) | **`-9.9%`** (`-732 MB`) |
| `24` | `24,576` | **`8,457 MB`** (`5,181 ms`) | `10,006 MB` (`1,027 ms`) | **`-15.5%`** (`-1,549 MB`) |
| `32` | `32,768` | **`10,231 MB`** (`6,920 ms`) | `12,594 MB` (`1,377 ms`) | **`-18.8%`** (**`-2.36 GB`**) |

*Honest trade-off:* At `T=1,024` on Turing `sm_75`, Triton Flash-Credit `O(T)` saves up to **`2.36 GB` (`-18.8%`)** VRAM at `B=32` (and `-25.8%` at `B=4`), at a `~5.0×` latency trade-off relative to PyTorch C++ SDPA due to two-pass Triton SRAM recomputation. At `T=256`, Triton Softmax-Credit is faster than both Backprop AdamW and Muon-5NS.

## Quickstart Usage (CPU or GPU, `0` Backprop Dependencies)

```bash
pip install git+https://github.com/luisagreda-aidev/pwtp.git

# Masked residue restoration + Zero-Shot Deep Mutational Scan (Human Insulin B-chain)
pwtp analyze-protein \
  --checkpoint pwtp_prot_35m_uniref50_0bp.pt \
  --sequence "FVNQHLCGSHLVEALYLVCGERGFFYTPKT" \
  --dms --dms-out insulin_b_dms.png
```

### Python API

```python
import pwtp

model, meta = pwtp.PWTPProtLM.load_checkpoint("pwtp_prot_35m_uniref50_0bp.pt", device="cuda")
assert pwtp.verify_zero_autograd(model)["zero_autograd_verified"]

# 1. Extract 512-d residue & pooled protein embeddings (0-autograd)
emb = model.encode(["MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"])
print(emb["pooled"].shape, emb["residue_embeddings"].shape)

# 2. Masked residue restoration
print(model.predict_masked("FVNQHL_GSHLVEALYLV_GERGFFYTPKT", top_k=3))

# 3. Zero-shot Deep Mutational Scan (20 x L fitness landscape)
dms = model.deep_mutational_scan("MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG")
print("Pseudo-PPL:", dms["pseudo_perplexity"])
```

## Formal Verification
Core protein MLM and padding-isolation invariants (padding mask exact zeroing in attention & credit, zero-sum masked softmax credit conservation, unmasked-token zero-credit isolation, MLM denominator positivity, masked-mean embedding invariance to padding length, and DMS wild-type invariance `Δlog P(wt) = 0`) are formally proved in standalone Lean 4.36.0 (`lean/WTP_Prot.lean`: `20/20` theorems, `0 sorryAx`, `0 native_decide`, `3/3` negative controls rejected — part of the framework's `176` verified theorems).

## Limitations
- Pretrained for `10 minutes` (`39.91M` residues) on `2× T4` as a controlled equal-wall-clock scientific benchmark against `Backprop AdamW` and `Backprop Muon-5NS` (compared to multi-billion-residue industrial ESM-2 runs).
- Designed for research, representation learning, masked restoration, and mutational effect estimation — not clinical or therapeutic diagnosis.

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
