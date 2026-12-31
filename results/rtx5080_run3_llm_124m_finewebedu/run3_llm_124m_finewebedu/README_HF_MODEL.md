---
license: mit
library_name: pytorch
language:
  - en
datasets:
  - HuggingFaceFW/fineweb-edu
tags:
  - zero-backpropagation
  - backpropagation-free
  - llm
  - gpt2-small
  - fineweb-edu
  - triton
  - bfloat16
  - pwtp
  - lean4-verified
metrics:
  - perplexity
  - accuracy
---

# PWTP-LLM (`124.2M` GPT-2 Small, `v0.12.0`) — Zero-Backprop LLM Trained on Real `FineWeb-Edu`

**Strictly `0 loss.backward()` · `100% @torch.no_grad()` · `requires_grad=False` (77 tensors) · 7/7 Custom Triton `BF16` Kernels (`Triton Flash-Credit`) · `cos_max <= 0.9567 < 0.975`.**

Created by **Luis Eduardo Agreda Gonzalez** (Independent Researcher, Caracas, Venezuela · ORCID: `0009-0005-0761-9337`).
- **Open-Source Framework & 196 Lean 4 Proofs:** https://github.com/luisagreda-aidev/pwtp
- **Zenodo Preprint (Concept DOI):** https://doi.org/10.5281/zenodo.25641480
- **Zero-Backprop Model Zoo Collection (4 Models):** https://huggingface.co/collections/luisagreda-aidev/pwtp-zero-backprop-model-zoo-6b349ae6f19900f10d7a675d

---

## 3-Seed Equal-Wall-Clock Victory Over BOTH `Backprop Muon-5NS` AND `Backprop AdamW` on Real `FineWeb-Edu`

![PWTP-LLM 124.2M FineWeb-Edu 3-Seed RTX 5080 BF16 Summary](run3_llm_124m_finewebedu_summary.png)

| Rank | Method (`124.2M`, `B=24, T=256`, `300 s/arm`, `RTX 5080 BF16`) | Val PPL (`300 s`, 3 Seeds) | Val Acc | Val PPL (`st=1500`) | Throughput | Peak VRAM |
|---:|---|---:|---:|---:|---:|---:|
| 🥇 **#1** | **`0-BP PWTP-LLM v0.8.0` (`Triton Flash-Credit`)** | **`127.05 ± 2.13`** | **`25.41%`** | `191.32` | **`58,416 tok/s`** | **`7,078 MB`** |
| 🥈 #2 | `Backprop Muon-5NS (Batched+SDPA+BF16)` | `133.44 ± 0.97` | `25.36%` | **`171.47`** | `46,196 tok/s` | `9,118 MB` |
| 🥉 #3 | `Backprop AdamW (Fused+SDPA+BF16)` | `182.85 ± 4.09` | `22.78%` | `257.21` | `55,708 tok/s` | `9,454 MB` |

- **Paired Bootstrap 95% CI (`n=384` blocks):** Beats `Backprop Muon-5NS` on **3/3 seeds** by **`Δ = -6.41` PPL** (`95% CI [-8.02, -4.87]`, `UCB95 = -5.10 < 0`) and `Backprop AdamW` by **`Δ = -55.79` PPL** (`95% CI [-59.34, -52.37]`).
- **Honest Scientific Note:** At equal step count (`st=1500 = 9.22M` tokens), `Backprop Muon-5NS` leads (`171.47` vs `191.32`), while `0-BP` beats `AdamW` (`257.21`) by **`-65.88` PPL** even per step. With `+26.5%` faster throughput, `0-BP` wins 3/3 seeds in equal wall-clock time.

### Per-Seed Breakdown (`300 s`)
| Seed | `0-BP PWTP-LLM` | `Backprop Muon-5NS` | `Backprop AdamW` |
|---:|---|---|---|
| `42` | **`128.95`** (`25.28%`, `58,420 tok/s`, `6,036 MB`, `cos=0.9543`) | `133.15` (`25.12%`, `46,195 tok/s`) | `187.47` (`22.49%`, `55,686 tok/s`) |
| `77` | **`124.73`** (`25.60%`, `58,399 tok/s`, `7,597 MB`, `cos=0.9550`) | `132.65` (`25.67%`, `46,183 tok/s`) | `179.72` (`23.10%`, `55,668 tok/s`) |
| `113` | **`127.46`** (`25.35%`, `58,429 tok/s`, `7,600 MB`, `cos=0.9567`) | `134.52` (`25.28%`, `46,210 tok/s`) | `181.37` (`22.74%`, `55,770 tok/s`) |

### Sample Unseen Completions (`0-BP` Seed 42, 5 min / `17.53M` tokens)
- **Prompt:** `In modern physics, the conservation of energy states that`  
  **0-BP Output:** _In modern physics, the conservation of energy states that may contribute to the reduction of renewable energy and the need to be put into the new energy system.<|endoftext|>A New Year in Science (BDA) is a unique resource for the development of energy for the development of climate change. In the United States, the United States and the United States, the United States may have_
- **Prompt:** `Photosynthesis is the biological process by which plants convert`  
  **0-BP Output:** _Photosynthesis is the biological process by which plants convert to other nutrients. - Small plants are a source of nutrients, as well as a source of nutrients. - Small plants are a major source of energy to produce, making it difficult to make sure that the plants are able to maintain well and effectively. - Small plants are often installed in the soil (like_
- **Prompt:** `The history of mathematics begins with ancient civilizations`  
  **0-BP Output:** _The history of mathematics begins with ancient civilizations. We can be found here to be the main point in our history. The world’s oldest and most famous, and most famous, are of a little more interesting and interesting. At the end of the world, it was the earliest-day tradition that we have grown and grown from a new generation of_

---

## Checkpoint & Quickstart
- **`pwtp_llm_124m_finewebedu_0bp.pt` (`471.3 MiB`)** — 124.2M GPT-2 Small trained with `0 loss.backward()` on `FineWeb-Edu` (`17.53M` tokens, Seed 42).
