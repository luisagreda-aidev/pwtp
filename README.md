# no-backprop-lab · **PWTP, Turbo-PWTP (`v0.3`), Deep-PWTP (`v0.4–v0.5.1`) & PWTP-LLM GPU (`v0.6.2`)**

Laboratorio independiente de investigación pura en aprendizaje profundo **sin backpropagation** (`0` `loss.backward()`, `requires_grad=False`, `@torch.no_grad()` obligatorio en todos los pesos), medido en **segundos reales de reloj en CPU MKL sin contención** y en **`2× NVIDIA Tesla T4` GPU** frente a `torch.optim.AdamW`, `torch.optim.SGD`, **`Muon` oficial** y **`DFA`** sobre datasets y arquitecturas reales (MLP, **CNN 2D y ResNet-8 en CIFAR-10 RGB**, **Transformer Causal de 2 y 6 capas >1M params en WikiText-2**, **LLMs Causales Modernos RoPE+SwiGLU de `33,5M` y `64,28M` en `2× T4` sobre 50.257 GPT-2 BPE**, **Pure Forward-Only con `0` lecturas de `W`**, profundidad extrema `10–20` capas y **aprendizaje continuo sin *replay***).

> Proyecto 100 % separado de Glypton (cero dependencias cruzadas).
> **Monografía Zenodo bilingüe (`v0.6.2 DOI: 10.5281/zenodo.25701727` · `Concept DOI: 10.5281/zenodo.25641480` · `v0.5.1: 10.5281/zenodo.25641481`, estilo ALANA, compilada con `tectonic`):**
> - **English (23 pp.):** [`paper/pwtp_paper_en.pdf`](paper/pwtp_paper_en.pdf) · LaTeX: [`paper/pwtp_paper_en.tex`](paper/pwtp_paper_en.tex)
> - **Español (23 pp.):** [`paper/pwtp_paper_es.pdf`](paper/pwtp_paper_es.pdf) · LaTeX: [`paper/pwtp_paper_es.tex`](paper/pwtp_paper_es.tex)
> - **Figuras y metadatos:** 9 figuras vectoriales PDF + PNG a 300 DPI en [`paper/figs/`](paper/figs/) (generador determinista: [`paper/generate_figures.py`](paper/generate_figures.py)) · Bibliografía: [`paper/references.bib`](paper/references.bib) · Metadatos Zenodo: [`paper/ZENODO_METADATA.json`](paper/ZENODO_METADATA.json).

## Resultados principales (`v0.5` · Benchmark 12 sin contención, `0` Backprop, 3 semillas reales)

- **Transformer Causal Profundo 6 Capas (`1,01 M` params, `T=64`, WikiText-2, `30,0 s` CPU):** **`Exp-TF(A'+B+C+LA) = 7,365 ± 0,006 ppl (43,74 %)`** (#1 en reloj real, `-0,291` ppl vs `Deep-PWTP v0.4 = 7,656`, supera a **`Muon-5NS = 7,399 ppl / 43,07 %`** corriendo `11,7 %` más rápido por paso y aplasta a `AdamW-1e3 = 9,780` y `AdamW-3e3 = 11,086`).
- **ResNet-8 Profunda (`493 K` params, 9 `Conv2d` + 3 `1×1` + GAP, CIFAR-10 + DataAug, `45,0 s` CPU):** **`Turbo-ResNet(Spd+GGN+OptLA+4NS) + Rust NHWC = 65,60 % ± 0,38 %`** (#1 GLOBAL, **`+4,20 pp` sobre `Muon-5NS = 61,40 %` (`LCB95 +3,66 pp`)** corriendo **`1,28×` más rápido**, `+6,89 pp` sobre `v0.4 = 58,71 %` (`1,39×` más rápido) y `+27,61 pp` sobre `AdamW-3e3 = 37,99 %`).
- **Real Split-CIFAR-10 Class-Incremental (`5×2` RGB, cabeza única de 10 clases, SIN task ID en test, `0` *replay*, `10 K` test):** **`ContinualRGB-ALL = 52,03 % ± 0,55 %`** (`T1_ret = 67,5 %`, **`+34,77 pp` vs `AdamW+EWC = 17,26 %`, `LCB95 +34,27 pp`**) y **`StemDamp+CosProto = 50,69 %`** con exactamente `171.290` params.
- **Pure Forward-Only Deep (`0` Backprop y `0` lecturas de `W`):** **`FwdOnly-6L(Probe) = 8,752 ppl (38,48 %)`** vence a ambos `AdamW-1e3` (`9,780`) y `AdamW-3e3` (`11,086`) y aplasta a `DFA-6L` (`15,675`); en CIFAR-10 2D CNN (`20 s` CPU), **`FwdOnly-CNN(Probe) = 63,01 %`** y **`Passive = 61,78 %`** aplastan a `DFA-CNN` (`33,53 %`, `LCB95 +26,75 pp`).
- **CIFAR-10 CNN 2D (`20 s`), Fashion-MNIST (`6 s`) y Split-MNIST CI (0 *replay*):** `Turbo-PWTP` #1 en CIFAR-10 (`68,27 %–69,88 %`) y Fashion-MNIST (`88,23 %`, `3,32×` más rápido que `Muon-5NS`); `WTP` **`76,24 %`** en Split-MNIST vs `AdamW+EWC` (`19,73 %`).
- **Lean 4.36.0:** **107 teoremas formales** (`WTP.lean` 19 + `WTP_Modern.lean` 11 + `WTP_Deep.lean` 8 + `WTP_SwarmExp.lean` 26 + `WTP_GPU.lean` 43, `0 sorryAx`, `0 native_decide`, `0` advertencias, **16/16 controles negativos rechazados**).

## 4 · Escalamiento GPU en `2× NVIDIA Tesla T4` (`PWTP-LLM v0.6.2` · `results/kaggle_v06_2/`)

- **Exp 1 · Paridad 3 semillas (`[42, 77, 113]`, `33,5M` Modern LLM RoPE+SwiGLU, `50.257` GPT-2 BPE, `cuda:0` sin contención):** a igualdad de pasos (`st=500`, `2,05M` tokens), 0-BP **`PWTP-LLM v0.6.2` (`17,10 ± 0,06` PPL / `43,32 %`)** vence **3/3 semillas** a `Backprop AdamW+WC+LA` (`18,46 ± 0,10` PPL / `42,61 %`, `Δ = −1,36` PPL, `IC95 [−1,42, −1,30]`), ahorrando **`−32,5 %` de VRAM** (`2.560` vs `3.793 MB`) con `cos_mean = 0,864` y `cos_max = 0,9157 <= 0,975`. A reloj igual (`120 s`), `Backprop Muon-5NS` lidera (`13,70` PPL) y `AdamW` (`15,98`, `165,4 ms/st`) supera por `−0,54` PPL a `PWTP` (`16,53`, `220,5 ms/st`) bajo `λ_gn = 0,30`.
- **Exp 2 · Duelo `64,28M` 12 capas en `2× T4` (`1.000` pasos = `8,19M` tokens BPE, `B_global = 32`):** 0-BP **`PWTP-LLM v0.6.2`** vence a `Backprop AdamW+WC+LA` en **los 5 hitos** (`st=1000`: **`9,68` PPL / `50,25 %`** vs `10,35` PPL / `49,63 %`, `Δ = −0,67` PPL, `IC95 [−0,73, −0,61]`), cumple estrictamente **`cos_max = 0,9379 <= 0,975`** en las 12 capas, logra el **#1 en escalamiento multi-GPU (`1,87×` vs `1,65×` Muon y `1,58×` AdamW)** y ahorra **`−21,7 %` de VRAM** (`4.383` vs `5.597 MB`), frente a `Backprop Muon-5NS` (`8,54` PPL / `52,26 %`).
- **Exp 3 · Adaptación continua sin confusores de 5 brazos (`TinyStories → WikiText-2`, 3 semillas, `0` *replay*):** bajo planificador amortiguado `0,35×` y proyector `Q_cons` idénticos, `0-BP PWTP + Q_cons` olvida **`3,71×` menos** que `BP-AdamW + Q_cons` (`+42,44 ± 7,13` vs `+157,45 ± 2,96` PPL; retención Dominio A `27,89 %` vs `19,75 %`), frente a mayor plasticidad en Dominio B de `BP-AdamW + Q_cons` (`486,6` vs `627,5` PPL).

## 3D · Blindaje Anti-Revisores: Paridad Exacta de Schedule, Convergencia Larga y Comparación ACIL/GPM (Benchmark 13, `v0.5.1`)

> Cero desventaja artificial para PyTorch Backprop: `Muon-5NS`, `AdamW` y `SGD-Mom` reciben el mismo calendario (`inv_decay` / `WarmupCosine` a ambos horizontes), el mismo `Lookahead` y LR afinado al alza, auditados en CPU 10 hilos 100 % sin contención (`bench13_paper_parity_uncontended.json`, 3 semillas `[42, 77, 113]`).

- **6L `1,01 M` Causal Transformer (`30,0 s` sin contención, paridad estricta):**
  - 0-BP **`Exp-TF(A'+B+C+LA) = 7,218 ± 0,118 PPL / 44,56 % ± 0,09 % acc (#1)`** (`130,7 ms/st`, `1,19×` más rápido que `Muon`) **empata estadísticamente en PPL** con el rival más fuerte `Muon-5NS+LA(0.75,lr=0.022)` (`7,181 ± 0,078`, `Δ = +0,037`, `IC95 [-0,044, +0,119]`, ganando 2/3 semillas), **vence estrictamente 3/3 semillas en precisión (`+0,70 pp`, `LCB95 = +0,46 pp`)** y aplasta a `AdamW+WC+LA` (`10,066`, `-2,85` PPL). **`FwdOnly-6L(Probe)` (`0` lecturas de $W$)** (`8,667 PPL / 38,82 %`) vence a ambos `AdamW` en 3/3 semillas.
  - **Barrido $\lambda_{\text{gn}}$ & convergencia larga `1.000` pasos (`exp_paper_tf_parity.json`):** incluso a $\lambda_{\text{gn}}=0{,}05$ ($\cos=0{,}800$, `37°` de $W^\top$), 0-BP (`8,588`) supera a `AdamW` (`9,823`); a `1.000` pasos (`2,05 M` tokens), 0-BP converge a **`5,662 PPL / 52,11 %`** (vs `Muon+LA 5,455`, `Muon(const) 5,647`) y 0-$W$ `FwdOnly-6L(Probe)` (`6,448`) sigue por delante de `AdamW+WC+LA` (`6,486`).
- **Deep ResNet-8 (`45,0 s` sin contención, paridad estricta, test completo `10 K`):**
  - 0-BP **`Turbo-ResNet(Spd+OptLA) = 64,95 % ± 0,17 % (#1)`** (con el `gn lam=0,75` sin cambios de `v0.4`, **`b0.c1 = 0,9737 <= 0,975` en TODAS las capas**, `144,8 ms/st`, **`1,41×`**) y **`Spd+GGN+OptLA+4NS = 64,84 % ± 0,24 %`** vencen en **3/3 semillas** a `Muon-5NS+WarmupCos(T=340)+LA(0.032)` (`63,00 %`, **`+1,95 pp`, `LCB95 = +1,37 pp`**) y a `Muon-5NS+WarmupCos(T=255)+LA(0.032)` (`62,57 %`, **`+2,39 pp`, `LCB95 = +1,91 pp`**); incluso en LR constante puro, `Spd-ConstLR` (`61,38 %`) vence a `Muon(const)` (`60,14 %`, `LCB95 = +0,02 pp`).
  - **Convergencia larga `1.600` pasos (`exp_paper_resnet_parity.json`, 2,05 épocas, test `10 K`):** 0-BP alcanza **`80,28 %`** (`Spd+GGN+OptLA+4NS`) y **`80,23 %`** (`Spd+OptLA`, `b0.c1 = 0,9616 <= 0,975`), superando ampliamente a `AdamW+WC+LA` (`71,44 %`, `+8,84 pp`) y `SGD+WC` (`54,29 %`, `+25,99 pp`), frente a `Muon+WC+LA(0.032) = 82,18 %` (`-1,90 pp` honesto a pasos iguales).
- **Split-CIFAR-10 CI (`0` *replay*) vs Backprop-ACIL & Backprop-GPM (`exp_paper_continual_lit.json`, 3 semillas, `10 K`):**
  - A `λ=0,03` pareado, 0-BP **`ContinualRGB-ALL = 58,54 % ± 0,29 %`** (`λ=0,01: 59,02 %`) vence a `BP-AdamW-3e3+V1ZCA+ACIL(ms1344)` (`57,85 %`, `LCB95 +0,44 pp`), `BP-AdamW-3e3+ACIL(ms1344)` (`57,20 %`, `LCB95 +1,11 pp`), `ACIL-RP` (`45,57 %`), `ACIL(fc128)` (`41,82 %`), `BP-AdamW+GPM` (`17,40–17,71 %` pese a `TIL_diag = 70,82 %`) y `AdamW+EWC` (`17,02 %`, `LCB95 +41,06 pp`). Con `171.290p` exactos, 0-BP `StemDamp+CosProto` (`58,03 %`) empata a `BP-AdamW-3e3+V1ZCA+ACIL`; sin `V1-ZCA` (`shared Conv1`), 0-BP (`56,17 %`) vence a `BP-AdamW-1e3` (`55,51 %`) y cede `-1,03 pp` a `BP-AdamW-3e3` (`57,20 %`); a `λ=0,8`, `BP-AdamW-3e3+V1ZCA+ACIL` (`54,28 %`) supera a `ContinualRGB-ALL` (`51,95 %`).

## Reproducción rápida

```powershell
# 1) Compilar kernel opcional Rust NHWC para Turbo-ResNet-8 (auto-fallback a PyTorch si falta)
rustc -O --crate-type=cdylib src\wtp\exp_rust_ops\resnet_ops.rs -o src\wtp\exp_rust_ops\resnet_ops.dll

# 2) Pruebas unitarias (25/25) + verificación Lean 4.36.0 (107 teoremas + 16/16 controles negativos)
.\.venv\Scripts\python.exe -B tests\test_wtp_core.py
.\.venv\Scripts\python.exe -B tests\test_modern_wtp.py
.\.venv\Scripts\python.exe -B tests\test_deep_pwtp.py
.\.venv\Scripts\python.exe -B tests\test_pwtp_llm_gpu.py
lean lean\WTP_SwarmExp.lean
lean lean\WTP_GPU.lean

# 3) Benchmark 13 · Árbitro anti-revisores sin contención (paridad estricta de schedule+LA, 3 semillas) y suite de paridad/convergencia larga/ACIL-GPM
.\.venv\Scripts\python.exe -u -B benchmarks\bench13_paper_parity_uncontended.py
.\.venv\Scripts\python.exe -u -B benchmarks\exp_paper_tf_parity.py
.\.venv\Scripts\python.exe -u -B benchmarks\exp_paper_resnet_parity.py
.\.venv\Scripts\python.exe -u -B benchmarks\exp_paper_continual_lit.py

# 4) Benchmark 12 · Duelo combinatorio Deep-PWTP v0.5 sin contención (6L TF, ResNet-8, Split-CIFAR-10 CI, FwdOnly)
.\.venv\Scripts\python.exe -u -B benchmarks\bench12_swarm_combinations.py

# 5) Experimentos individuales v0.5 y benchmarks v0.1–v0.4 (1 a 11)
.\.venv\Scripts\python.exe -u -B benchmarks\exp_tf_credit.py
.\.venv\Scripts\python.exe -u -B benchmarks\exp_resnet_turbo.py
.\.venv\Scripts\python.exe -u -B benchmarks\exp_continual_rgb.py
.\.venv\Scripts\python.exe -u -B benchmarks\exp_fwd_only_deep.py
.\.venv\Scripts\python.exe -u -B benchmarks\bench9_deep_6layer_transformer.py
.\.venv\Scripts\python.exe -u -B benchmarks\bench10_deep_resnet8_cifar10.py
.\.venv\Scripts\python.exe -u -B benchmarks\bench11_ultradeep_20layers.py
.\.venv\Scripts\python.exe -u -B benchmarks\bench8_turbo_vs_muon_adamw_sgd.py
# 6) Regenerar las 8 figuras vectoriales (PDF + PNG 300 DPI) y compilar las monografías EN y ES
.\.venv\Scripts\python.exe -B paper\generate_figures.py
tectonic paper\pwtp_paper_en.tex
tectonic paper\pwtp_paper_es.tex
```

Ver todas las tablas, ecuaciones, ablaciones y la declaración honesta de límites abiertos en [`REPORT_WTP.md`](REPORT_WTP.md) y en las monografías completas bilingües [`paper/pwtp_paper_en.pdf`](paper/pwtp_paper_en.pdf) ([`paper/pwtp_paper_en.tex`](paper/pwtp_paper_en.tex)) y [`paper/pwtp_paper_es.pdf`](paper/pwtp_paper_es.pdf) ([`paper/pwtp_paper_es.tex`](paper/pwtp_paper_es.tex)).
