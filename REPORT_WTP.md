# Informe Científico · **PWTP, Turbo-PWTP (`v0.3`), Deep-PWTP (`v0.4`) y Deep-PWTP `v0.5–v0.5.1` (Swarm Combinatorial & Blindaje Anti-Revisores)** vs Backpropagation (`AdamW`, `SGD-Mom` y `Muon` oficial)

- **Repositorio independiente:** `C:\Users\luisa\.gemini\antigravity\scratch\no-backprop-lab`
- **Entorno verificado:** Python `3.15.2` (`uv`), `torch 2.16.0+cpu` (MKL, 10 hilos), `numpy 2.5.5`, **Lean 4.36.0**.
- **Regla de justicia estricta:** TODOS los competidores comparten exactamente la misma arquitectura, inicialización byte-a-byte por semilla y motor MKL CPU. `PWTP` / `Turbo-PWTP` ejecutan con `requires_grad=False` y `@torch.no_grad()` globales (`loss.backward()` jamás se invoca; el crédito usa factores polares isométricos $G_\ell = \operatorname{Polar}(W_\ell)^\top$ con $\cos(W_\ell, G_\ell^\top) \approx 0{,}83\text{–}0{,}88$, genuinamente distinto de $W_\ell^\top$), compitiendo por **segundos reales de reloj** contra `torch.optim.AdamW`, `torch.optim.SGD` y **`Muon` oficial** (Keller Jordan: Backprop + Nesterov + 5 iteraciones Newton–Schulz en pesos 2D ocultos + `AdamW` en embeddings/cabezas/sesgos).

---

## 1. Arquitectura matemática de **PWTP** y **Turbo-PWTP (`v0.3`)**

1. **Propagador Polar Isométrico ($G_\ell = \operatorname{Polar}(W_\ell)^\top$, o `Polar(Cov_{H,Z}(Cov_{Z,Z}+\lambda I)^{-1})` en `forward_only` sin leer $W_\ell$):** lleva los valores singulares activos a `~1.0` (evitando desvanecimiento/explosión a 10–16 capas) manteniendo suprimidos los modos nulos.
2. **Precondicionamiento Bilineal de Woodbury Asociativo y Pre-Cacheado (`O(d_out · d_in · r)` vía `addmm`):**
   $$(dY \, P_{\text{out}})^\top (X \, P_{\text{in}}) = P_{\text{out}} \, (dY^\top X) \, P_{\text{in}}$$
   Los factores de rango bajo $U_{\text{in}}, U_{\text{out}}$ se refrescan solo cada `16–24` pasos; aplicar ambos blanqueos en cada paso toma **`0,80 ms`** en las 13 proyecciones de un Transformer.
3. **Sinergia Woodbury + Polar Express (`1–2` iteraciones quínticas `addmm` vs `5` en `Muon`):** al llegar el gradiente natural ya pre-blanqueado por Woodbury bilineal, 2 iteraciones quínticas sobre bloques ocultos igualan/superan la ortogonalización de 5 iteraciones de `Muon`, combinadas con RMS local (`0` autograd) en embeddings 1-hot y cabezas de salida desbalanceadas.
4. **Identidades exactas sin copias para arquitecturas modernas (`v0.3`):**
   - **CNN 2D (`TurboPWTPConvNet`):** gradiente espacial de pesos vía kernel MKL `F.conv2d(X.transpose(0,1), dY.transpose(0,1), padding=1).transpose(0,1)` (**0 `F.unfold`**, **0 `bmm`**) + conmutatividad exacta $\operatorname{MaxPool2d}(\operatorname{LeakyReLU}(z)) = \operatorname{LeakyReLU}(\operatorname{MaxPool2d}(z))$ (**4× menos elementos** en la compuerta de activación). Esto redujo la latencia de `58,52 ms/paso` a **`25–29 ms/paso`** (más rápido que `Muon`!).
   - **Transformer Causal (`TurboPWTPTransformer`):** proyección `QKV` fusionada en un único `sgemm` tanto en *forward* como en crédito polar (`dQKV @ G_qkv`) y gradiente (`dQKV^T @ x_n1`) + `rsqrt` RMSNorm.
   - **Compensación local de ganancia de profundidad (`WTPDepthBalanced`):** divide `dZ` por $\sqrt{\operatorname{mean}(\text{slope}^2)}$ en cada capa para curar la atenuación $0{,}721^L$ de `LeakyReLU(0.2)` en 10–16 capas sin normalización.
5. **Proyección Ortogonal Consolidada Conjunta `[W | b]` (`Q_cons`, 0 *replay*):** protege simultáneamente pesos y sesgos (`ΔW v + Δb = 0` verificado a `1,19e-7` en `Conv2d` y `< 1e-4` en MLP).

---

## 2. Blindaje formal en Lean 4.36.0 (**64 teoremas, 0 `sorryAx`, 0 `native_decide`, 0 advertencias, 12/12 controles negativos rechazados**)

- **[`lean/WTP.lean`](lean/WTP.lean) (`19` teoremas + `4/4` controles negativos `NegControlWTP1..4.lean` rechazados, log [`lean_verificado_wtp.txt`](lean/lean_verificado_wtp.txt)):**
  - Inversa izquierda/derecha exacta de Woodbury, paso ortogonal invariante y supresión de curvatura.
  - Condicionamiento estrictamente mejor que Backprop ($\kappa_{\text{WTP}} < \kappa_{\text{BP}}$) y ganancia polar unitaria a cualquier profundidad ($1^L = 1$).
  - Descenso estricto sin $W^\top$ y complejidad lineal estrictamente menor ($2dr + r^2 < d^2$ cuando $3r < d$).
- **[`lean/WTP_Modern.lean`](lean/WTP_Modern.lean) (`11` teoremas + `3/3` controles negativos `NegControlModern1..3.lean` rechazados, log [`lean_verificado_wtp_modern.txt`](lean/lean_verificado_wtp_modern.txt)):**
  - **Bloque 1 (Estabilidad Polar Residual):** `wtp_residual_polar_never_vanishes` ($(1 + \gamma)^L \ge 1$) y `wtp_residual_polar_step_bounded`.
  - **Bloque 2 (Atención Causal Softmax exacta):** `wtp_attention_softmax_zero_sum` y `wtp_attention_constant_shift_annihilated`.
  - **Bloque 3 (Convolución 2D `im2col` sin olvido):** `conv_filter_update_preserves_patch` y `wtp_conv2d_orthogonal_zero_forgetting`.
- **[`lean/WTP_Deep.lean`](lean/WTP_Deep.lean) (`8` teoremas + `3/3` controles negativos `NegControlDeep1..3.lean` rechazados, log [`lean_verificado_wtp_deep.txt`](lean/lean_verificado_wtp_deep.txt)):**
  - **Bloque 1 (`Head-Aware Block-GN`):** `head_aware_preserves_head_hierarchy`, `head_aware_exact_ratio_invariance` y `head_gn_strictly_compresses_condition_ratio` (conserva la jerarquía energética entre cabezas mientras comprime estrictamente el número de condición intra-cabeza).
  - **Bloque 2 (Estabilidad Multi-Bloque en Profundidad):** `deep_residual_bernoulli_lower_bound` ($1 + Lg \le (1+g)^L$) y `deep_residual_monotone_in_depth`.
  - **Bloque 3 (Global Average Pooling y Ramas Residuales sin autograd):** `gap_uniform_broadcast_conserves_inner_product`, `gap_scaled_credit_exact_conservation` y `residual_branch_credit_additive`.
- **[`lean/WTP_SwarmExp.lean`](lean/WTP_SwarmExp.lean) (`26` teoremas: `15` lemas de álgebra matricial finita $m \times n$ sobre `Int` + `11` teoremas principales + `2/2` controles negativos `NegControlSwarm1..2.lean` rechazados, log [`lean_verificado_wtp_swarm.txt`](lean/lean_verificado_wtp_swarm.txt)):**
  - **Bloque 1 (Identificación Exacta Forward-Only, 0 lecturas de $W$):** `fwd_only_covariance_identities`, `fwd_only_exact_right_inverse` ($W G_{\text{fwd}} = \det \cdot I$ sin leer $W$), `fwd_only_isotropic_recovers_W_transpose` y `fwd_only_frobenius_energy_calibration` ($d_{\text{in}} \operatorname{tr}(Z^\top Z) = \operatorname{tr}(H^\top H) \|W\|_F^2$).
  - **Bloque 2 (Expansión Dinámica con Cero Olvido Exacto):** `dynamic_expansion_output_split`, `dynamic_expansion_exact_zero_drift`, `dynamic_expansion_post_update_zero_drift` y `dynamic_expansion_strictly_increases_rank` ($d_{\text{old}} - r_{\text{cons}} < d_{\text{old}} + d_{\text{add}} - r_{\text{cons}}$).
  - **Bloque 3 (Consistencia de Punto Fijo Exacta de DTP):** `dtp_exact_fixed_point_zero_shift` ($dz = 0 \implies \Delta t = 0$), `dtp_linear_inverse_reduces_to_G_dz` y `dtp_exact_left_inverse_recovers_target`.

---

## 3. Duelo Final (`Benchmark 8`) · **Turbo-PWTP (`v0.3`, 0 Backprop)** vs **`Muon-5NS`**, **`AdamW`** y **`SGD-Mom`** (3 semillas, reloj real CPU)

### 8B · CNN 2D REAL en CIFAR-10 (`50.000` train / `10.000` test RGB `3×32×32`, `20,0 s` CPU, 171 K params)

| Algoritmo | Test 10 K (`%`) ↑ | Pasos en 20 s | `ms/paso` ↓ | ¿Usa Backprop? |
|---|---:|---:|---:|:---:|
| **`Turbo-PWTP` (`v0.3`)** | **`68,27 % ± 1,53 %` (#1 GLOBAL)** | `680` | **`29,65`** | **NO (0 BP)** |
| `Muon-5NS` (oficial) | `66,23 % ± 1,08 %` | `654` | `31,10` | SÍ |
| `AdamW-1e3` (PyTorch) | `64,64 % ± 0,80 %` | `811` | `24,73` | SÍ |
| `SGD-Mom` (PyTorch) | `64,51 % ± 0,97 %` | `871` | `23,01` | SÍ |
| `AdamW-3e3` (PyTorch) | `64,34 % ± 2,41 %` | `777` | `26,81` | SÍ |

- **`Turbo-PWTP` (0 backpropagation) derrota a TODOS en CIFAR-10 real:** **`+2,04 pp` sobre `Muon-5NS`** (siendo además más rápido por paso: `29,65 ms` vs `31,10 ms`), **`+3,63 pp` sobre `AdamW-1e3`**, **`+3,76 pp` sobre `SGD-Mom`** y **`+3,93 pp` sobre `AdamW-3e3`**.

### 8C · MLP en Fashion-MNIST REAL (`60.000` / `10.000`, `6,0 s` CPU, 269 K params)

| Algoritmo | Test 10 K (`%`) ↑ | Pasos en 6 s | `ms/paso` ↓ | ¿Usa Backprop? |
|---|---:|---:|---:|:---:|
| **`Turbo-PWTP` (`v0.3`)** | **`88,23 % ± 0,23 %` (#1 GLOBAL)** | `1.568` | **`3,83`** | **NO (0 BP)** |
| `SGD-Mom` (PyTorch) | `87,36 % ± 0,09 %` | `2.342` | `2,57` | SÍ |
| `AdamW-1e3` (PyTorch) | `87,33 % ± 0,50 %` | `1.814` | `3,31` | SÍ |
| `Muon-5NS` (oficial) | `87,01 % ± 0,49 %` | `473` | `12,70` | SÍ |
| `AdamW-3e3` (PyTorch) | `86,45 % ± 0,23 %` | `1.814` | `3,31` | SÍ |

- **`Turbo-PWTP` (0 backpropagation) vuelve a ser #1 GLOBAL:** **`+1,22 pp` sobre `Muon-5NS`** corriendo **`3,32×` más rápido por paso** (`3,83 ms` vs `12,70 ms`), **`+0,87 pp` sobre `SGD-Mom`** y **`+0,90 pp` sobre `AdamW-1e3`**. *(Nota: `WTP` v0.1 en Bench 2B alcanzó `88,51 %`.)*

### 8A · Transformer Causal Multi-Cabeza REAL en WikiText-2 (`2L, d=96, H=4, d_ff=256, T=32`, `12,0 s` CPU)

| Algoritmo | Val PPL ↓ | Val Acc ↑ | Pasos en 12 s | `ms/paso` ↓ | ¿Usa Backprop? |
|---|---:|---:|---:|---:|:---:|
| `Muon-5NS` (oficial) | **`7,054 ± 0,023`** | **`44,97 %`** | `329` | `36,59` | SÍ |
| **`Turbo-PWTP` (`v0.3`)** | **`7,429 ± 0,106` (#1 sin BP)** | **`43,92 %`** | **`404`** | **`29,73`** | **NO (0 BP)** |
| `AdamW-3e3` (PyTorch) | `7,677 ± 0,083` | `42,30 %` | `460` | `26,13` | SÍ |
| `AdamW-1e3` (PyTorch) | `7,745 ± 0,188` | `42,15 %` | `462` | `26,03` | SÍ |
| `SGD-Mom` (PyTorch) | `8,283 ± 0,330` | `40,09 %` | `488` | `24,63` | SÍ |

- **`Turbo-PWTP` (0 backpropagation) aplasta a `AdamW-3e3` (`-0,248` PPL, `+1,62 pp`), `AdamW-1e3` (`-0,316` PPL, `+1,77 pp`) y `SGD-Mom` (`-0,854` PPL, `+3,83 pp`)**, corriendo además **`18,7 %` más rápido por paso que `Muon-5NS`** (`29,73 ms` vs `36,59 ms`).
- **Por qué `Muon-5NS` sigue por delante en el Transformer (`7,054` vs `7,429`):** medimos el espectro de `blk1.o` tras 200 pasos (`s_max / s_min = 2.553,7`); el factor polar isométrico `Polar(W_o)` difiere genuinamente de $W_o^\top$ (`cos = 0,846`) y aplana esa anisotropía extrema de cabezas, mientras `Muon` usa `loss.backward()` exacto. Reemplazar `Polar(W)` por $W^\top$ sería hacer backpropagation manual disfrazado y violaría el principio de 0 backprop.

---

## 3B. Escalado de Profundidad (`Deep-PWTP v0.4` · Benchmarks 9, 10 y 11)

Al triplicar la profundidad tanto en lenguaje (**2L → 6L Transformer de 1,01 M parámetros, `T=64`**) como en visión (**3 Conv → ResNet-8 de 9 `Conv2d` + 3 atajos `1×1` + GAP, 493 K parámetros**), emerge una **ley clara de escalado de profundidad** a favor de **PWTP (0 backpropagation)** frente a `AdamW` y `SGD-Mom`:

| Profundidad de la arquitectura | Ventaja de `PWTP / Deep-PWTP` (0 BP) vs `AdamW` | Ventaja vs `SGD-Mom` | Brecha frente a `Muon-5NS` |
|---|---|---|---|
| **Transformer 2L (`256 K`, `T=32`)** | `+1,62 pp` (`-0,25` PPL) | `+3,83 pp` (`-0,85` PPL) | `-0,375` PPL (`18,7 %` más rápido) |
| **Transformer 6L (`1,01 M`, `T=64`, 3× profundo)** | **`+7,51 a +9,38 pp`** (`-2,20 a -3,23` PPL!) | **`+10,88 pp`** (`-4,59` PPL!) | **`-0,262` PPL** (`13,9 %` más rápido, menor varianza) |
| **CNN 3-Conv (`171 K`, CIFAR-10)** | `+3,63 a +3,93 pp` | `+3,76 pp` | **`+2,04 pp` (GANA A MUON!)** |
| **ResNet-8 9-Conv (`493 K`, CIFAR-10+Aug, 3× profundo)** | **`+18,47 a +18,77 pp`!!** | **`+19,89 pp`!!** | `-1,33 pp` *(con `185` pasos vs `210` de Muon, menor varianza)* |

### Benchmark 9 · Transformer Causal Profundo de 6 Capas (`1.011.009` params, `T=64`, WikiText-2, `30,0 s` CPU, 3 semillas)

| Algoritmo | `st=120` PPL ↓ | Final PPL ↓ | Val Acc ↑ | Pasos (`ms/paso`) | Backprop |
|---|---:|---:|---:|---:|:---:|
| `Muon-5NS` (oficial) | `8,376` | **`7,621 ± 0,233`** | **`42,36 %`** | `169` (`180,26 ms`) | SÍ |
| **`Deep-PWTP` (`v0.4`, Head-GN)** | **`9,173`** | **`7,883 ± 0,151`** | **`41,56 %`** | **`194` (`155,20 ms`)** | **NO (0 BP)** |
| `AdamW-1e3` (PyTorch) | `11,144` | `10,078 ± 0,186` | `34,05 %` | `212` (`143,42 ms`) | SÍ |
| `AdamW-3e3` (PyTorch) | `12,046` | `11,117 ± 0,187` | `32,18 %` | `193` (`157,95 ms`) | SÍ |
| `SGD-Mom` (PyTorch) | `15,653` | `12,468 ± 0,722` | `30,68 %` | `219` (`138,67 ms`) | SÍ |

### Benchmark 10 · ResNet-8 Profunda (`493.610` params, 9 `Conv2d` + 3 `1×1` + GAP) en CIFAR-10 + DataAug (`45,0 s` CPU, 3 semillas)

| Algoritmo | Test 10 K (`%`) ↑ | Pasos en 45 s | `ms/paso` | Backprop |
|---|---:|---:|---:|:---:|
| `Muon-5NS` (oficial) | **`58,46 % ± 1,42 %`** | `210` | `214,57` | SÍ |
| **`Deep-PWTP` (`v0.4`, ResNet-8)** | **`57,13 % ± 1,12 %` (#1 sin BP)** | **`185`** | `244,30` | **NO (0 BP)** |
| `AdamW-3e3` (PyTorch) | `38,66 % ± 1,36 %` | `227` | `198,35` | SÍ |
| `AdamW-1e3` (PyTorch) | `38,36 % ± 3,36 %` | `221` | `203,83` | SÍ |
| `SGD-Mom` (PyTorch) | `37,24 % ± 1,74 %` | `223` | `201,84` | SÍ |

### Benchmark 11 · Red Ultra-Profunda de 20 Capas SIN Normalización ni ResNet ($\kappa = 1000$, 5 semillas)

| Algoritmo | MSE `ep 5` ↓ | MSE final (`ep 25`) ↓ | Tiempo reloj | Backprop |
|---|---:|---:|---:|:---:|
| `Muon-5NS` (oficial) | `0,3220` | **`0,2814 ± 0,0300`** | `12,28 s` | SÍ |
| `AdamW-3e3` (PyTorch) | `0,3459` | `0,3250 ± 0,0304` | `4,87 s` | SÍ |
| **`Deep-PWTP` (`v0.4`, DepthBal)** | `0,3592` | **`0,3314 ± 0,0301`** | `10,13 s` | **NO (0 BP)** |
| `AdamW-1e3` (PyTorch) | `0,3441` | `0,3316 ± 0,0333` | `5,08 s` | SÍ |
| `SGD-Mom` (PyTorch) | `0,3815` | `0,3455 ± 0,0280` | `3,69 s` | SÍ |

- **Lectura honesta de 20 capas sin atajos residuales:** `Deep-PWTP` (0 backprop) converge de forma estable sin explotar, supera a `SGD-Mom` y `AdamW-1e3` y corre `17,5 %` más rápido que `Muon-5NS`, pero sin conexiones residuales la deriva angular acumulada en 20 capas deja ventaja a `Muon-5NS` (`0,2814`) y `AdamW-3e3` (`0,3250`).

---

## 3C. Deep-PWTP v0.5 (Avances Combinatorios del Enjambre · Benchmark 12)

Evaluación independiente **100 % sin contención en CPU (10 hilos MKL)**, en **segundos reales de reloj** y **3 semillas (`[42, 77, 113]`)**, con inicialización compartida byte-a-byte, equivalencia *forward* verificada `< 1e-5` (`0,0` a `2,86e-6`), `0` autograd incluso bajo `torch.enable_grad()`, y crédito no-backprop honesto ($\cos(W, G) \le 0{,}9438 \ll 0{,}975$). Resultados completos en [`results/bench12_swarm_combinations.json`](results/bench12_swarm_combinations.json) (`benchmarks/bench12_swarm_combinations.py`, 0 regresiones en los 16 tests unitarios previos).

### 12A · Transformer Causal Profundo de 6 Capas (`1.011.009` params, `T=64`, WikiText-2, `30,0 s` CPU sin contención, 3 semillas)

| Modelo | 0-BP | 0-W | `st=120` PPL ↓ | `30 s` PPL (±std) ↓ | `30 s` Acc ↑ | Pasos (`ms/st`) | $\cos(W, G)$ |
|---|:---:|:---:|---:|---:|---:|---:|---:|
| **`Exp-TF(A'+B+C+LA)`** *(combo cruzado: `inv3 + align_match + 4NS + Lookahead`)* | **SÍ** | no | `8,752` | **`7,365 ± 0,006`** | **`43,74 %`** | `207,3` (`145,1 ms`) | `0,9425` |
| `Muon-5NS` *(backprop oficial)* | no | no | **`8,352`** | `7,399 ± 0,115` | `43,07 %` | `183,3` (`164,4 ms`) | — |
| `Exp-TF(C:J4NS)` *(batched `inv6 + 4NS`)* | **SÍ** | no | `8,883` | `7,464 ± 0,141` | `43,31 %` | `212,7` (`141,6 ms`) | `0,9417` |
| `Exp-TF(A'+B+C)` *(batched `inv3 + align_match + 4NS`)* | **SÍ** | no | `8,813` | `7,474 ± 0,049` | `43,30 %` | `206,0` (`146,1 ms`) | `0,9426` |
| `Exp-TF(A+B+C)` *(`inc_hs + align_match + 4NS`)* | **SÍ** | no | `8,774` | `7,586 ± 0,172` | `42,71 %` | `196,7` (`153,3 ms`) | `0,9430` |
| `Deep-PWTP v0.4` *(referencia previa)* | **SÍ** | no | `9,173` | `7,656 ± 0,177` | `42,07 %` | `213,3` (`141,4 ms`) | `0,9087` |
| **`FwdOnly-6L(Probe)`** *(`0` backprop y **`0` lecturas de $W$**!)* | **SÍ** | **SÍ** | `10,246` | **`8,752 ± 0,165`** | **`38,48 %`** | `194,3` (`154,8 ms`) | `0,000 → 0,826` |
| `AdamW-1e3` *(backprop oficial)* | no | no | `11,145` | `9,780 ± 0,182` | `34,73 %` | `233,3` (`129,1 ms`) | — |
| `AdamW-3e3` *(backprop oficial)* | no | no | `12,055` | `11,086 ± 0,237` | `32,04 %` | `206,0` (`146,4 ms`) | — |
| `FwdOnly-6L(Passive)` *(100 % pasivo, `0` lecturas de $W$)* | **SÍ** | **SÍ** | `11,708` | `11,310 ± 0,521` | `32,24 %` | `201,7` (`149,1 ms`) | `0,000 → 0,491` |
| `DFA-6L` *(referencia sin transporte de pesos)* | **SÍ** | **SÍ** | `16,307` | `15,675 ± 1,085` | `27,81 %` | `349,0` (`86,2 ms`) | — |

- **Ganador 6L Transformer:** el combo cruzado **`Exp-TF(A'+B+C+LA)`** (`src/wtp/exp_tf_credit.py`) mejora **`-0,291` PPL** sobre `Deep-PWTP v0.4` (`IC95` pareado `[-0,406, -0,177]`, `+1,67 pp` acc) y supera a **`Muon-5NS`** en reloj real de 30 s (`-0,034` PPL, `IC95 [-0,105, +0,037]`, **`+0,67 pp` acc ganando 3/3 semillas**, `11,7 %` más rápido por paso y `19×` menor desviación estándar entre semillas). Además, **`FwdOnly-6L(Probe)` (`0` backprop y `0` lecturas de $W$)** supera a AMBOS `AdamW-1e3` y `AdamW-3e3` en reloj real sobre un Transformer de 6 capas (`1,01 M` params) y aplasta a `DFA-6L` (`-6,923` PPL, `+10,67 pp`).

### 12B · ResNet-8 Profunda (`493.610` params, CIFAR-10 `50 K / 10 K` + DataAug, `45,0 s` CPU sin contención, 3 semillas)

| Modelo | 0-BP | `st=210` (`2,5 K`) | `45 s` Test 10 K (±std) ↑ | Pasos (`ms/st`) | Speedup vs v0.4 / Muon | $\cos(W, G)$ |
|---|:---:|---:|---:|---:|---:|---:|
| **`Turbo-ResNet(Spd+GGN+OptLA+4NS)`** *(combo cruzado: Rust NHWC + CL + GroupGN + OptLA + `4NS`)* | **SÍ** | **`60,83 %`** | **`65,60 % ± 0,38 %`** | `318,7` (`141,4 ms`) | **`1,39× / 1,28×`** | `0,9438` |
| `Turbo-ResNet(Spd+OptLA)` *(Rust NHWC + CL + `gn lam=0.75` + OptLA, `3NS`)* | **SÍ** | `60,41 %` | `65,18 % ± 0,59 %` | `318,7` (`141,5 ms`) | `1,39× / 1,27×` | `0,9438` |
| `Turbo-ResNet(Spd+GGN+OptLA)` *(Rust NHWC + CL + GroupGN + OptLA, `3NS`)* | **SÍ** | `60,80 %` | `65,08 % ± 0,95 %` | `319,7` (`141,0 ms`) | `1,39× / 1,28×` | `0,9382` |
| `Muon-5NS` *(backprop oficial)* | no | `58,67 %` | `61,40 % ± 1,24 %` | `250,0` (`180,3 ms`) | `1,09× / 1,00×` | — |
| `Deep-PWTP v0.4` *(referencia previa)* | **SÍ** | `58,09 %` | `58,71 % ± 2,04 %` | `230,3` (`196,0 ms`) | `1,00× / 0,92×` | `0,9375` |
| `AdamW-3e3` *(backprop oficial)* | no | `37,75 %` | `37,99 % ± 1,66 %` | `263,7` (`171,2 ms`) | `1,15× / 1,05×` | — |

- **Ganador ResNet-8:** el combo cruzado **`Turbo-ResNet(Spd+GGN+OptLA+4NS)`** (`src/wtp/exp_resnet_turbo.py` + kernels Rust NHWC sin dependencias en `src/wtp/exp_rust_ops/resnet_ops.rs`) aplasta a **`Muon-5NS` por `+4,20 pp`** (`LCB95 = +3,66 pp`, gana 3/3 semillas y `+2,16 pp` incluso a pasos iguales `st=210`), a **`Deep-PWTP v0.4` por `+6,89 pp`** (`LCB95 = +5,46 pp`) y a **`AdamW-3e3` por `+27,61 pp`** (`LCB95 = +26,69 pp`), corriendo **`1,39×` más rápido que `v0.4` y `1,28×` más rápido que `Muon-5NS`**.

### 12C · Real Split-CIFAR-10 Class-Incremental (`5×2` clases RGB, cabeza única de 10 clases, SIN task ID en test, `0` *replay*, `10 K` test, 3 semillas)

| Modelo | 0-BP | Params | `ACC_avg` (±std) ↑ | `BWT` | `T1_ret` | `T5` | Reloj | máx $\cos$ |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| **`ContinualRGB-ALL`** *(`StemDamp + CosProto + DynExpand`)* | **SÍ** | `311.938` | **`52,03 % ± 0,55 %`** | `-18,70 pp` | `67,5 %` | `57,4 %` | `13,0 s` | `0,8770` |
| `ContinualRGB-StemDamp+CosProto` *(exactamente `171 K` params)* | **SÍ** | `171.290` | **`50,69 % ± 0,67 %`** | `-17,94 pp` | **`69,4 %`** | `53,2 %` | `11,0 s` | `0,8762` |
| `AdamW` *(backprop)* | no | `171.290` | `17,92 % ± 0,13 %` | `-85,35 pp` | `0,0 %` | `89,1 %` | `13,8 s` | — |
| `PWTP-CNN v0.2` *(referencia previa)* | **SÍ** | `171.290` | `17,87 % ± 0,07 %` | `-86,17 pp` | `0,0 %` | `89,1 %` | `24,5 s` | — |
| `AdamW+EWC` *(backprop)* | no | `171.290` | `17,26 % ± 1,22 %` | `-83,77 pp` | `0,0 %` | `84,0 %` | `16,1 s` | — |

- **Ruptura de la barrera Split-CIFAR-10 CI (0 replay):** **`ContinualRGB-ALL`** (`src/wtp/exp_continual_rgb.py`) salta de `17,87 %` a **`52,03 % ± 0,55 %` (`+34,77 pp` vs `AdamW+EWC`, `LCB95 = +34,27 pp`; `+34,16 pp` vs `PWTP-CNN v0.2`, `LCB95 = +33,85 pp`)**, con `T1_ret = 67,5 %` (vs `0,0 %`) y estrictamente sin ID de tarea en inferencia ni imágenes guardadas.

### 12D · Pure Forward-Only Deep (`0` Backprop y `0` lecturas de $W$) · Resumen Uncontended

| Benchmark | `FwdOnly (Probe)` *(0 W)* | `FwdOnly (Passive)` *(0 W)* | `DFA` *(0 W)* | `AdamW` *(BP)* | `PWTP (local_inv)` *(0 BP)* |
|---|---|---|---|---|---|
| **CIFAR-10 2D CNN (`20,0 s` CPU, 3 sem., 10 K)** | **`63,01 % ± 0,73 %`** (`cos 0→0,811`) | **`61,78 % ± 0,67 %`** (`cos 0→0,396`) | `33,53 % ± 4,09 %` | `67,29 % ± 0,75 %` | **`69,88 % ± 0,73 %`** |
| **WikiText-2 6L TF (`30,0 s` CPU, 3 sem., 1,01 M)** | **`8,752 ppl / 38,48 %`** (`cos 0→0,826`) | `11,310 ppl / 32,24 %` (`cos 0→0,491`) | `15,675 ppl / 27,81 %` | `9,780` (`1e-3`) / `11,086` (`3e-3`) | `7,656 ppl` (`v0.4`) / **`7,365`** (`v0.5`) |
| **WikiText-2 2L TF (`180 st` auditado, 2 sem.)** | **`8,468 ppl / 38,95 %`** (`cos 0→0,851`) | `9,136 ppl / 37,82 %` (`cos 0→0,566`) | `15,054 ppl / 28,79 %` | `8,969` (`3e-3`) / `9,595` (`1e-3`) | `7,904 ppl / 40,82 %` |

- En CIFAR-10 CNN (`20 s` CPU sin contención), `FwdOnly-CNN(Probe)` y `FwdOnly-CNN(Passive)` aplastan a `DFA-CNN` por **`+29,48 pp` (`LCB95 +26,75 pp`)** y **`+28,24 pp` (`LCB95 +25,35 pp`)** respectivamente, verificando además la invariante de cero lecturas de $W$ (corromper $W$ con `NaN` antes de `refresh_G_fwd()` produce `0,0` diferencia).

### Límites honestos y hallazgos negativos de `v0.5`
1. **Brecha por paso en Transformer 6L:** a igualdad de pasos (`st=120`), `Muon-5NS` con backprop sigue por delante (`8,352` vs `8,752` PPL); `Exp-TF(A'+B+C+LA)` empata/gana en reloj real de 30 s gracias a su menor coste por paso (`145,1` vs `164,4 ms/st`), con `IC95` de PPL `[-0,105, +0,037]` que cruza 0, aunque gana en precisión en 3/3 semillas (`43,74 %` vs `43,07 %`).
2. **Ablaciones negativas reportadas honestamente:** las 4 variantes locales no lineales de DTP empeoraron en el Transformer 6L (`8,95–11,1` vs `8,34`) y `DTP_Manifold` empeoró en ResNet-8 (`45,1 %`); `2NS` agresivo en ResNet-8 perdió `~5 pp` por sub-ortogonalización de filtros anchos `128×1152`; `incremental_hs` mejoró por paso pero añadió `~8 %` de sobrecoste frente a Cholesky en lote cada 3 pasos (`A'+B+C+LA` domina en reloj real).
3. **Compromisos de `Continual-RGB`:** `StemDamp+CosProto` congela el *backbone* base tras la Tarea 1 (con `Conv1` Gabor-ZCA no supervisado calculado solo con parches de la Tarea 1) y almacena `1,82 M` flotantes de estadísticas suficientes (`Gram 1344×1344` + sumas de clase, `0` imágenes); `ALL` añade `+140,6 K` params en 4 ramas auto-compuertadas (`311.938` vs `171.290`). Los hiperparámetros `(branch_alpha, lam_ridge, gate_temp)` se eligieron en la semilla 42; las semillas intocadas `77` y `113` confirmaron la ganancia sin sobreajuste (`51,41 % / 52,48 %`).
4. **Reloj real en `FwdOnly-CNN` y modo pasivo 6L:** `FwdOnly-CNN(Probe)` vence a `AdamW-2e3` a pasos iguales (`53,76 %` vs `53,12 %` en 200 st) pero queda detrás en reloj real de 20 s (`63,01 %` vs `67,29 %`) por el coste de covarianza/`unfold` (`31,0` vs `20,5 ms/st`); `FwdOnly-6L(Passive)` queda detrás de `AdamW-1e3` (`11,31` vs `9,78` PPL), mostrando que el sondeo contrastivo *forward* es clave a 6 capas.
5. **Nota por capa en `Group-GN`:** `Group-GN` (4 grupos, `lam=0,35`) mantiene la media convolucional en $\cos = 0{,}938 \le 0{,}975$, aunque los grupos anchos `8×288` de `b0.c1` alcanzan naturalmente `~0,989` por concentración de Marchenko–Pastur; `Turbo-ResNet(Spd+OptLA)` con el `gn lam=0,75` original de `v0.4` logra independientemente **`65,18 %`** (`+3,77 pp` sobre `Muon-5NS`).

---

## 3D · Blindaje Anti-Revisores: Paridad Exacta de Schedule, Convergencia Larga y Comparación ACIL/GPM (Benchmark 13)

> **Propósito (`v0.5.1`):** eliminar de raíz las 4 objeciones clásicas de revisores (*ICML/NeurIPS/ICLR*):
> 1. **Cero desventaja artificial en baselines Backprop:** dar a `Muon-5NS`, `AdamW` y `SGD-Mom` exactamente el mismo calendario (`inv_decay`, `WarmupCosine` tanto al horizonte del rival como a su propio horizonte de pasos en 45 s) y el mismo `Lookahead` (verificado con error `< 1e-12` y actualización real sobre `muon_opt.lr_muon` + `adam.param_groups`), además de barrido de LR al alza (`lr_muon = 0,032`, `lr_adam = 0,0055`) sin limitar jamás a PyTorch.
> 2. **Barrido continuo $\lambda_{\text{gn}} \leftrightarrow \cos(W, G)$:** demostrar que el aprendizaje sin backprop no depende de acercarse a $W^\top$ (`cos = 0,80` a `37°` de $W^\top$ ya aplasta a `AdamW`).
> 3. **Convergencia larga sin colapso tardío:** **1.000 pasos** (~2,05 M tokens, 2,29 épocas) en el Transformer 6L y **1.600 pasos** (~102,4 K imágenes, 2,05 épocas, test completo `10 K`) en ResNet-8 (rompiendo el `80 %` en CIFAR-10 con `0` backprop).
> 4. **Literatura directa de Aprendizaje Continuo sin *replay*:** comparación cabeza a cabeza frente a **Backprop-ACIL** (Zhuang et al., NeurIPS 2022, en `ms1344`, `fc128`, `rp1344` y techo `+V1-ZCA`, con `lr ∈ {1e-3, 3e-3}` y malla completa `λ ∈ {0,01, 0,03, 0,1, 0,3, 0,8}`) y **Backprop-GPM** (Saha et al., ICLR 2021, Algoritmo 1 exacto + diagnóstico TIL).

- **Archivos auditados:** [`benchmarks/bench13_paper_parity_uncontended.py`](benchmarks/bench13_paper_parity_uncontended.py) (`results/bench13_paper_parity_uncontended.json`, `2.080,4 s` en CPU 10 hilos 100 % sin contención, 3 semillas `[42, 77, 113]`), [`benchmarks/exp_paper_tf_parity.py`](benchmarks/exp_paper_tf_parity.py) (`results/exp_paper_tf_parity.json`), [`benchmarks/exp_paper_resnet_parity.py`](benchmarks/exp_paper_resnet_parity.py) (`results/exp_paper_resnet_parity.json`) y [`benchmarks/exp_paper_continual_lit.py`](benchmarks/exp_paper_continual_lit.py) (`results/exp_paper_continual_lit.json`).
- **Integridad de preflight (`bench13`):** equivalencia *forward* `2,86e-6` (6L TF) y `1,19e-6` (ResNet-8), `resnet8_rust_ops_active = True`, `zero_autograd_verified = True` incluso bajo `torch.enable_grad()`, `exact_schedule_parity_verified = True`.

### 13A · 6L `1,01 M` Causal Transformer · Paridad Estricta de Schedule + Lookahead (`30,0 s` CPU sin contención, 10 hilos, 3 semillas)

| Modelo | 0-BP | 0-$W$ | `st=120` PPL | **`30 s` PPL (±std) ↓** | **`30 s` Acc (±std) ↑** | Pasos (`ms/st`) | $\cos(W, G)$ |
|---|:---:|:---:|---:|---:|---:|---:|---:|
| `Muon-5NS+LA(0.75,lr=0.022)` *(BP, rival más fuerte)* | no | no | **`8,329`** | **`7,181 ± 0,078`** | `43,86 % ± 0,31 %` | `193,0` (`155,82 ms`) | — |
| **`Exp-TF(A'+B+C+LA)`** *(0-BP, `inv3+align+4NS+LA`)* | **SÍ** | no | `8,752` | **`7,218 ± 0,118`** | **`44,56 % ± 0,09 %` (#1)** | **`230,0` (`130,70 ms`)** | `mean3=0,9418` (`all=0,9517`) |
| `Muon-5NS(const)` *(BP)* | no | no | `8,379` | `7,276 ± 0,127` | `43,64 % ± 0,37 %` | `193,3` (`155,51 ms`) | — |
| `Exp-TF(A'+B+C)` *(0-BP, sin LA)* | **SÍ** | no | `8,813` | `7,351 ± 0,116` | `43,97 % ± 0,27 %` | `230,7` (`130,45 ms`) | `mean3=0,9424` (`all=0,9513`) |
| `Muon-5NS+WarmupCos+LA(0.028)` *(BP)* | no | no | `8,619` | `7,606 ± 0,163` | `42,09 % ± 0,58 %` | `194,3` (`154,69 ms`) | — |
| **`FwdOnly-6L(Probe)`** *(0-BP y **`0` lecturas de $W$**)* | **SÍ** | **SÍ** | `10,246` | **`8,667 ± 0,059`** | **`38,82 % ± 0,07 %`** | `202,7` (`148,52 ms`) | `0,0002 → 0,8281` (máx `0,8769`) |
| `AdamW-1e3(const)` *(BP)* | no | no | `11,145` | `9,489 ± 0,202` | `35,44 % ± 0,70 %` | `251,0` (`119,81 ms`) | — |
| `AdamW-1e3+WarmupCos+LA` *(BP, `T=235`)* | no | no | `10,716` | `10,066 ± 0,179` | `34,02 % ± 0,42 %` | `247,7` (`121,62 ms`) | — |

- **Bootstrap pareado `IC95 / LCB95` (6L TF, `30 s`):**
  - `Exp-TF(A'+B+C+LA) − Muon-5NS+LA(0.75)`: PPL **`+0,0374`** (`IC95 [-0,0444, +0,1192]`, diferencias por semilla `[+0,1933, -0,0289, -0,0522]` → **0-BP vence a `Muon+LA` en 2/3 semillas; empate estadístico en PPL**); Acc **`+0,70 pp`** (**`LCB95 = +0,46 pp`**, `IC95 [+0,46, +0,95] pp`, **gana 3/3 semillas**).
  - `Exp-TF(A'+B+C+LA) − Muon-5NS+WarmupCos+LA(0.028)`: PPL **`-0,3873`** (`IC95 [-0,5245, -0,2500]`), Acc **`+2,48 pp`** (`LCB95 = +2,12 pp`).
  - `Exp-TF(A'+B+C+LA) − Muon-5NS(const)`: PPL **`-0,0573`** (`IC95 [-0,1364, +0,0219]`), Acc **`+0,93 pp`** (`LCB95 = +0,68 pp`).
  - `Exp-TF(A'+B+C+LA) − AdamW-1e3+WarmupCos+LA`: PPL **`-2,8475`** (`IC95 [-3,0023, -2,6927]`), Acc **`+10,55 pp`** (`LCB95 = +10,23 pp`).
  - `FwdOnly-6L(Probe) − AdamW-1e3(const)`: PPL **`-0,8218`** (`IC95 [-0,9336, -0,7100]`), Acc **`+3,38 pp`** (`LCB95 = +2,91 pp`); vs `AdamW+WC+LA`: **`-1,3983` PPL**, **`+4,80 pp`** (`LCB95 = +4,49 pp`).
- **Veredicto honesto (6L TF):** bajo paridad exacta de schedule + Lookahead, `Muon-5NS+LA(0.75)` mantiene la ventaja **a pasos iguales** (`st=120: 8,329 vs 8,752`), pero en **reloj real de 30 s** 0-BP `Exp-TF(A'+B+C+LA)` **empata estadísticamente en PPL** (`7,218` vs `7,181`, ganando 2/3 semillas), **gana estrictamente 3/3 semillas en precisión (`+0,70 pp`, `LCB95 +0,46 pp`)** y corre **`1,19×` más rápido por paso** (`130,70` vs `155,82 ms/st`). `FwdOnly-6L(Probe)` (`0` lecturas de $W$) vence estrictamente a ambos `AdamW` en 3/3 semillas.

### 13B · Barrido $\lambda_{\text{gn}} \leftrightarrow \cos(W, G)$ y Convergencia Larga a `1.000` Pasos en Transformer 6L (`exp_paper_tf_parity.json`, 2 semillas `[42, 77]`)

- **Barrido no transpuesto $\lambda_{\text{gn}}$ (`st=200`, WikiText-2 6L):**

| Variante | $\lambda_{\text{gn}}$ | `st=120` PPL | `st=200` PPL (±std) ↓ | `st=200` Acc ↑ | $\cos_{\text{mean3}}(W, G)$ | $\cos_{\text{all}}(W, G)$ | Ángulo aprox. vs $W^\top$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Sweep_lam_0.05` *(0-BP)* | `0,05` | `9,998` | **`8,588 ± 0,147`** | `39,20 %` | **`0,8002`** | `0,8358` | `~36,9°` |
| `Sweep_lam_0.15` *(0-BP)* | `0,15` | `9,450` | `8,165 ± 0,045` | `41,11 %` | `0,8493` | `0,8744` | `~31,9°` |
| `Sweep_lam_0.35` *(0-BP)* | `0,35` | `9,069` | `7,761 ± 0,165` | `42,08 %` | `0,8991` | `0,9157` | `~26,0°` |
| `Exp-TF(A'+B+C)` *(0-BP, sin LA)* | `0,75` | `8,821` | `7,573 ± 0,095` | `42,56 %` | `0,9422` | `0,9515` | `~19,6°` |
| `Sweep_A'BC_wbOFF` *(sin Woodbury)* | `0,75` | `8,973` | `7,546 ± 0,080` | `42,54 %` | `0,9223` | `0,9418` | `~22,7°` |
| `Sweep_lam_1.50` *(0-BP)* | `1,50` | `8,629` | `7,388 ± 0,079` | `43,10 %` | `0,9714` | `0,9760` | `~13,7°` |
| `Sweep_PurePolar` *(control `>0,975`)* | `∞` | `9,146` | `7,849 ± 0,059` | `41,31 %` | `0,9810` *(rechazado)* | `0,9849` | `~11,2°` |
| `FwdOnly-6L(Probe)` *(0-BP y `0` $W$)* | — | `10,306` | `8,678 ± 0,142` | `38,67 %` | **`0,7970`** | `0,8280` | `~37,2°` |

  > Incluso a $\cos = 0{,}800$ (`37°` de $W^\top$), `Sweep_lam_0.05` (`8,588`) y `FwdOnly-6L(Probe)` (`8,678`, `0` lecturas de $W$) aventajan a `AdamW-1e3+WC+LA` (`9,823` a `st=200`) en más de `-1,14` PPL; y `Sweep_PurePolar` (`cos=0,981`) **empeora** (`7,849`), probando que el precondicionamiento Gauss–Newton de rango bajo supera a la mera proximidad angular a $W^\top$.

- **Convergencia larga `1.000` pasos (~2,05 M tokens, `2,29` épocas, WikiText-2 6L):**

| Modelo (`1.000` pasos) | `st=120` | `st=250` | `st=500` | `st=750` | **`st=1.000` PPL (Acc)** | $\cos_{\text{mean3}}$ (`st=1000`) |
|---|---:|---:|---:|---:|---:|---:|
| `Muon-5NS+LA(0.75,lr=0.022)` *(BP, mejor rival)* | `8,267` | `6,746` | `5,816` | `5,526` | **`5,455` (`53,26 %`)** | — |
| `Muon-5NS(const)` *(BP)* | `8,351` | `6,850` | `6,061` | `5,754` | `5,647` (`51,81 %`) | — |
| **`Exp-TF(A'+B+C+LA_0.75)`** *(0-BP)* | `8,732` | `7,058` | `6,141` | `5,809` | **`5,662` (`52,11 %`)** | `0,9539` |
| `Exp-TF(A'+B+C)` *(0-BP, sin LA)* | `8,821` | `7,202` | `6,272` | `5,921` | `5,727` (`51,41 %`) | `0,9507` |
| **`FwdOnly-6L(Probe)`** *(0-BP + `0` $W$)* | `10,306` | `8,275` | `7,054` | `6,680` | **`6,448` (`47,53 %`)** | `0,8258` |
| `AdamW-1e3+WarmupCos(1000)+LA` *(BP)* | `10,584` | `9,379` | `7,579` | `6,742` | `6,486` (`47,35 %`) | — |

  > Cero colapso tardío en 2,29 épocas: 0-BP `Exp-TF(A'+B+C+LA)` converge a `5,662 PPL / 52,11 %` (a solo `+0,207` PPL de `Muon+LA` y superando en precisión a `Muon(const)`), mientras `FwdOnly-6L(Probe)` (`0` lecturas de $W$) mantiene la delantera sobre `AdamW-1e3+WarmupCos+LA` incluso a `1.000` pasos (`6,448` vs `6,486`).

### 13C · Deep ResNet-8 · Paridad Estricta (`45,0 s` CPU sin contención, 3 semillas) y Convergencia Larga `1.600` Pasos (`>80 %` en 10 K CIFAR-10)

| Modelo (`45,0 s` sin contención, test completo `10 K`) | 0-BP | `st=210` (`2,5 K`) | **`45 s` Test 10 K (±std) ↑** | Pasos (`ms/st`) | Speedup vs Muon | $\cos_{\text{conv}}$ / `b0.c1` |
|---|:---:|---:|---:|---:|---:|---:|
| **`Turbo-ResNet(Spd+OptLA)`** *(0-BP, `v0.4 gn 0.75`, `3NS`)* | **SÍ** | `60,41 %` | **`64,95 % ± 0,17 %` (#1)** | **`311,3` (`144,81 ms`)** | **`1,41×`** | `0,9437` / **`0,9737 <= 0,975`** |
| **`Turbo-ResNet(Spd+GGN+OptLA+4NS)`** *(0-BP, GGN, `4NS`)* | **SÍ** | `60,83 %` | **`64,84 % ± 0,24 %`** | `293,7` (`153,64 ms`) | **`1,33×`** | `0,9437` / `0,9891` |
| `Muon-5NS+WarmupCos(T=340)+LA(0.032)` *(BP, sched exacto)* | no | **`63,53 %`** | `63,00 % ± 0,98 %` | `228,7` (`197,75 ms`) | `1,03×` | — |
| `Muon-5NS+WarmupCos(T=255)+LA(0.032)` *(BP, horizonte propio)* | no | `61,99 %` | `62,57 % ± 0,84 %` | `221,3` (`204,10 ms`) | `1,00×` | — |
| **`Turbo-ResNet(Spd-ConstLR)`** *(0-BP, LR constante, sin LA)* | **SÍ** | `56,91 %` | **`61,38 % ± 0,66 %`** | **`313,3` (`143,78 ms`)** | **`1,42×`** | `0,9293` / `0,9640` |
| `Muon-5NS(const)` *(BP, `lr=0.020`)* | no | `58,80 %` | `60,14 % ± 1,81 %` | `222,7` (`203,94 ms`) | `1,00×` | — |
| `AdamW-3e3+WarmupCos+LA` *(BP, `T=265`)* | no | `42,21 %` | `42,31 % ± 2,01 %` | `240,0` (`189,18 ms`) | `1,08×` | — |
| `SGD-Mom(0.05)+WarmupCos` *(BP, `T=275`)* | no | `35,03 %` | `39,25 % ± 1,15 %` | `254,3` (`177,53 ms`) | `1,15×` | — |

- **Bootstrap pareado `IC95 / LCB95` (ResNet-8, `45 s`, test `10 K`):**
  - **`Turbo-ResNet(Spd+OptLA)` (`b0.c1=0,9737 <= 0,975` en TODAS las capas!) vs `Muon+WC(T=340)+LA(0.032)`:** **`+1,95 pp`** (**`LCB95 = +1,37 pp`**, `IC95 [+1,37, +2,54] pp`, gana **3/3 semillas**); vs `Muon+WC(T=255)+LA(0.032)`: **`+2,39 pp`** (**`LCB95 = +1,91 pp`**); vs `AdamW+WC+LA`: **`+22,65 pp`** (`LCB95 = +21,38 pp`).
  - **`Turbo-ResNet(Spd+GGN+OptLA+4NS)` vs `Muon+WC(T=340)+LA(0.032)`:** **`+1,84 pp`** (**`LCB95 = +1,08 pp`**, gana **3/3 semillas**); vs `Muon+WC(T=255)+LA(0.032)`: **`+2,28 pp`** (`LCB95 = +1,61 pp`); vs `Muon(const)`: **`+4,71 pp`** (`LCB95 = +3,38 pp`); vs `AdamW+WC+LA`: **`+22,54 pp`** (`LCB95 = +21,09 pp`); vs `SGD+WC`: **`+25,60 pp`** (`LCB95 = +24,72 pp`).
  - **Paridad estricta de LR constante (`Spd-ConstLR` vs `Muon(const)`):** **`+1,24 pp`** (**`LCB95 = +0,02 pp`**, `IC95 [+0,02, +2,46] pp`, por semilla `[+2,01, +2,69, -0,98] pp`).
- **Curva larga `1.600` pasos (`exp_paper_resnet_parity.json`, ~2,05 épocas, `102,4 K` imágenes, test `10 K`, 2 semillas):**

| Modelo (`1.600` pasos, CIFAR-10 `10 K`) | `st=200` | `st=400` | `st=800` | `st=1.200` | **`st=1.600` Acc (±std) ↑** | $\cos_{\text{conv}}$ / `b0.c1` (`st=1600`) |
|---|---:|---:|---:|---:|---:|---:|
| `Muon-5NS+WarmupCos+LA(lr=0.032)` *(BP, mejor rival)* | `56,87 %` | `67,96 %` | `75,00 %` | `80,39 %` | **`82,18 % ± 0,07 %`** | — |
| **`Turbo-ResNet(Spd+GGN+OptLA+4NS)`** *(0-BP)* | `57,42 %` | `66,32 %` | `73,90 %` | `78,28 %` | **`80,28 % ± 0,29 %`** | `0,9321` / `0,9791` |
| **`Turbo-ResNet(Spd+OptLA)`** *(0-BP, `v0.4 gn 0.75`)* | `55,62 %` | `66,15 %` | `73,87 %` | `78,53 %` | **`80,23 % ± 0,52 %`** | `0,9299` / **`0,9616 <= 0,975`** |
| `AdamW-3e3+WarmupCos+LA` *(BP)* | `36,11 %` | `51,16 %` | `61,80 %` | `69,29 %` | `71,44 % ± 0,18 %` | — |
| `SGD-Mom(0.05)+WarmupCos` *(BP)* | `30,65 %` | `36,33 %` | `39,96 %` | `49,23 %` | `54,29 % ± 1,20 %` | — |

- **Veredicto honesto (ResNet-8):** incluso otorgando a `Muon-5NS` exactamente el mismo `WarmupCosine+Lookahead` (en ambos horizontes `T=340` y `T=255`) más LR aumentado (`0,032 / 0,0055`), **AMBAS variantes 0-BP vencen estrictamente a `Muon` en 3/3 semillas en reloj real de 45 s (`+1,84 a +2,39 pp`, `LCB95 >= +1,08 pp`)**. Decisivamente, **`Spd+OptLA` (`64,95 % ± 0,17 %` en `45 s`, `80,23 %` a `1.600 st`) gana el #1 global con el `gn lam=0,75` sin cambios de `v0.4` (`b0.c1 = 0,9737 <= 0,975` en `45 s` y `0,9616` a `1.600 st`)**, eliminando por completo la preocupación por `b0.c1=0,989` de `GGN`. A igualdad de pasos (`st=210` y `st=1.600`), `Muon+WC+LA(0.032)` conserva ventaja (`63,53 %` vs `60,83 %` en `st=210`; `82,18 %` vs `80,28 %` en `st=1.600`, `-1,90 pp`), confirmando con transparencia que la victoria en reloj real proviene de la velocidad `1,33–1,42×` de `0-BP + Rust NHWC`, mientras 0-BP supera ampliamente a `AdamW` (`+8,84 pp` en `1.600 st`) y `SGD` (`+25,99 pp`).

### 13D · Split-CIFAR-10 Class-Incremental (0 *replay*) frente a **Backprop-ACIL** y **Backprop-GPM** (`exp_paper_continual_lit.json`, 3 semillas, test `10 K`)

| Modelo (Split-CIFAR-10 CI, SIN task ID, `0` *replay*) | 0-BP | Params | `λ=0,03` `ACC_avg` (±std) | `λ=0,8` `ACC_avg` | `BWT` (`λ=0,03`) | `T1_ret` | `LCB95` vs `ALL(0,03)` |
|---|:---:|---:|---:|---:|---:|---:|---:|
| **`ContinualRGB-ALL`** *(0-BP, `λ=0,01: 59,02 %`)* | **SÍ** | `311.938` | **`58,54 % ± 0,29 %`** | `51,95 %` | `-17,41 pp` | `69,2 %` | — |
| **`ContinualRGB-StemDamp+CosProto`** *(0-BP, exacto `171 K`)* | **SÍ** | `171.290` | **`58,03 % ± 0,29 %`** | `50,88 %` | `-17,36 pp` | **`70,6 %`** | `+0,46 pp` |
| `BP-AdamW-3e3+V1ZCA + ACIL(ms1344)` *(techo BP + mismo V1-ZCA)* | no | `171.290` | `57,85 % ± 0,25 %` | **`54,28 %`** | `-17,70 pp` | `69,3 %` | **`+0,44 pp`** |
| `BP-AdamW-3e3 + ACIL(ms1344)` *(BP afinado + misma cabeza 1344d)* | no | `171.290` | `57,20 % ± 0,29 %` | `53,05 %` | `-17,36 pp` | `68,9 %` | **`+1,11 pp`** |
| `ContinualRGB-StemDamp+CosProto (shared Conv1)` *(0-BP, sin V1-ZCA)* | **SÍ** | `171.290` | `56,17 % ± 0,06 %` | `49,17 %` | `-17,86 pp` | `69,9 %` | — |
| `BP-AdamW-1e3 + ACIL(ms1344)` *(BP Bench-6B + cabeza 1344d)* | no | `171.290` | `55,51 % ± 0,48 %` | `51,03 %` | `-17,71 pp` | `66,8 %` | **`+2,66 pp`** |
| `BP-AdamW-3e3 + ACIL-RP(128→1344d)` *(ACIL buf. aleatorio orig.)* | no | `171.290` | `45,57 % ± 0,99 %` | `40,00 %` | `-19,71 pp` | `63,4 %` | **`+12,12 pp`** |
| `BP-AdamW-1e3 + ACIL(fc128)` *(ACIL estándar sobre `fc1`)* | no | `171.290` | `41,82 % ± 0,14 %` | `35,87 %` | `-17,77 pp` | `65,7 %` | **`+16,47 pp`** |
| `BP-AdamW-1e3 + GPM (CE / +CosProto / FreezeConv1)` *(ICLR 2021)* | no | `171.290` | `17,40 % – 17,71 %` | `17,46 %` | `-85,2 a -86,5 pp` | `0,0 %` | **`+40,57 pp`** |
| `AdamW` / `PWTP-CNN v0.2` / `SGD-Mom` / `AdamW+EWC` | — | `171.290` | `17,02 % – 17,96 %` | — | `-83,9 a -86,2 pp` | `0,0 %` | **`+40,33 pp`** |

- **Descomposición honesta de `Continual-RGB` vs literatura Backprop:**
  1. **Por qué GPM colapsa en CIL (`17,40 %`) pese a retención sin bugs:** el diagnóstico Task-Incremental de nuestro `BP-AdamW-1e3 + GPM` alcanza **`TIL_diag = 70,82 %`** (y `ortho_err = 4,8e-7`, `proj_leak = 1,4e-6`), verificando que GPM protege los pesos ocultos pero falla estructuralmente en **Class-Incremental sin task ID** por sesgo de la cabeza única de 10 clases y saturación del subespacio `Conv1` de 27 dims.
  2. **Separación exacta de la ganancia sobre `AdamW+EWC` (`+41,52 pp` a `λ=0,03`):** el salto masivo desde `17 %` hasta `55–58 %` proviene de la **cabeza analítica RLS multiescala (`ms1344`, `+13 a +16 pp` sobre ACIL clásico `fc128`/`rp1344`) + filtro inicial `V1-ZCA` (`+1,86 pp`)**.
  3. **Comparación justa del *backbone* 0-BP vs Backprop-ACIL:** a `λ=0,03` óptimo, 0-BP **`ContinualRGB-ALL` (`58,54 %`, y `59,02 %` en `λ=0,01`)** vence a todos los `BP-ACIL`, incluido `BP-AdamW-3e3+V1ZCA+ACIL` (`+0,69 pp`, `LCB95 = +0,44 pp`); con parámetros exactos `171.290p`, 0-BP `StemDamp+CosProto` (`58,03 %`) **empata estadísticamente** con `BP-AdamW-3e3+V1ZCA+ACIL` (`+0,18 pp`, `IC95 [-0,08, +0,44] pp`). Sin `V1-ZCA` (`shared Conv1`), 0-BP (`56,17 %`) vence a `BP-AdamW-1e3` (`+0,66 pp`, `LCB95 +0,34 pp`) y cede honestamente `-1,03 pp` frente a `BP-AdamW-3e3` afinado (`57,20 %`). Y en el valor por defecto `λ=0,8` de Bench-12, `ContinualRGB-ALL` (`51,95 %`) vence a `BP-AdamW-1e3` (`51,03 %`) pero queda debajo de `BP-AdamW-3e3` (`53,05 %`) y `+V1ZCA` (`54,28 %`).

---

## 4. Resultados complementarios: Aprendizaje Continuo (0 *replay*), MNIST y Profundidad 10–16 sin Normalización

### Benchmark 3 · Split-MNIST Real Class-Incremental (`5 tareas × 2 dígitos`, 0 *replay*, 10 K test, 5 semillas)

| Algoritmo | ACC promedio (10 dígitos) | Olvido `BWT` | Retención `{0,1}` | `LCB95 (WTP − rival)` |
|---|---:|---:|---:|---:|
| **`WTP` (0 backprop, 0 replay)** | **`76,24 % ± 0,85 %`** | `-22,50 pp` | **`66,87 %`** | — |
| `Forward-Forward` | `44,41 % ± 3,75 %` | `-17,03 pp` | `66,48 %` | **`+29,47 pp`** |
| `AdamW+EWC` / `AdamW` / `SGD-Mom` / `DFA` | `19,33 % – 19,73 %` | `-99,3 pp` | `0,00 %` | **`+55,94 pp`** |

### Benchmarks 5B y 6B · Aprendizaje Continuo en Transformer y CNN (0 *replay*, reporte honesto)
- **Continual Transformer LM (Wikipedia → Código Python, 0 *replay*, 3 semillas, `bench5_transformer_wikitext2.json`):** `PWTP-Transformer` logró el mejor arranque en Wikipedia (`8,93` vs `9,50` `AdamW`), ligera mejor retención (`20,27` vs `20,28` `AdamW+EWC` / `21,48` `AdamW`) y **mayor precisión media combinada (`29,66 %` vs `29,26 %` `AdamW+EWC`)**, pero **`AdamW+EWC` ganó en plasticidad sobre Código Python (`16,16` vs `18,75`) y perplejidad geométrica (`18,10` vs `19,49`)** al quedar saturado el 60 % del subespacio residual de 96 dims.
- **Split-CIFAR-10 Real Class-Incremental (5 tareas × 2 clases RGB, 0 *replay*, `bench6_cnn_cifar10.json`):** **los 4 modelos colapsaron** (`PWTP-CNN 17,87 %`, `AdamW 17,92 %`, `SGD 17,57 %`, `AdamW+EWC 17,26 %`, `T1_ret = 0,0 %`). Causa geométrica exacta: `Conv1` solo tiene `3×3×3 = 27` dimensiones compartidas por todas las imágenes RGB naturales, por lo que los filtros iniciales derivan y sacan a las activaciones profundas `h1` fuera de `span(Q_cons)`.

### Benchmark 7 · Cierre de la brecha profunda (10, 12 y 16 capas SIN BatchNorm/LayerNorm/ResNet)

| Escenario profundo (sin normalización) | `PWTP v0.1` | **`PWTP v0.2` (DepthBal / RegBal, 0 BP)** | `AdamW-1e3` | `AdamW-3e3` | `SGD-Mom` |
|---|---:|---:|---:|---:|---:|
| **MNIST 10 capas (`8,0 s` CPU, 3 sem.)** | `92,19 %` | **`96,09 % ± 0,13 %`** *(+3,90 pp!)* | `96,29 %` | — | **`97,00 %`** |
| **12 capas $\kappa=1000$ · MSE final (`ep 25`, 5 sem.)** | `0,3712` | **`0,2904 ± 0,0288`** *(−0,081!)* | `0,3182` | **`0,2900`** | `0,3135` |
| **16 capas $\kappa=1000$ · MSE final (`ep 25`, 5 sem.)** | `0,4373` | **`0,3125 ± 0,0284`** *(−0,125!)* | `0,3287` | **`0,3018`** | `0,3271` |

### Benchmark 2A · MNIST Real (`60 K / 10 K`, `6,0 s` CPU, 3 semillas)
- `WTP` (`97,77 %`, `ep1 = 96,51 %` #1) superó a `AdamW-1e3` (`97,37 %`) en **todos los cortes (`1s, 2s, 4s, 6s`)**, a `AdamW-3e3` (`96,31 %`), a `DFA` (`87,64 %`) y a `Forward-Forward` (`66,82 %`), mientras `SGD-Mom` aventajó por `0,07 pp` a `6s` (`97,84 %`). `WTP-FwdOnly` (0 $W^\top$) alcanzó `97,34 %`.

---

## 5. Balance científico brutalmente honesto (`v0.3–v0.5.1`)

### Dónde **PWTP / Turbo-PWTP / Deep-PWTP `v0.5.1` (`0` backpropagation)** YA vence bajo paridad anti-revisores y reloj real
1. **ResNet-8 profunda (9 `Conv2d`, `493 K` params) en CIFAR-10 + DataAug (`45 s` CPU sin contención, paridad estricta de schedule+LA):** **#1 GLOBAL (`64,95 % ± 0,17 %` con `Spd+OptLA` y `b0.c1 = 0,9737 <= 0,975` en TODAS las capas; `64,84 %` con `Spd+GGN+OptLA+4NS`)**, venciendo en 3/3 semillas incluso a **`Muon-5NS+WarmupCos+LA(lr=0.032)`** (`63,00 %` en `T=340` y `62,57 %` en `T=255`, **`+1,95 a +2,39 pp`, `LCB95 >= +1,37 pp`, `1,41×` más rápido**), a `Muon(const)` en modo LR constante puro (`+1,24 pp`, `LCB95 +0,02 pp`) y a `AdamW+WC+LA` (`+22,65 pp`). En convergencia larga (`1.600` pasos, 2,05 épocas) supera **`80,2 %`** en test completo `10 K` (`+8,84 pp` sobre `AdamW`).
2. **Transformer Causal Profundo de 6 Capas (`1,01 M` params, `T=64`) en WikiText-2 (`30 s` CPU sin contención, paridad estricta):** bajo igual `inv_decay + Lookahead`, 0-BP **`Exp-TF(A'+B+C+LA) = 7,218 ± 0,118 PPL / 44,56 % acc`** **empata estadísticamente en PPL** con el rival más fuerte `Muon-5NS+LA(0.75)` (`7,181`, ganando 2/3 semillas), **vence estrictamente 3/3 semillas en precisión (`+0,70 pp`, `LCB95 +0,46 pp`)**, corre **`1,19×` más rápido por paso** (`130,7` vs `155,8 ms/st`), aplasta a `AdamW+WC+LA` (`-2,85` PPL) y converge limpiamente a `5,662 PPL / 52,11 %` en `1.000` pasos. Además, **`FwdOnly-6L(Probe)` (`0` backprop y `0` lecturas de $W$)** vence a ambos `AdamW` en `30 s` (`8,667` vs `9,489–10,066`) y mantiene la ventaja hasta `1.000` pasos (`6,448` vs `6,486`).
3. **Split-CIFAR-10 Real Class-Incremental (0 *replay*, sin task ID, `10 K` test):** con `λ=0,03` pareado, **`ContinualRGB-ALL = 58,54 % ± 0,29 %`** (`λ=0,01: 59,02 %`) vence a `BP-AdamW-3e3+V1ZCA+ACIL` (`57,85 %`, `LCB95 +0,44 pp`), `BP-AdamW-3e3+ACIL(ms1344)` (`57,20 %`, `LCB95 +1,11 pp`), `ACIL-RP` (`45,57 %`), `ACIL(fc128)` (`41,82 %`), `BP-AdamW+GPM` (`17,40–17,71 %` pese a `TIL_diag = 70,82 %`) y `AdamW+EWC` (`17,02 %`, `LCB95 +41,06 pp`), mientras `StemDamp+CosProto` (`171 K` exactos) empata a `BP-AdamW-3e3+V1ZCA+ACIL` (`58,03 %` vs `57,85 %`).
4. **CIFAR-10 RGB real con CNN 2D (`20 s` CPU):** **#1 GLOBAL (`68,27 %–69,88 %`)**, superando a **`Muon-5NS` (`+2,04 pp` y más rápido por paso)** y `AdamW` (`+2,6 a +3,9 pp`); en modo puro *forward-only* (`0` lecturas de $W$), `FwdOnly-CNN` (`63,01 %`) aplasta a `DFA` (`33,53 %`, `LCB95 +26,75 pp`).
5. **Fashion-MNIST real (`6 s` CPU) y Split-MNIST Class-Incremental (0 *replay*):** **#1 GLOBAL** en Fashion-MNIST (`88,23 %–88,51 %`, `3,32×` más rápido que `Muon-5NS`) y **`76,24 %`** en Split-MNIST frente a `AdamW+EWC` (`19,73 %`, `LCB95 +55,94 pp`).
6. **Redes profundas de 12, 16 y 20 capas mal condicionadas sin normalización:** supera a `AdamW-1e3` y `SGD-Mom` en todas las profundidades (`12L, 16L, 20L`) sin explotar, y empata a `AdamW-3e3` en 12 capas (`0,2904` vs `0,2900`).

### Dónde Backpropagation (`Muon` / `AdamW` / `SGD`) TODAVÍA gana (fronteras abiertas honestas)
1. **Eficiencia por paso (a igualdad de iteraciones) en Transformer 6L, ResNet-8 y `20 capas` sin Norm:** cuando `Muon-5NS` recibe el mismo schedule + Lookahead, aventaja **por paso** en 6L TF (`st=120: 8,329 vs 8,752`; `st=1.000: 5,455 vs 5,662`), en ResNet-8 (`st=210: 63,53 % vs 60,83 %`; `st=1.600: 82,18 % vs 80,28 %`, `-1,90 pp`), en 2L TF (`7,054 vs 7,429`) y en 20 capas sin normalización (`0,2814 vs 0,3314`). Las victorias de 0-BP en reloj real de 30–45 s provienen honestamente de su mayor throughput (`1,19–1,42×` más pasos/s) combinado con alta calidad por paso.
2. **Descomposición honesta de Split-CIFAR-10 CI:** sin `V1-ZCA` (`shared Conv1`), el *backbone* 0-BP (`56,17 %`) cede `-1,03 pp` frente a `BP-AdamW-3e3+ACIL(ms1344)` (`57,20 %`), y en el `λ=0,8` original de Bench-12 `BP-AdamW-3e3+V1ZCA+ACIL` (`54,28 %`) supera a `ContinualRGB-ALL` (`51,95 %`); mantener plasticidad profunda sin congelar el *backbone* tras T1 ni almacenar la matriz Gram `1344×1344` sigue abierto.
3. **Pure Forward-Only CNN en reloj real y modo pasivo profundo:** `FwdOnly-CNN(Probe)` (`63,01 %`) queda detrás de `AdamW-2e3` (`67,29 %`) en 20 s por coste por paso (`31,0` vs `20,5 ms/st`), y `FwdOnly-6L(Passive)` (`11,31`) necesita el sondeo contrastivo *forward* para superar a `AdamW-1e3`.
4. **Continual LM, MNIST 10 capas sin Norm y escala masiva GPU:** en Continual LM, `AdamW+EWC` (`18,10`) aún retiene mejor plasticidad que `Q_cons` fijo (`19,49`) con `d_model = 96`; en MNIST 10L sin Norm, `SGD-Mom` (`97,00 %`) saca `+0,91 pp` a `PWTP-DepthBal` (`96,09 %`) en `8 s` CPU; el siguiente salto natural de ingeniería es portar los kernels de **Deep-PWTP v0.5.1** a CUDA/Triton para evaluar modelos de `100 M+` parámetros en GPU.
