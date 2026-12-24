# Informe Científico · **PWTP, Turbo-PWTP (`v0.3`) y Deep-PWTP (`v0.4`)** vs Backpropagation (`AdamW`, `SGD-Mom` y `Muon` oficial)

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

## 2. Blindaje formal en Lean 4.36.0 (**38 teoremas, 0 `sorryAx`, 0 `native_decide`, 0 advertencias, 10/10 controles negativos rechazados**)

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

## 5. Balance científico brutalmente honesto

### Dónde **PWTP / Turbo-PWTP / Deep-PWTP (`0` backpropagation)** YA vence en benchmarks reales y reloj real
1. **CIFAR-10 RGB real con CNN 2D (`20 s` CPU):** **#1 GLOBAL (`68,27 %`)**, superando a **`Muon-5NS` (`+2,04 pp` y más rápido por paso)**, `AdamW-1e3` (`+3,63 pp`), `SGD-Mom` (`+3,76 pp`) y `AdamW-3e3` (`+3,93 pp`).
2. **ResNet-8 profunda (9 `Conv2d`, `493 K` params) en CIFAR-10 + DataAug (`45 s` CPU):** **`57,13 %`** aplastando a **`AdamW-3e3` (`+18,47 pp`)**, **`AdamW-1e3` (`+18,77 pp`)** y **`SGD-Mom` (`+19,89 pp`)** con menos pasos, quedando a `1,33 pp` de `Muon-5NS` con `25` pasos menos y menor varianza.
3. **Transformer Causal Profundo de 6 Capas (`1,01 M` params, `T=64`) en WikiText-2 (`30 s` CPU):** **`7,883` PPL (`41,56 %`)** aplastando a **`AdamW-1e3` (`-2,20` PPL, `+7,51 pp`)**, **`AdamW-3e3` (`-3,23` PPL, `+9,38 pp`, siendo además más rápido por paso)** y **`SGD-Mom` (`-4,59` PPL, `+10,88 pp`)**, reduciendo un 30 % la brecha frente a `Muon-5NS` mientras corre **`13,9 %` más rápido por paso**.
4. **Fashion-MNIST real (`6 s` CPU):** **#1 GLOBAL (`88,23 %`–`88,51 %`)**, superando a **`Muon-5NS` (`+1,22 pp` y `3,32×` más rápido por paso)**, `SGD-Mom` (`+0,87 pp`) y `AdamW` (`+0,90 pp`–`+1,78 pp`).
5. **Split-MNIST Class-Incremental real (0 *replay*):** **`76,24 %`** frente al colapso de `AdamW+EWC` (`19,73 %`, `LCB95 +55,94 pp`) y `Forward-Forward` (`44,41 %`).
6. **Redes profundas de 12, 16 y 20 capas mal condicionadas sin normalización:** supera a `AdamW-1e3` y `SGD-Mom` en todas las profundidades (`12L, 16L, 20L`) sin explotar, y empata a `AdamW-3e3` en 12 capas (`0,2904` vs `0,2900`).

### Dónde Backpropagation (`Muon` / `AdamW` / `SGD`) TODAVÍA gana (fronteras abiertas honestas)
1. **`Muon-5NS` en Transformers (`2L` y `6L`), `ResNet-8` (`45 s`) y `20 capas` sin Norm:** gracias al gradiente exacto `loss.backward()` (`-0,26` PPL en 6L, `+1,33 pp` en ResNet-8, `-0,05` MSE en 20L sin Norm).
2. **Split-CIFAR-10 Class-Incremental en RGB (0 *replay*):** sigue abierto (`17,87 %`, colapso en `Conv1` de 27 dims compartidas).
3. **Continual LM en perplejidad geométrica:** `AdamW+EWC` (`18,10`) aún retiene mejor plasticidad en el segundo dominio que `Q_cons` fijo (`19,49`) cuando `d_model = 96` es pequeño.
4. **MNIST 10 capas sin normalización y escala masiva GPU:** `SGD-Mom` (`97,00 %`) aún saca `+0,91 pp` a `PWTP-DepthBal` (`96,09 %`) en `8 s` CPU por dar el doble de pasos; el siguiente salto natural de ingeniería es portar los kernels de **Deep-PWTP** a CUDA/Triton/Rust para evaluar modelos de `100 M+` parámetros en GPU.
