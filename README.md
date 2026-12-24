# no-backprop-lab · **PWTP, Turbo-PWTP (`v0.3`) & Deep-PWTP (`v0.4`)**

Laboratorio independiente de investigación pura en aprendizaje profundo **sin backpropagation** (`0` `loss.backward()`, `requires_grad=False`, `@torch.no_grad()` obligatorio en todos los pesos), medido en **segundos reales de reloj (CPU MKL)** frente a `torch.optim.AdamW`, `torch.optim.SGD` y **`Muon` oficial** sobre datasets y arquitecturas reales (MLP, **CNN 2D y ResNet-8 en CIFAR-10 RGB**, **Transformer Causal de 2 y 6 capas >1M params en WikiText-2**, profundidad extrema `10–20` capas y aprendizaje continuo sin *replay*).

> Proyecto 100 % separado de Glypton (cero dependencias cruzadas).

## Resultados principales (`v0.3–v0.4`, 0 Backprop, 3–5 semillas reales)

- **Transformer Causal Profundo 6 Capas (`1,01 M` params, `T=64`, WikiText-2, `30 s` CPU):** **`Deep-PWTP = 7,883 ppl (41,56 %)`** aplasta a `AdamW-1e3 = 10,078 (34,05 %)`, `AdamW-3e3 = 11,117 (32,18 %)` y `SGD-Mom = 12,468 (30,68 %)`, corriendo `13,9 %` más rápido por paso que `Muon-5NS` (`7,621 ppl`).
- **ResNet-8 Profunda (`493 K` params, 9 `Conv2d` + 3 `1×1` + GAP, CIFAR-10 + DataAug, `45 s` CPU):** **`Deep-PWTP = 57,13 %`** aplasta a `AdamW-3e3 = 38,66 %` (`+18,47 pp`), `AdamW-1e3 = 38,36 %` (`+18,77 pp`) y `SGD-Mom = 37,24 %` (`+19,89 pp`), quedando a `1,33 pp` de `Muon-5NS` (`58,46 %`) con 25 pasos menos.
- **CIFAR-10 RGB (`50 K / 10 K`, CNN 2D, `20 s` CPU):** **`Turbo-PWTP = 68,27 %` (#1 GLOBAL)** vs `Muon-5NS = 66,23 %` (`+2,04 pp`, más rápido por paso), `AdamW-1e3 = 64,64 %`, `SGD-Mom = 64,51 %`, `AdamW-3e3 = 64,34 %`.
- **Fashion-MNIST (`60 K / 10 K`, MLP, `6 s` CPU):** **`Turbo-PWTP = 88,23 %` (#1 GLOBAL)** vs `SGD-Mom = 87,36 %`, `AdamW-1e3 = 87,33 %`, `Muon-5NS = 87,01 %` (`3,32×` más rápido por paso que Muon).
- **Split-MNIST Class-Incremental (0 *replay*, `10 K` test, 5 semillas):** **`WTP = 76,24 %`** vs `AdamW+EWC = 19,73 %` (`LCB95 +55,94 pp`) y `Forward-Forward = 44,41 %`.
- **Lean 4.36.0:** **38 teoremas formales** (`WTP.lean` + `WTP_Modern.lean` + `WTP_Deep.lean`, `0 sorryAx`, `0 native_decide`, `0` advertencias, **10/10 controles negativos rechazados**).

## Reproducción rápida

```powershell
# 1) Pruebas unitarias (16/16) + verificación Lean 4.36.0 (38 teoremas + 10/10 controles negativos)
.\.venv\Scripts\python.exe -B tests\test_wtp_core.py
.\.venv\Scripts\python.exe -B tests\test_modern_wtp.py
.\.venv\Scripts\python.exe -B tests\test_deep_pwtp.py

# 2) Benchmarks profundos Deep-PWTP v0.4 (6L Transformer 1M, ResNet-8 CIFAR-10, 20 capas sin Norm)
.\.venv\Scripts\python.exe -u -B benchmarks\bench9_deep_6layer_transformer.py
.\.venv\Scripts\python.exe -u -B benchmarks\bench10_deep_resnet8_cifar10.py
.\.venv\Scripts\python.exe -u -B benchmarks\bench11_ultradeep_20layers.py

# 3) Duelo Turbo-PWTP v0.3 vs Muon-5NS vs AdamW vs SGD-Mom (WikiText-2, CIFAR-10, Fashion-MNIST)
.\.venv\Scripts\python.exe -u -B benchmarks\bench8_turbo_vs_muon_adamw_sgd.py
```

# 3) Benchmarks completos 1 a 7 (profundidad 10-16, MNIST/Fashion, Split-MNIST, Transformer, CNN CIFAR-10)
.\.venv\Scripts\python.exe -u -B benchmarks\bench1_deep_illcond.py
.\.venv\Scripts\python.exe -u -B benchmarks\bench2_mnist_wallclock.py
.\.venv\Scripts\python.exe -u -B benchmarks\bench3_split_mnist.py
.\.venv\Scripts\python.exe -u -B benchmarks\bench4_wikitext2_lm.py
.\.venv\Scripts\python.exe -u -B benchmarks\bench5_transformer_wikitext2.py
.\.venv\Scripts\python.exe -u -B benchmarks\bench6_cnn_cifar10.py
.\.venv\Scripts\python.exe -u -B benchmarks\bench7_deep_refinement.py
```

Ver todas las tablas, ecuaciones, ablaciones y la declaración honesta de límites abiertos en [`REPORT_WTP.md`](REPORT_WTP.md).
