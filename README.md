# no-backprop-lab · **PWTP & Turbo-PWTP (`v0.3`)**

Laboratorio independiente de investigación pura en aprendizaje profundo **sin backpropagation** (`0` `loss.backward()`, `requires_grad=False`, `@torch.no_grad()` obligatorio en todos los pesos), medido en **segundos reales de reloj (CPU MKL)** frente a `torch.optim.AdamW`, `torch.optim.SGD` y **`Muon` oficial** sobre datasets y arquitecturas reales (MLP, **CNN 2D en CIFAR-10 RGB**, **Transformer Causal Multi-Cabeza en WikiText-2**, y aprendizaje continuo sin *replay*).

> Proyecto 100 % separado de Glypton (cero dependencias cruzadas).

## Resultados principales (`Turbo-PWTP v0.3`, 0 Backprop, 3 semillas reales)

- **CIFAR-10 RGB (`50 K / 10 K`, CNN 2D, `20 s` CPU):** **`Turbo-PWTP = 68,27 %` (#1 GLOBAL)** vs `Muon-5NS = 66,23 %` (`+2,04 pp`, más rápido por paso), `AdamW-1e3 = 64,64 %`, `SGD-Mom = 64,51 %`, `AdamW-3e3 = 64,34 %`.
- **Fashion-MNIST (`60 K / 10 K`, MLP, `6 s` CPU):** **`Turbo-PWTP = 88,23 %` (#1 GLOBAL)** vs `SGD-Mom = 87,36 %`, `AdamW-1e3 = 87,33 %`, `Muon-5NS = 87,01 %` (`3,32×` más rápido por paso que Muon).
- **WikiText-2 (`T=32`, Transformer Causal Multi-Cabeza, `12 s` CPU):** **`Turbo-PWTP = 7,429 ppl (43,92 %)`** supera a `AdamW-3e3 = 7,677 (42,30 %)`, `AdamW-1e3 = 7,745` y `SGD-Mom = 8,283` (`18,7 %` más rápido por paso que `Muon-5NS`, que conserva #1 en calidad con `7,054 ppl` usando backprop).
- **Split-MNIST Class-Incremental (0 *replay*, `10 K` test, 5 semillas):** **`WTP = 76,24 %`** vs `AdamW+EWC = 19,73 %` (`LCB95 +55,94 pp`) y `Forward-Forward = 44,41 %`.
- **Lean 4.36.0:** **30 teoremas formales** (`lean/WTP.lean` + `lean/WTP_Modern.lean`, `0 sorryAx`, `0 native_decide`, `0` advertencias, **7/7 controles negativos rechazados**).

## Reproducción rápida

```powershell
# 1) Pruebas unitarias (13/13) + verificación Lean 4.36.0 (30 teoremas + 7/7 controles negativos)
.\.venv\Scripts\python.exe -B tests\test_wtp_core.py
.\.venv\Scripts\python.exe -B tests\test_modern_wtp.py

# 2) Duelo final Turbo-PWTP (0 BP) vs Muon-5NS vs AdamW vs SGD-Mom (WikiText-2, CIFAR-10, Fashion-MNIST)
.\.venv\Scripts\python.exe -u -B benchmarks\bench8_turbo_vs_muon_adamw_sgd.py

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
