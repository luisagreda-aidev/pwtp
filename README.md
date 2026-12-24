# no-backprop-lab · **PWTP, Turbo-PWTP (`v0.3`) & Deep-PWTP (`v0.4–v0.5`)**

Laboratorio independiente de investigación pura en aprendizaje profundo **sin backpropagation** (`0` `loss.backward()`, `requires_grad=False`, `@torch.no_grad()` obligatorio en todos los pesos), medido en **segundos reales de reloj (CPU MKL sin contención)** frente a `torch.optim.AdamW`, `torch.optim.SGD`, **`Muon` oficial** y **`DFA`** sobre datasets y arquitecturas reales (MLP, **CNN 2D y ResNet-8 en CIFAR-10 RGB**, **Transformer Causal de 2 y 6 capas >1M params en WikiText-2**, **Pure Forward-Only con `0` lecturas de `W`**, profundidad extrema `10–20` capas y **Split-MNIST / Split-CIFAR-10 Class-Incremental sin *replay***).

> Proyecto 100 % separado de Glypton (cero dependencias cruzadas).

## Resultados principales (`v0.5` · Benchmark 12 sin contención, `0` Backprop, 3 semillas reales)

- **Transformer Causal Profundo 6 Capas (`1,01 M` params, `T=64`, WikiText-2, `30,0 s` CPU):** **`Exp-TF(A'+B+C+LA) = 7,365 ± 0,006 ppl (43,74 %)`** (#1 en reloj real, `-0,291` ppl vs `Deep-PWTP v0.4 = 7,656`, supera a **`Muon-5NS = 7,399 ppl / 43,07 %`** corriendo `11,7 %` más rápido por paso y aplasta a `AdamW-1e3 = 9,780` y `AdamW-3e3 = 11,086`).
- **ResNet-8 Profunda (`493 K` params, 9 `Conv2d` + 3 `1×1` + GAP, CIFAR-10 + DataAug, `45,0 s` CPU):** **`Turbo-ResNet(Spd+GGN+OptLA+4NS) + Rust NHWC = 65,60 % ± 0,38 %`** (#1 GLOBAL, **`+4,20 pp` sobre `Muon-5NS = 61,40 %` (`LCB95 +3,66 pp`)** corriendo **`1,28×` más rápido**, `+6,89 pp` sobre `v0.4 = 58,71 %` (`1,39×` más rápido) y `+27,61 pp` sobre `AdamW-3e3 = 37,99 %`).
- **Real Split-CIFAR-10 Class-Incremental (`5×2` RGB, cabeza única de 10 clases, SIN task ID en test, `0` *replay*, `10 K` test):** **`ContinualRGB-ALL = 52,03 % ± 0,55 %`** (`T1_ret = 67,5 %`, **`+34,77 pp` vs `AdamW+EWC = 17,26 %`, `LCB95 +34,27 pp`**) y **`StemDamp+CosProto = 50,69 %`** con exactamente `171.290` params.
- **Pure Forward-Only Deep (`0` Backprop y `0` lecturas de `W`):** **`FwdOnly-6L(Probe) = 8,752 ppl (38,48 %)`** vence a ambos `AdamW-1e3` (`9,780`) y `AdamW-3e3` (`11,086`) y aplasta a `DFA-6L` (`15,675`); en CIFAR-10 2D CNN (`20 s` CPU), **`FwdOnly-CNN(Probe) = 63,01 %`** y **`Passive = 61,78 %`** aplastan a `DFA-CNN` (`33,53 %`, `LCB95 +26,75 pp`).
- **CIFAR-10 CNN 2D (`20 s`), Fashion-MNIST (`6 s`) y Split-MNIST CI (0 *replay*):** `Turbo-PWTP` #1 en CIFAR-10 (`68,27 %–69,88 %`) y Fashion-MNIST (`88,23 %`, `3,32×` más rápido que `Muon-5NS`); `WTP` **`76,24 %`** en Split-MNIST vs `AdamW+EWC` (`19,73 %`).
- **Lean 4.36.0:** **64 teoremas formales** (`WTP.lean` 19 + `WTP_Modern.lean` 11 + `WTP_Deep.lean` 8 + `WTP_SwarmExp.lean` 26, `0 sorryAx`, `0 native_decide`, `0` advertencias, **12/12 controles negativos rechazados**).

## Reproducción rápida

```powershell
# 1) Compilar kernel opcional Rust NHWC para Turbo-ResNet-8 (auto-fallback a PyTorch si falta)
rustc -O --crate-type=cdylib src\wtp\exp_rust_ops\resnet_ops.rs -o src\wtp\exp_rust_ops\resnet_ops.dll

# 2) Pruebas unitarias (16/16) + verificación Lean 4.36.0 (64 teoremas + 12/12 controles negativos)
.\.venv\Scripts\python.exe -B tests\test_wtp_core.py
.\.venv\Scripts\python.exe -B tests\test_modern_wtp.py
.\.venv\Scripts\python.exe -B tests\test_deep_pwtp.py
lean lean\WTP_SwarmExp.lean

# 3) Benchmark 12 · Duelo combinatorio Deep-PWTP v0.5 sin contención (6L TF, ResNet-8, Split-CIFAR-10 CI, FwdOnly)
.\.venv\Scripts\python.exe -u -B benchmarks\bench12_swarm_combinations.py

# 4) Experimentos individuales v0.5 y benchmarks v0.1–v0.4 (1 a 11)
.\.venv\Scripts\python.exe -u -B benchmarks\exp_tf_credit.py
.\.venv\Scripts\python.exe -u -B benchmarks\exp_resnet_turbo.py
.\.venv\Scripts\python.exe -u -B benchmarks\exp_continual_rgb.py
.\.venv\Scripts\python.exe -u -B benchmarks\exp_fwd_only_deep.py
.\.venv\Scripts\python.exe -u -B benchmarks\bench9_deep_6layer_transformer.py
.\.venv\Scripts\python.exe -u -B benchmarks\bench10_deep_resnet8_cifar10.py
.\.venv\Scripts\python.exe -u -B benchmarks\bench11_ultradeep_20layers.py
.\.venv\Scripts\python.exe -u -B benchmarks\bench8_turbo_vs_muon_adamw_sgd.py
```

Ver todas las tablas, ecuaciones, ablaciones y la declaración honesta de límites abiertos en [`REPORT_WTP.md`](REPORT_WTP.md).
