# no-backprop-lab · **PWTP** (*Polar-Woodbury Target Propagation*)

Laboratorio independiente de investigación pura en optimización y asignación de crédito profunda **sin backpropagation** (`0` `loss.backward()`, `requires_grad=False`, `@torch.no_grad()` obligatorio en todos los pesos), medido **en tiempo real de reloj (segundos de CPU MKL)** frente a `torch.optim.AdamW` y `torch.optim.SGD` oficiales sobre datasets reales estándar.

> Proyecto 100 % separado de Glypton (cero BM25, cero chatbots, cero dependencias cruzadas).

## Instalación y ejecución rápida

```powershell
# Ejecutar pruebas unitarias + verificación formal en Lean 4.36.0
.\.venv\Scripts\python.exe -B tests\test_wtp_core.py

# Reproducir los 4 benchmarks reales frente a PyTorch AdamW / SGD / EWC / DFA / Forward-Forward
.\.venv\Scripts\python.exe -u -B benchmarks\bench1_deep_illcond.py
.\.venv\Scripts\python.exe -u -B benchmarks\bench2_mnist_wallclock.py
.\.venv\Scripts\python.exe -u -B benchmarks\bench3_split_mnist.py
.\.venv\Scripts\python.exe -u -B benchmarks\bench4_wikitext2_lm.py
```

Ver el análisis científico completo, las ecuaciones exactas, las pruebas en Lean 4 y la declaración honesta de victorias y límites en [`REPORT_WTP.md`](REPORT_WTP.md).
