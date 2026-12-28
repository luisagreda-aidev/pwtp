# Reproducibility & Verification Guide

All headline numbers in the bilingual monographs (`paper/pwtp_paper_en.pdf` and `paper/pwtp_paper_es.pdf`, Zenodo v0.8.0 DOI `10.5281/zenodo.25706322`) are backed by archived JSON logs in `results/`, deterministic figure scripts in `paper/generate_figures.py`, standalone Lean `4.36.0` proof logs in `lean/`, and self-contained Kaggle `2× NVIDIA T4` notebooks in `notebooks/`.

## 1. Quick Full-Stack Verification (< 1 Minute)

```bash
pip install -e ".[dev]"
pwtp info
python -B scripts/verify_all.py
```

This checks:
1. Public API & zero-autograd integrity (`requires_grad=False`, `0` autograd even inside `torch.enable_grad()`).
2. All 7 unit test files (`tests/test_*.py`, `42` assertions/tests across CPU + GPU `v0.6.2`/`v0.7.0`/`v0.8.0` + package API).
3. All 6 standalone Lean `4.36.0` proof modules (`136` theorems, `0 Mathlib`, `0 sorryAx`, `0 native_decide`) and `20/20` intentionally falsified negative controls (`NegControl*.lean`) rejected with non-zero exit code (when `lean` is installed).
4. Optional Rust NHWC C-ABI kernel build (`pwtp build-rust`).

## 2. Reproducing GPU Suites (`2× NVIDIA Tesla T4`, Kaggle)

Every GPU suite is packaged as a single self-contained Jupyter notebook (generated deterministically by `notebooks/build_kaggle_*.py`) that runs on Kaggle's free `GPU T4 x2` accelerator (`PyTorch 2.11+cu130`, `Triton 3.6.0`, `tiktoken`, `datasets`):

| Version | Notebook | Generator | Archived JSON Log | Runtime |
|---|---|---|---|---|
| `v0.6.2` | `notebooks/pwtp_v062_kaggle_2xt4.ipynb` | `notebooks/build_kaggle_v062_rigor.py` | `results/kaggle_v06_2/pwtp_v062_kaggle_2xt4_rigor.json` | ~47 min |
| `v0.7.0` | `notebooks/pwtp_v07_kaggle_2xt4.ipynb` | `notebooks/build_kaggle_v07_turbo.py` | `results/kaggle_v07_0/pwtp_v07_turbo_kaggle_2xt4.json` | ~41 min |
| **`v0.8.0`** | **`notebooks/pwtp_v08_kaggle_2xt4.ipynb`** | **`notebooks/build_kaggle_v08_apex.py`** | **`results/kaggle_v08_0/pwtp_v08_apex_kaggle_2xt4.json`** | **~48 min** |

## 3. Reproducing CPU Benchmark Suites (Benchmarks 1–13)

First build the optional multi-threaded Rust NHWC accelerator (auto-falls back to PyTorch if `rustc` is unavailable):

```bash
pwtp build-rust
```

Then run any suite uncontended (fixed seeds `[42, 77, 113]`):

```bash
# Strict schedule + Lookahead parity (Bench 13: 6L TF 30s + ResNet-8 45s)
python -u -B benchmarks/bench13_paper_parity_uncontended.py

# 1,000-step 6L TF convergence + lambda_gn sweep
python -u -B benchmarks/exp_paper_tf_parity.py

# 1,600-step ResNet-8 (80%+ CIFAR-10) convergence
python -u -B benchmarks/exp_paper_resnet_parity.py

# Split-CIFAR-10 zero-replay CIL vs Backprop-ACIL & Backprop-GPM
python -u -B benchmarks/exp_paper_continual_lit.py

# Benchmarks 1–12
python -u -B benchmarks/bench8_turbo_vs_muon_adamw_sgd.py
python -u -B benchmarks/bench12_swarm_combinations.py
```

## 4. Reproducing All 11 Publication Figures & Both Monographs

```bash
python -B paper/generate_figures.py
tectonic paper/pwtp_paper_en.tex
tectonic paper/pwtp_paper_es.tex
```

## 5. Verifying Lean 4.36.0 Formal Proofs

```bash
lean --version  # Lean (version 4.36.0, ...)
for f in WTP WTP_Modern WTP_Deep WTP_SwarmExp WTP_GPU WTP_Adaptive; do
  lean "lean/${f}.lean"
done
```

All 6 files exit `0` with zero warnings, zero `sorryAx`, zero `native_decide`, and all `20/20` `lean/NegControl*.lean` files exit `1`.

## 6. Version Lineage on Zenodo

- **Concept DOI (always latest):** `10.5281/zenodo.25641480`
- **v0.8.0 (`Apex-GPU` + 123.55M GPT-2 Small + 136 Lean Proofs + GitHub Framework):** `10.5281/zenodo.25706322`
- **v0.6.2 (`PWTP-LLM` 33.5M–64.28M on 2× T4 + 107 Lean Proofs):** `10.5281/zenodo.25701727`
- **v0.5.1 (Deep-PWTP CPU Parity + Rust NHWC + 64 Lean Proofs):** `10.5281/zenodo.25641481`
