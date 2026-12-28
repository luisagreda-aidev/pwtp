# Security & Research Integrity Policy

**PWTP** is an open-source scientific machine learning library and formal verification suite.

- **No network telemetry or hidden downloads in core training modules:** All core engines (`src/wtp/`, `src/pwtp/`) execute purely locally on CPU or CUDA GPUs. Dataset loaders only fetch public benchmark corpora (`MNIST`, `Fashion-MNIST`, `CIFAR-10`, `WikiText-2`, `TinyStories`) when explicitly invoked by benchmark scripts or Kaggle notebooks.
- **No unsafe binary blobs committed:** Precompiled shared libraries (`*.dll`, `*.so`, `*.dylib`) are excluded via `.gitignore`; the optional Rust NHWC accelerator (`src/wtp/exp_rust_ops/resnet_ops.rs`) is auditable, zero-dependency Rust source compiled locally by the user via `pwtp build-rust`.
- **Reporting vulnerabilities or integrity discrepancies:** Please email `luisagreda.ai@gmail.com` or open a private security advisory on GitHub (`https://github.com/luisagreda-aidev/pwtp/security`).
