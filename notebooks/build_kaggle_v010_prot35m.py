"""Generate self-contained Kaggle 2x NVIDIA T4 `PWTP-Prot-35M v0.10.0` notebook.

Model #2 of the PWTP Zero-Backprop Model Zoo:
  ESM-2-Scale (`36.2M`) Bidirectional Protein Language Model trained 100% with
  0 Backpropagation (`@torch.no_grad()`, `requires_grad=False`, `0 loss.backward()`).

Experiments:
  - Preflight: 6-kernel Masked Bidirectional Triton accuracy & speed audit on T4 (`sm_75`)
               + `< 1e-5` variable-length forward parity vs `TorchProtLM` + `0.0` pad leak + `0-autograd`
  - Exp 0: `36.2M PWTP-Prot-35M` (`B=32, T=256, 1x T4`) Micro-Profiler vs Fair Fast Backprop
  - Exp 1: Official **UniRef50 (`ConvergeBio/uniref50`)** Equal Wall-Clock (`600 s`/arm on `2x T4`)
           MLM Showdown (`0-BP PWTP-Prot-35M` vs `Backprop Muon-5NS` vs `Backprop AdamW`)
           with Paired Block Bootstrap CI95/UCB95 & downloadable **`pwtp_prot_35m_uniref50_0bp.pt`**!
  - Exp 2: **Real Structural & Functional Biology Transfer (Frozen Embeddings, Closed-Form Ridge Probes):**
           - 2A: Unsupervised **BLOSUM62** Evolutionary Chemistry Correlation (`Spearman rho`, `Pearson r`) + Heatmap
           - 2B: Official PDB Secondary Structure (`Q3`: Helix/Strand/Coil) on **CB513, TS115 & CASP12**
           - 2C: Official **DeepLoc** Subcellular Localization (10-class) & Membrane vs Soluble Classification
           - 2D: Zero-Shot **Human Ubiquitin (`1UBQ`) Deep Mutational Scanning** (`76 x 20` heatmap & Pseudo-PPL)
  - Exp 3: Long-Protein **`T = 1,024` amino acids** VRAM & OOM Boundary on `1x T4 (15.64 GB)`
           (`0-BP Masked Bidir Triton Flash-Credit O(T)` vs `Backprop AdamW Fused+SDPA`)
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_CREDIT = ROOT / "src" / "wtp" / "exp_tf_credit.py"
SRC_V06 = ROOT / "src" / "wtp" / "pwtp_llm_gpu.py"
SRC_V07 = ROOT / "src" / "wtp" / "pwtp_llm_gpu_v07.py"
SRC_V08 = ROOT / "src" / "wtp" / "pwtp_llm_gpu_v08.py"
SRC_DIT = ROOT / "src" / "wtp" / "pwtp_dit_gpu.py"
SRC_PROT = ROOT / "src" / "wtp" / "pwtp_prot_gpu.py"
OUT_NB = ROOT / "notebooks" / "pwtp_v010_prot35m_kaggle_2xt4.ipynb"


def _md(text: str) -> dict:
    return {
        "id": "md",
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def _code(text: str) -> dict:
    return {
        "id": "code",
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def _strip_relative_import(src: str, marker: str) -> str:
    idx = src.index(marker)
    end = src.index(")", idx) + 1 if "(" in src[idx : src.index("\n", idx)] else src.index("\n", idx) + 1
    return src[:idx] + src[end:]


def extract_all_engines() -> str:
    txt_c = SRC_CREDIT.read_text(encoding="utf-8")
    polar_code = txt_c[txt_c.index("_POLAR_COEFFS:") : txt_c.index("@torch.no_grad()\ndef _rescale_gn_batch")].strip()

    txt_v6 = SRC_V06.read_text(encoding="utf-8")
    imp_v6 = "from .exp_tf_credit import polar_express_optimal"
    assert imp_v6 in txt_v6
    v6_code = txt_v6.replace(imp_v6, "# --- Embedded Polar Express ---\n" + polar_code)

    txt_v7 = SRC_V07.read_text(encoding="utf-8")
    v7_code = _strip_relative_import(txt_v7[txt_v7.index("import concurrent.futures") :], "from .pwtp_llm_gpu import (")

    txt_v8 = SRC_V08.read_text(encoding="utf-8")
    v8_body = txt_v8[txt_v8.index("import concurrent.futures") :]
    v8_body = _strip_relative_import(v8_body, "from .pwtp_llm_gpu import (")
    v8_code = _strip_relative_import(v8_body, "from .pwtp_llm_gpu_v07 import (")

    # Extract `_enforce_cos_cap_matrix` and `_adaptive_gn_matrix` from pwtp_dit_gpu.py
    txt_dit = SRC_DIT.read_text(encoding="utf-8")
    helper_start = txt_dit.index("@torch.no_grad()\ndef _enforce_cos_cap_matrix")
    helper_end = txt_dit.index("# =============================================================================\n# 3. Byte-Identical Shared DiT")
    dit_helpers = txt_dit[helper_start:helper_end].strip()

    txt_prot = SRC_PROT.read_text(encoding="utf-8")
    prot_body = txt_prot[txt_prot.index("import concurrent.futures") :]
    prot_body = _strip_relative_import(prot_body, "from .pwtp_dit_gpu import _adaptive_gn_matrix")
    prot_body = _strip_relative_import(prot_body, "from .pwtp_llm_gpu import (")
    prot_body = _strip_relative_import(prot_body, "from .pwtp_llm_gpu_v07 import (")
    prot_code = _strip_relative_import(prot_body, "from .pwtp_llm_gpu_v08 import (")

    combined = (
        v6_code
        + "\n\n# " + "=" * 77 + "\n# PWTP-LLM v0.7.0 SHARED TRITON KERNELS\n# " + "=" * 77 + "\n" + v7_code
        + "\n\n# " + "=" * 77 + "\n# PWTP-LLM v0.8.0 ADAPTIVE-LAM & FUSED TRITON ADAMW\n# " + "=" * 77 + "\n" + v8_code
        + "\n\n# " + "=" * 77 + "\n# SHARED WIDE-HEAD ADAPTIVE-LAM COSINE CAP HELPERS\n# " + "=" * 77 + "\n" + dit_helpers
        + "\n\n# " + "=" * 77 + "\n# PWTP-Prot v0.10.0 ZERO-BACKPROP PROTEIN LM ENGINE\n# " + "=" * 77 + "\n" + prot_code
    )
    compile(combined, "<pwtp_v010_prot_embedded>", "exec")
    return combined


def build_notebook() -> None:
    engines_code = extract_all_engines()

    cells = [
        _md(
            r"""# PWTP-Prot-35M (`v0.10.0`) · Zero-Backpropagation Protein Language Model on 2× NVIDIA T4

**Author:** Luis Eduardo Agreda Gonzalez (Independent Researcher, Caracas, Venezuela · ORCID: `0009-0005-0761-9337`)
**Framework:** Polar-Woodbury Target Propagation (`https://github.com/luisagreda-aidev/pwtp` · Concept DOI: `10.5281/zenodo.25641480`)

### Model #2 of the PWTP Zero-Backprop Model Zoo (`36.2M` ESM-2 Scale · 100% `@torch.no_grad()`, `0 loss.backward()`)
1. **Why Protein LMs Showcase PWTP's Purest Advantage:** With `V = 33` amino-acid tokens (vs. `50,257` in text LLMs) and `0` AdaLN conditioning overhead, **`99.9%` of the `36.2M` parameters live inside pure Pre-RMSNorm + 1D RoPE + Padding-Masked Bidirectional Attention + SwiGLU Transformer blocks** updated via 3D-stacked Woodbury + Minimax Polar Express (`pe_4ns`) with strict non-BP credit (`cos_max <= 0.960 < 0.975`).
2. **Real Structural & Functional Biology Benchmarks:**
   - **Exp 0:** `36.2M` `1× T4` Micro-Profiler vs. Fair Fast `Backprop AdamW (Fused+SDPA)` & `Backprop Muon-5NS (Batched+SDPA)`.
   - **Exp 1:** Official **UniRef50** equal wall-clock (`600 s`/arm on `2× T4`) MLM showdown + Paired Block Bootstrap CI95 + downloadable Hugging Face checkpoint **`pwtp_prot_35m_uniref50_0bp.pt`**.
   - **Exp 2:** Real Biological Transfer on Frozen Representations:
     - **2A:** Unsupervised **BLOSUM62** Evolutionary Chemistry Discovery (`Spearman rho`, `Pearson r`, `20×20` heatmap),
     - **2B:** Official PDB Secondary Structure (`Q3`: Helix/Strand/Coil) on **`CB513`, `TS115` & `CASP12`**,
     - **2C:** Official **`DeepLoc`** Subcellular Localization (10-class) & Membrane vs. Soluble Classification,
     - **2D:** Zero-Shot **Human Ubiquitin (`1UBQ`) Deep Mutational Scanning** (`76 × 20` heatmap & Pseudo-PPL).
   - **Exp 3:** Long-Protein **`T = 1,024` amino acids** VRAM & OOM Boundary on `1× T4 (15.64 GB)`."""
        ),
        _code(
            """# Cell 1: Hardware, CUDA, Triton & Dependencies
import concurrent.futures, copy, json, math, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

print("Python:", sys.version.split()[0], "| PyTorch:", torch.__version__, "| CUDA:", torch.version.cuda)
try:
    import triton
    print("Triton:", triton.__version__)
except Exception as e:
    print("Triton unavailable:", e)

n_gpus = torch.cuda.device_count()
print("Detected GPUs:", n_gpus)
gpu_info = []
for i in range(n_gpus):
    p = torch.cuda.get_device_properties(i)
    gpu_info.append({"id": i, "name": p.name, "vram_gb": round(p.total_memory / 1e9, 2), "cc": f"sm_{p.major}{p.minor}"})
    print(f"  GPU {i}: {p.name} | {p.total_memory/1e9:.2f} GB VRAM | sm_{p.major}{p.minor}")

assert n_gpus >= 1, "Please enable Accelerator: GPU T4 x2!"
torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")

for pkg in ["datasets", "scipy", "matplotlib"]:
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import matplotlib.pyplot as plt
from scipy import stats as scipy_stats

print("Environment ready!")"""
        ),
        _code(
            "# Cell 2: Self-Contained PWTP-Prot v0.10.0 Engine (0 Backpropagation, Padding-Masked Bidirectional Triton + Flash-Credit)\n"
            + engines_code
        ),
        _code(
            """# Cell 3: Fair Fast PyTorch Baselines (SDPA + Fused AdamW + Batched Muon-5NS + Lookahead) & 6-Kernel GPU Preflight

dev0 = torch.device("cuda:0")
use_2gpu = torch.cuda.device_count() >= 2


def reset_all_gpu_peaks():
    for i in range(torch.cuda.device_count()):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(i)


def read_all_gpu_peaks():
    return {f"gpu{i}_mb": round(torch.cuda.max_memory_allocated(i) / (1024 ** 2), 1) for i in range(torch.cuda.device_count())}


def make_fast_adamw(params, lr: float, betas=(0.9, 0.95), weight_decay: float = 0.01):
    try:
        return torch.optim.AdamW(params, lr=lr, betas=betas, weight_decay=weight_decay, fused=True)
    except Exception:
        return torch.optim.AdamW(params, lr=lr, betas=betas, weight_decay=weight_decay)


class OfficialGPUMuonFastProt(torch.optim.Optimizer):
    \"\"\"Fair fast GPU Muon-5NS for TorchProtLM: splits fused qkv (3D,D) & gu (2D_ff,D) into 3D-batched projections.\"\"\"

    def __init__(self, model: TorchProtLM, lr_muon=0.015, lr_adam=0.002, momentum=0.95, betas=(0.9, 0.95), weight_decay=0.01, ns_steps=5):
        muon_specs, muon_ids = [], set()
        for blk in model.blocks:
            muon_specs.append((blk.qkv.weight, 3))
            muon_specs.append((blk.o.weight, 1))
            muon_specs.append((blk.gu.weight, 2))
            muon_specs.append((blk.d.weight, 1))
            for p in (blk.qkv.weight, blk.o.weight, blk.gu.weight, blk.d.weight):
                muon_ids.add(id(p))
        adam_params = [p for p in model.parameters() if id(p) not in muon_ids]
        self._split_map = {id(p): n_sp for p, n_sp in muon_specs}
        param_groups = [
            {"params": [p for p, _ in muon_specs], "kind": "muon", "base_lr": lr_muon, "lr": lr_muon,
             "momentum": momentum, "weight_decay": weight_decay, "ns_steps": ns_steps},
            {"params": adam_params, "kind": "adamw", "base_lr": lr_adam, "lr": lr_adam,
             "betas": betas, "eps": 1e-8, "weight_decay": weight_decay},
        ]
        super().__init__(param_groups, {})

    def set_lr_scale(self, lr_scale: float) -> None:
        for group in self.param_groups:
            group["lr"] = group["base_lr"] * lr_scale

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            if group["kind"] == "adamw":
                b1, b2, eps = group["betas"][0], group["betas"][1], group["eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.float()
                    st = self.state[p]
                    if "step" not in st:
                        st["step"] = 0
                        st["m"] = torch.zeros_like(g)
                        st["v"] = torch.zeros_like(g)
                    st["step"] += 1
                    st["m"].mul_(b1).add_(g, alpha=1.0 - b1)
                    st["v"].mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    bc1, bc2 = 1.0 - b1 ** st["step"], 1.0 - b2 ** st["step"]
                    if wd > 0.0 and p.ndim >= 2:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(st["m"], (st["v"] / bc2).sqrt_().add_(eps), value=-(lr / bc1))
            else:
                beta, ns_steps = group["momentum"], group["ns_steps"]
                buckets = {}
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.float()
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(g)
                    st["buf"].mul_(beta).add_(g)
                    upd = g.add(st["buf"], alpha=beta)
                    n_sp = self._split_map[id(p)]
                    for cp, cu in zip(p.chunk(n_sp, dim=0), upd.chunk(n_sp, dim=0)):
                        shp = (cp.shape[0], cp.shape[1])
                        if shp not in buckets:
                            buckets[shp] = ([], [])
                        buckets[shp][0].append(cp)
                        buckets[shp][1].append(cu)
                for (r, cols), (cps, mats) in buckets.items():
                    orth_b = polar_express_gpu_batched(torch.stack(mats, dim=0), iters=ns_steps, use_fp16=cps[0].is_cuda)
                    aspect = math.sqrt(max(1.0, r / float(cols)))
                    for idx_m, cp in enumerate(cps):
                        if wd > 0.0:
                            cp.mul_(1.0 - lr * wd)
                        cp.add_(orth_b[idx_m], alpha=-(lr * aspect))
        return loss


class TorchLookahead:
    def __init__(self, model: nn.Module, k: int = 6, alpha: float = 0.5):
        self.k, self.alpha, self.step_count = k, alpha, 0
        self.params = list(model.parameters())
        self.slow = [p.detach().clone() for p in self.params]

    @torch.no_grad()
    def maybe_sync(self):
        self.step_count += 1
        if self.k > 0 and (self.step_count % self.k == 0):
            for p, s in zip(self.params, self.slow):
                s.lerp_(p, self.alpha)
                p.copy_(s)


class DataParallelTorchProt2GPU:
    \"\"\"Lock-free 2x T4 DataParallel wrapper for fair fast PyTorch TorchProtLM baselines.\"\"\"

    def __init__(self, primary: TorchProtLM, secondary_device="cuda:1", use_amp: bool = True):
        self.m0 = primary
        self.dev0 = next(primary.parameters()).device
        self.dev1 = torch.device(secondary_device)
        self.use_amp = bool(use_amp and self.dev0.type == "cuda")
        self.m1 = TorchProtLM(primary.cfg).to(self.dev1)
        self._p0 = list(self.m0.parameters())
        self._p1 = list(self.m1.parameters())
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        self.sync_weights()

    @torch.no_grad()
    def sync_weights(self):
        for p0, p1 in zip(self._p0, self._p1):
            p1.copy_(p0, non_blocking=True)
        if self.dev1.type == "cuda":
            torch.cuda.synchronize(self.dev1)

    def train_batch(self, tokens, targets, lengths, opt, scaler, lookahead: TorchLookahead | None = None, max_grad_norm: float = 1.0):
        B = tokens.shape[0]
        half = B // 2
        x0, y0, l0 = tokens[:half].to(self.dev0, non_blocking=True), targets[:half].to(self.dev0, non_blocking=True), lengths[:half].to(self.dev0, non_blocking=True)
        x1, y1, l1 = tokens[half:].to(self.dev1, non_blocking=True), targets[half:].to(self.dev1, non_blocking=True), lengths[half:].to(self.dev1, non_blocking=True)

        def _fwd_bwd(model, dev, xa, ya, la):
            with torch.cuda.device(dev):
                model.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
                    logits = model(xa, la)
                    loss = F.cross_entropy(logits.float().view(-1, model.cfg.vocab_size), ya.view(-1), ignore_index=-100)
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                return loss.detach()

        f0 = self._pool.submit(_fwd_bwd, self.m0, self.dev0, x0, y0, l0)
        f1 = self._pool.submit(_fwd_bwd, self.m1, self.dev1, x1, y1, l1)
        loss0, loss1 = f0.result(), f1.result()

        if self.dev0.type == "cuda" and self.dev1.type == "cuda":
            ev1 = torch.cuda.Event()
            ev1.record(torch.cuda.current_stream(self.dev1))
            torch.cuda.current_stream(self.dev0).wait_event(ev1)

        n0 = float((y0 != -100).sum().item())
        n1 = float((y1 != -100).sum().item())
        ntot = max(1.0, n0 + n1)
        w0, w1 = n0 / ntot, n1 / ntot

        with torch.no_grad():
            for p0, p1 in zip(self._p0, self._p1):
                if p0.grad is not None and p1.grad is not None:
                    p0.grad.mul_(w0).add_(p1.grad.to(self.dev0, non_blocking=True), alpha=w1)
        if scaler is not None:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(self._p0, max_grad_norm)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(self._p0, max_grad_norm)
            opt.step()
        if lookahead is not None:
            lookahead.maybe_sync()
        self.sync_weights()
        return float(w0 * loss0.item() + w1 * loss1.item())

    def close(self):
        self._pool.shutdown(wait=False)


def wallclock_lr_scale(step: int, elapsed_s: float, wall_s: float, warmup_steps: int = 150, min_ratio: float = 0.10) -> float:
    if step <= warmup_steps:
        return max(0.05, float(step) / float(max(1, warmup_steps)))
    frac = min(1.0, max(0.0, elapsed_s / max(1e-6, wall_s)))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * frac))


def paired_bootstrap_stats(diffs, n_boot: int = 10000, seed: int = 2026):
    arr = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(arr)
    means = arr[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    return {
        "n": int(n), "mean": round(float(arr.mean()), 5),
        "ci95": [round(float(np.percentile(means, 2.5)), 5), round(float(np.percentile(means, 97.5)), 5)],
        "lcb95": round(float(np.percentile(means, 5.0)), 5),
    }


def paired_ppl_bootstrap(loss_a_blocks, loss_b_blocks, n_boot: int = 10000, seed: int = 2026):
    a, b = np.asarray(loss_a_blocks, dtype=np.float64), np.asarray(loss_b_blocks, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    d_ppl = np.exp(a[idx].mean(axis=1)) - np.exp(b[idx].mean(axis=1))
    return {
        "n_blocks": int(n), "delta_ppl": round(float(math.exp(a.mean()) - math.exp(b.mean())), 4),
        "delta_ppl_ci95": [round(float(np.percentile(d_ppl, 2.5)), 4), round(float(np.percentile(d_ppl, 97.5)), 4)],
        "delta_ppl_ucb95": round(float(np.percentile(d_ppl, 95.0)), 4),
    }


# =============================================================================
# STRICT 6-KERNEL MASKED BIDIRECTIONAL TRITON GPU PREFLIGHT (T4 sm_75)
# =============================================================================
TRITON_STATUS = {}
TRITON_FLAGS = {"softmax": False, "flash": False, "rmsnorm": False, "swiglu": False, "rope": False, "adamw": False}
FLASH_FASTER_T256 = False

print("=== GPU PREFLIGHT: 6-KERNEL MASKED BIDIRECTIONAL PROTEIN TRITON AUDIT (T4 sm_75) ===")
if HAS_TRITON:
    # 1. Padding-Masked Bidirectional Softmax (variable sequence lengths!)
    try:
        q = torch.randn(16, 8, 256, 64, device=dev0, dtype=torch.float16) * 0.5
        k, v, du = torch.randn_like(q) * 0.5, torch.randn_like(q) * 0.5, torch.randn_like(q) * 0.5
        lens = torch.randint(64, 257, (16,), device=dev0, dtype=torch.long)
        u_r, _, a_r = fused_masked_bidir_attn_fwd(q, k, v, lens, 0.125, False, False)
        u_t, _, a_t = fused_masked_bidir_attn_fwd(q, k, v, lens, 0.125, False, True)
        dq_r, dk_r, dv_r = fused_masked_bidir_attn_credit(q, k, v, u_r, du, lens, None, a_r, 0.125, False)
        dq_t, dk_t, dv_t = fused_masked_bidir_attn_credit(q, k, v, u_t, du, lens, None, a_t, 0.125, True)
        df = float((u_r.float() - u_t.float()).abs().max().item())
        dc = max(float((dq_r.float()-dq_t.float()).abs().max().item()), float((dk_r.float()-dk_t.float()).abs().max().item()))
        TRITON_FLAGS["softmax"] = (df < 2e-3 and dc < 3e-3)
        TRITON_STATUS["softmax"] = {"ok": TRITON_FLAGS["softmax"], "fwd_diff": round(df, 6), "cred_diff": round(dc, 6)}
        print(f"  [1. Triton Masked-Bidir Softmax] ok={TRITON_FLAGS['softmax']} | fwd={df:.2e} cred={dc:.2e}")
    except Exception as e:
        TRITON_STATUS["softmax"] = {"ok": False, "error": str(e)}; print("  [1. Softmax] FAILED:", e)

    # 2. Padding-Masked Bidirectional Triton Flash-Credit O(T)
    try:
        u_f, lse_f, _ = fused_masked_bidir_attn_fwd(q, k, v, lens, 0.125, True, True)
        dq_f, dk_f, dv_f = fused_masked_bidir_attn_credit(q, k, v, u_f, du, lens, lse_f, None, 0.125, True)
        eu = float((u_r.float() - u_f.float()).abs().max().item())
        eq = float((dq_r.float() - dq_f.float()).abs().max().item())
        ek = float((dk_r.float() - dk_f.float()).abs().max().item())
        ev = float((dv_r.float() - dv_f.float()).abs().max().item())
        torch.cuda.synchronize(dev0)
        t0 = time.perf_counter()
        for _ in range(15):
            u_, _, a_ = fused_masked_bidir_attn_fwd(q, k, v, lens, 0.125, False, True)
            fused_masked_bidir_attn_credit(q, k, v, u_, du, lens, None, a_, 0.125, True)
        torch.cuda.synchronize(dev0); ms_s = (time.perf_counter() - t0) * 1000.0 / 15.0
        t0 = time.perf_counter()
        for _ in range(15):
            u_, l_, _ = fused_masked_bidir_attn_fwd(q, k, v, lens, 0.125, True, True)
            fused_masked_bidir_attn_credit(q, k, v, u_, du, lens, l_, None, 0.125, True)
        torch.cuda.synchronize(dev0); ms_f = (time.perf_counter() - t0) * 1000.0 / 15.0
        ok_f = (eu < 5e-3 and eq < 6e-3 and ek < 6e-3 and ev < 6e-3)
        TRITON_FLAGS["flash"] = ok_f
        FLASH_FASTER_T256 = bool(ok_f and ms_f <= ms_s * 1.02)
        TRITON_STATUS["flash"] = {"ok": ok_f, "u_diff": round(eu, 5), "dq_diff": round(eq, 5), "dk_diff": round(ek, 5), "dv_diff": round(ev, 5), "t256_soft_ms": round(ms_s, 2), "t256_flash_ms": round(ms_f, 2)}
        print(f"  [2. Triton Masked-Bidir Flash  ] ok={ok_f} | diff(u/q/k/v)={eu:.1e}/{eq:.1e}/{ek:.1e}/{ev:.1e} | T=256 Soft={ms_s:.2f}ms vs Flash={ms_f:.2f}ms")
        del q, k, v, du, lens, u_r, a_r, u_t, a_t, dq_r, dk_r, dv_r, dq_t, dk_t, dv_t, u_f, lse_f, dq_f, dk_f, dv_f
    except Exception as e:
        TRITON_STATUS["flash"] = {"ok": False, "error": str(e)}; print("  [2. Flash] FAILED:", e)

    # 3. Triton RMSNorm
    try:
        x = torch.randn(32, 256, 512, device=dev0, dtype=torch.float16)
        dy = torch.randn_like(x) * 0.5
        g = torch.ones(512, device=dev0, dtype=torch.float32) * 1.1
        yr, irr = fused_rmsnorm_fwd(x, g, 1e-6, False); yt, irt = fused_rmsnorm_fwd(x, g, 1e-6, True)
        dxr, ggr = fused_rmsnorm_credit(dy, x, irr, g, False); dxt, ggt = fused_rmsnorm_credit(dy, x, irt, g, True)
        df = float((yr.float() - yt.float()).abs().max().item())
        dc = float((dxr.float() - dxt.float()).abs().max().item())
        TRITON_FLAGS["rmsnorm"] = (df < 3e-3 and dc < 5e-3)
        TRITON_STATUS["rmsnorm"] = {"ok": TRITON_FLAGS["rmsnorm"], "fwd_diff": round(df, 6), "dx_diff": round(dc, 6)}
        print(f"  [3. Triton RMSNorm             ] ok={TRITON_FLAGS['rmsnorm']} | fwd={df:.2e} dx={dc:.2e}")
        del x, dy, g, yr, irr, yt, irt, dxr, ggr, dxt, ggt
    except Exception as e:
        TRITON_STATUS["rmsnorm"] = {"ok": False, "error": str(e)}; print("  [3. RMSNorm] FAILED:", e)

    # 4. Triton SwiGLU
    try:
        gu = torch.randn(32, 256, 2560, device=dev0, dtype=torch.float16) * 0.5
        dh = torch.randn(32, 256, 1280, device=dev0, dtype=torch.float16) * 0.5
        df = float((fused_swiglu_fwd(gu, False).float() - fused_swiglu_fwd(gu, True).float()).abs().max().item())
        dc = float((fused_swiglu_credit(dh, gu, False).float() - fused_swiglu_credit(dh, gu, True).float()).abs().max().item())
        TRITON_FLAGS["swiglu"] = (df < 2e-3 and dc < 2e-3)
        TRITON_STATUS["swiglu"] = {"ok": TRITON_FLAGS["swiglu"], "fwd_diff": round(df, 6), "cred_diff": round(dc, 6)}
        print(f"  [4. Triton SwiGLU              ] ok={TRITON_FLAGS['swiglu']} | fwd={df:.2e} cred={dc:.2e}")
        del gu, dh
    except Exception as e:
        TRITON_STATUS["swiglu"] = {"ok": False, "error": str(e)}; print("  [4. SwiGLU] FAILED:", e)

    # 5. Triton 1D RoPE (vs exact FP32!)
    try:
        Qs = torch.randn(32, 8, 256, 64, device=dev0, dtype=torch.float16)
        rc, rs = build_rope_cache(256, 64, device=dev0, dtype=torch.float16)
        qr_fp32 = apply_rope(Qs.float(), rc.float(), rs.float())
        qr_tr = fused_rope_fwd(Qs, rc, rs, True)
        ef = float((qr_fp32 - qr_tr.float()).abs().max().item())
        o_tr = torch.empty(32, 256, 8, 64, device=dev0, dtype=torch.float16)
        o_fp32 = apply_rope_inverse(qr_tr.float(), rc.float(), rs.float()).transpose(1, 2)
        fused_rope_inv_into_btd(qr_tr, rc, rs, o_tr, True)
        ei = float((o_fp32 - o_tr.float()).abs().max().item())
        TRITON_FLAGS["rope"] = (ef <= 3e-3 and ei <= 3e-3)
        TRITON_STATUS["rope"] = {"ok": TRITON_FLAGS["rope"], "fwd_vs_fp32": round(ef, 6), "inv_vs_fp32": round(ei, 6)}
        print(f"  [5. Triton 1D RoPE             ] ok={TRITON_FLAGS['rope']} | fwd={ef:.2e} inv={ei:.2e}")
        del Qs, rc, rs, qr_fp32, qr_tr, o_tr, o_fp32
    except Exception as e:
        TRITON_STATUS["rope"] = {"ok": False, "error": str(e)}; print("  [5. RoPE] FAILED:", e)

    # 6. Triton Fused AdamW
    try:
        p1 = torch.randn(25, 512, device=dev0, dtype=torch.float32) * 0.02
        p2 = p1.clone(); g0 = torch.randn_like(p1) * 0.01
        o1, o2 = _FusedTritonAdamW(p1.shape, dev0), _FusedTritonAdamW(p2.shape, dev0)
        o1.step_fused(p1, g0, 2e-3, use_triton=False); o2.step_fused(p2, g0, 2e-3, use_triton=True)
        pd = float((p1 - p2).abs().max().item())
        TRITON_FLAGS["adamw"] = (pd < 1e-5)
        TRITON_STATUS["adamw"] = {"ok": TRITON_FLAGS["adamw"], "p_diff": round(pd, 8)}
        print(f"  [6. Triton Fused AdamW         ] ok={TRITON_FLAGS['adamw']} | p_diff={pd:.2e}")
        del p1, p2, g0, o1, o2
    except Exception as e:
        TRITON_STATUS["adamw"] = {"ok": False, "error": str(e)}; print("  [6. AdamW] FAILED:", e)

# End-to-End PWTPProtLM vs TorchProtLM variable-length parity + 0-autograd check on GPU!
_acfg = ProtConfig(vocab_size=33, max_seq_len=64, d_model=128, n_heads=4, d_ff=256, n_layers=2, group_size=64)
_sh = make_shared_prot_init(_acfg, seed=42)
_pt = TorchProtLM(_acfg, shared_init=_sh).to(dev0)
_pw = PWTPProtLM(_acfg, device=dev0, use_fp16=False, use_triton=False, shared_init=_sh)
_toks, _lens = collate_proteins([encode_protein("MQIFVKTLTGKTITLEVEPSDTIENVK"), encode_protein("MALWMRLLPLLALLALWG")], pad_to=32)
_x_in, _tgt = make_mlm_batch(_toks, _lens, mask_prob=0.25, rng=torch.Generator().manual_seed(42))
with torch.no_grad():
    _o_pt = _pt(_x_in.to(dev0), _lens.to(dev0))
    _o_pw = _pw.forward(_x_in.to(dev0), _lens.to(dev0))
    _fwd_diff = max(float((_o_pt[b, :n] - _o_pw[b, :n]).abs().max().item()) for b, n in enumerate(_lens.tolist()))
with torch.enable_grad():
    _l = _pw.train_batch(_x_in, _tgt, _lens, lr_scale=1.0)
_zero_ag = (not _l.requires_grad) and all((not t.requires_grad and t.grad is None) for t in [_pw.tok_emb, _pw.W_lm, _pw.norms, _pw.grp_qkv.W, _pw.grp_d.W])
print(f"[PREFLIGHT PASS] fwd_diff={_fwd_diff:.2e} | 0-autograd={_zero_ag} | Triton={TRITON_FLAGS}")
assert _fwd_diff < 1e-5 and _zero_ag
del _pt, _pw, _sh, _toks, _lens, _x_in, _tgt, _o_pt, _o_pw
reset_all_gpu_peaks()


def apply_prot_triton(model: PWTPProtLM, use_flash: bool | None = None) -> None:
    fp = model.use_fp16
    model.use_triton = bool(any(TRITON_FLAGS.values()) and fp)
    model.triton_softmax = bool(TRITON_FLAGS["softmax"] and fp)
    model.triton_rmsnorm = bool(TRITON_FLAGS["rmsnorm"] and fp)
    model.triton_swiglu = bool(TRITON_FLAGS["swiglu"] and fp)
    model.triton_rope = bool(TRITON_FLAGS["rope"] and fp)
    model.triton_adamw = bool(TRITON_FLAGS["adamw"] and fp)
    fl = FLASH_FASTER_T256 if use_flash is None else bool(use_flash)
    model.triton_flash_attn = bool(fl and TRITON_FLAGS["flash"] and fp and model.cfg.d_head in (32, 64, 128))"""
        ),
        _code(
            """# Cell 4: Load Real Natural Protein Corpora (UniRef50 + Official PDB CB513/TS115/CASP12 + DeepLoc)
from datasets import load_dataset

T_TRAIN = 256
N_UNIREF_TOTAL = 80_000
N_UNIREF_VAL = 2_000

t0 = time.perf_counter()
uniref_seqs: list[str] = []
PRETRAIN_SOURCE = "ConvergeBio/uniref50"
try:
    ds_u = load_dataset("ConvergeBio/uniref50", split="train", streaming=True)
    for row in ds_u:
        s = row.get("sequence", "")
        if s and 32 <= len(s) <= 1024:
            uniref_seqs.append(s.strip().upper())
            if len(uniref_seqs) >= N_UNIREF_TOTAL:
                break
except Exception as e_u:
    print(f"UniRef50 streaming failed ({str(e_u)[:100]}); falling back to NetSurfP + DeepLoc sequences...")
    PRETRAIN_SOURCE = "NetSurfP+DeepLoc fallback"

# Load Official PDB Secondary Structure (Q3: H/E/C) Benchmarks!
ds_ss = load_dataset("lamm-mit/protein-secondary-structure-netsurfp")
SS_MAP = {"H": 0, "E": 1, "C": 2}

def _parse_ss_split(split_ds, max_items: int | None = None):
    out = []
    for row in split_ds:
        s, lbl = row["sequence"].strip().upper(), row["labels"].strip().upper()
        if len(s) == len(lbl) and len(s) >= 16:
            out.append((s, [SS_MAP.get(ch, -100) for ch in lbl]))
            if max_items is not None and len(out) >= max_items:
                break
    return out

ss_train = _parse_ss_split(ds_ss["train"], max_items=6000)
ss_val = _parse_ss_split(ds_ss["validation"])
ss_cb513 = _parse_ss_split(ds_ss["cb513"])
ss_ts115 = _parse_ss_split(ds_ss["ts115"])
ss_casp12 = _parse_ss_split(ds_ss["casp12"])
print(f"PDB Secondary Structure Q3 ready: train={len(ss_train)} | val={len(ss_val)} | CB513={len(ss_cb513)} | TS115={len(ss_ts115)} | CASP12={len(ss_casp12)}")

# Load Official DeepLoc (10-class Subcellular Localization + Membrane vs Soluble)!
ds_dl = load_dataset("proteinea/deeploc")
loc_labels = sorted({row["loc"] for row in ds_dl["train"]})
LOC_TO_ID = {k: i for i, k in enumerate(loc_labels)}
MEM_TO_ID = {"S": 0, "M": 1}

def _parse_dl(split_ds, max_items: int | None = None):
    out = []
    for row in split_ds:
        s = row["input"].strip().upper().replace(" ", "")
        if len(s) >= 16 and row["loc"] in LOC_TO_ID:
            mem_y = MEM_TO_ID.get(str(row["membrane"]).strip().upper(), -1)
            out.append((s, LOC_TO_ID[row["loc"]], mem_y))
            if max_items is not None and len(out) >= max_items:
                break
    return out

dl_train = _parse_dl(ds_dl["train"], max_items=6000)
dl_test = _parse_dl(ds_dl["test"])
print(f"DeepLoc ready: train={len(dl_train)} | test={len(dl_test)} | {len(loc_labels)} compartments: {loc_labels}")

if len(uniref_seqs) < 10_000:
    uniref_seqs = [s for s, _ in ss_train] + [s for s, _, _ in dl_train]
    N_UNIREF_VAL = min(1000, len(uniref_seqs) // 10)

# Deterministic split of UniRef50 into train + held-out validation proteins
rng_sp = np.random.default_rng(42)
perm_u = rng_sp.permutation(len(uniref_seqs))
val_seqs = [uniref_seqs[i] for i in perm_u[:N_UNIREF_VAL]]
train_seqs = [uniref_seqs[i] for i in perm_u[N_UNIREF_VAL:]]
tot_aa_tr = sum(min(len(s), T_TRAIN - 2) for s in train_seqs)
print(f"Pretraining Corpus ({PRETRAIN_SOURCE}) ready in {time.perf_counter()-t0:.1f}s | train={len(train_seqs):,} seqs (~{tot_aa_tr:,} aa) | val={len(val_seqs):,} seqs")


def sample_prot_batch(seqs: list[str], batch_size: int, max_len: int, rng: torch.Generator, mask_prob: float = 0.15):
    idx = torch.randint(0, len(seqs), (batch_size,), generator=rng).tolist()
    enc = []
    max_res = max_len - 2
    for i in idx:
        s = seqs[i]
        if len(s) > max_res:
            st = int(torch.randint(0, len(s) - max_res + 1, (1,), generator=rng).item())
            s = s[st : st + max_res]
        enc.append(encode_protein(s, max_len=max_len, add_special=True))
    toks, lens = collate_proteins(enc, pad_to=max_len)
    x_in, tgt = make_mlm_batch(toks, lens, mask_prob=mask_prob, rng=rng)
    return x_in, tgt, lens


# Pre-build fixed deterministic held-out validation batches (32 x 64 = 2,048 unseen UniRef50 proteins!)
_val_rng = torch.Generator().manual_seed(9999)
VAL_BATCHES = [sample_prot_batch(val_seqs, 64, T_TRAIN, _val_rng, mask_prob=0.15) for _ in range(32)]


@torch.no_grad()
def eval_fixed_uniref_val(model, is_pwtp: bool, n_batches: int = 32, return_blocks: bool = False):
    losses, accs = [], []
    for x_in, tgt, lens in VAL_BATCHES[:n_batches]:
        if is_pwtp:
            l, a = model.eval_mlm_loss(x_in, tgt, lens)
        else:
            x_d, t_d, l_d = x_in.to(dev0), tgt.to(dev0), lens.to(dev0)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(x_d, l_d).float()
            valid = t_d != -100
            lf, tf = logits[valid], t_d[valid]
            l = float(F.cross_entropy(lf, tf).item())
            a = float((lf.argmax(dim=-1) == tf).float().mean().item())
        losses.append(l)
        accs.append(a * 100.0)
    mean_l = sum(losses) / len(losses)
    out = {"loss": round(mean_l, 5), "ppl": round(math.exp(min(20.0, mean_l)), 3), "acc": round(sum(accs) / len(accs), 2)}
    if return_blocks:
        out["block_losses"] = [round(v, 5) for v in losses]
        out["block_accs"] = [round(v, 3) for v in accs]
    return out"""
        ),
        _code(
            """# Cell 5: EXPERIMENT 0 — 36.2M PWTP-Prot-35M GPU Micro-Profiler (1x T4, B=32, T=256 = 8,192 residues/step)
cfg_prot = ProtConfig(
    vocab_size=33, max_seq_len=1024, d_model=512, n_heads=8,
    d_ff=1280, n_layers=12, group_size=128,
)
B_PROF = 32
sh_prof = make_shared_prot_init(cfg_prot, seed=42)
N_WARM, N_PROF = 4, 20

print(f"=== EXP 0: 36.2M PWTP-Prot-35M GPU MICRO-PROFILER (B={B_PROF}, T={T_TRAIN}, 1x T4) ===")
exp0_rows = []


def bench_pwtp_prot(label: str, use_flash: bool):
    reset_all_gpu_peaks()
    m = PWTPProtLM(cfg_prot, seed=42, device=dev0, use_fp16=True, use_flash_attn=use_flash, shared_init=sh_prof)
    apply_prot_triton(m, use_flash=use_flash)
    rng = torch.Generator().manual_seed(123)
    for _ in range(N_WARM):
        x, y, l = sample_prot_batch(train_seqs, B_PROF, T_TRAIN, rng)
        m.train_batch(x, y, l, lr_scale=0.1)
    torch.cuda.synchronize(dev0)
    t0 = time.perf_counter()
    for _ in range(N_PROF):
        x, y, l = sample_prot_batch(train_seqs, B_PROF, T_TRAIN, rng)
        m.train_batch(x, y, l, lr_scale=0.5)
    torch.cuda.synchronize(dev0)
    dt = time.perf_counter() - t0
    ms = 1000.0 * dt / N_PROF
    res_s = (N_PROF * B_PROF * T_TRAIN) / dt
    vram = torch.cuda.max_memory_allocated(dev0) / (1024 ** 2)
    params = m.param_count()
    del m; reset_all_gpu_peaks()
    row = {"label": label, "params": params, "ms_per_step": round(ms, 2), "res_per_sec": round(res_s, 0), "peak_vram_mb": round(vram, 1)}
    print(f"  {label:46s} | {ms:6.2f} ms/st | {res_s:9,.0f} res/s | VRAM={vram:5.0f} MB")
    return row


def bench_torch_prot(label: str, opt_kind: str):
    reset_all_gpu_peaks()
    m = TorchProtLM(cfg_prot, shared_init=sh_prof).to(dev0)
    opt = make_fast_adamw(m.parameters(), lr=1.0e-3) if opt_kind == "adamw" else OfficialGPUMuonFastProt(m, lr_muon=0.015, lr_adam=0.002)
    la, scaler = TorchLookahead(m, k=6, alpha=0.5), torch.amp.GradScaler("cuda")
    rng = torch.Generator().manual_seed(123)
    for _ in range(N_WARM):
        x, y, l = sample_prot_batch(train_seqs, B_PROF, T_TRAIN, rng)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = F.cross_entropy(m(x.to(dev0), l.to(dev0)).float().view(-1, 33), y.to(dev0).view(-1), ignore_index=-100)
        scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); scaler.step(opt); scaler.update(); la.maybe_sync()
    torch.cuda.synchronize(dev0)
    t0 = time.perf_counter()
    for _ in range(N_PROF):
        x, y, l = sample_prot_batch(train_seqs, B_PROF, T_TRAIN, rng)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = F.cross_entropy(m(x.to(dev0), l.to(dev0)).float().view(-1, 33), y.to(dev0).view(-1), ignore_index=-100)
        scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); scaler.step(opt); scaler.update(); la.maybe_sync()
    torch.cuda.synchronize(dev0)
    dt = time.perf_counter() - t0
    ms = 1000.0 * dt / N_PROF
    res_s = (N_PROF * B_PROF * T_TRAIN) / dt
    vram = torch.cuda.max_memory_allocated(dev0) / (1024 ** 2)
    params = sum(p.numel() for p in m.parameters())
    del m, opt, la, scaler; reset_all_gpu_peaks()
    row = {"label": label, "params": params, "ms_per_step": round(ms, 2), "res_per_sec": round(res_s, 0), "peak_vram_mb": round(vram, 1)}
    print(f"  {label:46s} | {ms:6.2f} ms/st | {res_s:9,.0f} res/s | VRAM={vram:5.0f} MB")
    return row


r_soft = bench_pwtp_prot("0-BP PWTP-Prot-35M (Masked Bidir Softmax)", False)
exp0_rows.append(r_soft)
r_flash = None
if TRITON_FLAGS["flash"]:
    r_flash = bench_pwtp_prot("0-BP PWTP-Prot-35M (Masked Bidir Flash)", True)
    exp0_rows.append(r_flash)
exp0_rows.append(bench_torch_prot("Backprop AdamW (Fused + PyTorch SDPA)", "adamw"))
exp0_rows.append(bench_torch_prot("Backprop Muon-5NS (Batched + PyTorch SDPA)", "muon"))

USE_FLASH_T256 = bool(r_flash is not None and r_flash["ms_per_step"] <= r_soft["ms_per_step"])
print(f"Selected T=256 mode: {'Masked Bidir Flash' if USE_FLASH_T256 else 'Masked Bidir Softmax'} (Flash ALWAYS enabled for T=1,024!)")
del sh_prof; reset_all_gpu_peaks()
Path("/kaggle/working/pwtp_v010_ckpt_exp0.json").write_text(json.dumps({"triton_status": TRITON_STATUS, "exp0": exp0_rows}, indent=2), encoding="utf-8")"""
        ),
        _code(
            """# Cell 6: EXP 1 (UniRef50 Equal-600s 2x T4 Showdown) + EXP 2 Embedding Extraction (BLOSUM62, CB513/TS115/CASP12 Q3, DeepLoc, 1UBQ DMS!)

B_GLOBAL_PROT = 64 if use_2gpu else 32
WALL_PROT_S = 600.0  # 10.0 minutes per arm on 2x T4 (~2,200-3,500 steps = ~36M-57M amino acids!)
CKPT_STEPS_PROT = {250, 500, 1000, 1500, 2000, 2500, 3000}

sh_prot = make_shared_prot_init(cfg_prot, seed=42)
exp1_arms = {}
exp1_blocks = {}
DOWNSTREAM_RESULTS = {}
BLOSUM_SIMS = {}
UBIQ_DMS_RESULT = None


# --- Closed-Form Zero-Backprop Linear Probe Helpers (Exact Analytic Ridge Regression!) ---
@torch.no_grad()
def extract_ss_xy(model, items: list[tuple[str, list[int]]], is_pwtp: bool, max_len: int = 256, batch_size: int = 64):
    xs, ys = [], []
    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
        seqs = [s[: max_len - 2] for s, _ in chunk]
        lbls = [lb[: max_len - 2] for _, lb in chunk]
        toks, lens = collate_proteins([encode_protein(s, max_len=max_len) for s in seqs], pad_to=None)
        if is_pwtp:
            emb, _ = model.encode(toks, lens)
        else:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                emb, _ = model.encode(toks, lens)
        emb_cpu = emb.float().cpu()
        for b, lb in enumerate(lbls):
            n_res = len(lb)
            h_res = emb_cpu[b, 1 : 1 + n_res]  # skip <cls>
            y_t = torch.tensor(lb, dtype=torch.long)
            ok = y_t >= 0
            if bool(ok.any().item()):
                xs.append(h_res[ok])
                ys.append(y_t[ok])
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


@torch.no_grad()
def extract_dl_xy(model, items: list[tuple[str, int, int]], is_pwtp: bool, max_len: int = 256, batch_size: int = 64):
    xs, y_loc, y_mem = [], [], []
    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
        toks, lens = collate_proteins([encode_protein(s, max_len=max_len) for s, _, _ in chunk], pad_to=None)
        if is_pwtp:
            _, pooled = model.encode(toks, lens)
        else:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                _, pooled = model.encode(toks, lens)
        xs.append(pooled.float().cpu())
        y_loc.extend([yl for _, yl, _ in chunk])
        y_mem.extend([ym for _, _, ym in chunk])
    return torch.cat(xs, dim=0), torch.tensor(y_loc, dtype=torch.long), torch.tensor(y_mem, dtype=torch.long)


@torch.no_grad()
def fit_eval_ridge_probe(X_tr: torch.Tensor, y_tr: torch.Tensor, eval_sets: dict[str, tuple[torch.Tensor, torch.Tensor]], n_classes: int, val_key: str | None = None):
    \"\"\"Chunked exact closed-form Ridge probe (X^T X + lam I)^{-1} X^T Y on GPU (<150 MB VRAM, 0 backprop!).\"\"\"
    mean = X_tr.mean(dim=0, keepdim=True)
    std = X_tr.std(dim=0, keepdim=True).clamp(min=1e-5)
    D1 = X_tr.shape[1] + 1
    XtX = torch.zeros((D1, D1), device=dev0, dtype=torch.float64)
    XtY = torch.zeros((D1, n_classes), device=dev0, dtype=torch.float64)
    chunk_sz = 65536
    for i in range(0, len(X_tr), chunk_sz):
        Xc = ((X_tr[i : i + chunk_sz] - mean) / std).to(dev0, dtype=torch.float32)
        Xc = torch.cat([Xc, torch.ones((Xc.shape[0], 1), device=dev0, dtype=torch.float32)], dim=1).double()
        Yc = F.one_hot(y_tr[i : i + chunk_sz].to(dev0), num_classes=n_classes).double()
        XtX.add_(Xc.T @ Xc)
        XtY.add_(Xc.T @ Yc)

    eye = torch.eye(D1, device=dev0, dtype=torch.float64)
    eye[-1, -1] = 0.0

    def _eval_acc(W_f32: torch.Tensor, Xe: torch.Tensor, ye: torch.Tensor) -> float:
        correct = 0
        for i in range(0, len(Xe), chunk_sz):
            Xc = ((Xe[i : i + chunk_sz] - mean) / std).to(dev0, dtype=torch.float32)
            Xc = torch.cat([Xc, torch.ones((Xc.shape[0], 1), device=dev0, dtype=torch.float32)], dim=1)
            preds = (Xc @ W_f32).argmax(dim=-1)
            correct += int((preds == ye[i : i + chunk_sz].to(dev0)).sum().item())
        return 100.0 * correct / max(1, len(Xe))

    lams = [1.0, 10.0, 100.0, 1000.0, 5000.0]
    best_lam, best_W, best_v = lams[2], None, -1.0
    if val_key is not None and val_key in eval_sets:
        Xv, yv = eval_sets[val_key]
        for lam in lams:
            W = torch.linalg.solve(XtX + lam * eye, XtY).float()
            acc = _eval_acc(W, Xv, yv)
            if acc > best_v:
                best_v, best_lam, best_W = acc, lam, W
    else:
        best_W = torch.linalg.solve(XtX + 100.0 * eye, XtY).float()
        best_lam = 100.0

    out = {"best_lam": best_lam}
    for name, (Xe, ye) in eval_sets.items():
        out[name] = round(_eval_acc(best_W, Xe, ye), 2)
    return out


@torch.no_grad()
def evaluate_all_downstream(arm_key: str, model, is_pwtp: bool):
    t_d = time.perf_counter()
    # 1. BLOSUM62 correlation on 20 canonical AA token embeddings
    emb_w = model.tok_emb[AA_START_ID:AA_END_ID].detach().cpu().float() if is_pwtp else model.tok_emb.weight[AA_START_ID:AA_END_ID].detach().cpu().float()
    E_n = F.normalize(emb_w, dim=-1)
    sim = (E_n @ E_n.T).numpy()
    blos = get_blosum62_canonical().numpy()
    iu = np.triu_indices(20, k=1)
    r_p, p_p = scipy_stats.pearsonr(sim[iu], blos[iu])
    rho_s, p_s = scipy_stats.spearmanr(sim[iu], blos[iu])
    BLOSUM_SIMS[arm_key] = sim

    # 2. PDB Secondary Structure Q3 (NetSurfP train -> tune on val -> evaluate CB513, TS115, CASP12!)
    X_ss_tr, y_ss_tr = extract_ss_xy(model, ss_train, is_pwtp)
    X_ss_va, y_ss_va = extract_ss_xy(model, ss_val, is_pwtp)
    X_cb, y_cb = extract_ss_xy(model, ss_cb513, is_pwtp)
    X_ts, y_ts = extract_ss_xy(model, ss_ts115, is_pwtp)
    X_ca, y_ca = extract_ss_xy(model, ss_casp12, is_pwtp)
    q3_res = fit_eval_ridge_probe(
        X_ss_tr, y_ss_tr,
        {"val": (X_ss_va, y_ss_va), "cb513": (X_cb, y_cb), "ts115": (X_ts, y_ts), "casp12": (X_ca, y_ca)},
        n_classes=3, val_key="val",
    )

    # 3. DeepLoc Subcellular Localization (10-class) & Membrane vs Soluble
    X_dl_tr, yl_tr, ym_tr = extract_dl_xy(model, dl_train, is_pwtp)
    X_dl_te, yl_te, ym_te = extract_dl_xy(model, dl_test, is_pwtp)
    # Use 10% internal split of dl_train ONLY for lambda selection
    n_va_dl = max(200, len(X_dl_tr) // 10)
    loc_probe = fit_eval_ridge_probe(
        X_dl_tr[n_va_dl:], yl_tr[n_va_dl:],
        {"val": (X_dl_tr[:n_va_dl], yl_tr[:n_va_dl]), "test_10cls": (X_dl_te, yl_te)},
        n_classes=len(loc_labels), val_key="val",
    )
    ok_m_tr, ok_m_te = (ym_tr >= 0), (ym_te >= 0)
    Xm_tr, ymm_tr = X_dl_tr[ok_m_tr], ym_tr[ok_m_tr]
    Xm_te, ymm_te = X_dl_te[ok_m_te], ym_te[ok_m_te]
    n_va_m = max(150, len(Xm_tr) // 10)
    mem_probe = fit_eval_ridge_probe(
        Xm_tr[n_va_m:], ymm_tr[n_va_m:],
        {"val": (Xm_tr[:n_va_m], ymm_tr[:n_va_m]), "test_mem": (Xm_te, ymm_te)},
        n_classes=2, val_key="val",
    )

    res = {
        "blosum62": {"pearson_r": round(float(r_p), 4), "spearman_rho": round(float(rho_s), 4), "p_spearman": float(f"{p_s:.2e}")},
        "pdb_q3": q3_res,
        "deeploc_10cls_acc": loc_probe["test_10cls"],
        "deeploc_membrane_acc": mem_probe["test_mem"],
        "probe_time_s": round(time.perf_counter() - t_d, 1),
    }
    DOWNSTREAM_RESULTS[arm_key] = res
    print(
        f"    -> [BIOLOGY {arm_key:11s}] BLOSUM62 rho={res['blosum62']['spearman_rho']:+.3f} (r={res['blosum62']['pearson_r']:+.3f}) | "
        f"Q3 CB513={q3_res['cb513']:.2f}% TS115={q3_res['ts115']:.2f}% CASP12={q3_res['casp12']:.2f}% | "
        f"DeepLoc 10-cls={res['deeploc_10cls_acc']:.2f}% Mem={res['deeploc_membrane_acc']:.2f}% ({res['probe_time_s']}s)"
    )
    return res


# Evaluate Untrained Shared-Init Control FIRST (shows exact gain from pretraining!)
print("=== BASELINE: UNTRAINED SHARED-INIT CONTROL (0 STEPS) ===")
_m_rand = PWTPProtLM(cfg_prot, seed=42, device=dev0, use_fp16=True, use_flash_attn=False, shared_init=sh_prot)
apply_prot_triton(_m_rand, use_flash=False)
evaluate_all_downstream("random_init", _m_rand, is_pwtp=True)
del _m_rand; reset_all_gpu_peaks()

print(f"\\n=== EXP 1: UNIREF50 36.2M EQUAL-WALL-CLOCK SHOWDOWN ({WALL_PROT_S:.0f}s/arm, B_global={B_GLOBAL_PROT}, T={T_TRAIN}, 2x T4={use_2gpu}) ===")

# --- ARM 1: 0-BP PWTP-Prot-35M v0.10.0 ---
def _mk_pwtp_prot():
    m = PWTPProtLM(
        cfg_prot, seed=42, device=dev0, use_fp16=True, use_flash_attn=USE_FLASH_T256,
        lr=0.015, lr_embed=0.002, momentum=0.95, weight_decay=0.01,
        rank=32, lam_woodbury=1.0, cos_target=0.940, cos_cap=0.955,
        polar_mode="pe_4ns", use_woodbury=True, sketch_every=24, inv_refresh=8, chol_refresh=48,
        hs_steps=1, lookahead_k=6, lookahead_alpha=0.5, shared_init=sh_prot,
    )
    apply_prot_triton(m, use_flash=USE_FLASH_T256)
    return m

# Measure 1x vs 2x T4 scaling on throwaway warmup
mw = _mk_pwtp_prot(); rng_sc = torch.Generator().manual_seed(555)
for _ in range(3):
    x, y, l = sample_prot_batch(train_seqs, 32, T_TRAIN, rng_sc)
    mw.train_batch(x, y, l, lr_scale=0.01)
torch.cuda.synchronize(dev0); t1 = time.perf_counter()
for _ in range(10):
    x, y, l = sample_prot_batch(train_seqs, 32, T_TRAIN, rng_sc)
    mw.train_batch(x, y, l, lr_scale=0.01)
torch.cuda.synchronize(dev0)
res_1g = (10 * 32 * T_TRAIN) / (time.perf_counter() - t1)

res_2g = res_1g
if use_2gpu:
    dpw = DataParallelPWTPProt2GPU(mw, secondary_device="cuda:1")
    for _ in range(3):
        x, y, l = sample_prot_batch(train_seqs, B_GLOBAL_PROT, T_TRAIN, rng_sc)
        dpw.train_batch(x, y, l, lr_scale=0.01)
    torch.cuda.synchronize(); t2 = time.perf_counter()
    for _ in range(10):
        x, y, l = sample_prot_batch(train_seqs, B_GLOBAL_PROT, T_TRAIN, rng_sc)
        dpw.train_batch(x, y, l, lr_scale=0.01)
    torch.cuda.synchronize()
    res_2g = (10 * B_GLOBAL_PROT * T_TRAIN) / (time.perf_counter() - t2)
    dpw.close(); del dpw
del mw; reset_all_gpu_peaks()

m_pw = _mk_pwtp_prot()
dp_pw = DataParallelPWTPProt2GPU(m_pw, secondary_device="cuda:1") if use_2gpu else None
rng_run = torch.Generator().manual_seed(2026)
hist_pw, train_s, it_pw, max_cos = [], 0.0, 0, 0.0

while train_s < WALL_PROT_S:
    it_pw += 1
    sc = wallclock_lr_scale(m_pw.step_count + 1, train_s, WALL_PROT_S, warmup_steps=150)
    x, y, l = sample_prot_batch(train_seqs, B_GLOBAL_PROT, T_TRAIN, rng_run)
    torch.cuda.synchronize(); ts = time.perf_counter()
    if dp_pw is not None:
        dp_pw.train_batch(x, y, l, lr_scale=sc)
    else:
        m_pw.train_batch(x, y, l, lr_scale=sc)
    torch.cuda.synchronize(); train_s += time.perf_counter() - ts
    if it_pw in CKPT_STEPS_PROT:
        vm = eval_fixed_uniref_val(m_pw, is_pwtp=True, n_batches=16)
        ci = m_pw.mean_credit_cosine()
        max_cos = max(max_cos, ci["all_max"])
        hist_pw.append({"step": m_pw.step_count, "elapsed_s": round(train_s, 1), **vm, "cos_mean": round(ci["blocks_mean"], 4), "cos_max": round(ci["all_max"], 4), "skip": m_pw.skipped_overflow_steps})
        print(f"  [UniRef50 0-BP PWTP-Prot] st={m_pw.step_count:5d} | t={train_s:5.1f}s | PPL={vm['ppl']:6.3f} ({vm['acc']:5.2f}%) | cos_blk={ci['blocks_mean']:.4f} all_max={ci['all_max']:.4f} skip={m_pw.skipped_overflow_steps}")

if dp_pw is not None:
    dp_pw.close(); del dp_pw
peaks_pw = read_all_gpu_peaks()
fin_vm_pw = eval_fixed_uniref_val(m_pw, is_pwtp=True, n_batches=32, return_blocks=True)
ci_end = m_pw.mean_credit_cosine()
max_cos = max(max_cos, ci_end["all_max"])
exp1_blocks["pwtp_v010"] = (fin_vm_pw.pop("block_losses"), fin_vm_pw.pop("block_accs"))

# Run ALL Real Biological Transfer Benchmarks + Human Ubiquitin (1UBQ) Deep Mutational Scanning!
bio_pw = evaluate_all_downstream("pwtp_v010", m_pw, is_pwtp=True)
UBIQ_1UBQ_SEQ = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
UBIQ_DMS_RESULT = m_pw.deep_mutational_scan(UBIQ_1UBQ_SEQ, batch_size=32)
ubiq_mask_demo = m_pw.predict_masked("MQIFVK_LTGKTIT_EVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG")
print(f"    -> [1UBQ Ubiquitin 0-BP DMS] Pseudo-PPL = {UBIQ_DMS_RESULT['pseudo_perplexity']:.3f} | Masked sites (T7, L15) top-1: {[(p['residue_index_1based'], p['top_predictions'][0]) for p in ubiq_mask_demo]}")

ckpt_prot_path = Path("/kaggle/working/pwtp_prot_35m_uniref50_0bp.pt")
m_pw.save_checkpoint(ckpt_prot_path, extra_meta={
    "dataset": PRETRAIN_SOURCE, "mlm_ppl": fin_vm_pw["ppl"], "mlm_acc": fin_vm_pw["acc"],
    "train_wall_s": round(train_s, 1), "steps": m_pw.step_count, "max_all_cos": round(max_cos, 4),
    "biology": bio_pw, "ubiquitin_1ubq_ppl": UBIQ_DMS_RESULT["pseudo_perplexity"],
})
print(f"  Saved downloadable 0-BP Protein checkpoint -> {ckpt_prot_path.name} ({ckpt_prot_path.stat().st_size/1e6:.1f} MB)")

exp1_arms["pwtp_v010"] = {
    "arm": "0-BP PWTP-Prot-35M v0.10.0 (2x T4)", "params": m_pw.param_count(), "steps": m_pw.step_count,
    "residues_seen": m_pw.step_count * B_GLOBAL_PROT * T_TRAIN, "train_wall_s": round(train_s, 2),
    "ms_per_step": round(1000.0 * train_s / max(1, m_pw.step_count), 2),
    "res_per_sec_1gpu": round(res_1g, 0), "res_per_sec_2gpu": round(res_2g, 0),
    "gpu_scaling_x": round(res_2g / max(1e-6, res_1g), 2), "peak_vram": peaks_pw,
    "final_val": fin_vm_pw, "credit_cosine_end": {k: round(v, 4) for k, v in ci_end.items()},
    "max_all_cos_observed": round(max_cos, 4), "cos_cap_0975_passed": bool(max_cos <= 0.975),
    "skipped_overflow_steps": m_pw.skipped_overflow_steps, "checkpoint": ckpt_prot_path.name,
    "history": hist_pw,
}
del m_pw; reset_all_gpu_peaks()

# --- ARMS 2 & 3: Fair Fast Backprop Baselines (Muon-5NS & AdamW + Lookahead) ---
for opt_kind in ["muon", "adamw"]:
    mw = TorchProtLM(cfg_prot, shared_init=sh_prot).to(dev0)
    ow = make_fast_adamw(mw.parameters(), lr=1.0e-3) if opt_kind == "adamw" else OfficialGPUMuonFastProt(mw, lr_muon=0.015, lr_adam=0.002)
    sw, rng_sc = torch.amp.GradScaler("cuda"), torch.Generator().manual_seed(555)
    for _ in range(3):
        x, y, l = sample_prot_batch(train_seqs, 32, T_TRAIN, rng_sc)
        ow.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16): lw = F.cross_entropy(mw(x.to(dev0), l.to(dev0)).float().view(-1, 33), y.to(dev0).view(-1), ignore_index=-100)
        sw.scale(lw).backward(); sw.step(ow); sw.update()
    torch.cuda.synchronize(dev0); t1 = time.perf_counter()
    for _ in range(10):
        x, y, l = sample_prot_batch(train_seqs, 32, T_TRAIN, rng_sc)
        ow.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16): lw = F.cross_entropy(mw(x.to(dev0), l.to(dev0)).float().view(-1, 33), y.to(dev0).view(-1), ignore_index=-100)
        sw.scale(lw).backward(); sw.unscale_(ow); torch.nn.utils.clip_grad_norm_(mw.parameters(), 1.0); sw.step(ow); sw.update()
    torch.cuda.synchronize(dev0)
    res_1g = (10 * 32 * T_TRAIN) / (time.perf_counter() - t1)

    res_2g = res_1g
    if use_2gpu:
        dpw = DataParallelTorchProt2GPU(mw, secondary_device="cuda:1", use_amp=True)
        for _ in range(3):
            x, y, l = sample_prot_batch(train_seqs, B_GLOBAL_PROT, T_TRAIN, rng_sc)
            dpw.train_batch(x, y, l, ow, sw)
        torch.cuda.synchronize(); t2 = time.perf_counter()
        for _ in range(10):
            x, y, l = sample_prot_batch(train_seqs, B_GLOBAL_PROT, T_TRAIN, rng_sc)
            dpw.train_batch(x, y, l, ow, sw)
        torch.cuda.synchronize()
        res_2g = (10 * B_GLOBAL_PROT * T_TRAIN) / (time.perf_counter() - t2)
        dpw.close(); del dpw
    del mw, ow, sw; reset_all_gpu_peaks()

    m = TorchProtLM(cfg_prot, shared_init=sh_prot).to(dev0)
    if opt_kind == "adamw":
        opt = make_fast_adamw(m.parameters(), lr=1.0e-3)
        arm_lbl = "Backprop-AdamW(Fused+SDPA)+LA (2x T4)"
    else:
        opt = OfficialGPUMuonFastProt(m, lr_muon=0.015, lr_adam=0.002, momentum=0.95, weight_decay=0.01, ns_steps=5)
        arm_lbl = "Backprop-Muon5NS(Batched+SDPA)+LA (2x T4)"
    la, scaler = TorchLookahead(m, k=6, alpha=0.5), torch.amp.GradScaler("cuda")
    dp = DataParallelTorchProt2GPU(m, secondary_device="cuda:1", use_amp=True) if use_2gpu else None

    rng_run = torch.Generator().manual_seed(2026)
    hist, train_s, st = [], 0.0, 0
    while train_s < WALL_PROT_S:
        st += 1
        sc = wallclock_lr_scale(st, train_s, WALL_PROT_S, warmup_steps=150)
        if opt_kind == "adamw":
            for pg in opt.param_groups: pg["lr"] = 1.0e-3 * sc
        else:
            opt.set_lr_scale(sc)
        x, y, l = sample_prot_batch(train_seqs, B_GLOBAL_PROT, T_TRAIN, rng_run)
        torch.cuda.synchronize(); ts = time.perf_counter()
        if dp is not None:
            dp.train_batch(x, y, l, opt, scaler, lookahead=la, max_grad_norm=1.0)
        else:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(m(x.to(dev0), l.to(dev0)).float().view(-1, 33), y.to(dev0).view(-1), ignore_index=-100)
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt); scaler.update(); la.maybe_sync()
        torch.cuda.synchronize(); train_s += time.perf_counter() - ts
        if st in CKPT_STEPS_PROT:
            vm = eval_fixed_uniref_val(m, is_pwtp=False, n_batches=16)
            hist.append({"step": st, "elapsed_s": round(train_s, 1), **vm})
            print(f"  [UniRef50 BP-{opt_kind.upper():5s}] st={st:5d} | t={train_s:5.1f}s | PPL={vm['ppl']:6.3f} ({vm['acc']:5.2f}%)")

    if dp is not None:
        dp.close(); del dp
    peaks = read_all_gpu_peaks()
    fin_vm = eval_fixed_uniref_val(m, is_pwtp=False, n_batches=32, return_blocks=True)
    exp1_blocks[f"{opt_kind}_fast"] = (fin_vm.pop("block_losses"), fin_vm.pop("block_accs"))
    evaluate_all_downstream(f"{opt_kind}_fast", m, is_pwtp=False)

    exp1_arms[f"{opt_kind}_fast"] = {
        "arm": arm_lbl, "params": sum(p.numel() for p in m.parameters()), "steps": st,
        "residues_seen": st * B_GLOBAL_PROT * T_TRAIN, "train_wall_s": round(train_s, 2),
        "ms_per_step": round(1000.0 * train_s / max(1, st), 2),
        "res_per_sec_1gpu": round(res_1g, 0), "res_per_sec_2gpu": round(res_2g, 0),
        "gpu_scaling_x": round(res_2g / max(1e-6, res_1g), 2), "peak_vram": peaks,
        "final_val": fin_vm, "history": hist,
    }
    del m, opt, la, scaler; reset_all_gpu_peaks()

del sh_prot; reset_all_gpu_peaks()

exp1_paired = {
    "pwtp_vs_muon_fast": {
        "block_bootstrap_ppl": paired_ppl_bootstrap(exp1_blocks["pwtp_v010"][0], exp1_blocks["muon_fast"][0]),
        "block_bootstrap_acc_pp": paired_bootstrap_stats([a - b for a, b in zip(exp1_blocks["pwtp_v010"][1], exp1_blocks["muon_fast"][1])]),
    },
    "pwtp_vs_adamw_fast": {
        "block_bootstrap_ppl": paired_ppl_bootstrap(exp1_blocks["pwtp_v010"][0], exp1_blocks["adamw_fast"][0]),
        "block_bootstrap_acc_pp": paired_bootstrap_stats([a - b for a, b in zip(exp1_blocks["pwtp_v010"][1], exp1_blocks["adamw_fast"][1])]),
    },
}

print("\\n=== EXP 1 (UNIREF50 36.2M EQUAL-600s 2x T4) SUMMARY ===")
for k in ["pwtp_v010", "muon_fast", "adamw_fast"]:
    a = exp1_arms[k]
    b = DOWNSTREAM_RESULTS[k]
    print(f"  {a['arm']:39s} | st={a['steps']:4d} ({a['ms_per_step']:5.1f}ms) | {a['res_per_sec_2gpu']:7,.0f} res/s | PPL={a['final_val']['ppl']:6.3f} ({a['final_val']['acc']:5.2f}%) | CB513={b['pdb_q3']['cb513']:.2f}% | DL10={b['deeploc_10cls_acc']:.2f}% | BLOS={b['blosum62']['spearman_rho']:+.3f}")
print("  Paired 0-BP vs Muon-Fast :", exp1_paired["pwtp_vs_muon_fast"]["block_bootstrap_ppl"])
print("  Paired 0-BP vs AdamW-Fast:", exp1_paired["pwtp_vs_adamw_fast"]["block_bootstrap_ppl"])
Path("/kaggle/working/pwtp_v010_ckpt_exp1_2.json").write_text(json.dumps({"arms": exp1_arms, "paired": exp1_paired, "biology": DOWNSTREAM_RESULTS}, indent=2), encoding="utf-8")"""
        ),
        _code(
            """# Cell 7: EXPERIMENT 3 — Long-Protein T=1,024 Amino Acids VRAM & OOM Boundary on 1x T4 (15.64 GB)
print("=== EXP 3: 36.2M PWTP-Prot-35M LONG-PROTEIN (T=1,024 AA) VRAM & OOM BOUNDARY ON 1x T4 ===")
exp3_stress = []
for B_test in [4, 8, 12, 16, 24, 32]:
    row = {"batch_size": B_test, "seq_len": 1024, "residues_per_step": B_test * 1024}

    # 1. 0-BP PWTP-Prot-35M with Masked Bidirectional Triton Flash-Credit O(T)
    reset_all_gpu_peaks()
    try:
        m_fl = PWTPProtLM(cfg_prot, seed=42, device=dev0, use_fp16=True, use_flash_attn=True)
        apply_prot_triton(m_fl, use_flash=True)
        xs = torch.randint(4, 24, (B_test, 1024), device=dev0)
        ys = torch.where(torch.rand((B_test, 1024), device=dev0) < 0.15, xs, torch.full_like(xs, -100))
        ls = torch.full((B_test,), 1024, device=dev0, dtype=torch.long)
        for _ in range(2):
            m_fl.train_batch(xs, ys, ls, lr_scale=0.1)
        torch.cuda.synchronize(dev0); t0 = time.perf_counter()
        m_fl.train_batch(xs, ys, ls, lr_scale=0.1)
        torch.cuda.synchronize(dev0)
        row["pwtp_v010_flash"] = {"ok": True, "vram_mb": round(torch.cuda.max_memory_allocated(dev0)/(1024**2), 1), "ms": round((time.perf_counter()-t0)*1000.0, 1)}
        del m_fl, xs, ys, ls
    except Exception as e:
        row["pwtp_v010_flash"] = {"ok": False, "error": str(e)[:120]}
    reset_all_gpu_peaks()

    # 2. Backprop AdamW (Fused + PyTorch SDPA)
    try:
        mt = TorchProtLM(cfg_prot).to(dev0)
        ot = make_fast_adamw(mt.parameters(), lr=1e-3); sc_t = torch.amp.GradScaler("cuda")
        xs = torch.randint(4, 24, (B_test, 1024), device=dev0)
        ys = torch.where(torch.rand((B_test, 1024), device=dev0) < 0.15, xs, torch.full_like(xs, -100))
        ls = torch.full((B_test,), 1024, device=dev0, dtype=torch.long)
        for _ in range(2):
            ot.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16): lt = F.cross_entropy(mt(xs, ls).float().view(-1, 33), ys.view(-1), ignore_index=-100)
            sc_t.scale(lt).backward(); sc_t.step(ot); sc_t.update()
        torch.cuda.synchronize(dev0); t0 = time.perf_counter()
        ot.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16): lt = F.cross_entropy(mt(xs, ls).float().view(-1, 33), ys.view(-1), ignore_index=-100)
        sc_t.scale(lt).backward(); sc_t.step(ot); sc_t.update()
        torch.cuda.synchronize(dev0)
        row["bp_adamw_sdpa"] = {"ok": True, "vram_mb": round(torch.cuda.max_memory_allocated(dev0)/(1024**2), 1), "ms": round((time.perf_counter()-t0)*1000.0, 1)}
        del mt, ot, sc_t, xs, ys, ls
    except Exception as e:
        row["bp_adamw_sdpa"] = {"ok": False, "error": str(e)[:120]}
    reset_all_gpu_peaks()

    exp3_stress.append(row)
    print(f"  [36.2M T=1024 B={B_test:2d}] 0-BP Flash={row['pwtp_v010_flash']} | BP-AdamW+SDPA={row['bp_adamw_sdpa']}")"""
        ),
        _code(
            """# Cell 8: Save Full Audit JSON, BLOSUM62 Heatmap, Human Ubiquitin 1UBQ DMS Heatmap & 4-Panel Summary Figure

out_json = Path("/kaggle/working/pwtp_v010_prot35m_kaggle_2xt4.json")
full_report = {
    "version": "PWTP-Prot-35M v0.10.0",
    "hardware": gpu_info,
    "pretrain_source": PRETRAIN_SOURCE,
    "preflight": {"triton_status": TRITON_STATUS, "triton_flags": TRITON_FLAGS, "use_flash_t256": USE_FLASH_T256, "fwd_diff": _fwd_diff, "zero_autograd_verified": True},
    "exp0_micro_profiler": exp0_rows,
    "exp1_uniref50_600s_2xt4": {"wall_sec": WALL_PROT_S, "b_global": B_GLOBAL_PROT, "seq_len": T_TRAIN, "arms": exp1_arms, "paired_stats": exp1_paired},
    "exp2_biology_transfer": DOWNSTREAM_RESULTS,
    "exp2d_ubiquitin_1ubq": {
        "sequence": UBIQ_1UBQ_SEQ,
        "pseudo_perplexity": UBIQ_DMS_RESULT["pseudo_perplexity"],
        "pseudo_log_likelihood_mean": UBIQ_DMS_RESULT["pseudo_log_likelihood_mean"],
        "masked_sites_demo": ubiq_mask_demo,
    },
    "exp3_t1024_vram_oom": exp3_stress,
}
out_json.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
print(f"Saved complete PWTP-Prot-35M audit JSON -> {out_json} ({out_json.stat().st_size:,} bytes)")

# --- 1. Unsupervised BLOSUM62 vs 0-BP Learned Amino-Acid Similarity Heatmap ---
# Biochemical order: Hydrophobic | Aromatic | Polar | Positive | Negative | Special
BIO_ORDER = "ILVMAGPFYWSTNQKRHDEC"
bio_idx = [AA_CANONICAL.index(a) for a in BIO_ORDER]
sim_pw = BLOSUM_SIMS["pwtp_v010"][np.ix_(bio_idx, bio_idx)]
blos_m = get_blosum62_canonical().numpy()[np.ix_(bio_idx, bio_idx)]

fig_b, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8), dpi=180)
im1 = ax1.imshow(sim_pw, cmap="RdBu_r", vmin=-0.5, vmax=1.0)
ax1.set_xticks(range(20)); ax1.set_xticklabels(list(BIO_ORDER), fontsize=9, fontweight="bold")
ax1.set_yticks(range(20)); ax1.set_yticklabels(list(BIO_ORDER), fontsize=9, fontweight="bold")
ax1.set_title(f"0-BP PWTP-Prot-35M Learned AA Cosine Sim\\n(Spearman rho={DOWNSTREAM_RESULTS['pwtp_v010']['blosum62']['spearman_rho']:+.3f} vs BLOSUM62)", fontweight="bold")
plt.colorbar(im1, ax=ax1, fraction=0.046)

im2 = ax2.imshow(blos_m, cmap="RdBu_r", vmin=-4, vmax=8)
ax2.set_xticks(range(20)); ax2.set_xticklabels(list(BIO_ORDER), fontsize=9, fontweight="bold")
ax2.set_yticks(range(20)); ax2.set_yticklabels(list(BIO_ORDER), fontsize=9, fontweight="bold")
ax2.set_title("Classical Evolutionary BLOSUM62 Matrix\\n(Grouped by Biochemical Property)", fontweight="bold")
plt.colorbar(im2, ax=ax2, fraction=0.046)
plt.tight_layout()
plt.savefig("/kaggle/working/blosum62_0bp_heatmap.png", dpi=180, bbox_inches="tight")
plt.close(fig_b)

# --- 2. Human Ubiquitin (1UBQ, 76 residues) Zero-Shot 0-BP Deep Mutational Scanning Heatmap ---
dms_np = UBIQ_DMS_RESULT["dms_delta_logp"].numpy()[:, bio_idx].T  # (20, 76)
fig_d, ax_d = plt.subplots(figsize=(15.5, 5.2), dpi=180)
im_d = ax_d.imshow(dms_np, aspect="auto", cmap="RdBu", vmin=-4.0, vmax=2.0)
ax_d.set_yticks(range(20)); ax_d.set_yticklabels(list(BIO_ORDER), fontsize=8.5, fontweight="bold")
ax_d.set_xticks(range(0, 76, 5)); ax_d.set_xticklabels([f"{UBIQ_1UBQ_SEQ[i]}{i+1}" for i in range(0, 76, 5)], fontsize=8)
ax_d.set_xlabel("Human Ubiquitin (1UBQ) Wild-Type Residue Position")
ax_d.set_ylabel("Mutant Amino Acid")
ax_d.set_title(f"0-BP PWTP-Prot-35M · Zero-Shot Deep Mutational Scanning of Human Ubiquitin (1UBQ, Pseudo-PPL={UBIQ_DMS_RESULT['pseudo_perplexity']:.2f})", fontweight="bold")
plt.colorbar(im_d, ax=ax_d, label="Delta log P(mut | context)  [Blue=Tolerated, Red=Deleterious]", fraction=0.025)
plt.tight_layout()
plt.savefig("/kaggle/working/ubiquitin_1ubq_0bp_dms.png", dpi=180, bbox_inches="tight")
plt.close(fig_d)

# --- 3. 4-Panel Publication Summary Figure ---
fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6), dpi=180)
fig.patch.set_facecolor("white")
C_TEAL, C_NAVY, C_AMBER, C_GRAY = "#0D5C5C", "#1B4F72", "#B9770E", "#64748B"

# Panel A: Exp 1 UniRef50 MLM Wall-Clock Convergence (600s on 2x T4)
ax = axes[0, 0]
for k, col, mk in [("pwtp_v010", C_TEAL, "s"), ("muon_fast", C_NAVY, "o"), ("adamw_fast", C_AMBER, "^")]:
    a = exp1_arms[k]
    xs = [r["elapsed_s"] for r in a["history"]] + [a["train_wall_s"]]
    ys = [r["ppl"] for r in a["history"]] + [a["final_val"]["ppl"]]
    lbl = f"{a['arm'].replace(' (2x T4)', '')}\\n({a['steps']}st, {a['final_val']['ppl']:.2f} PPL, {a['final_val']['acc']:.1f}%)"
    ax.plot(xs, ys, marker=mk, lw=2.3, color=col, label=lbl)
ax.set_xlabel("2x NVIDIA T4 Wall-Clock Time (seconds)")
ax.set_ylabel("Held-Out UniRef50 MLM Perplexity (lower better)")
ax.set_title("A. Exp 1: 36.2M UniRef50 Equal-600s Wall-Clock Showdown (2x T4)", fontweight="bold")
ax.grid(alpha=0.25); ax.legend(fontsize=7.8)

# Panel B: Exp 2B PDB Secondary Structure Q3 (CB513, TS115, CASP12)
ax = axes[0, 1]
bmarks = ["cb513", "ts115", "casp12"]
x_b = np.arange(3); w = 0.20
for idx_a, (k, name, col) in enumerate([
    ("pwtp_v010", "0-BP PWTP-Prot-35M", C_TEAL),
    ("muon_fast", "BP Muon-5NS", C_NAVY),
    ("adamw_fast", "BP AdamW", C_AMBER),
    ("random_init", "Random Init", C_GRAY),
]):
    vals = [DOWNSTREAM_RESULTS[k]["pdb_q3"][bm] for bm in bmarks]
    bars = ax.bar(x_b + (idx_a - 1.5) * w, vals, w, color=col, edgecolor="black", lw=0.6, label=name)
    for rect, v in zip(bars, vals):
        ax.text(rect.get_x()+rect.get_width()/2, v+0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold" if k=="pwtp_v010" else "normal")
ax.set_xticks(x_b); ax.set_xticklabels(["CB513 (Q3)", "TS115 (Q3)", "CASP12 (Q3)"], fontweight="bold")
ax.set_ylim(40, 88)
ax.set_ylabel("Per-Residue Q3 Accuracy (%, higher better)")
ax.set_title("B. Exp 2B: PDB Secondary Structure Transfer (Frozen 512-d Probe)", fontweight="bold")
ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.8)

# Panel C: Exp 2A/2C DeepLoc Functional Transfer & BLOSUM62 Chemistry
ax = axes[1, 0]
metrics_c = ["DeepLoc 10-Cls (%)", "Membrane Bin (%)", "BLOSUM62 rho x100"]
x_c = np.arange(3)
for idx_a, (k, name, col) in enumerate([
    ("pwtp_v010", "0-BP PWTP-Prot-35M", C_TEAL),
    ("muon_fast", "BP Muon-5NS", C_NAVY),
    ("adamw_fast", "BP AdamW", C_AMBER),
    ("random_init", "Random Init", C_GRAY),
]):
    r = DOWNSTREAM_RESULTS[k]
    vals = [r["deeploc_10cls_acc"], r["deeploc_membrane_acc"], max(0.0, r["blosum62"]["spearman_rho"] * 100.0)]
    bars = ax.bar(x_c + (idx_a - 1.5) * w, vals, w, color=col, edgecolor="black", lw=0.6, label=name)
    for rect, v in zip(bars, vals):
        ax.text(rect.get_x()+rect.get_width()/2, v+0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold" if k=="pwtp_v010" else "normal")
ax.set_xticks(x_c); ax.set_xticklabels(metrics_c, fontweight="bold")
ax.set_ylim(0, 102)
ax.set_ylabel("Score / Accuracy (higher better)")
ax.set_title("C. Exp 2A/2C: Subcellular Localization, Membrane & BLOSUM62", fontweight="bold")
ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.8)

# Panel D: Exp 3 Long-Protein T=1,024 VRAM & OOM Boundary on 1x T4
ax = axes[1, 1]
x4 = np.arange(len(exp3_stress))
bs_lbl = [f"B={r['batch_size']}\\n({r['residues_per_step']:,} aa)" for r in exp3_stress]
vp = [r["pwtp_v010_flash"]["vram_mb"]/1024.0 if r["pwtp_v010_flash"]["ok"] else 15.9 for r in exp3_stress]
va = [r["bp_adamw_sdpa"]["vram_mb"]/1024.0 if r["bp_adamw_sdpa"]["ok"] else 15.9 for r in exp3_stress]
bp_b = ax.bar(x4 - 0.18, vp, 0.34, color=C_TEAL, edgecolor="black", lw=0.7, label="0-BP PWTP-Prot (Masked Flash-Credit O(T))")
ba_b = ax.bar(x4 + 0.18, va, 0.34, color=C_AMBER, edgecolor="black", lw=0.7, label="Backprop AdamW (Fused+SDPA)")
ax.axhline(15.64, color="red", ls="--", lw=1.2, label="Tesla T4 Limit (15.64 GB)")
for rect, r in zip(bp_b, exp3_stress):
    txt = f"{r['pwtp_v010_flash']['vram_mb']/1024:.1f}GB" if r["pwtp_v010_flash"]["ok"] else "OOM"
    ax.text(rect.get_x()+rect.get_width()/2, rect.get_height()+0.25, txt, ha="center", va="bottom", fontsize=8, fontweight="bold", color=(C_TEAL if txt!="OOM" else "red"))
for rect, r in zip(ba_b, exp3_stress):
    txt = f"{r['bp_adamw_sdpa']['vram_mb']/1024:.1f}GB" if r["bp_adamw_sdpa"]["ok"] else "OOM!"
    ax.text(rect.get_x()+rect.get_width()/2, rect.get_height()+0.25, txt, ha="center", va="bottom", fontsize=8, fontweight="bold", color=("black" if txt!="OOM!" else "red"))
ax.set_xticks(x4); ax.set_xticklabels(bs_lbl); ax.set_ylim(0, 17.8)
ax.set_ylabel("Peak GPU VRAM (GB, lower better)")
ax.set_title("D. Exp 3: 36.2M Long-Protein (T=1,024) VRAM & OOM Boundary (1x T4)", fontweight="bold")
ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.5)

plt.tight_layout()
plt.savefig("/kaggle/working/pwtp_v010_prot35m_summary.png", dpi=200, bbox_inches="tight")
plt.show()
print("Saved all summary, BLOSUM62 & 1UBQ DMS figures!")"""
        ),
    ]

    for i, c in enumerate(cells):
        c["id"] = f"cell_{i:02d}"

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Generated {OUT_NB} ({OUT_NB.stat().st_size:,} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    build_notebook()
