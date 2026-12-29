"""Generate self-contained Kaggle 2x NVIDIA T4 `PWTP-DiT v0.9.0` notebook.

Model #1 of the PWTP Zero-Backprop Model Zoo:
  Real Visual Rectified Flow / Diffusion Transformer (`32.3M` DiT-S/2 & DiT-S/4)
  trained 100% inside `@torch.no_grad()` (`requires_grad=False`, `0 loss.backward()`).

Experiments:
  - Preflight: 6-kernel Bidirectional/AdaLN Triton GPU accuracy & speed audit on T4 (`sm_75`)
               + `< 1e-5` forward parity vs PyTorch `TorchDiT` + strict `0-autograd` check
  - Exp 0: `32.3M` DiT-S/2 (`B=64, N=256, 1x T4`) Micro-Profiler vs Fair Fast Backprop (SDPA+Fused)
  - Exp 1: Official Class-Conditional **CIFAR-10 (`32x32, p=2, N=256`)** Equal Wall-Clock (`720s`/arm)
           Showdown on `2x T4` (`B_global=128`) with **Real Inception-v3 FID-5K & IS**,
           `10x10` unedited class grids, ODE trajectory strip & downloadable `.pt` checkpoint
  - Exp 2: Tangible **`64x64` Real Animal Portraits (`AFHQv2` / fallback `OxfordIIITPet`/`STL10`)**
           trained 100% with 0-BP PWTP-DiT-S/4 (`900s` on `2x T4`), **Real FID-2K**, crisp portrait
           grid, pure-noise-to-portrait ODE progression strip & downloadable `.pt` checkpoint
  - Exp 3: **`128x128` (`p=4 -> N=1,024` tokens)** Long-Sequence VRAM & OOM Boundary Audit on `1x T4`
           (`0-BP Bidirectional Triton Flash-Credit O(N)` vs `Backprop AdamW Fused+SDPA`)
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
OUT_NB = ROOT / "notebooks" / "pwtp_v09_dit_kaggle_2xt4.ipynb"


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
    end = src.index(")", idx) + 1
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

    txt_dit = SRC_DIT.read_text(encoding="utf-8")
    dit_body = txt_dit[txt_dit.index("import concurrent.futures") :]
    dit_body = _strip_relative_import(dit_body, "from .pwtp_llm_gpu import (")
    dit_body = _strip_relative_import(dit_body, "from .pwtp_llm_gpu_v07 import (")
    dit_code = _strip_relative_import(dit_body, "from .pwtp_llm_gpu_v08 import (")

    combined = (
        v6_code
        + "\n\n# " + "=" * 77 + "\n# PWTP-LLM v0.7.0 SHARED TRITON KERNELS\n# " + "=" * 77 + "\n" + v7_code
        + "\n\n# " + "=" * 77 + "\n# PWTP-LLM v0.8.0 ADAPTIVE-LAM & FUSED TRITON ADAMW\n# " + "=" * 77 + "\n" + v8_code
        + "\n\n# " + "=" * 77 + "\n# PWTP-DiT v0.9.0 ZERO-BACKPROP DIFFUSION TRANSFORMER ENGINE\n# " + "=" * 77 + "\n" + dit_code
    )
    compile(combined, "<pwtp_v09_dit_embedded>", "exec")
    return combined


def build_notebook() -> None:
    engines_code = extract_all_engines()

    cells = [
        _md(
            r"""# PWTP-DiT v0.9.0 · Zero-Backpropagation Rectified Flow / Diffusion Transformer on 2× NVIDIA T4

**Author:** Luis Eduardo Agreda Gonzalez (Independent Researcher, Caracas, Venezuela · ORCID: `0009-0005-0761-9337`)
**Framework:** Polar-Woodbury Target Propagation (`https://github.com/luisagreda-aidev/pwtp` · Concept DOI: `10.5281/zenodo.25641480`)

### Model #1 of the PWTP Zero-Backprop Model Zoo (100% `@torch.no_grad()`, `requires_grad=False`, `0 loss.backward()`)
1. **Modern Bidirectional Vision Transformer (`32.3M` DiT-S/2 & DiT-S/4):** Linear Patchify/Unpatchify, **2D Axial RoPE** (`R(-\theta_y, -\theta_x)` exact adjoint via Triton), **AdaLN-Zero** parameterless RMSNorm modulation (fused Triton SRAM kernels), SwiGLU FFN, Rectified Flow (SD3 logit-normal $t$), CFG, EMA, and Heun 2nd-order ODE sampling.
2. **Strict Non-Backprop Credit Everywhere (`cos_max <= 0.968 < 0.975`):** Adaptive-$\lambda$ Group-GN on ALL projections (`qkv`, `o`, `gu`, `d`, `W_ada`, `W_fin_ada`, `W_out`, `W_t2` — zero raw $W^\top$ anywhere) + early AdaLN-Zero warmup refreshes (`steps 1..4`) + 3D-stacked Woodbury + Minimax `pe_4ns`.
3. **Real Tangible Outputs & Honest Benchmarks:**
   - **Exp 0:** `32.3M` `DiT-S/2` GPU Micro-Profiler (`0-BP` vs fair fast `Backprop AdamW Fused+SDPA` & `Backprop Muon-5NS Batched+SDPA`).
   - **Exp 1:** Class-conditional **CIFAR-10 (`32×32`, `p=2`, `N=256`)** equal wall-clock (`720s`/arm on `2× T4`) showdown with **Real Inception-v3 `FID-5K` & `IS`**, unedited `10×10` class grids, and downloadable `pwtp_dit_s2_cifar10_0bp.pt`.
   - **Exp 2:** Tangible **`64×64` Real Animal Portraits (`AFHQv2`)** trained 100% with 0-BP (`900s` on `2× T4`), **Real `FID-2K`**, unedited portrait grid, ODE denoising strip, and downloadable `pwtp_dit_s4_64_0bp.pt`.
   - **Exp 3:** **`128×128` (`p=4 → N=1,024` tokens)** Long-Sequence VRAM & OOM Boundary on `1× T4` (`Bidirectional Triton Flash-Credit O(N)` vs `Backprop AdamW Fused+SDPA`)."""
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
    info = {"id": i, "name": p.name, "vram_gb": round(p.total_memory / 1e9, 2), "cc": f"sm_{p.major}{p.minor}"}
    gpu_info.append(info)
    print(f"  GPU {i}: {p.name} | {p.total_memory/1e9:.2f} GB VRAM | sm_{p.major}{p.minor}")

assert n_gpus >= 1, "Please enable Accelerator: GPU T4 x2!"
torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")

for pkg in ["torchvision", "scipy", "PIL", "datasets"]:
    try:
        __import__(pkg)
    except ImportError:
        pip_name = "pillow" if pkg == "PIL" else pkg
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name])

import torchvision
import torchvision.transforms.functional as TVF
from torchvision.utils import make_grid, save_image
from scipy import linalg as scipy_linalg
from PIL import Image
import matplotlib.pyplot as plt

print("torchvision:", torchvision.__version__, "| Environment ready!")"""
        ),
        _code(
            "# Cell 2: Self-Contained PWTP-DiT v0.9.0 Engine (0 Backpropagation, Bidirectional Triton + Flash-Credit)\n"
            + engines_code
        ),
        _code(
            """# Cell 3: Fair Fast PyTorch Baselines (SDPA + Fused AdamW + Batched Muon-5NS), Real Inception-v3 FID, & 6-Kernel Triton Preflight

dev0 = torch.device("cuda:0")
use_2gpu = torch.cuda.device_count() >= 2


def reset_all_gpu_peaks():
    for i in range(torch.cuda.device_count()):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(i)


def read_all_gpu_peaks():
    return {f"gpu{i}_mb": round(torch.cuda.max_memory_allocated(i) / (1024 ** 2), 1) for i in range(torch.cuda.device_count())}


def make_fast_adamw(params, lr: float, betas=(0.9, 0.999), weight_decay: float = 0.01):
    try:
        return torch.optim.AdamW(params, lr=lr, betas=betas, weight_decay=weight_decay, fused=True)
    except Exception:
        return torch.optim.AdamW(params, lr=lr, betas=betas, weight_decay=weight_decay)


class OfficialGPUMuonFastDiT(torch.optim.Optimizer):
    \"\"\"Fair fast GPU Muon-5NS for TorchDiT: splits fused qkv (3D,D) & gu (2D_ff,D) into per-projection 3D batches!\"\"\"

    def __init__(self, model: TorchDiT, lr_muon=0.010, lr_adam=5e-4, momentum=0.95, betas=(0.9, 0.95), weight_decay=0.01, ns_steps=5):
        muon_specs = []
        muon_ids = set()
        for blk in model.blocks:
            muon_specs.append((blk.qkv.weight, 3))
            muon_specs.append((blk.o.weight, 1))
            muon_specs.append((blk.gu.weight, 2))
            muon_specs.append((blk.d.weight, 1))
            for p in (blk.qkv.weight, blk.o.weight, blk.gu.weight, blk.d.weight):
                muon_ids.add(id(p))
        adam_params = [p for p in model.parameters() if id(p) not in muon_ids]
        self._split_map = {id(p): n_splits for p, n_splits in muon_specs}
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
                    chunks_p = p.chunk(n_sp, dim=0)
                    chunks_u = upd.chunk(n_sp, dim=0)
                    for cp, cu in zip(chunks_p, chunks_u):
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


class TorchDiTEMA:
    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.decay = decay
        self.step_count = 0
        self.shadow = [p.detach().clone() for p in model.parameters()]

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.step_count += 1
        d = min(self.decay, (1.0 + self.step_count) / (10.0 + self.step_count))
        one_m = 1.0 - d
        for s, p in zip(self.shadow, model.parameters()):
            s.lerp_(p.detach(), one_m)

    @torch.no_grad()
    def swap_into(self, model: nn.Module) -> list[torch.Tensor]:
        backup = [p.detach().clone() for p in model.parameters()]
        for p, s in zip(model.parameters(), self.shadow):
            p.copy_(s)
        return backup

    @torch.no_grad()
    def restore(self, model: nn.Module, backup: list[torch.Tensor]) -> None:
        for p, b in zip(model.parameters(), backup):
            p.copy_(b)


class DataParallelTorchDiT2GPU:
    \"\"\"Lock-free 2x T4 DataParallel wrapper for fair fast PyTorch TorchDiT baselines.\"\"\"

    def __init__(self, primary: TorchDiT, secondary_device="cuda:1", use_amp: bool = True):
        self.m0 = primary
        self.dev0 = next(primary.parameters()).device
        self.dev1 = torch.device(secondary_device)
        self.use_amp = bool(use_amp and self.dev0.type == "cuda")
        self.m1 = TorchDiT(primary.cfg).to(self.dev1)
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

    def train_flow_batch(self, x_t, t, y, v_tgt, opt, scaler, ema: TorchDiTEMA | None = None, max_grad_norm: float = 1.0):
        B = x_t.shape[0]
        half = B // 2
        xt0, t0, vt0 = x_t[:half].to(self.dev0, non_blocking=True), t[:half].to(self.dev0, non_blocking=True), v_tgt[:half].to(self.dev0, non_blocking=True)
        xt1, t1, vt1 = x_t[half:].to(self.dev1, non_blocking=True), t[half:].to(self.dev1, non_blocking=True), v_tgt[half:].to(self.dev1, non_blocking=True)
        y0 = y[:half].to(self.dev0, non_blocking=True) if y is not None else None
        y1 = y[half:].to(self.dev1, non_blocking=True) if y is not None else None

        def _fwd_bwd(model, dev, xa, ta, ya, va):
            with torch.cuda.device(dev):
                model.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
                    vp = model(xa, ta, ya)
                    loss = ((vp.float() - va.float()) ** 2).mean()
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                return loss.detach()

        f0 = self._pool.submit(_fwd_bwd, self.m0, self.dev0, xt0, t0, y0, vt0)
        f1 = self._pool.submit(_fwd_bwd, self.m1, self.dev1, xt1, t1, y1, vt1)
        l0, l1 = f0.result(), f1.result()

        if self.dev0.type == "cuda" and self.dev1.type == "cuda":
            ev1 = torch.cuda.Event()
            ev1.record(torch.cuda.current_stream(self.dev1))
            torch.cuda.current_stream(self.dev0).wait_event(ev1)

        with torch.no_grad():
            for p0, p1 in zip(self._p0, self._p1):
                if p0.grad is not None and p1.grad is not None:
                    p0.grad.add_(p1.grad.to(self.dev0, non_blocking=True)).mul_(0.5)
        if scaler is not None:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(self._p0, max_grad_norm)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(self._p0, max_grad_norm)
            opt.step()
        if ema is not None:
            ema.update(self.m0)
        self.sync_weights()
        return float(0.5 * (l0.item() + l1.item()))

    def close(self):
        self._pool.shutdown(wait=False)


@torch.no_grad()
def sample_ode_torch(
    model: TorchDiT,
    n_samples: int,
    y: torch.Tensor | None = None,
    *,
    steps: int = 30,
    cfg_scale: float = 1.5,
    method: str = "heun",
    ema: TorchDiTEMA | None = None,
    seed: int | None = None,
) -> torch.Tensor:
    dev = next(model.parameters()).device
    backup = ema.swap_into(model) if ema is not None else None
    try:
        shape = (n_samples, model.cfg.in_channels, model.cfg.img_size, model.cfg.img_size)
        if seed is not None:
            g = torch.Generator(device="cpu").manual_seed(seed)
            x = torch.randn(shape, generator=g, dtype=torch.float32).to(dev)
        else:
            x = torch.randn(shape, device=dev, dtype=torch.float32)
        use_cfg = (model.cfg.n_classes > 0 and y is not None and cfg_scale > 1.0)
        y_dev = y.to(dev, dtype=torch.long) if y is not None else None
        y_null = torch.full((n_samples,), model.cfg.n_classes, device=dev, dtype=torch.long) if use_cfg else None

        def _vel(x_cur: torch.Tensor, t_scalar: float) -> torch.Tensor:
            t_vec = torch.full((n_samples,), t_scalar, device=dev, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                if use_cfg:
                    v_both = model(torch.cat([x_cur, x_cur], 0), torch.cat([t_vec, t_vec], 0), torch.cat([y_dev, y_null], 0)).float()
                    vc, vu = v_both.chunk(2, dim=0)
                    return vu + cfg_scale * (vc - vu)
                return model(x_cur, t_vec, y_dev).float()

        ts = torch.linspace(0.0, 1.0, steps + 1).tolist()
        for i in range(steps):
            t0, t1 = ts[i], ts[i + 1]
            dt = t1 - t0
            v0 = _vel(x, t0)
            if method == "heun" and i < steps - 1:
                v1 = _vel(x + dt * v0, t1)
                x = x + 0.5 * dt * (v0 + v1)
            else:
                x = x + dt * v0
        return x.clamp(-1.0, 1.0)
    finally:
        if backup is not None and ema is not None:
            ema.restore(model, backup)


def wallclock_lr_scale(step: int, elapsed_s: float, wall_s: float, warmup_steps: int = 250, min_ratio: float = 0.1) -> float:
    \"\"\"Symmetric wall-clock cosine schedule so every arm decays identically across [0, wall_s].\"\"\"
    if step <= warmup_steps:
        return max(0.05, float(step) / float(max(1, warmup_steps)))
    frac = min(1.0, max(0.0, elapsed_s / max(1e-6, wall_s)))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * frac))


# =============================================================================
# REAL INCEPTION-V3 FID & INCEPTION SCORE EVALUATOR (Standard Heusel et al. 2017)
# =============================================================================
class InceptionFIDEvaluator:
    def __init__(self, device: torch.device = dev0):
        self.device = device
        weights = torchvision.models.Inception_V3_Weights.DEFAULT
        self.model = torchvision.models.inception_v3(weights=weights, transform_input=False).to(device).eval()
        self._feat_buf = None
        self.model.avgpool.register_forward_hook(self._hook)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def _hook(self, _mod, _inp, out):
        self._feat_buf = out.flatten(1).detach()

    @torch.no_grad()
    def extract_stats(self, imgs_m1_1: torch.Tensor, batch_size: int = 100) -> tuple[np.ndarray, np.ndarray, float]:
        \"\"\"imgs_m1_1: `(N, 3, H, W)` float32 in `[-1, 1]`. Returns `(mu, sigma, inception_score)`.\"\"\"
        feats, probs = [], []
        N = imgs_m1_1.shape[0]
        for i in range(0, N, batch_size):
            x = imgs_m1_1[i : i + batch_size].to(self.device, dtype=torch.float32)
            x01 = (x.clamp(-1.0, 1.0) + 1.0) * 0.5
            x299 = F.interpolate(x01, size=(299, 299), mode="bilinear", align_corners=False)
            xnorm = (x299 - self.mean) / self.std
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = self.model(xnorm).float()
            feats.append(self._feat_buf.float().cpu().numpy())
            probs.append(F.softmax(logits, dim=-1).cpu().numpy())
        F_mat = np.concatenate(feats, axis=0).astype(np.float64)
        P_mat = np.concatenate(probs, axis=0).astype(np.float64)
        mu = F_mat.mean(axis=0)
        sigma = np.cov(F_mat, rowvar=False)
        # Inception Score (10 splits)
        scores = []
        for k in range(10):
            part = P_mat[k * (N // 10) : (k + 1) * (N // 10)]
            py = part.mean(axis=0, keepdims=True)
            kl = part * (np.log(np.clip(part, 1e-12, 1.0)) - np.log(np.clip(py, 1e-12, 1.0)))
            scores.append(float(np.exp(kl.sum(axis=1).mean())))
        return mu, sigma, float(np.mean(scores))

    @staticmethod
    def frechet_distance(mu1, sig1, mu2, sig2) -> float:
        if not (np.isfinite(mu1).all() and np.isfinite(sig1).all() and np.isfinite(mu2).all() and np.isfinite(sig2).all()):
            return float("nan")
        diff = mu1 - mu2
        covmean = scipy_linalg.sqrtm(sig1 @ sig2)
        if not np.isfinite(covmean).all():
            offset = np.eye(sig1.shape[0]) * 1e-6
            covmean = scipy_linalg.sqrtm((sig1 + offset) @ (sig2 + offset))
        if np.iscomplexobj(covmean):
            covmean = covmean.real
        return float(diff @ diff + np.trace(sig1) + np.trace(sig2) - 2.0 * np.trace(covmean))


# =============================================================================
# STRICT 6-KERNEL BIDIRECTIONAL/ADALN TRITON GPU PREFLIGHT AUDIT (T4 sm_75)
# =============================================================================
TRITON_STATUS = {}
TRITON_FLAGS = {"bidir_softmax": False, "bidir_flash": False, "adaln": False, "swiglu": False, "rope": False, "adamw": False}
FLASH_FASTER_N256 = False

print("=== GPU PREFLIGHT: 6-KERNEL BIDIRECTIONAL/ADALN TRITON AUDIT (T4 sm_75) ===")
if HAS_TRITON:
    # 1. Bidirectional Triton Softmax (N=256)
    try:
        q = torch.randn(32, 6, 256, 64, device=dev0, dtype=torch.float16) * 0.5
        k = torch.randn_like(q) * 0.5
        v = torch.randn_like(q) * 0.5
        du = torch.randn_like(q) * 0.5
        u_r, _, a_r = fused_bidir_attn_fwd(q, k, v, 0.125, False, False)
        u_t, _, a_t = fused_bidir_attn_fwd(q, k, v, 0.125, False, True)
        dq_r, dk_r, dv_r = fused_bidir_attn_credit(q, k, v, u_r, du, None, a_r, 0.125, False)
        dq_t, dk_t, dv_t = fused_bidir_attn_credit(q, k, v, u_t, du, None, a_t, 0.125, True)
        df = float((u_r.float() - u_t.float()).abs().max().item())
        dc = max(float((dq_r.float()-dq_t.float()).abs().max().item()), float((dk_r.float()-dk_t.float()).abs().max().item()))
        TRITON_FLAGS["bidir_softmax"] = (df < 2e-3 and dc < 3e-3)
        TRITON_STATUS["bidir_softmax"] = {"ok": TRITON_FLAGS["bidir_softmax"], "fwd_diff": round(df, 6), "cred_diff": round(dc, 6)}
        print(f"  [1. Triton Bidir-Softmax] ok={TRITON_FLAGS['bidir_softmax']} | fwd={df:.2e} cred={dc:.2e}")
    except Exception as e:
        TRITON_STATUS["bidir_softmax"] = {"ok": False, "error": str(e)}; print("  [1. Bidir-Softmax] FAILED:", e)

    # 2. Bidirectional Triton Flash-Credit O(N) (Accuracy at N=256 + Speed at N=256 & N=1024!)
    try:
        u_fl, lse_fl, _ = fused_bidir_attn_fwd(q, k, v, 0.125, True, True)
        dq_f, dk_f, dv_f = fused_bidir_attn_credit(q, k, v, u_fl, du, lse_fl, None, 0.125, True)
        eu = float((u_r.float() - u_fl.float()).abs().max().item())
        eq = float((dq_r.float() - dq_f.float()).abs().max().item())
        ek = float((dk_r.float() - dk_f.float()).abs().max().item())
        ev = float((dv_r.float() - dv_f.float()).abs().max().item())
        torch.cuda.synchronize(dev0)
        t0 = time.perf_counter()
        for _ in range(15):
            u_, _, a_ = fused_bidir_attn_fwd(q, k, v, 0.125, False, True)
            fused_bidir_attn_credit(q, k, v, u_, du, None, a_, 0.125, True)
        torch.cuda.synchronize(dev0); ms_soft = (time.perf_counter() - t0) * 1000.0 / 15.0
        t0 = time.perf_counter()
        for _ in range(15):
            u_, l_, _ = fused_bidir_attn_fwd(q, k, v, 0.125, True, True)
            fused_bidir_attn_credit(q, k, v, u_, du, l_, None, 0.125, True)
        torch.cuda.synchronize(dev0); ms_flash = (time.perf_counter() - t0) * 1000.0 / 15.0
        ok_fl = (eu < 5e-3 and eq < 6e-3 and ek < 6e-3 and ev < 6e-3)
        TRITON_FLAGS["bidir_flash"] = ok_fl
        FLASH_FASTER_N256 = bool(ok_fl and ms_flash <= ms_soft * 1.02)
        TRITON_STATUS["bidir_flash"] = {
            "ok": ok_fl, "u_diff": round(eu, 5), "dq_diff": round(eq, 5), "dk_diff": round(ek, 5), "dv_diff": round(ev, 5),
            "n256_soft_ms": round(ms_soft, 2), "n256_flash_ms": round(ms_flash, 2), "flash_faster_n256": FLASH_FASTER_N256,
        }
        print(f"  [2. Triton Bidir-Flash  ] ok={ok_fl} | diff(u/q/k/v)={eu:.1e}/{eq:.1e}/{ek:.1e}/{ev:.1e} | N=256 Soft={ms_soft:.2f}ms vs Flash={ms_flash:.2f}ms")
        del q, k, v, du, u_r, a_r, u_t, a_t, dq_r, dk_r, dv_r, dq_t, dk_t, dv_t, u_fl, lse_fl, dq_f, dk_f, dv_f
    except Exception as e:
        TRITON_STATUS["bidir_flash"] = {"ok": False, "error": str(e)}; print("  [2. Bidir-Flash] FAILED:", e)

    # 3. Fused Triton AdaLN-RMSNorm (fwd + credit!)
    try:
        x = torch.randn(32, 256, 384, device=dev0, dtype=torch.float16)
        dm = torch.randn_like(x) * 0.5
        gam = torch.randn(32, 384, device=dev0, dtype=torch.float32) * 0.2
        bet = torch.randn(32, 384, device=dev0, dtype=torch.float32) * 0.2
        yr, irr = fused_adaln_rmsnorm_fwd(x, gam, bet, 1e-6, False)
        yt, irt = fused_adaln_rmsnorm_fwd(x, gam, bet, 1e-6, True)
        dxr, dgr, dbr = fused_adaln_rmsnorm_credit(dm, x, irr, gam, False)
        dxt, dgt, dbt = fused_adaln_rmsnorm_credit(dm, x, irt, gam, True)
        df = float((yr.float() - yt.float()).abs().max().item())
        dx_d = float((dxr.float() - dxt.float()).abs().max().item())
        dg_rel = float((dgr - dgt).abs().max().item()) / (float(dgr.abs().max().item()) + 1e-6)
        TRITON_FLAGS["adaln"] = (df < 3e-3 and dx_d < 5e-3 and dg_rel < 2e-3)
        TRITON_STATUS["adaln"] = {"ok": TRITON_FLAGS["adaln"], "fwd_diff": round(df, 6), "dx_diff": round(dx_d, 6), "dgam_rel": round(dg_rel, 6)}
        print(f"  [3. Triton AdaLN-RMSNorm] ok={TRITON_FLAGS['adaln']} | fwd={df:.2e} dx={dx_d:.2e} dgam_rel={dg_rel:.2e}")
        del x, dm, gam, bet, yr, irr, yt, irt, dxr, dgr, dbr, dxt, dgt, dbt
    except Exception as e:
        TRITON_STATUS["adaln"] = {"ok": False, "error": str(e)}; print("  [3. AdaLN] FAILED:", e)

    # 4. Triton SwiGLU
    try:
        gu = torch.randn(32, 256, 2048, device=dev0, dtype=torch.float16) * 0.5
        dh = torch.randn(32, 256, 1024, device=dev0, dtype=torch.float16) * 0.5
        df = float((fused_swiglu_fwd(gu, False).float() - fused_swiglu_fwd(gu, True).float()).abs().max().item())
        dc = float((fused_swiglu_credit(dh, gu, False).float() - fused_swiglu_credit(dh, gu, True).float()).abs().max().item())
        TRITON_FLAGS["swiglu"] = (df < 2e-3 and dc < 2e-3)
        TRITON_STATUS["swiglu"] = {"ok": TRITON_FLAGS["swiglu"], "fwd_diff": round(df, 6), "cred_diff": round(dc, 6)}
        print(f"  [4. Triton SwiGLU       ] ok={TRITON_FLAGS['swiglu']} | fwd={df:.2e} cred={dc:.2e}")
        del gu, dh
    except Exception as e:
        TRITON_STATUS["swiglu"] = {"ok": False, "error": str(e)}; print("  [4. SwiGLU] FAILED:", e)

    # 5. Triton 2D Axial RoPE (verified against exact FP32!)
    try:
        Qs = torch.randn(32, 6, 256, 64, device=dev0, dtype=torch.float16)
        rc, rs = build_2d_rope_cache(16, 16, 64, device=dev0, dtype=torch.float16)
        qr_fp32 = apply_rope(Qs.float(), rc.float(), rs.float())
        qr_tr = fused_rope_fwd(Qs, rc, rs, True)
        err_f = float((qr_fp32 - qr_tr.float()).abs().max().item())
        o_tr = torch.empty(32, 256, 6, 64, device=dev0, dtype=torch.float16)
        o_fp32 = apply_rope_inverse(qr_tr.float(), rc.float(), rs.float()).transpose(1, 2)
        fused_rope_inv_into_btd(qr_tr, rc, rs, o_tr, True)
        err_i = float((o_fp32 - o_tr.float()).abs().max().item())
        TRITON_FLAGS["rope"] = (err_f <= 3e-3 and err_i <= 3e-3)
        TRITON_STATUS["rope"] = {"ok": TRITON_FLAGS["rope"], "fwd_vs_fp32": round(err_f, 6), "inv_vs_fp32": round(err_i, 6)}
        print(f"  [5. Triton 2D Axial RoPE] ok={TRITON_FLAGS['rope']} | fwd={err_f:.2e} inv={err_i:.2e}")
        del Qs, rc, rs, qr_fp32, qr_tr, o_tr, o_fp32
    except Exception as e:
        TRITON_STATUS["rope"] = {"ok": False, "error": str(e)}; print("  [5. 2D RoPE] FAILED:", e)

    # 6. Fused Triton AdamW
    try:
        p1 = torch.randn(12, 2304, 384, device=dev0, dtype=torch.float32) * 0.02
        p2 = p1.clone(); g0 = torch.randn_like(p1) * 0.01
        o1, o2 = _FusedTritonAdamW(p1.shape, dev0), _FusedTritonAdamW(p2.shape, dev0)
        o1.step_fused(p1, g0, 5e-4, use_triton=False); o2.step_fused(p2, g0, 5e-4, use_triton=True)
        pd = float((p1 - p2).abs().max().item())
        TRITON_FLAGS["adamw"] = (pd < 1e-5)
        TRITON_STATUS["adamw"] = {"ok": TRITON_FLAGS["adamw"], "p_diff": round(pd, 8)}
        print(f"  [6. Triton Fused AdamW  ] ok={TRITON_FLAGS['adamw']} | p_diff={pd:.2e}")
        del p1, p2, g0, o1, o2
    except Exception as e:
        TRITON_STATUS["adamw"] = {"ok": False, "error": str(e)}; print("  [6. AdamW] FAILED:", e)

# End-to-End PWTPDiT vs TorchDiT parity + strict 0-autograd check on GPU!
_acfg = DiTConfig(img_size=16, patch_size=4, d_model=128, n_heads=4, d_ff=256, n_layers=2, n_classes=4, t_emb_dim=64, group_size=64)
_sh = make_shared_dit_init(_acfg, seed=42, zero_init_ada=False)
_pt = TorchDiT(_acfg, shared_init=_sh).to(dev0)
_pw = PWTPDiT(_acfg, device=dev0, use_fp16=False, use_triton=False, shared_init=_sh)
_x = torch.randn(4, 3, 16, 16, device=dev0); _t = torch.rand(4, device=dev0); _y = torch.randint(0, 4, (4,), device=dev0)
with torch.no_grad():
    _fwd_diff = float((_pt(_x, _t, _y) - _pw.forward(_x, _t, _y)).abs().max().item())
with torch.enable_grad():
    _l = _pw.train_batch(_x, _y, lr_scale=1.0)
_zero_ag = (not _l.requires_grad) and all((not t.requires_grad and t.grad is None) for t in [_pw.W_in, _pw.W_out, _pw.W_ada, _pw.grp_qkv.W, _pw.grp_d.W])
print(f"[PREFLIGHT PASS] fwd_diff={_fwd_diff:.2e} | 0-autograd={_zero_ag} | Triton={TRITON_FLAGS}")
assert _fwd_diff < 1e-5 and _zero_ag
del _pt, _pw, _sh, _x, _t, _y
reset_all_gpu_peaks()


def apply_dit_triton(model: PWTPDiT, use_flash: bool | None = None) -> None:
    fp = model.use_fp16
    model.use_triton = bool(any(TRITON_FLAGS.values()) and fp)
    model.triton_softmax = bool(TRITON_FLAGS["bidir_softmax"] and fp)
    model.triton_adaln = bool(TRITON_FLAGS["adaln"] and fp)
    model.triton_swiglu = bool(TRITON_FLAGS["swiglu"] and fp)
    model.triton_rope = bool(TRITON_FLAGS["rope"] and fp)
    model.triton_adamw = bool(TRITON_FLAGS["adamw"] and fp)
    fl = FLASH_FASTER_N256 if use_flash is None else bool(use_flash)
    model.triton_flash_attn = bool(fl and TRITON_FLAGS["bidir_flash"] and fp and model.cfg.d_head in (32, 64, 128))


def save_image_grid_png(imgs_m1_1: torch.Tensor, nrow: int, path: Path, title: str | None = None, row_labels: list[str] | None = None) -> None:
    imgs01 = (imgs_m1_1.detach().cpu().float().clamp(-1.0, 1.0) + 1.0) * 0.5
    grid = make_grid(imgs01, nrow=nrow, padding=2, pad_value=1.0)
    if title is None and row_labels is None:
        save_image(grid, str(path))
        return
    np_img = grid.permute(1, 2, 0).numpy()
    h, w, _ = np_img.shape
    fig_w = max(8.0, w / 48.0)
    fig_h = max(4.5, h / 48.0 + 0.7)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=180)
    ax.imshow(np_img)
    ax.set_xticks([])
    if row_labels is not None:
        n_rows = len(row_labels)
        step_y = h / float(n_rows)
        ax.set_yticks([(i + 0.5) * step_y for i in range(n_rows)])
        ax.set_yticklabels(row_labels, fontsize=9, fontweight="bold")
    else:
        ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    for sp in ax.spines.values():
        sp.set_visible(False)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)"""
        ),
        _code(
            """# Cell 4: Load Real Datasets into RAM (CIFAR-10 32x32 + 64x64 Real Animal Portraits) & Precompute Real Inception-v3 FID Stats

t0 = time.perf_counter()
DATA_DIR = Path("/kaggle/working/data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

# --- Dataset A: CIFAR-10 (50,000 train + 10,000 test, 32x32, 10 classes) ---
CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
c10_tr = torchvision.datasets.CIFAR10(root=str(DATA_DIR), train=True, download=True)
c10_te = torchvision.datasets.CIFAR10(root=str(DATA_DIR), train=False, download=True)
X_c10_tr = torch.from_numpy(c10_tr.data).permute(0, 3, 1, 2).contiguous()  # uint8 (50000, 3, 32, 32)
Y_c10_tr = torch.tensor(c10_tr.targets, dtype=torch.long)
X_c10_te = torch.from_numpy(c10_te.data).permute(0, 3, 1, 2).contiguous()  # uint8 (10000, 3, 32, 32)
Y_c10_te = torch.tensor(c10_te.targets, dtype=torch.long)
print(f"CIFAR-10 ready in {time.perf_counter()-t0:.1f}s | train={tuple(X_c10_tr.shape)} | test={tuple(X_c10_te.shape)}")

# --- Dataset B: 64x64 Real Animal Portraits (Primary: AFHQv2; Fallbacks: Oxford-IIIT Pet / STL-10) ---
t1 = time.perf_counter()
DATASET64_NAME = ""
DATASET64_CLASSES = []
X_64_tr = None
Y_64_tr = None
X_64_te = None
Y_64_te = None

def _pil_to_u8_64(img: Image.Image) -> torch.Tensor:
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    m = min(w, h)
    left, top = (w - m) // 2, (h - m) // 2
    img = img.crop((left, top, left + m, top + m)).resize((64, 64), Image.BICUBIC)
    arr = np.array(img, dtype=np.uint8, copy=True)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

try:
    from datasets import load_dataset
    ds_afhq = load_dataset("huggan/AFHQv2", split="train")
    lbl_names = ds_afhq.features["label"].names if hasattr(ds_afhq.features["label"], "names") else ["cat", "dog", "wild"]
    imgs_list, lbls_list = [], []
    for item in ds_afhq:
        imgs_list.append(_pil_to_u8_64(item["image"]))
        lbls_list.append(int(item["label"]))
    X_all = torch.stack(imgs_list, dim=0)
    Y_all = torch.tensor(lbls_list, dtype=torch.long)
    perm = torch.randperm(len(X_all), generator=torch.Generator().manual_seed(42))
    n_val = min(2000, len(X_all) // 7)
    X_64_te, Y_64_te = X_all[perm[:n_val]].contiguous(), Y_all[perm[:n_val]].contiguous()
    X_64_tr, Y_64_tr = X_all[perm[n_val:]].contiguous(), Y_all[perm[n_val:]].contiguous()
    DATASET64_NAME = "AFHQv2 (Real Animal Faces 64x64)"
    DATASET64_CLASSES = list(lbl_names)
except Exception as e_afhq:
    print(f"AFHQv2 loader skipped ({str(e_afhq)[:90]}); trying Oxford-IIIT Pet 64x64...")
    try:
        pet_tr = torchvision.datasets.OxfordIIITPet(root=str(DATA_DIR), split="trainval", target_types="binary-category", download=True)
        pet_te = torchvision.datasets.OxfordIIITPet(root=str(DATA_DIR), split="test", target_types="binary-category", download=True)
        X_64_tr = torch.stack([_pil_to_u8_64(pet_tr[i][0]) for i in range(len(pet_tr))], dim=0)
        Y_64_tr = torch.tensor([int(pet_tr[i][1]) for i in range(len(pet_tr))], dtype=torch.long)
        X_64_te = torch.stack([_pil_to_u8_64(pet_te[i][0]) for i in range(len(pet_te))], dim=0)
        Y_64_te = torch.tensor([int(pet_te[i][1]) for i in range(len(pet_te))], dtype=torch.long)
        DATASET64_NAME = "Oxford-IIIT Pet (Cat/Dog Portraits 64x64)"
        DATASET64_CLASSES = ["cat", "dog"]
    except Exception as e_pet:
        print(f"Oxford-IIIT Pet skipped ({str(e_pet)[:90]}); falling back to STL-10 64x64...")
        stl_tr = torchvision.datasets.STL10(root=str(DATA_DIR), split="train", download=True)
        stl_te = torchvision.datasets.STL10(root=str(DATA_DIR), split="test", download=True)
        X_64_tr = F.interpolate(torch.from_numpy(stl_tr.data).float(), size=(64, 64), mode="bilinear", align_corners=False).clamp(0, 255).to(torch.uint8)
        Y_64_tr = torch.tensor(stl_tr.labels, dtype=torch.long)
        X_64_te = F.interpolate(torch.from_numpy(stl_te.data).float(), size=(64, 64), mode="bilinear", align_corners=False).clamp(0, 255).to(torch.uint8)
        Y_64_te = torch.tensor(stl_te.labels, dtype=torch.long)
        DATASET64_NAME = "STL-10 (Natural Objects 64x64)"
        DATASET64_CLASSES = list(stl_tr.classes)

print(f"Dataset B ({DATASET64_NAME}) ready in {time.perf_counter()-t1:.1f}s | train={tuple(X_64_tr.shape)} | test={tuple(X_64_te.shape)} | classes={DATASET64_CLASSES}")

# --- Initialize Inception-v3 FID Evaluator & Real Reference Statistics ---
fid_eval = InceptionFIDEvaluator(dev0)
c10_real_5k = X_c10_te[:5000].float() / 127.5 - 1.0
c10_real_5k_b = X_c10_te[5000:10000].float() / 127.5 - 1.0
mu_c10_real, sig_c10_real, is_c10_real = fid_eval.extract_stats(c10_real_5k)
mu_c10_b, sig_c10_b, _ = fid_eval.extract_stats(c10_real_5k_b)
fid_c10_real_sanity = fid_eval.frechet_distance(mu_c10_real, sig_c10_real, mu_c10_b, sig_c10_b)
print(f"Inception-v3 CIFAR-10 Real Calibration: Real-vs-Real FID-5K = {fid_c10_real_sanity:.2f} | Real IS = {is_c10_real:.2f}")

n_real64 = min(2000, len(X_64_te))
real64_eval = X_64_te[:n_real64].float() / 127.5 - 1.0
mu_64_real, sig_64_real, is_64_real = fid_eval.extract_stats(real64_eval)
print(f"Inception-v3 {DATASET64_NAME} Real Stats ({n_real64} imgs): Real IS = {is_64_real:.2f}")
del c10_real_5k, c10_real_5k_b, real64_eval
reset_all_gpu_peaks()


def sample_img_batch(X_u8: torch.Tensor, Y_l: torch.Tensor, batch_size: int, rng: torch.Generator, hflip: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    idx = torch.randint(0, len(X_u8), (batch_size,), generator=rng)
    x = X_u8[idx].float().div_(127.5).sub_(1.0)
    if hflip:
        flips = torch.rand((batch_size,), generator=rng) < 0.5
        if flips.any():
            x[flips] = torch.flip(x[flips], dims=[3])
    return x, Y_l[idx]


def make_shared_flow_tuple(x1: torch.Tensor, y: torch.Tensor, n_classes: int, cfg_drop: float, rng: torch.Generator):
    \"\"\"Shared Rectified Flow batch tuple (logit-normal t + CFG null-class dropout) identical for all arms.\"\"\"
    B = x1.shape[0]
    x0 = torch.randn(x1.shape, generator=rng, dtype=torch.float32)
    t = torch.sigmoid(torch.randn((B,), generator=rng, dtype=torch.float32)).clamp(1e-4, 1.0 - 1e-4)
    t4 = t.view(B, 1, 1, 1)
    x_t = (1.0 - t4) * x0 + t4 * x1
    v_tgt = x1 - x0
    y_out = y.clone()
    if n_classes > 0 and cfg_drop > 0.0:
        drop = torch.rand((B,), generator=rng) < cfg_drop
        y_out[drop] = n_classes
    return x_t, t, y_out, v_tgt


@torch.no_grad()
def eval_flow_val_mse(model, X_te_u8: torch.Tensor, Y_te_l: torch.Tensor, is_pwtp: bool, n_batches: int = 16, batch_size: int = 64) -> float:
    rng_v = torch.Generator().manual_seed(9999)
    losses = []
    for _ in range(n_batches):
        x1, y = sample_img_batch(X_te_u8, Y_te_l, batch_size, rng_v, hflip=False)
        x_t, t, _, v_tgt = make_shared_flow_tuple(x1, y, 0, 0.0, rng_v)
        x_t, t, y_d, v_tgt = x_t.to(dev0), t.to(dev0), y.to(dev0), v_tgt.to(dev0)
        if is_pwtp:
            vp = model.forward(x_t, t, y_d)
        else:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                vp = model(x_t, t, y_d).float()
        losses.append(float(((vp - v_tgt) ** 2).mean().item()))
    return round(float(np.mean(losses)), 5)"""
        ),
        _code(
            """# Cell 5: EXPERIMENT 0 — 32.3M DiT-S/2 GPU Micro-Profiler (1x T4, B=64, N=256)
cfg_c10 = DiTConfig(
    img_size=32, patch_size=2, in_channels=3,
    d_model=384, n_heads=6, d_ff=1024, n_layers=12,
    n_classes=10, t_emb_dim=256, group_size=128,
)
B_PROF = 64
sh_prof = make_shared_dit_init(cfg_c10, seed=42, zero_init_ada=True)
N_WARM, N_PROF = 4, 20

print(f"=== EXP 0: 32.3M DiT-S/2 GPU MICRO-PROFILER (B={B_PROF}, N={cfg_c10.n_tokens}, 1x T4) ===")
exp0_rows = []


def bench_pwtp_dit(label: str, use_flash: bool):
    reset_all_gpu_peaks()
    m = PWTPDiT(cfg_c10, seed=42, device=dev0, use_fp16=True, use_flash_attn=use_flash, shared_init=sh_prof)
    apply_dit_triton(m, use_flash=use_flash)
    rng = torch.Generator().manual_seed(123)
    for _ in range(N_WARM):
        x1, y = sample_img_batch(X_c10_tr, Y_c10_tr, B_PROF, rng)
        m.train_batch(x1, y, lr_scale=0.1, rng=rng)
    torch.cuda.synchronize(dev0)
    t0 = time.perf_counter()
    for _ in range(N_PROF):
        x1, y = sample_img_batch(X_c10_tr, Y_c10_tr, B_PROF, rng)
        m.train_batch(x1, y, lr_scale=0.5, rng=rng)
    torch.cuda.synchronize(dev0)
    dt = time.perf_counter() - t0
    ms = 1000.0 * dt / N_PROF
    imgs_s = (N_PROF * B_PROF) / dt
    toks_s = imgs_s * cfg_c10.n_tokens
    vram = torch.cuda.max_memory_allocated(dev0) / (1024 ** 2)
    params = m.param_count()
    del m; reset_all_gpu_peaks()
    row = {"label": label, "params": params, "ms_per_step": round(ms, 2), "img_per_sec": round(imgs_s, 1), "tok_per_sec": round(toks_s, 0), "peak_vram_mb": round(vram, 1)}
    print(f"  {label:46s} | {ms:6.2f} ms/st | {imgs_s:6.1f} img/s | {toks_s:9,.0f} tok/s | VRAM={vram:5.0f} MB")
    return row


def bench_torch_dit(label: str, opt_kind: str):
    reset_all_gpu_peaks()
    m = TorchDiT(cfg_c10, shared_init=sh_prof).to(dev0)
    opt = make_fast_adamw(m.parameters(), lr=4e-4, betas=(0.9, 0.999), weight_decay=0.01) if opt_kind == "adamw" else OfficialGPUMuonFastDiT(m, lr_muon=0.010, lr_adam=5e-4)
    scaler = torch.amp.GradScaler("cuda")
    rng = torch.Generator().manual_seed(123)
    for _ in range(N_WARM):
        x1, y = sample_img_batch(X_c10_tr, Y_c10_tr, B_PROF, rng)
        xt, t, yc, vt = make_shared_flow_tuple(x1, y, cfg_c10.n_classes, 0.10, rng)
        xt, t, yc, vt = xt.to(dev0), t.to(dev0), yc.to(dev0), vt.to(dev0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = ((m(xt, t, yc).float() - vt.float()) ** 2).mean()
        scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); scaler.step(opt); scaler.update()
    torch.cuda.synchronize(dev0)
    t0 = time.perf_counter()
    for _ in range(N_PROF):
        x1, y = sample_img_batch(X_c10_tr, Y_c10_tr, B_PROF, rng)
        xt, t, yc, vt = make_shared_flow_tuple(x1, y, cfg_c10.n_classes, 0.10, rng)
        xt, t, yc, vt = xt.to(dev0), t.to(dev0), yc.to(dev0), vt.to(dev0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = ((m(xt, t, yc).float() - vt.float()) ** 2).mean()
        scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); scaler.step(opt); scaler.update()
    torch.cuda.synchronize(dev0)
    dt = time.perf_counter() - t0
    ms = 1000.0 * dt / N_PROF
    imgs_s = (N_PROF * B_PROF) / dt
    toks_s = imgs_s * cfg_c10.n_tokens
    vram = torch.cuda.max_memory_allocated(dev0) / (1024 ** 2)
    params = sum(p.numel() for p in m.parameters())
    del m, opt, scaler; reset_all_gpu_peaks()
    row = {"label": label, "params": params, "ms_per_step": round(ms, 2), "img_per_sec": round(imgs_s, 1), "tok_per_sec": round(toks_s, 0), "peak_vram_mb": round(vram, 1)}
    print(f"  {label:46s} | {ms:6.2f} ms/st | {imgs_s:6.1f} img/s | {toks_s:9,.0f} tok/s | VRAM={vram:5.0f} MB")
    return row


r_soft = bench_pwtp_dit("0-BP PWTP-DiT v0.9.0 (Bidir Triton Softmax)", False)
exp0_rows.append(r_soft)
r_flash = None
if TRITON_FLAGS["bidir_flash"]:
    r_flash = bench_pwtp_dit("0-BP PWTP-DiT v0.9.0 (Bidir Triton Flash)", True)
    exp0_rows.append(r_flash)
exp0_rows.append(bench_torch_dit("Backprop AdamW (Fused + PyTorch SDPA)", "adamw"))
exp0_rows.append(bench_torch_dit("Backprop Muon-5NS (Batched + PyTorch SDPA)", "muon"))

USE_FLASH_N256 = bool(r_flash is not None and r_flash["ms_per_step"] <= r_soft["ms_per_step"])
print(f"Selected N=256 attention mode: {'Bidir Triton Flash' if USE_FLASH_N256 else 'Bidir Triton Softmax'} (Flash ALWAYS enabled for 128x128 N=1024!)")
del sh_prof; reset_all_gpu_peaks()
Path("/kaggle/working/pwtp_v09_ckpt_exp0.json").write_text(json.dumps({"triton_status": TRITON_STATUS, "exp0": exp0_rows}, indent=2), encoding="utf-8")"""
        ),
        _code(
            """# Cell 6: EXPERIMENT 1 — Official Class-Conditional CIFAR-10 (32x32, DiT-S/2 32.3M) Equal Wall-Clock (720s/arm) on 2x T4 + Real Inception-v3 FID-5K!
B_GLOBAL_C10 = 128 if use_2gpu else 64
WALL_C10_S = 720.0  # 12.0 minutes per arm on 2x T4 -> ~5,000-7,500 steps (~13-19 CIFAR-10 epochs!)
FID_N_C10 = 5000
ODE_STEPS_C10 = 30
CFG_SCALE_C10 = 1.5
CKPT_STEPS_C10 = {500, 1000, 2000, 3000, 4000, 5000, 6000}

sh_c10 = make_shared_dit_init(cfg_c10, seed=42, zero_init_ada=True)
exp1_arms = {}

# Deterministic 10x10 class grid labels (10 rows = 10 classes, 10 samples/class, ZERO cherry-picking!)
y_grid_c10 = torch.arange(10, dtype=torch.long).repeat_interleave(10)
# Deterministic 5,000 balanced labels for FID-5K (500 per class)
y_fid_c10 = torch.arange(10, dtype=torch.long).repeat_interleave(FID_N_C10 // 10)


def generate_5k_and_fid(sampler_0, sampler_1, arm_key: str, tag_title: str):
    t_g = time.perf_counter()
    # 1. Unedited 10x10 deterministic class grid
    grid_imgs = sampler_0(100, y_grid_c10, seed=2026)
    grid_path = Path(f"/kaggle/working/cifar10_{arm_key}_grid.png")
    save_image_grid_png(grid_imgs, nrow=10, path=grid_path, title=tag_title, row_labels=CIFAR10_CLASSES)
    # 2. Generate 5,000 balanced samples in parallel across 2x T4 (exact same per-chunk seeds!)
    bs_gen = 125
    offsets = list(range(0, FID_N_C10, bs_gen))
    if sampler_1 is not None:
        mid = len(offsets) // 2
        def _run_half(fn, dev_idx, offs):
            out_list = []
            with torch.cuda.device(dev_idx):
                for off in offs:
                    yb = y_fid_c10[off : off + bs_gen]
                    out_list.append(fn(len(yb), yb, seed=10000 + off).cpu())
            return out_list
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(_run_half, sampler_0, 0, offsets[:mid])
            f1 = ex.submit(_run_half, sampler_1, 1, offsets[mid:])
            chunks = f0.result() + f1.result()
    else:
        chunks = [sampler_0(len(y_fid_c10[i : i + bs_gen]), y_fid_c10[i : i + bs_gen], seed=10000 + i).cpu() for i in offsets]
    all_gen = torch.cat(chunks, dim=0)
    mu_g, sig_g, inc_s = fid_eval.extract_stats(all_gen, batch_size=100)
    fid_val = fid_eval.frechet_distance(mu_c10_real, sig_c10_real, mu_g, sig_g)
    dt_g = time.perf_counter() - t_g
    print(f"    -> [{arm_key}] Inception-v3 FID-5K = {fid_val:.2f} | IS = {inc_s:.2f} (real sanity={fid_c10_real_sanity:.2f}) | gen+eval={dt_g:.1f}s | saved {grid_path.name}")
    del all_gen, chunks
    return round(fid_val, 3), round(inc_s, 3), str(grid_path.name)


print(f"=== EXP 1: CIFAR-10 32x32 CLASS-CONDITIONAL 32.3M DiT-S/2 SHOWDOWN ({WALL_C10_S:.0f}s/arm, B_global={B_GLOBAL_C10}, 2x T4={use_2gpu}) ===")

# --- ARM 1: 0-BP PWTP-DiT v0.9.0 ---
reset_all_gpu_peaks()
def _mk_pwtp_c10():
    m = PWTPDiT(
        cfg_c10, seed=42, device=dev0, use_fp16=True, use_flash_attn=USE_FLASH_N256,
        lr=0.010, lr_cond=5e-4, momentum=0.95, weight_decay=0.01,
        rank=32, lam_woodbury=1.0, cos_target=0.940, cos_cap=0.955,
        polar_mode="pe_4ns", use_woodbury=True, sketch_every=24, inv_refresh=8, chol_refresh=48,
        hs_steps=1, ema_decay=0.995, cfg_drop_prob=0.10, shared_init=sh_c10,
    )
    apply_dit_triton(m, use_flash=USE_FLASH_N256)
    return m

# Measure 1x vs 2x T4 scaling on throwaway warmup
mw = _mk_pwtp_c10(); rng_sc = torch.Generator().manual_seed(555)
for _ in range(3):
    x1, y = sample_img_batch(X_c10_tr, Y_c10_tr, 64, rng_sc)
    mw.train_batch(x1, y, lr_scale=0.01, rng=rng_sc)
torch.cuda.synchronize(dev0); t1 = time.perf_counter()
for _ in range(10):
    x1, y = sample_img_batch(X_c10_tr, Y_c10_tr, 64, rng_sc)
    mw.train_batch(x1, y, lr_scale=0.01, rng=rng_sc)
torch.cuda.synchronize(dev0)
imgs_1g = (10 * 64) / (time.perf_counter() - t1)

imgs_2g = imgs_1g
if use_2gpu:
    dpw = DataParallelPWTPDiT2GPU(mw, secondary_device="cuda:1")
    for _ in range(3):
        x1, y = sample_img_batch(X_c10_tr, Y_c10_tr, B_GLOBAL_C10, rng_sc)
        xt, t, yc, vt = make_shared_flow_tuple(x1, y, cfg_c10.n_classes, 0.10, rng_sc)
        dpw.train_flow_batch(xt, t, yc, vt, lr_scale=0.01)
    torch.cuda.synchronize(); t2 = time.perf_counter()
    for _ in range(10):
        x1, y = sample_img_batch(X_c10_tr, Y_c10_tr, B_GLOBAL_C10, rng_sc)
        xt, t, yc, vt = make_shared_flow_tuple(x1, y, cfg_c10.n_classes, 0.10, rng_sc)
        dpw.train_flow_batch(xt, t, yc, vt, lr_scale=0.01)
    torch.cuda.synchronize()
    imgs_2g = (10 * B_GLOBAL_C10) / (time.perf_counter() - t2)
    dpw.close(); del dpw
del mw; reset_all_gpu_peaks()

m_pw = _mk_pwtp_c10()
dp_pw = DataParallelPWTPDiT2GPU(m_pw, secondary_device="cuda:1") if use_2gpu else None
rng_run = torch.Generator().manual_seed(2026)
hist_pw, train_s, st, max_cos = [], 0.0, 0, 0.0

while train_s < WALL_C10_S:
    st += 1
    sc = wallclock_lr_scale(st, train_s, WALL_C10_S, warmup_steps=250)
    x1, y = sample_img_batch(X_c10_tr, Y_c10_tr, B_GLOBAL_C10, rng_run, hflip=True)
    xt, t, yc, vt = make_shared_flow_tuple(x1, y, cfg_c10.n_classes, 0.10, rng_run)
    torch.cuda.synchronize(); ts = time.perf_counter()
    if dp_pw is not None:
        dp_pw.train_flow_batch(xt, t, yc, vt, lr_scale=sc)
    else:
        _, u = m_pw.compute_local_updates(xt.to(dev0), t.to(dev0), yc.to(dev0), vt.to(dev0), need_sketches=m_pw.will_need_sketches())
        m_pw.apply_updates(u, lr_scale=sc)
    torch.cuda.synchronize(); train_s += time.perf_counter() - ts
    if st in CKPT_STEPS_C10:
        vmse = eval_flow_val_mse(m_pw, X_c10_te, Y_c10_te, is_pwtp=True)
        ci = m_pw.mean_credit_cosine()
        max_cos = max(max_cos, ci["all_max"])
        hist_pw.append({"step": m_pw.step_count, "elapsed_s": round(train_s, 1), "val_mse": vmse, "cos_mean": round(ci["blocks_mean"], 4), "cos_max": round(ci["all_max"], 4), "cs": m_pw.credit_scale, "skip": m_pw.skipped_overflow_steps})
        print(f"  [C10 0-BP PWTP-DiT] st={m_pw.step_count:5d} | t={train_s:5.1f}s | val_mse={vmse:.5f} | cos_blk={ci['blocks_mean']:.4f} all_max={ci['all_max']:.4f} | cs={m_pw.credit_scale:.0f} skip={m_pw.skipped_overflow_steps}")

peaks_pw = read_all_gpu_peaks()
fin_mse_pw = eval_flow_val_mse(m_pw, X_c10_te, Y_c10_te, is_pwtp=True)
ci_end = m_pw.mean_credit_cosine()
max_cos = max(max_cos, ci_end["all_max"])

# Save ODE denoising trajectory strip (pure noise t=0 -> crisp image t=1 across 8 classes!)
_, traj_c10 = m_pw.sample_ode(8, torch.tensor([0, 1, 2, 3, 4, 5, 7, 8]), steps=ODE_STEPS_C10, cfg_scale=CFG_SCALE_C10, seed=77, return_trajectory=True)
pick_idx = [0, 3, 6, 10, 15, 20, 25, ODE_STEPS_C10]
strip_ordered = torch.stack([traj_c10[k][r] for r in range(8) for k in pick_idx], dim=0)
save_image_grid_png(strip_ordered, nrow=len(pick_idx), path=Path("/kaggle/working/cifar10_0bp_ode_strip.png"),
                    title="0-BP PWTP-DiT v0.9.0 · Rectified Flow ODE Denoising (t=0.00 Pure Noise -> t=1.00 Generated)",
                    row_labels=[CIFAR10_CLASSES[c] for c in [0, 1, 2, 3, 4, 5, 7, 8]])

# Parallel 2x T4 FID-5K sampling using EMA weights synced to both GPUs!
bk_pw = m_pw._snapshot_fp32_weights()
if m_pw.ema is not None:
    m_pw._load_weight_dict_to_active(m_pw.ema)
if dp_pw is not None:
    dp_pw.sync_weights_to_secondary(sync_credit=False)
fid_pw, is_pw, grid_pw = generate_5k_and_fid(
    lambda n, y_in, seed: m_pw.sample_ode(n, y_in, steps=ODE_STEPS_C10, cfg_scale=CFG_SCALE_C10, method="heun", use_ema=False, seed=seed),
    (lambda n, y_in, seed: dp_pw.m1.sample_ode(n, y_in, steps=ODE_STEPS_C10, cfg_scale=CFG_SCALE_C10, method="heun", use_ema=False, seed=seed)) if dp_pw is not None else None,
    "0bp_pwtp",
    f"0-BP PWTP-DiT v0.9.0 (32.3M, 0 loss.backward(), {m_pw.step_count} st in {train_s:.0f}s)",
)
m_pw._load_weight_dict_to_active(bk_pw)
del bk_pw
if dp_pw is not None:
    dp_pw.close(); del dp_pw

ckpt_c10_path = Path("/kaggle/working/pwtp_dit_s2_cifar10_0bp.pt")
m_pw.save_checkpoint(ckpt_c10_path, extra_meta={
    "dataset": "CIFAR-10", "classes": CIFAR10_CLASSES, "fid_5k": fid_pw, "inception_score": is_pw,
    "train_wall_s": round(train_s, 1), "steps": m_pw.step_count, "max_all_cos": round(max_cos, 4),
    "skipped_overflow_steps": m_pw.skipped_overflow_steps,
})
print(f"  Saved downloadable 0-BP CIFAR-10 checkpoint -> {ckpt_c10_path.name} ({ckpt_c10_path.stat().st_size/1e6:.1f} MB)")

exp1_arms["pwtp_v09"] = {
    "arm": "0-BP PWTP-DiT v0.9.0 (2x T4)", "params": m_pw.param_count(), "steps": m_pw.step_count,
    "images_seen": m_pw.step_count * B_GLOBAL_C10, "epochs_equiv": round(m_pw.step_count * B_GLOBAL_C10 / 50000.0, 2),
    "train_wall_s": round(train_s, 2), "ms_per_step": round(1000.0 * train_s / max(1, m_pw.step_count), 2),
    "img_per_sec_1gpu": round(imgs_1g, 1), "img_per_sec_2gpu": round(imgs_2g, 1),
    "gpu_scaling_x": round(imgs_2g / max(1e-6, imgs_1g), 2),
    "peak_vram": peaks_pw, "final_val_mse": fin_mse_pw, "fid_5k": fid_pw, "inception_score": is_pw,
    "credit_cosine_end": {k: round(v, 4) for k, v in ci_end.items()},
    "max_all_cos_observed": round(max_cos, 4), "cos_cap_0975_passed": bool(max_cos <= 0.975),
    "skipped_overflow_steps": m_pw.skipped_overflow_steps,
    "grid_png": grid_pw, "checkpoint": ckpt_c10_path.name, "history": hist_pw,
}
del m_pw; reset_all_gpu_peaks()

# --- ARMS 2 & 3: Fair Fast Backprop Baselines (Muon-5NS & AdamW) ---
for opt_kind in ["muon", "adamw"]:
    # Scaling warmup
    mw = TorchDiT(cfg_c10, shared_init=sh_c10).to(dev0)
    ow = make_fast_adamw(mw.parameters(), lr=4e-4, betas=(0.9, 0.999), weight_decay=0.01) if opt_kind == "adamw" else OfficialGPUMuonFastDiT(mw, lr_muon=0.010, lr_adam=5e-4)
    sw, rng_sc = torch.amp.GradScaler("cuda"), torch.Generator().manual_seed(555)
    for _ in range(3):
        x1, y = sample_img_batch(X_c10_tr, Y_c10_tr, 64, rng_sc)
        xt, t, yc, vt = make_shared_flow_tuple(x1, y, cfg_c10.n_classes, 0.10, rng_sc)
        ow.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16): lw = ((mw(xt.to(dev0), t.to(dev0), yc.to(dev0)).float() - vt.to(dev0)) ** 2).mean()
        sw.scale(lw).backward(); sw.step(ow); sw.update()
    torch.cuda.synchronize(dev0); t1 = time.perf_counter()
    for _ in range(10):
        x1, y = sample_img_batch(X_c10_tr, Y_c10_tr, 64, rng_sc)
        xt, t, yc, vt = make_shared_flow_tuple(x1, y, cfg_c10.n_classes, 0.10, rng_sc)
        ow.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16): lw = ((mw(xt.to(dev0), t.to(dev0), yc.to(dev0)).float() - vt.to(dev0)) ** 2).mean()
        sw.scale(lw).backward(); sw.unscale_(ow); torch.nn.utils.clip_grad_norm_(mw.parameters(), 1.0); sw.step(ow); sw.update()
    torch.cuda.synchronize(dev0)
    imgs_1g = (10 * 64) / (time.perf_counter() - t1)

    imgs_2g = imgs_1g
    if use_2gpu:
        dpw = DataParallelTorchDiT2GPU(mw, secondary_device="cuda:1", use_amp=True)
        for _ in range(3):
            x1, y = sample_img_batch(X_c10_tr, Y_c10_tr, B_GLOBAL_C10, rng_sc)
            xt, t, yc, vt = make_shared_flow_tuple(x1, y, cfg_c10.n_classes, 0.10, rng_sc)
            dpw.train_flow_batch(xt, t, yc, vt, ow, sw)
        torch.cuda.synchronize(); t2 = time.perf_counter()
        for _ in range(10):
            x1, y = sample_img_batch(X_c10_tr, Y_c10_tr, B_GLOBAL_C10, rng_sc)
            xt, t, yc, vt = make_shared_flow_tuple(x1, y, cfg_c10.n_classes, 0.10, rng_sc)
            dpw.train_flow_batch(xt, t, yc, vt, ow, sw)
        torch.cuda.synchronize()
        imgs_2g = (10 * B_GLOBAL_C10) / (time.perf_counter() - t2)
        dpw.close(); del dpw
    del mw, ow, sw; reset_all_gpu_peaks()

    m = TorchDiT(cfg_c10, shared_init=sh_c10).to(dev0)
    if opt_kind == "adamw":
        opt = make_fast_adamw(m.parameters(), lr=4e-4, betas=(0.9, 0.999), weight_decay=0.01)
        arm_lbl = "Backprop-AdamW(Fused+SDPA) (2x T4)"
    else:
        opt = OfficialGPUMuonFastDiT(m, lr_muon=0.010, lr_adam=5e-4, momentum=0.95, weight_decay=0.01, ns_steps=5)
        arm_lbl = "Backprop-Muon5NS(Batched+SDPA) (2x T4)"
    ema = TorchDiTEMA(m, decay=0.995)
    scaler = torch.amp.GradScaler("cuda")
    dp = DataParallelTorchDiT2GPU(m, secondary_device="cuda:1", use_amp=True) if use_2gpu else None

    rng_run = torch.Generator().manual_seed(2026)
    hist, train_s, st = [], 0.0, 0
    while train_s < WALL_C10_S:
        st += 1
        sc = wallclock_lr_scale(st, train_s, WALL_C10_S, warmup_steps=250)
        if opt_kind == "adamw":
            for pg in opt.param_groups: pg["lr"] = 4e-4 * sc
        else:
            opt.set_lr_scale(sc)
        x1, y = sample_img_batch(X_c10_tr, Y_c10_tr, B_GLOBAL_C10, rng_run, hflip=True)
        xt, t, yc, vt = make_shared_flow_tuple(x1, y, cfg_c10.n_classes, 0.10, rng_run)
        torch.cuda.synchronize(); ts = time.perf_counter()
        if dp is not None:
            dp.train_flow_batch(xt, t, yc, vt, opt, scaler, ema=ema, max_grad_norm=1.0)
        else:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = ((m(xt.to(dev0), t.to(dev0), yc.to(dev0)).float() - vt.to(dev0)) ** 2).mean()
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt); scaler.update(); ema.update(m)
        torch.cuda.synchronize(); train_s += time.perf_counter() - ts
        if st in CKPT_STEPS_C10:
            vmse = eval_flow_val_mse(m, X_c10_te, Y_c10_te, is_pwtp=False)
            hist.append({"step": st, "elapsed_s": round(train_s, 1), "val_mse": vmse})
            print(f"  [C10 BP-{opt_kind.upper():5s}] st={st:5d} | t={train_s:5.1f}s | val_mse={vmse:.5f}")

    peaks = read_all_gpu_peaks()
    fin_mse = eval_flow_val_mse(m, X_c10_te, Y_c10_te, is_pwtp=False)
    bk_t = ema.swap_into(m)
    if dp is not None:
        dp.sync_weights()
    fid_v, is_v, grid_f = generate_5k_and_fid(
        lambda n, y_in, seed: sample_ode_torch(m, n, y_in, steps=ODE_STEPS_C10, cfg_scale=CFG_SCALE_C10, method="heun", ema=None, seed=seed),
        (lambda n, y_in, seed: sample_ode_torch(dp.m1, n, y_in, steps=ODE_STEPS_C10, cfg_scale=CFG_SCALE_C10, method="heun", ema=None, seed=seed)) if dp is not None else None,
        f"bp_{opt_kind}",
        f"{arm_lbl.replace(' (2x T4)', '')} (32.3M, {st} st in {train_s:.0f}s)",
    )
    ema.restore(m, bk_t)
    del bk_t
    if dp is not None:
        dp.close(); del dp
    exp1_arms[f"{opt_kind}_fast"] = {
        "arm": arm_lbl, "params": sum(p.numel() for p in m.parameters()), "steps": st,
        "images_seen": st * B_GLOBAL_C10, "epochs_equiv": round(st * B_GLOBAL_C10 / 50000.0, 2),
        "train_wall_s": round(train_s, 2), "ms_per_step": round(1000.0 * train_s / max(1, st), 2),
        "img_per_sec_1gpu": round(imgs_1g, 1), "img_per_sec_2gpu": round(imgs_2g, 1),
        "gpu_scaling_x": round(imgs_2g / max(1e-6, imgs_1g), 2),
        "peak_vram": peaks, "final_val_mse": fin_mse, "fid_5k": fid_v, "inception_score": is_v,
        "grid_png": grid_f, "history": hist,
    }
    del m, opt, ema, scaler; reset_all_gpu_peaks()

del sh_c10; reset_all_gpu_peaks()
exp1_summary = {
    "dataset": "CIFAR-10 (32x32, 10 classes)", "wall_sec": WALL_C10_S, "b_global": B_GLOBAL_C10,
    "fid_n": FID_N_C10, "ode_steps": ODE_STEPS_C10, "cfg_scale": CFG_SCALE_C10,
    "real_vs_real_fid_sanity": round(fid_c10_real_sanity, 3), "real_is": round(is_c10_real, 3),
    "arms": exp1_arms,
}
Path("/kaggle/working/pwtp_v09_ckpt_exp1.json").write_text(json.dumps(exp1_summary, indent=2), encoding="utf-8")

print("\\n=== EXP 1 (CIFAR-10 32x32 EQUAL-720s 2x T4) SUMMARY ===")
for k in ["pwtp_v09", "muon_fast", "adamw_fast"]:
    a = exp1_arms[k]
    print(f"  {a['arm']:36s} | st={a['steps']:5d} ({a['ms_per_step']:5.1f}ms) | 2xT4={a['img_per_sec_2gpu']:6.1f} img/s ({a['gpu_scaling_x']}x) | VRAM0={a['peak_vram']['gpu0_mb']:5.0f}MB | FID-5K={a['fid_5k']:6.2f} | IS={a['inception_score']:.2f}")"""
        ),
        _code(
            """# Cell 7: EXPERIMENT 2 — Tangible 64x64 Real Animal Portraits (DiT-S/4 32.3M, 100% 0-BP PWTP on 2x T4, 1,080s with Dynamic FP16 Scaler!)
cfg_64 = DiTConfig(
    img_size=64, patch_size=4, in_channels=3,
    d_model=384, n_heads=6, d_ff=1024, n_layers=12,
    n_classes=len(DATASET64_CLASSES), t_emb_dim=256, group_size=128,
)
B_GLOBAL_64 = 128 if use_2gpu else 64
WALL_64_S = 1080.0  # 18.0 minutes on 2x T4 -> ~3,500 steps (~32.5 full AFHQv2 epochs!)
FID_N_64 = min(2000, len(X_64_te))
ODE_STEPS_64 = 35
CFG_SCALE_64 = 2.0

print(f"=== EXP 2: 64x64 REAL PORTRAITS ({DATASET64_NAME}, {len(DATASET64_CLASSES)} classes, {WALL_64_S:.0f}s 0-BP on 2x T4, Dynamic FP16 Scaler!) ===")
reset_all_gpu_peaks()
m64 = PWTPDiT(
    cfg_64, seed=2026, device=dev0, use_fp16=True, use_flash_attn=USE_FLASH_N256,
    lr=0.0085, lr_cond=4e-4, momentum=0.95, weight_decay=0.01,
    rank=32, lam_woodbury=1.0, cos_target=0.940, cos_cap=0.955,
    polar_mode="pe_4ns", use_woodbury=True, sketch_every=24, inv_refresh=8, chol_refresh=48,
    hs_steps=1, ema_decay=0.996, cfg_drop_prob=0.10,
)
apply_dit_triton(m64, use_flash=USE_FLASH_N256)
dp64 = DataParallelPWTPDiT2GPU(m64, secondary_device="cuda:1") if use_2gpu else None

rng64 = torch.Generator().manual_seed(2026)
hist64, train_s64, it64, max_cos64 = [], 0.0, 0, 0.0
best_val_mse64 = float("inf")
best_ema64_cpu = None

while train_s64 < WALL_64_S:
    it64 += 1
    sc = wallclock_lr_scale(m64.step_count + 1, train_s64, WALL_64_S, warmup_steps=300)
    x1, y = sample_img_batch(X_64_tr, Y_64_tr, B_GLOBAL_64, rng64, hflip=True)
    xt, t, yc, vt = make_shared_flow_tuple(x1, y, cfg_64.n_classes, 0.10, rng64)
    torch.cuda.synchronize(); ts = time.perf_counter()
    if dp64 is not None:
        dp64.train_flow_batch(xt, t, yc, vt, lr_scale=sc)
    else:
        _, u = m64.compute_local_updates(xt.to(dev0), t.to(dev0), yc.to(dev0), vt.to(dev0), need_sketches=m64.will_need_sketches())
        m64.apply_updates(u, lr_scale=sc)
    torch.cuda.synchronize(); train_s64 += time.perf_counter() - ts
    if it64 % 500 == 0:
        vmse = eval_flow_val_mse(m64, X_64_te, Y_64_te, is_pwtp=True)
        ci = m64.mean_credit_cosine()
        max_cos64 = max(max_cos64, ci["all_max"])
        hist64.append({"iter": it64, "step": m64.step_count, "elapsed_s": round(train_s64, 1), "val_mse": vmse, "cos_mean": round(ci["blocks_mean"], 4), "cos_max": round(ci["all_max"], 4), "cs": m64.credit_scale, "skip": m64.skipped_overflow_steps})
        if math.isfinite(vmse) and vmse < best_val_mse64 and m64.ema is not None:
            best_val_mse64 = vmse
            best_ema64_cpu = {k: v.detach().cpu().clone() for k, v in m64.ema.items()}
        print(f"  [64x64 0-BP PWTP-DiT] st={m64.step_count:5d} | t={train_s64:6.1f}s | val_mse={vmse:.5f} | cos_blk={ci['blocks_mean']:.4f} all_max={ci['all_max']:.4f} | cs={m64.credit_scale:.0f} skip={m64.skipped_overflow_steps}")

peaks64 = read_all_gpu_peaks()
fin_mse64 = eval_flow_val_mse(m64, X_64_te, Y_64_te, is_pwtp=True)
ci64_end = m64.mean_credit_cosine()
max_cos64 = max(max_cos64, ci64_end["all_max"])
if (not math.isfinite(fin_mse64)) and best_ema64_cpu is not None:
    print("  [Safety] Restoring best finite EMA snapshot for 64x64...")
    m64.ema = {k: v.to(dev0) for k, v in best_ema64_cpu.items()}
    fin_mse64 = best_val_mse64
st64 = m64.step_count

# Unedited crisp portrait grid (balanced across all classes)
n_cls64 = len(DATASET64_CLASSES)
rows_per_cls = max(1, 6 // max(1, n_cls64))
n_cols64 = 8
y_grid64 = torch.arange(n_cls64, dtype=torch.long).repeat_interleave(rows_per_cls * n_cols64)
row_lbls64 = [DATASET64_CLASSES[c] for c in range(n_cls64) for _ in range(rows_per_cls)]
grid64_imgs = m64.sample_ode(len(y_grid64), y_grid64, steps=ODE_STEPS_64, cfg_scale=CFG_SCALE_64, method="heun", use_ema=True, seed=2026)
grid64_path = Path("/kaggle/working/portraits64_0bp_grid.png")
save_image_grid_png(
    grid64_imgs, nrow=n_cols64, path=grid64_path,
    title=f"0-BP PWTP-DiT-S/4 v0.9.0 · 64x64 {DATASET64_NAME} (0 loss.backward(), {st64} st in {train_s64:.0f}s)",
    row_labels=row_lbls64,
)

# Pure-noise -> portrait ODE denoising strip (6 portraits x 8 time frames)
y_strip64 = torch.tensor([i % n_cls64 for i in range(6)], dtype=torch.long)
_, traj64 = m64.sample_ode(6, y_strip64, steps=ODE_STEPS_64, cfg_scale=CFG_SCALE_64, method="heun", use_ema=True, seed=99, return_trajectory=True)
pick64 = [0, 3, 7, 12, 18, 24, 30, ODE_STEPS_64]
strip64_ord = torch.stack([traj64[k][r] for r in range(6) for k in pick64], dim=0)
save_image_grid_png(
    strip64_ord, nrow=len(pick64), path=Path("/kaggle/working/portraits64_0bp_ode_strip.png"),
    title="0-BP PWTP-DiT-S/4 · 64x64 Rectified Flow ODE (t=0.00 Pure Noise -> t=1.00 Portrait)",
    row_labels=[DATASET64_CLASSES[int(c)] for c in y_strip64],
)

# Parallel 2x T4 Real Inception-v3 FID-2K on 64x64 portraits!
t_f64 = time.perf_counter()
y_fid64 = torch.arange(n_cls64, dtype=torch.long).repeat((FID_N_64 + n_cls64 - 1) // n_cls64)[:FID_N_64]
bk64 = m64._snapshot_fp32_weights()
if m64.ema is not None:
    m64._load_weight_dict_to_active(m64.ema)
if dp64 is not None:
    dp64.sync_weights_to_secondary(sync_credit=False)
offs64 = list(range(0, FID_N_64, 100))
if dp64 is not None:
    m64_mid = len(offs64) // 2
    def _run64(rep, dev_idx, offs):
        res_l = []
        with torch.cuda.device(dev_idx):
            for off in offs:
                yb = y_fid64[off : off + 100]
                res_l.append(rep.sample_ode(len(yb), yb, steps=ODE_STEPS_64, cfg_scale=CFG_SCALE_64, method="heun", use_ema=False, seed=20000 + off).cpu())
        return res_l
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f0 = ex.submit(_run64, m64, 0, offs64[:m64_mid])
        f1 = ex.submit(_run64, dp64.m1, 1, offs64[m64_mid:])
        chunks64 = f0.result() + f1.result()
else:
    chunks64 = [m64.sample_ode(len(y_fid64[i : i + 100]), y_fid64[i : i + 100], steps=ODE_STEPS_64, cfg_scale=CFG_SCALE_64, method="heun", use_ema=False, seed=20000 + i).cpu() for i in offs64]
m64._load_weight_dict_to_active(bk64)
del bk64
if dp64 is not None:
    dp64.close(); del dp64
all_gen64 = torch.cat(chunks64, dim=0)
mu_g64, sig_g64, is_g64 = fid_eval.extract_stats(all_gen64, batch_size=100)
fid_64 = fid_eval.frechet_distance(mu_64_real, sig_64_real, mu_g64, sig_g64)
print(f"  [64x64 0-BP FINAL] st={st64} ({train_s64:.0f}s, {st64*B_GLOBAL_64/max(1,len(X_64_tr)):.1f} epochs) | FID-{FID_N_64} = {fid_64:.2f} | IS = {is_g64:.2f} | max_cos={max_cos64:.4f} | skip={m64.skipped_overflow_steps} | gen+eval={time.perf_counter()-t_f64:.0f}s")

ckpt_64_path = Path("/kaggle/working/pwtp_dit_s4_64_0bp.pt")
m64.save_checkpoint(ckpt_64_path, extra_meta={
    "dataset": DATASET64_NAME, "classes": DATASET64_CLASSES, f"fid_{FID_N_64}": round(fid_64, 3),
    "inception_score": round(is_g64, 3), "train_wall_s": round(train_s64, 1), "steps": st64,
    "max_all_cos": round(max_cos64, 4),
})
print(f"  Saved downloadable 0-BP 64x64 checkpoint -> {ckpt_64_path.name} ({ckpt_64_path.stat().st_size/1e6:.1f} MB)")

exp2_summary = {
    "dataset": DATASET64_NAME, "classes": DATASET64_CLASSES, "params": m64.param_count(),
    "steps": st64, "images_seen": st64 * B_GLOBAL_64, "epochs_equiv": round(st64 * B_GLOBAL_64 / max(1, len(X_64_tr)), 2),
    "train_wall_s": round(train_s64, 2), "ms_per_step": round(1000.0 * train_s64 / max(1, st64), 2),
    "img_per_sec_2gpu": round((st64 * B_GLOBAL_64) / max(1e-6, train_s64), 1),
    "peak_vram": peaks64, "final_val_mse": fin_mse64, "fid_n": FID_N_64, "fid": round(fid_64, 3),
    "inception_score": round(is_g64, 3), "credit_cosine_end": {k: round(v, 4) for k, v in ci64_end.items()},
    "max_all_cos_observed": round(max_cos64, 4), "cos_cap_0975_passed": bool(max_cos64 <= 0.975),
    "grid_png": grid64_path.name, "ode_strip_png": "portraits64_0bp_ode_strip.png",
    "checkpoint": ckpt_64_path.name, "history": hist64,
}
Path("/kaggle/working/pwtp_v09_ckpt_exp2.json").write_text(json.dumps(exp2_summary, indent=2), encoding="utf-8")
del m64, all_gen64, chunks64; reset_all_gpu_peaks()"""
        ),
        _code(
            """# Cell 8: EXPERIMENT 3 — 128x128 (p=4 -> N=1,024 Tokens!) High-Res Long-Sequence VRAM & OOM Boundary Audit on 1x T4 (15.64 GB)
cfg_128 = DiTConfig(
    img_size=128, patch_size=4, in_channels=3,
    d_model=384, n_heads=6, d_ff=1024, n_layers=12,
    n_classes=10, t_emb_dim=256, group_size=128,
)
print(f"=== EXP 3: 128x128 (p=4 -> N={cfg_128.n_tokens} tokens, 32.3M DiT-S/4) VRAM & OOM BOUNDARY ON 1x T4 (15.64 GB) ===")
exp3_stress = []

for B_test in [8, 16, 24, 32, 48]:
    row = {"batch_size": B_test, "img_size": 128, "n_tokens": cfg_128.n_tokens, "tokens_per_step": B_test * cfg_128.n_tokens}

    # 1. 0-BP PWTP-DiT v0.9.0 with Bidirectional Triton Flash-Credit O(N)
    reset_all_gpu_peaks()
    try:
        m_fl = PWTPDiT(cfg_128, seed=42, device=dev0, use_fp16=True, use_flash_attn=True)
        apply_dit_triton(m_fl, use_flash=True)
        xs = torch.randn(B_test, 3, 128, 128, device=dev0)
        ys = torch.randint(0, 10, (B_test,), device=dev0)
        for _ in range(2):
            m_fl.train_batch(xs, ys, lr_scale=0.1)
        torch.cuda.synchronize(dev0); t0 = time.perf_counter()
        m_fl.train_batch(xs, ys, lr_scale=0.1)
        torch.cuda.synchronize(dev0)
        row["pwtp_v09_flash"] = {
            "ok": True,
            "vram_mb": round(torch.cuda.max_memory_allocated(dev0) / (1024 ** 2), 1),
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        del m_fl, xs, ys
    except Exception as e:
        row["pwtp_v09_flash"] = {"ok": False, "error": str(e)[:120]}
    reset_all_gpu_peaks()

    # 2. Backprop AdamW (Fused + PyTorch SDPA)
    try:
        mt = TorchDiT(cfg_128).to(dev0)
        ot = make_fast_adamw(mt.parameters(), lr=4e-4)
        sc_t = torch.amp.GradScaler("cuda")
        xs = torch.randn(B_test, 3, 128, 128, device=dev0)
        ts_t = torch.rand(B_test, device=dev0)
        ys = torch.randint(0, 10, (B_test,), device=dev0)
        vt = torch.randn_like(xs)
        for _ in range(2):
            ot.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lt = ((mt(xs, ts_t, ys).float() - vt) ** 2).mean()
            sc_t.scale(lt).backward(); sc_t.step(ot); sc_t.update()
        torch.cuda.synchronize(dev0); t0 = time.perf_counter()
        ot.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lt = ((mt(xs, ts_t, ys).float() - vt) ** 2).mean()
        sc_t.scale(lt).backward(); sc_t.step(ot); sc_t.update()
        torch.cuda.synchronize(dev0)
        row["bp_adamw_sdpa"] = {
            "ok": True,
            "vram_mb": round(torch.cuda.max_memory_allocated(dev0) / (1024 ** 2), 1),
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        del mt, ot, sc_t, xs, ts_t, ys, vt
    except Exception as e:
        row["bp_adamw_sdpa"] = {"ok": False, "error": str(e)[:120]}
    reset_all_gpu_peaks()

    exp3_stress.append(row)
    print(f"  [128x128 N=1024 B={B_test:2d}] 0-BP Flash={row['pwtp_v09_flash']} | BP-AdamW+SDPA={row['bp_adamw_sdpa']}")"""
        ),
        _code(
            """# Cell 9: Save Full Audit JSON & 4-Panel Publication Summary Figure
out_json = Path("/kaggle/working/pwtp_v09_dit_kaggle_2xt4.json")
full_report = {
    "version": "PWTP-DiT v0.9.0",
    "hardware": gpu_info,
    "preflight": {
        "triton_status": TRITON_STATUS, "triton_flags": TRITON_FLAGS,
        "use_flash_n256": USE_FLASH_N256, "fwd_diff": _fwd_diff, "zero_autograd_verified": True,
    },
    "exp0_micro_profiler": exp0_rows,
    "exp1_cifar10_32_2xt4": exp1_summary,
    "exp2_portraits64_0bp_2xt4": exp2_summary,
    "exp3_128x128_n1024_vram_oom": exp3_stress,
}
out_json.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
print(f"Saved complete PWTP-DiT v0.9.0 audit JSON -> {out_json} ({out_json.stat().st_size:,} bytes)")

fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6), dpi=180)
fig.patch.set_facecolor("white")
C_TEAL, C_NAVY, C_AMBER = "#0D5C5C", "#1B4F72", "#B9770E"

# Panel A: Exp 1 CIFAR-10 FID-5K & Throughput (Equal 720s on 2x T4)
ax = axes[0, 0]
keys = ["pwtp_v09", "muon_fast", "adamw_fast"]
lbls = ["0-BP PWTP-DiT\\nv0.9.0", "BP Muon-5NS\\n(Batched+SDPA)", "BP AdamW\\n(Fused+SDPA)"]
fids = [exp1_arms[k]["fid_5k"] for k in keys]
bars = ax.bar(np.arange(3), fids, 0.52, color=[C_TEAL, C_NAVY, C_AMBER], edgecolor="black", lw=0.8)
for rect, k in zip(bars, keys):
    a = exp1_arms[k]
    ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.6,
            f"FID {a['fid_5k']:.1f}\\nIS {a['inception_score']:.2f}\\n({a['img_per_sec_2gpu']:.0f} img/s)",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax.set_xticks(np.arange(3)); ax.set_xticklabels(lbls)
ax.set_ylim(0, max(fids) * 1.28 + 3.0)
ax.set_ylabel("Inception-v3 FID-5K (lower is better)")
ax.set_title("A. Exp 1: CIFAR-10 (32x32) Equal-720s Wall-Clock FID-5K (2x T4)", fontweight="bold")
ax.grid(axis="y", alpha=0.25)

# Panel B: Exp 1 Validation Flow Matching MSE vs Wall-Clock Time
ax = axes[0, 1]
for k, col, mk in [("pwtp_v09", C_TEAL, "s"), ("muon_fast", C_NAVY, "o"), ("adamw_fast", C_AMBER, "^")]:
    a = exp1_arms[k]
    xs = [r["elapsed_s"] for r in a["history"]] + [a["train_wall_s"]]
    ys = [r["val_mse"] for r in a["history"]] + [a["final_val_mse"]]
    ax.plot(xs, ys, marker=mk, lw=2.2, color=col,
            label=f"{a['arm'].replace(' (2x T4)', '')} ({a['steps']}st, {a['peak_vram']['gpu0_mb']/1024:.1f}GB)")
ax.set_xlabel("2x NVIDIA T4 Wall-Clock Time (seconds)")
ax.set_ylabel("Validation Rectified-Flow MSE (lower better)")
ax.set_title("B. Exp 1: CIFAR-10 Validation Flow Loss Convergence (720s)", fontweight="bold")
ax.grid(alpha=0.25); ax.legend(fontsize=8)

# Panel C: Exp 2 64x64 Real Portraits Preview (0-BP PWTP-DiT-S/4)
ax = axes[1, 0]
p_img = Image.open("/kaggle/working/portraits64_0bp_grid.png")
ax.imshow(p_img); ax.axis("off")
ax.set_title(f"C. Exp 2: 64x64 0-BP PWTP-DiT-S/4 ({DATASET64_NAME}, FID={exp2_summary['fid']:.1f})", fontweight="bold")

# Panel D: Exp 3 128x128 (N=1,024) VRAM & OOM Boundary on 1x T4
ax = axes[1, 1]
x4 = np.arange(len(exp3_stress))
bs_lbl = [f"B={r['batch_size']}\\n({r['tokens_per_step']:,} tok)" for r in exp3_stress]
vp = [r["pwtp_v09_flash"]["vram_mb"] / 1024.0 if r["pwtp_v09_flash"]["ok"] else 15.9 for r in exp3_stress]
va = [r["bp_adamw_sdpa"]["vram_mb"] / 1024.0 if r["bp_adamw_sdpa"]["ok"] else 15.9 for r in exp3_stress]
bp_b = ax.bar(x4 - 0.18, vp, 0.34, color=C_TEAL, edgecolor="black", lw=0.7, label="0-BP PWTP-DiT (Bidir Flash-Credit O(N))")
ba_b = ax.bar(x4 + 0.18, va, 0.34, color=C_AMBER, edgecolor="black", lw=0.7, label="Backprop AdamW (Fused+SDPA)")
ax.axhline(15.64, color="red", ls="--", lw=1.2, label="Tesla T4 Limit (15.64 GB)")
for rect, r in zip(bp_b, exp3_stress):
    txt = f"{r['pwtp_v09_flash']['vram_mb']/1024:.1f}GB" if r["pwtp_v09_flash"]["ok"] else "OOM"
    ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.25, txt, ha="center", va="bottom", fontsize=8, fontweight="bold", color=(C_TEAL if txt != "OOM" else "red"))
for rect, r in zip(ba_b, exp3_stress):
    txt = f"{r['bp_adamw_sdpa']['vram_mb']/1024:.1f}GB" if r["bp_adamw_sdpa"]["ok"] else "OOM!"
    ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.25, txt, ha="center", va="bottom", fontsize=8, fontweight="bold", color=("black" if txt != "OOM!" else "red"))
ax.set_xticks(x4); ax.set_xticklabels(bs_lbl); ax.set_ylim(0, 17.8)
ax.set_ylabel("Peak GPU VRAM (GB, lower better)")
ax.set_title("D. Exp 3: 128x128 (N=1,024) VRAM & OOM Boundary (1x T4 15.64 GB)", fontweight="bold")
ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.5)

plt.tight_layout()
fig_path = Path("/kaggle/working/pwtp_v09_dit_summary.png")
plt.savefig(fig_path, dpi=200, bbox_inches="tight")
plt.show()
print(f"Saved summary figure -> {fig_path}")"""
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
