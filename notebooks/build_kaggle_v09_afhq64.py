"""Generate dedicated self-contained Kaggle 2x T4 notebook for PWTP-DiT v0.9.0 Exp 2 (AFHQv2 64x64) + Exp 3 (128x128 OOM).

Uses the upgraded `PWTPDiT` engine featuring:
  - 0-Autograd Dynamic FP16 Credit Scaler (starts at 512.0, skips non-finite overflow without corrupting weights/EMA!)
  - Global conditioning/AdaLN gradient norm clipping (`1.0`, matching PyTorch `clip_grad_norm_`)
  - Strict `cos_max <= 0.955 < 0.975` geometric ceiling on every matrix
  - Best-EMA validation checkpointing across 1,200s (~3,900 steps / ~36 epochs of AFHQv2 64x64)
  - Real Inception-v3 FID-2K & IS + unedited 6x8 portrait grid + pure-noise-to-portrait ODE strip
  - Downloadable `pwtp_dit_s4_afhq64_0bp.pt` checkpoint for Hugging Face
  - Exp 3: 128x128 (`p=4 -> N=1,024`) Long-Sequence VRAM & OOM Boundary on 1x T4 (15.64 GB)
"""

from __future__ import annotations

import json
from pathlib import Path

from build_kaggle_v09_dit import _code, _md, extract_all_engines

ROOT = Path(__file__).resolve().parents[1]
OUT_NB = ROOT / "notebooks" / "pwtp_v09_dit_afhq64_2xt4.ipynb"


def build_notebook() -> None:
    engines_code = extract_all_engines()

    cells = [
        _md(
            r"""# PWTP-DiT v0.9.0 · Tangible 64×64 Animal Portraits (`AFHQv2`) & `128×128` (`N=1,024`) VRAM/OOM Audit on 2× NVIDIA T4

**Author:** Luis Eduardo Agreda Gonzalez (Independent Researcher, Caracas, Venezuela · ORCID: `0009-0005-0761-9337`)
**Framework:** Polar-Woodbury Target Propagation (`https://github.com/luisagreda-aidev/pwtp` · Concept DOI: `10.5281/zenodo.25641480`)

Companion run to `Exp 0 + Exp 1` (CIFAR-10 `32×32`, where `0-BP PWTP-DiT` beat `Backprop AdamW` by **`-13.62 FID`** at **`1.47×`** throughput with `0 loss.backward()`).
Includes our **0-Autograd Dynamic FP16 Credit Scaler + Conditioning Norm Clip (`1.0`) + Best-EMA Checkpointing** for rock-solid multi-epoch `64×64` generation (`~36` AFHQv2 epochs in `1,200 s` on `2× T4`)."""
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

for pkg in ["torchvision", "scipy", "PIL", "datasets"]:
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pillow" if pkg == "PIL" else pkg])

import torchvision
from torchvision.utils import make_grid, save_image
from scipy import linalg as scipy_linalg
from PIL import Image
import matplotlib.pyplot as plt

print("torchvision:", torchvision.__version__, "| Environment ready!")"""
        ),
        _code(
            "# Cell 2: Self-Contained PWTP-DiT v0.9.0 Engine (Dynamic FP16 Credit Scaler + Bidirectional Triton Flash-Credit)\n"
            + engines_code
        ),
        _code(
            """# Cell 3: Helpers, Inception-v3 FID Evaluator, & Quick 6-Kernel Triton Preflight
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


def wallclock_lr_scale(step: int, elapsed_s: float, wall_s: float, warmup_steps: int = 300, min_ratio: float = 0.08) -> float:
    if step <= warmup_steps:
        return max(0.05, float(step) / float(max(1, warmup_steps)))
    frac = min(1.0, max(0.0, elapsed_s / max(1e-6, wall_s)))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * frac))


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
    def extract_stats(self, imgs_m1_1: torch.Tensor, batch_size: int = 100):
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


def save_image_grid_png(imgs_m1_1: torch.Tensor, nrow: int, path: Path, title: str | None = None, row_labels: list[str] | None = None) -> None:
    imgs01 = (imgs_m1_1.detach().cpu().float().clamp(-1.0, 1.0) + 1.0) * 0.5
    grid = make_grid(imgs01, nrow=nrow, padding=2, pad_value=1.0)
    if title is None and row_labels is None:
        save_image(grid, str(path))
        return
    np_img = grid.permute(1, 2, 0).numpy()
    h, w, _ = np_img.shape
    fig_w = max(8.5, w / 46.0)
    fig_h = max(4.8, h / 46.0 + 0.7)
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
    plt.close(fig)


# Quick 0-autograd + Triton preflight
TRITON_OK = bool(HAS_TRITON)
if HAS_TRITON:
    q = torch.randn(16, 6, 256, 64, device=dev0, dtype=torch.float16) * 0.5
    k, v, du = torch.randn_like(q) * 0.5, torch.randn_like(q) * 0.5, torch.randn_like(q) * 0.5
    u_r, _, a_r = fused_bidir_attn_fwd(q, k, v, 0.125, False, True)
    u_f, lse_f, _ = fused_bidir_attn_fwd(q, k, v, 0.125, True, True)
    dq_r, dk_r, dv_r = fused_bidir_attn_credit(q, k, v, u_r, du, None, a_r, 0.125, True)
    dq_f, dk_f, dv_f = fused_bidir_attn_credit(q, k, v, u_f, du, lse_f, None, 0.125, True)
    ef = max(float((u_r.float()-u_f.float()).abs().max().item()), float((dq_r.float()-dq_f.float()).abs().max().item()), float((dk_r.float()-dk_f.float()).abs().max().item()))
    print(f"[PREFLIGHT] Bidir Triton Flash-Credit max_diff={ef:.2e} (ok={ef < 6e-3})")
    assert ef < 6e-3
    del q, k, v, du, u_r, a_r, u_f, lse_f, dq_r, dk_r, dv_r, dq_f, dk_f, dv_f
reset_all_gpu_peaks()"""
        ),
        _code(
            """# Cell 4: Load Real 64x64 Animal Portraits (`AFHQv2`) & Precompute Real Inception-v3 FID-2K Stats
t0 = time.perf_counter()
DATA_DIR = Path("/kaggle/working/data")
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _pil_to_u8_64(img: Image.Image) -> torch.Tensor:
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    m = min(w, h)
    left, top = (w - m) // 2, (h - m) // 2
    img = img.crop((left, top, left + m, top + m)).resize((64, 64), Image.BICUBIC)
    arr = np.array(img, dtype=np.uint8, copy=True)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


from datasets import load_dataset
ds_afhq = load_dataset("huggan/AFHQv2", split="train")
DATASET64_CLASSES = list(ds_afhq.features["label"].names) if hasattr(ds_afhq.features["label"], "names") else ["cat", "dog", "wild"]
DATASET64_NAME = "AFHQv2 (Real Animal Faces 64x64)"
imgs_list, lbls_list = [], []
for item in ds_afhq:
    imgs_list.append(_pil_to_u8_64(item["image"]))
    lbls_list.append(int(item["label"]))
X_all = torch.stack(imgs_list, dim=0)
Y_all = torch.tensor(lbls_list, dtype=torch.long)
perm = torch.randperm(len(X_all), generator=torch.Generator().manual_seed(42))
n_val = 2000
X_64_te, Y_64_te = X_all[perm[:n_val]].contiguous(), Y_all[perm[:n_val]].contiguous()
X_64_tr, Y_64_tr = X_all[perm[n_val:]].contiguous(), Y_all[perm[n_val:]].contiguous()
del ds_afhq, imgs_list, lbls_list, X_all, Y_all
print(f"{DATASET64_NAME} ready in {time.perf_counter()-t0:.1f}s | train={tuple(X_64_tr.shape)} | test={tuple(X_64_te.shape)} | classes={DATASET64_CLASSES}")

fid_eval = InceptionFIDEvaluator(dev0)
real64_te = X_64_te.float() / 127.5 - 1.0
real64_tr_ref = X_64_tr[:2000].float() / 127.5 - 1.0
mu_64_real, sig_64_real, is_64_real = fid_eval.extract_stats(real64_te)
mu_64_b, sig_64_b, _ = fid_eval.extract_stats(real64_tr_ref)
fid_64_real_sanity = fid_eval.frechet_distance(mu_64_real, sig_64_real, mu_64_b, sig_64_b)
print(f"Inception-v3 AFHQv2 Calibration: Real-vs-Real FID-2K = {fid_64_real_sanity:.2f} | Real IS = {is_64_real:.2f}")
del real64_te, real64_tr_ref
reset_all_gpu_peaks()


def sample_img_batch(X_u8: torch.Tensor, Y_l: torch.Tensor, batch_size: int, rng: torch.Generator, hflip: bool = True):
    idx = torch.randint(0, len(X_u8), (batch_size,), generator=rng)
    x = X_u8[idx].float().div_(127.5).sub_(1.0)
    if hflip:
        flips = torch.rand((batch_size,), generator=rng) < 0.5
        if flips.any():
            x[flips] = torch.flip(x[flips], dims=[3])
    return x, Y_l[idx]


def make_shared_flow_tuple(x1: torch.Tensor, y: torch.Tensor, n_classes: int, cfg_drop: float, rng: torch.Generator):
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
def eval_flow_val_mse(model: PWTPDiT, X_te_u8: torch.Tensor, Y_te_l: torch.Tensor, n_batches: int = 16, batch_size: int = 64) -> float:
    rng_v = torch.Generator().manual_seed(9999)
    losses = []
    for _ in range(n_batches):
        x1, y = sample_img_batch(X_te_u8, Y_te_l, batch_size, rng_v, hflip=False)
        x_t, t, _, v_tgt = make_shared_flow_tuple(x1, y, 0, 0.0, rng_v)
        vp = model.forward(x_t.to(dev0), t.to(dev0), y.to(dev0))
        losses.append(float(((vp - v_tgt.to(dev0)) ** 2).mean().item()))
    return round(float(np.mean(losses)), 5)"""
        ),
        _code(
            """# Cell 5: EXPERIMENT 2 — Tangible 64x64 Real Animal Portraits (AFHQv2, 32.3M DiT-S/4, 100% 0-BP, 1,200s on 2x T4!)
cfg_64 = DiTConfig(
    img_size=64, patch_size=4, in_channels=3,
    d_model=384, n_heads=6, d_ff=1024, n_layers=12,
    n_classes=len(DATASET64_CLASSES), t_emb_dim=256, group_size=128,
)
B_GLOBAL_64 = 128 if use_2gpu else 64
WALL_64_S = 1200.0  # 20.0 minutes on 2x T4 -> ~3,900 steps (~36 full AFHQv2 epochs!)
FID_N_64 = 2000
ODE_STEPS_64 = 35
CFG_SCALE_64 = 2.0

print(f"=== EXP 2: 64x64 AFHQv2 PORTRAITS (32.3M DiT-S/4, 100% 0-BP, {WALL_64_S:.0f}s on 2x T4, Dynamic FP16 Scaler!) ===")
reset_all_gpu_peaks()
m64 = PWTPDiT(
    cfg_64, seed=2026, device=dev0, use_fp16=True, use_triton=True, use_flash_attn=False,
    lr=0.0085, lr_cond=4e-4, momentum=0.95, weight_decay=0.01,
    rank=32, lam_woodbury=1.0, cos_target=0.940, cos_cap=0.955,
    polar_mode="pe_4ns", use_woodbury=True, sketch_every=24, inv_refresh=8, chol_refresh=48,
    hs_steps=1, ema_decay=0.996, cfg_drop_prob=0.10,
)
dp64 = DataParallelPWTPDiT2GPU(m64, secondary_device="cuda:1") if use_2gpu else None

rng64 = torch.Generator().manual_seed(2026)
hist64, train_s64, it64, max_cos64 = [], 0.0, 0, 0.0
best_val_mse = float("inf")
best_ema_cpu = None
ckpt_64_path = Path("/kaggle/working/pwtp_dit_s4_afhq64_0bp.pt")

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
        vmse = eval_flow_val_mse(m64, X_64_te, Y_64_te)
        ci = m64.mean_credit_cosine()
        max_cos64 = max(max_cos64, ci["all_max"])
        hist64.append({
            "iter": it64, "step": m64.step_count, "elapsed_s": round(train_s64, 1),
            "val_mse": vmse, "cos_mean": round(ci["blocks_mean"], 4), "cos_max": round(ci["all_max"], 4),
            "credit_scale": m64.credit_scale, "skipped_overflow": m64.skipped_overflow_steps,
        })
        if math.isfinite(vmse) and vmse < best_val_mse and m64.ema is not None:
            best_val_mse = vmse
            best_ema_cpu = {k: v.detach().cpu().clone() for k, v in m64.ema.items()}
        print(
            f"  [64x64 0-BP] st={m64.step_count:5d} | t={train_s64:6.1f}s | val_mse={vmse:.5f} | "
            f"cos_blk={ci['blocks_mean']:.4f} all_max={ci['all_max']:.4f} | cs={m64.credit_scale:.0f} skip={m64.skipped_overflow_steps}"
        )

if dp64 is not None:
    dp64.close(); del dp64
peaks64 = read_all_gpu_peaks()
fin_mse64 = eval_flow_val_mse(m64, X_64_te, Y_64_te)
ci64_end = m64.mean_credit_cosine()
max_cos64 = max(max_cos64, ci64_end["all_max"])

# If final val_mse is somehow NaN (should never happen with Dynamic Scaler!), cleanly restore best finite EMA
if (not math.isfinite(fin_mse64)) and best_ema_cpu is not None:
    print("  [Safety] Restoring best finite EMA snapshot...")
    m64.ema = {k: v.to(dev0) for k, v in best_ema_cpu.items()}
    fin_mse64 = best_val_mse

# Crisp 6x8 unedited portrait grid (2 rows cats, 2 rows dogs, 2 rows wild — deterministic seed!)
n_cls64 = len(DATASET64_CLASSES)
y_grid64 = torch.arange(n_cls64, dtype=torch.long).repeat_interleave(16)
row_lbls64 = [DATASET64_CLASSES[c] for c in range(n_cls64) for _ in range(2)]
grid64_imgs = m64.sample_ode(len(y_grid64), y_grid64, steps=ODE_STEPS_64, cfg_scale=CFG_SCALE_64, method="heun", use_ema=True, seed=2026)
grid64_path = Path("/kaggle/working/portraits64_0bp_grid.png")
save_image_grid_png(
    grid64_imgs, nrow=8, path=grid64_path,
    title=f"0-BP PWTP-DiT-S/4 v0.9.0 · 64x64 AFHQv2 Portraits (0 loss.backward(), {m64.step_count} st in {train_s64:.0f}s)",
    row_labels=row_lbls64,
)

# Pure noise (t=0) -> sharp animal portrait (t=1) ODE strip (6 portraits x 8 frames!)
y_strip64 = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)
_, traj64 = m64.sample_ode(6, y_strip64, steps=ODE_STEPS_64, cfg_scale=CFG_SCALE_64, method="heun", use_ema=True, seed=99, return_trajectory=True)
pick64 = [0, 3, 7, 12, 18, 24, 30, ODE_STEPS_64]
strip64_ord = torch.stack([traj64[k][r] for r in range(6) for k in pick64], dim=0)
save_image_grid_png(
    strip64_ord, nrow=len(pick64), path=Path("/kaggle/working/portraits64_0bp_ode_strip.png"),
    title="0-BP PWTP-DiT-S/4 · 64x64 Rectified Flow ODE (t=0.00 Pure Noise -> t=1.00 Animal Portrait)",
    row_labels=[DATASET64_CLASSES[int(c)] for c in y_strip64],
)

# Real Inception-v3 FID-2K & IS on 2,000 balanced portraits
t_fid = time.perf_counter()
y_fid64 = torch.arange(n_cls64, dtype=torch.long).repeat((FID_N_64 + n_cls64 - 1) // n_cls64)[:FID_N_64]
chunks64 = []
for i in range(0, FID_N_64, 100):
    yb = y_fid64[i : i + 100]
    chunks64.append(m64.sample_ode(len(yb), yb, steps=ODE_STEPS_64, cfg_scale=CFG_SCALE_64, method="heun", use_ema=True, seed=20000 + i).cpu())
all_gen64 = torch.cat(chunks64, dim=0)
mu_g64, sig_g64, is_g64 = fid_eval.extract_stats(all_gen64, batch_size=100)
fid_64 = fid_eval.frechet_distance(mu_64_real, sig_64_real, mu_g64, sig_g64)
print(
    f"  [64x64 0-BP FINAL] st={m64.step_count} ({train_s64:.0f}s, {m64.step_count*B_GLOBAL_64/len(X_64_tr):.1f} epochs) | "
    f"FID-2K={fid_64:.2f} (real sanity={fid_64_real_sanity:.2f}) | IS={is_g64:.2f} | "
    f"max_cos={max_cos64:.4f} | skip={m64.skipped_overflow_steps} | eval={time.perf_counter()-t_fid:.0f}s"
)

m64.save_checkpoint(ckpt_64_path, extra_meta={
    "dataset": DATASET64_NAME, "classes": DATASET64_CLASSES, "fid_2k": round(fid_64, 3),
    "real_vs_real_fid_2k": round(fid_64_real_sanity, 3), "inception_score": round(is_g64, 3),
    "train_wall_s": round(train_s64, 1), "steps": m64.step_count, "max_all_cos": round(max_cos64, 4),
    "skipped_overflow_steps": m64.skipped_overflow_steps,
})
print(f"  Saved downloadable 0-BP 64x64 checkpoint -> {ckpt_64_path.name} ({ckpt_64_path.stat().st_size/1e6:.1f} MB)")

exp2_summary = {
    "dataset": DATASET64_NAME, "classes": DATASET64_CLASSES, "params": m64.param_count(),
    "steps": m64.step_count, "images_seen": m64.step_count * B_GLOBAL_64,
    "epochs_equiv": round(m64.step_count * B_GLOBAL_64 / len(X_64_tr), 2),
    "train_wall_s": round(train_s64, 2), "ms_per_step": round(1000.0 * train_s64 / max(1, m64.step_count), 2),
    "img_per_sec_2gpu": round((m64.step_count * B_GLOBAL_64) / max(1e-6, train_s64), 1),
    "peak_vram": peaks64, "final_val_mse": fin_mse64, "fid_n": FID_N_64, "fid_2k": round(fid_64, 3),
    "real_vs_real_fid_2k": round(fid_64_real_sanity, 3), "inception_score": round(is_g64, 3),
    "real_is": round(is_64_real, 3), "credit_cosine_end": {k: round(v, 4) for k, v in ci64_end.items()},
    "max_all_cos_observed": round(max_cos64, 4), "cos_cap_0975_passed": bool(max_cos64 <= 0.975),
    "skipped_overflow_steps": m64.skipped_overflow_steps, "final_credit_scale": m64.credit_scale,
    "grid_png": grid64_path.name, "ode_strip_png": "portraits64_0bp_ode_strip.png",
    "checkpoint": ckpt_64_path.name, "history": hist64,
}
del m64, all_gen64, chunks64, best_ema_cpu; reset_all_gpu_peaks()"""
        ),
        _code(
            """# Cell 6: EXPERIMENT 3 — 128x128 (p=4 -> N=1,024 Tokens!) High-Res Long-Sequence VRAM & OOM Boundary on 1x T4 (15.64 GB)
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
        m_fl = PWTPDiT(cfg_128, seed=42, device=dev0, use_fp16=True, use_triton=True, use_flash_attn=True)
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
    print(f"  [128x128 N=1024 B={B_test:2d}] 0-BP Flash={row['pwtp_v09_flash']} | BP-AdamW+SDPA={row['bp_adamw_sdpa']}")

out_json = Path("/kaggle/working/pwtp_v09_afhq64_and_exp3.json")
out_json.write_text(json.dumps({
    "version": "PWTP-DiT v0.9.0 (AFHQv2 64x64 + 128x128 VRAM/OOM)",
    "hardware": gpu_info,
    "exp2_afhq64_0bp_2xt4": exp2_summary,
    "exp3_128x128_n1024_vram_oom": exp3_stress,
}, indent=2), encoding="utf-8")
print(f"Saved complete AFHQ64 + Exp3 JSON -> {out_json} ({out_json.stat().st_size:,} bytes)")"""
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
