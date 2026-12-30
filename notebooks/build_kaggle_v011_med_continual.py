"""Build self-contained Kaggle 2x T4 notebook for PWTP-MedContinual v0.11.0 (Model #3).

Generates `notebooks/pwtp_v011_med_continual_kaggle_2xt4.ipynb` with byte-identical
embedded `wtp` package modules from `src/wtp/`, real MedMNIST v2 (64x64 RGB) 5-Hospital
continual benchmark (39 clinical classes, ZERO replay), Task-ID-Free Split-PathMNIST CIL,
and downloadable Hugging Face checkpoints.
"""

from __future__ import annotations

import base64
import json
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_WTP = ROOT / "src" / "wtp"
OUT_NB = ROOT / "notebooks" / "pwtp_v011_med_continual_kaggle_2xt4.ipynb"


def _pack_source_files() -> dict[str, str]:
    files = [
        "wtp_core.py",
        "wtp_transformer.py",
        "wtp_cnn.py",
        "turbo_pwtp.py",
        "exp_tf_credit.py",
        "pwtp_llm_gpu.py",
        "pwtp_llm_gpu_v07.py",
        "pwtp_llm_gpu_v08.py",
        "pwtp_dit_gpu.py",
        "pwtp_med_continual.py",
    ]
    packed: dict[str, str] = {}
    for fname in files:
        raw = (SRC_WTP / fname).read_bytes()
        packed[fname] = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")
    return packed


def _md_cell(text: str, cid: str) -> dict:
    return {"cell_type": "markdown", "id": cid, "metadata": {}, "source": text.splitlines(keepends=True)}


def _code_cell(code: str, cid: str) -> dict:
    return {"cell_type": "code", "id": cid, "execution_count": None, "metadata": {}, "outputs": [], "source": code.splitlines(keepends=True)}


def build_notebook() -> Path:
    packed = _pack_source_files()
    packed_json = json.dumps(packed, separators=(",", ":"))

    c0_md = """# PWTP-MedContinual v0.11.0 — Zero-Backprop Replay-Free Continual Medical Vision on 2× NVIDIA T4

**Model #3 of the PWTP Zero-Backprop Model Zoo** (Luis Eduardo Agreda Gonzalez · ORCID `0009-0005-0761-9337` · [GitHub](https://github.com/luisagreda-aidev/pwtp))

### Strict Scientific Protocol
- **0 `loss.backward()`** (`@torch.no_grad()`, `requires_grad=False`, `max cos(W, G) <= 0.975`) across all 21 Conv2d layers + heads (`11.17M` ResNet-18-GN without BatchNorm).
- **0 Stored Patient Images (HIPAA/GDPR Replay-Free):** Only compact orthonormal subspace bases `Q_cons` and second-order feature statistics `(G_gram, C_sum, N_cls)` cross hospital boundaries.
- **Subspace-Protected Polar Express (`SP-PE`, formally proved in `lean/WTP_MedContinual.lean`):** Preserves `(W_new - W_old) @ Q_cons == 0` under active Polar Express + Subspace-Protected Weight Decay.
- **Experiments:**
  - **Exp 0:** `1× T4` Micro-Profiler (`11.17M`, `B=64, 64×64`) vs Fused AMP Backprop `AdamW`, `Muon-5NS`, `Online EWC`, `LwF`.
  - **Exp 1:** **5-Hospital Multi-Modality Clinical Continual Stream** (`PathMNIST` → `BloodMNIST` → `DermaMNIST/HAM10000` → `OrganAMNIST` → `OCTMNIST`, **39 real clinical classes**, `31,384` unseen official test images, **ZERO replay**!) + Joint Privacy-Violating Oracle upper bound + Downloadable HF Checkpoint (`pwtp_medcontinual_11m_5mod_0bp.pt`).
  - **Exp 2:** **Task-ID-Free Class-Incremental `Split-PathMNIST`** (3 sequential colon pathology phases × 3 classes = 9 classes on a SINGLE unified argmax, **ZERO replay, ZERO Task ID**!).
  - **Exp 3:** Subspace Rank Utilization, `<1e-6` Zero-Drift Audit, Clinical Prediction Gallery & Publication Summary Dashboard.
"""

    c1_env = """# Cell 1: Hardware, Environment & Dependencies (medmnist + pillow + matplotlib)
import gc, json, math, os, subprocess, sys, time
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

print(f"Python: {sys.version.split()[0]} | PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}")
n_gpus = torch.cuda.device_count()
print(f"Detected GPUs: {n_gpus}")
assert n_gpus >= 1, "Please enable Accelerator: GPU T4 x2!"
GPU_INFO = []
for i in range(n_gpus):
    p = torch.cuda.get_device_properties(i)
    GPU_INFO.append({"id": i, "name": p.name, "vram_gb": round(p.total_memory / 1e9, 2), "cc": f"sm_{p.major}{p.minor}"})
    print(f"  GPU {i}: {p.name} | {p.total_memory / 1e9:.2f} GB VRAM | sm_{p.major}{p.minor}")

for pkg in ("medmnist", "PIL", "matplotlib"):
    try:
        __import__(pkg)
        print(f"  Package `{pkg}`: already installed")
    except ImportError:
        pip_name = "Pillow" if pkg == "PIL" else pkg
        print(f"  Installing `{pip_name}`...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name])

torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")
WORK_DIR = Path("/kaggle/working")
print("Environment ready!")
"""

    c2_pkg = f"""# Cell 2: Unpack Verified Byte-Identical `wtp` Package Modules (0-Autograd PWTP-MedContinual v0.11.0)
import base64, zlib

PKG_ROOT = WORK_DIR / "pwtp_pkg"
WTP_DIR = PKG_ROOT / "wtp"
WTP_DIR.mkdir(parents=True, exist_ok=True)

_PACKED_SOURCES = {packed_json}
for fname, b64 in _PACKED_SOURCES.items():
    raw = zlib.decompress(base64.b64decode(b64.encode("ascii")))
    (WTP_DIR / fname).write_bytes(raw)
(WTP_DIR / "__init__.py").write_text("# Embedded verified PWTP modules\\n", encoding="utf-8")

if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from wtp.pwtp_med_continual import (
    DEFAULT_MED_MODALITIES,
    DEFAULT_MED_NUM_CLASSES,
    DataParallelPWTPMed2GPU,
    LwFTeacher,
    MedResNetConfig,
    OnlineEWCState,
    PWTPMedResNet,
    TorchMedResNet,
    continual_metrics_from_matrix,
    make_shared_med_init,
)
from wtp.pwtp_llm_gpu_v08 import polar_express_gpu_batched_optimal

print("Unpacked & imported verified PWTP-MedContinual v0.11.0 cleanly!")
"""

    c3_data = """# Cell 3: Load 5 Official Real Clinical Imaging Modalities (`MedMNIST v2`, 64x64 RGB, 39 Clinical Classes)
import medmnist
from medmnist import INFO

MODALITIES = [
    ("pathmnist",   "PathMNIST",   "Colon Pathology (H&E Histology)"),
    ("bloodmnist",  "BloodMNIST",  "Peripheral Blood Microscopy"),
    ("dermamnist",  "DermaMNIST",  "Skin Cancer Dermoscopy (HAM10000)"),
    ("organamnist", "OrganAMNIST", "Abdominal CT (Axial Organs)"),
    ("octmnist",    "OCTMNIST",    "Retinal OCT (Maculopathy)"),
]
DATA_ROOT = Path("/tmp/medmnist_data")
DATA_ROOT.mkdir(parents=True, exist_ok=True)
MAX_TRAIN_PER_MOD = 16000  # Stratified cap keeping full official test sets intact!


def _load_medmnist_split(flag: str, split: str, max_n: int | None = None, seed: int = 42):
    info = INFO[flag]
    cls = getattr(medmnist, info["python_class"])
    last_err = None
    for attempt in range(3):
        try:
            ds = cls(split=split, root=str(DATA_ROOT), size=64, as_rgb=True, download=True)
            break
        except Exception as exc:
            last_err = exc
            print(f"  Retry {attempt + 1}/3 downloading {flag} ({split}): {exc}")
            time.sleep(5)
    else:
        raise RuntimeError(f"Failed to download {flag} ({split}): {last_err}")

    imgs = ds.imgs  # (N, 64, 64) or (N, 64, 64, 3) uint8
    if imgs.ndim == 3:
        imgs = np.repeat(imgs[:, :, :, None], 3, axis=3)
    elif imgs.shape[-1] == 1:
        imgs = np.repeat(imgs, 3, axis=3)
    labels = ds.labels.reshape(-1).astype(np.int64)

    if max_n is not None and len(labels) > max_n:
        # Stratified deterministic subsample preserving exact clinical class ratios
        rng = np.random.default_rng(seed)
        n_cls = len(info["label"])
        keep = []
        for c in range(n_cls):
            idx_c = np.where(labels == c)[0]
            k_c = max(1, int(round(max_n * len(idx_c) / len(labels))))
            keep.append(rng.choice(idx_c, size=min(len(idx_c), k_c), replace=False))
        sel = np.concatenate(keep)
        rng.shuffle(sel)
        imgs = imgs[sel]
        labels = labels[sel]

    x_u8 = torch.from_numpy(np.ascontiguousarray(imgs)).permute(0, 3, 1, 2).contiguous()  # (N, 3, 64, 64) uint8
    y_i64 = torch.from_numpy(np.ascontiguousarray(labels)).long()
    class_names = [info["label"][str(i)] for i in range(len(info["label"]))]
    return x_u8, y_i64, class_names


t0_dl = time.perf_counter()
MED_DATA = []
TASK_NUM_CLASSES = []
TASK_CLASS_NAMES = []
GLOBAL_CLASS_NAMES = []
for flag, short_name, desc in MODALITIES:
    x_tr, y_tr, cnames = _load_medmnist_split(flag, "train", max_n=MAX_TRAIN_PER_MOD, seed=42)
    x_te, y_te, _ = _load_medmnist_split(flag, "test", max_n=None, seed=42)
    MED_DATA.append({
        "flag": flag,
        "name": short_name,
        "desc": desc,
        "n_classes": len(cnames),
        "class_names": cnames,
        "x_train": x_tr,
        "y_train": y_tr,
        "x_test": x_te,
        "y_test": y_te,
    })
    TASK_NUM_CLASSES.append(len(cnames))
    TASK_CLASS_NAMES.append(cnames)
    GLOBAL_CLASS_NAMES.extend([f"{short_name}: {cn}" for cn in cnames])
    print(f"  [{short_name:11s}] train={tuple(x_tr.shape)} | test={tuple(x_te.shape)} | {len(cnames):2d} classes ({desc})")

print(f"All 5 official MedMNIST v2 64x64 clinical datasets ready in {time.perf_counter() - t0_dl:.1f}s! "
      f"Total train={sum(len(d['y_train']) for d in MED_DATA):,} | Total unseen test={sum(len(d['y_test']) for d in MED_DATA):,} | Classes={sum(TASK_NUM_CLASSES)}")


def _u8_to_norm_float(xb_u8: torch.Tensor, augment: bool = False, gen: torch.Generator | None = None) -> torch.Tensor:
    x = xb_u8.float().mul_(2.0 / 255.0).sub_(1.0)
    if augment:
        # Mild label-preserving clinical flip augmentation (horizontal flip for histology/cells/derma/OCT)
        flip = torch.rand((x.shape[0], 1, 1, 1), generator=gen) < 0.5
        x = torch.where(flip, torch.flip(x, dims=[-1]), x)
    return x


def iter_eval_batches(x_u8: torch.Tensor, y: torch.Tensor, batch_size: int = 128):
    for s in range(0, len(y), batch_size):
        yield _u8_to_norm_float(x_u8[s : s + batch_size]), y[s : s + batch_size]


def iter_consolidation_batches(x_u8: torch.Tensor, y: torch.Tensor, max_n: int = 1024, batch_size: int = 64, seed: int = 42):
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(len(y), generator=g)[: min(len(y), max_n)]
    for s in range(0, len(idx), batch_size):
        bi = idx[s : s + batch_size]
        yield _u8_to_norm_float(x_u8[bi]), y[bi]


def sample_train_batch(x_u8: torch.Tensor, y: torch.Tensor, batch_size: int, gen: torch.Generator, allow_flip: bool = True):
    idx = torch.randint(0, len(y), (batch_size,), generator=gen)
    return _u8_to_norm_float(x_u8[idx], augment=allow_flip, gen=gen), y[idx]
"""

    c4_preflight = """# Cell 4: GPU Preflight Audit (0-Autograd, Forward Parity, CUDA FP16 SP-PE Exact Zero-Drift Theorem!)
def verify_zero_autograd_local(model) -> dict:
    seen = set()
    tensors = []
    def _walk(obj):
        if id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, torch.Tensor):
            tensors.append(obj)
        elif isinstance(obj, (list, tuple, set)):
            for it in obj:
                _walk(it)
        elif isinstance(obj, dict):
            for v in obj.values():
                _walk(v)
        elif hasattr(obj, "__dict__"):
            for v in obj.__dict__.values():
                _walk(v)
    _walk(model)
    bad_req = sum(1 for t in tensors if t.requires_grad)
    bad_grad = sum(1 for t in tensors if t.grad is not None)
    return {"tensors_audited": len(tensors), "zero_autograd_verified": (len(tensors) > 0 and bad_req == 0 and bad_grad == 0)}


CFG_5MOD = MedResNetConfig(
    img_size=64,
    in_channels=3,
    channels=(64, 128, 256, 512),
    gn_groups=16,
    task_num_classes=tuple(TASK_NUM_CLASSES),
    task_names=tuple(m[1] for m in MODALITIES),
    group_size=64,
)

print("=== GPU PREFLIGHT AUDIT (11.17M PWTP-MedContinual v0.11.0 on CUDA) ===")
init_pf = make_shared_med_init(CFG_5MOD, seed=42)
m_pf_p = PWTPMedResNet(CFG_5MOD, seed=42, device="cuda:0", use_fp16=False, freeze_stem_after_t0=False, shared_init=init_pf)
m_pf_b = TorchMedResNet(CFG_5MOD, seed=42, shared_init=init_pf).to("cuda:0").eval()

x_pf = _u8_to_norm_float(MED_DATA[0]["x_test"][:8]).to("cuda:0")
with torch.no_grad():
    fwd_diff = float((m_pf_p.forward(x_pf, task_id=0) - m_pf_b(x_pf, task_id=0)).abs().max().item())
assert fwd_diff < 1e-4, f"Forward parity failed: {fwd_diff}"

# Verify CUDA FP16 SP-PE Exact Zero-Drift Theorem across ALL 21 Conv2d layers!
m_fp16 = PWTPMedResNet(CFG_5MOD, seed=42, device="cuda:0", use_fp16=True, freeze_stem_after_t0=False, weight_decay=1e-2, shared_init=init_pf)
with torch.enable_grad():
    xb0, yb0 = sample_train_batch(MED_DATA[0]["x_train"], MED_DATA[0]["y_train"], 32, torch.Generator().manual_seed(1))
    m_fp16.train_batch(xb0, yb0, task_id=0)
m_fp16.consolidate_task(iter_consolidation_batches(MED_DATA[0]["x_train"], MED_DATA[0]["y_train"], max_n=128, batch_size=32), task_id=0)
snap_pf = m_fp16.snapshot_backbone_weights()
with torch.enable_grad():
    for s in range(6):
        xb1, yb1 = sample_train_batch(MED_DATA[1]["x_train"], MED_DATA[1]["y_train"], 32, torch.Generator().manual_seed(100 + s))
        m_fp16.train_batch(xb1, yb1, task_id=1)
drift_pf = m_fp16.measure_subspace_drift(snap_pf)
cos_pf = m_fp16.mean_credit_cosine()
audit_pf = verify_zero_autograd_local(m_fp16)

assert audit_pf["zero_autograd_verified"], f"Autograd leaked: {audit_pf}"
assert drift_pf["max_rel_drift"] < 1e-5, f"GPU FP16 SP-PE zero drift breached: {drift_pf}"
assert cos_pf["all_max"] <= 0.975, f"Non-BP separation breached: {cos_pf}"

PREFLIGHT = {
    "backbone_params": m_fp16.backbone_param_count(),
    "total_params": m_fp16.param_count(),
    "fwd_diff_fp32": fwd_diff,
    "zero_autograd_verified": audit_pf["zero_autograd_verified"],
    "tensors_audited": audit_pf["tensors_audited"],
    "fp16_sp_pe_max_rel_drift": drift_pf["max_rel_drift"],
    "cos_max": cos_pf["all_max"],
    "skipped_overflow_steps": m_fp16.skipped_overflow_steps,
}
print(f"[PREFLIGHT PASS] params={PREFLIGHT['total_params']:,} | fwd_diff={fwd_diff:.2e} | 0-autograd={audit_pf['zero_autograd_verified']} "
      f"({audit_pf['tensors_audited']} tensors) | FP16 SP-PE max_drift={drift_pf['max_rel_drift']:.2e} | cos_max={cos_pf['all_max']:.4f} <= 0.975")

del m_pf_p, m_pf_b, m_fp16, snap_pf, x_pf
gc.collect(); torch.cuda.empty_cache()
"""

    c5_exp0 = """# Cell 5: EXP 0 — 1x T4 GPU Micro-Profiler (11.17M ResNet-18-GN, B=64, 64x64)
def _jordan_5ns_2d(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    # Standard 5-step Jordan Muon Newton-Schulz orthogonalization (a=3.4445, b=-4.7750, c=2.0315)
    transposed = G.shape[0] > G.shape[1]
    X = G.T if transposed else G
    X = X / (X.norm() + eps)
    for _ in range(5):
        A = X @ X.T
        B = -4.7750 * A + 2.0315 * (A @ A)
        X = 3.4445 * X + B @ X
    return X.T if transposed else X


def _step_muon_5ns(conv_params, opt_head, scaler, mu_bufs, lr_muon, wd, momentum=0.90):
    with torch.no_grad():
        finite = True
        for p in conv_params:
            if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
                finite = False
                break
        if finite:
            for p in conv_params:
                if p.grad is None:
                    continue
                g2 = p.grad.detach().float().reshape(p.shape[0], -1)
                gn = float(torch.linalg.norm(g2).item())
                if gn > 5.0:
                    g2 = g2 * (5.0 / (gn + 1e-8))
                m = mu_bufs[id(p)]
                m.mul_(momentum).add_(g2)
                u = g2 + momentum * m
                orth = _jordan_5ns_2d(u)
                sc = math.sqrt(max(1.0, float(g2.shape[0]) / max(1.0, float(g2.shape[1]))))
                w2 = p.data.view(p.shape[0], -1)
                if wd > 0.0:
                    w2.mul_(1.0 - lr_muon * wd)
                w2.sub_(orth, alpha=lr_muon * sc)
    scaler.step(opt_head)


def profile_arm_1gpu(label: str, mode: str, n_warm: int = 4, n_meas: int = 15) -> dict:
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(0)
    init = make_shared_med_init(CFG_5MOD, seed=42)
    gen = torch.Generator().manual_seed(999)
    xb, yb = sample_train_batch(MED_DATA[1]["x_train"], MED_DATA[1]["y_train"], 64, gen, allow_flip=False)
    xb_g, yb_g = xb.to("cuda:0"), yb.to("cuda:0")

    if mode == "pwtp":
        m = PWTPMedResNet(CFG_5MOD, seed=42, device="cuda:0", use_fp16=True, shared_init=init)
        # Consolidate mock Q_cons so profiler includes REAL null-space projection overhead!
        m.consolidate_task(iter_consolidation_batches(MED_DATA[0]["x_train"], MED_DATA[0]["y_train"], max_n=128, batch_size=64), task_id=0)
        torch.cuda.reset_peak_memory_stats(0)
        for _ in range(n_warm):
            m.train_batch(xb_g, yb_g, task_id=1)
        torch.cuda.synchronize(0)
        t0 = time.perf_counter()
        for _ in range(n_meas):
            m.train_batch(xb_g, yb_g, task_id=1)
        torch.cuda.synchronize(0)
        dt_ms = (time.perf_counter() - t0) * 1000.0 / n_meas
        vram = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
        del m
    else:
        m = TorchMedResNet(CFG_5MOD, seed=42, shared_init=init).to("cuda:0")
        scaler = torch.amp.GradScaler("cuda")
        conv_p = [p for n, p in m.named_parameters() if "heads" not in n and "unified_head" not in n]
        head_p = [p for n, p in m.named_parameters() if "heads" in n or "unified_head" in n]
        if mode == "muon":
            opt_h = torch.optim.AdamW(head_p, lr=1.5e-3, weight_decay=1e-4, fused=True)
            mu_bufs = {id(p): torch.zeros((p.shape[0], p.numel() // p.shape[0]), device="cuda:0") for p in conv_p}
            opt = None
        else:
            opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-4, fused=True)
            opt_h, mu_bufs = None, None
        ewc = OnlineEWCState(lam_ewc=800.0) if mode == "ewc" else None
        lwf = LwFTeacher(lam_lwf=1.5) if mode == "lwf" else None
        if ewc is not None:
            ewc.consolidate(m, iter_consolidation_batches(MED_DATA[0]["x_train"], MED_DATA[0]["y_train"], max_n=128, batch_size=64), task_id=0, device=torch.device("cuda:0"))
        if lwf is not None:
            lwf.snapshot(m, task_id=0)
        torch.cuda.reset_peak_memory_stats(0)

        def _one_step():
            m.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(m(xb_g, task_id=1), yb_g)
                if ewc is not None:
                    loss = loss + ewc.penalty(m)
                if lwf is not None:
                    loss = loss + lwf.distillation_loss(m, xb_g)
            scaler.scale(loss).backward()
            if mode == "muon":
                scaler.unscale_(opt_h)
                for p in conv_p:
                    if p.grad is not None:
                        p.grad.div_(scaler.get_scale())
                _step_muon_5ns(conv_p, opt_h, scaler, mu_bufs, 0.015, 1e-4)
                scaler.update()
            else:
                scaler.step(opt); scaler.update()

        for _ in range(n_warm):
            _one_step()
        torch.cuda.synchronize(0)
        t0 = time.perf_counter()
        for _ in range(n_meas):
            _one_step()
        torch.cuda.synchronize(0)
        dt_ms = (time.perf_counter() - t0) * 1000.0 / n_meas
        vram = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
        del m, scaler, opt, opt_h, mu_bufs, ewc, lwf

    gc.collect(); torch.cuda.empty_cache()
    ips = 64.0 / (dt_ms / 1000.0)
    print(f"  {label:46s} | {dt_ms:6.2f} ms/st | {ips:7.1f} img/s | VRAM={vram:7.1f} MB")
    return {"label": label, "ms_per_step": round(dt_ms, 2), "img_per_sec": round(ips, 1), "peak_vram_mb": round(vram, 1)}


print("=== EXP 0: 11.17M ResNet-18-GN 1x T4 MICRO-PROFILER (B=64, 64x64, ACTIVE CONTINUAL CONSTRAINTS) ===")
EXP0_RESULTS = [
    profile_arm_1gpu("0-BP PWTP-MedContinual v0.11.0 (SP-PE+Q_cons)", "pwtp"),
    profile_arm_1gpu("Backprop AdamW (Fused + AMP FP16)",             "adamw"),
    profile_arm_1gpu("Backprop Muon-5NS (Batched + AMP FP16)",        "muon"),
    profile_arm_1gpu("Backprop AdamW + Online EWC (0-Replay)",        "ewc"),
    profile_arm_1gpu("Backprop AdamW + LwF Distillation (0-Replay)",  "lwf"),
]
(WORK_DIR / "pwtp_v011_ckpt_exp0.json").write_text(json.dumps({"preflight": PREFLIGHT, "exp0": EXP0_RESULTS}, indent=2))
print("Saved Exp 0 checkpoint!")
"""

    c6_exp1 = """# Cell 6: EXP 1 — 5-Hospital Multi-Modality Clinical Continual Learning Showdown (2x T4, ZERO REPLAY!)
STEPS_PER_HOSPITAL = 750
B_GLOBAL = 128
USE_2GPU = (n_gpus >= 2)


def _cosine_lr_scale(step: int, total_steps: int, warmup: int = 30) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total_steps - warmup))
    return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


@torch.no_grad()
def eval_torch_all_modalities(model: TorchMedResNet, device: str = "cuda:0") -> tuple[list[float], list[dict]]:
    model.eval()
    accs, details = [], []
    for tid, md in enumerate(MED_DATA):
        correct, total = 0, 0
        preds_all, targs_all = [], []
        for xb, yb in iter_eval_batches(md["x_test"], md["y_test"], batch_size=256):
            logits = model(xb.to(device), task_id=tid)
            pr = logits.argmax(dim=-1).cpu()
            correct += int((pr == yb).sum().item())
            total += int(yb.numel())
            preds_all.append(pr); targs_all.append(yb)
        acc = round(100.0 * correct / max(1, total), 3)
        accs.append(acc)
        details.append({"acc": acc, "correct": correct, "total": total})
    return accs, details


@torch.no_grad()
def eval_pwtp_all_modalities(model: PWTPMedResNet, eval_woodbury: bool = False):
    accs, wb_accs = [], []
    offset = 0
    for tid, md in enumerate(MED_DATA):
        r_til = model.eval_loader(iter_eval_batches(md["x_test"], md["y_test"], batch_size=256), task_id=tid)
        accs.append(r_til["acc"])
        if eval_woodbury and model.W_woodbury is not None:
            r_wb = model.eval_loader(
                iter_eval_batches(md["x_test"], md["y_test"], batch_size=256),
                use_woodbury=True, class_offset=offset,
            )
            wb_accs.append(r_wb["acc"])
        offset += md["n_classes"]
    return accs, wb_accs


def run_pwtp_5hospital(seed: int = 42) -> tuple[dict, PWTPMedResNet]:
    gc.collect(); torch.cuda.empty_cache()
    for gi in range(n_gpus):
        torch.cuda.reset_peak_memory_stats(gi)
    init = make_shared_med_init(CFG_5MOD, seed=seed)
    if USE_2GPU:
        trainer = DataParallelPWTPMed2GPU(
            CFG_5MOD, devices=("cuda:0", "cuda:1"), seed=seed, use_fp16=True,
            lr_backbone=0.015, lr_head=2.5e-3, momentum=0.90, weight_decay=1e-4,
            cos_target=0.940, cos_cap=0.955, polar_mode="pe_4ns", inv_refresh=12,
            freeze_stem_after_t0=True, lam_woodbury_head=0.35, shared_init=init,
        )
        m0 = trainer.m0
    else:
        trainer = PWTPMedResNet(
            CFG_5MOD, seed=seed, device="cuda:0", use_fp16=True,
            lr_backbone=0.015, lr_head=2.5e-3, momentum=0.90, weight_decay=1e-4,
            cos_target=0.940, cos_cap=0.955, polar_mode="pe_4ns", inv_refresh=12,
            freeze_stem_after_t0=True, lam_woodbury_head=0.35, shared_init=init,
        )
        m0 = trainer

    acc_matrix = []
    snap_after_t0 = None
    drift_t0_after_t5 = None
    train_sec = 0.0
    cons_sec = 0.0
    max_cos_seen = 0.0
    offset = 0

    for tid, md in enumerate(MED_DATA):
        gen = torch.Generator().manual_seed(seed * 100 + tid)
        allow_flip = (md["flag"] != "organamnist")  # Preserve anatomical L/R laterality on Abdominal CT!
        t0 = time.perf_counter()
        for st in range(STEPS_PER_HOSPITAL):
            xb, yb = sample_train_batch(md["x_train"], md["y_train"], B_GLOBAL, gen, allow_flip=allow_flip)
            lrs = _cosine_lr_scale(st, STEPS_PER_HOSPITAL)
            trainer.train_batch(xb, yb, task_id=tid, lr_scale=lrs)
        for gi in range(n_gpus):
            torch.cuda.synchronize(gi)
        train_sec += (time.perf_counter() - t0)

        t_c = time.perf_counter()
        trainer.consolidate_task(
            iter_consolidation_batches(md["x_train"], md["y_train"], max_n=2048, batch_size=64, seed=seed + tid),
            task_id=tid, energy_thresh=0.92, max_task_rank_frac=0.22, max_total_rank_frac=0.78,
            max_samples=1024, update_woodbury=True, class_offset=offset,
        )
        cons_sec += (time.perf_counter() - t_c)
        offset += md["n_classes"]

        if tid == 0:
            snap_after_t0 = m0.snapshot_backbone_weights()
        cos_now = m0.mean_credit_cosine()["all_max"]
        max_cos_seen = max(max_cos_seen, cos_now)

        row_til, row_wb = eval_pwtp_all_modalities(m0, eval_woodbury=(tid == len(MED_DATA) - 1))
        acc_matrix.append(row_til)
        print(f"  [0-BP PWTP | After H{tid+1} {md['name']:11s}] TIL={row_til} | cos_max={cos_now:.4f} | skips={m0.skipped_overflow_steps}")

    drift_t0_after_t5 = m0.measure_subspace_drift(snap_after_t0)
    metrics = continual_metrics_from_matrix(acc_matrix)
    wb_39_avg = round(sum(row_wb) / len(row_wb), 3) if row_wb else 0.0
    total_steps = STEPS_PER_HOSPITAL * len(MED_DATA)
    ips = (total_steps * B_GLOBAL) / max(1e-6, train_sec)
    vram_g0 = round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 1)
    vram_g1 = round(torch.cuda.max_memory_allocated(1) / (1024 ** 2), 1) if USE_2GPU else 0.0

    # Save downloadable Hugging Face checkpoint!
    ckpt_path = WORK_DIR / "pwtp_medcontinual_11m_5mod_0bp.pt"
    m0.save_checkpoint(ckpt_path, extra_meta={
        "dataset": "MedMNIST v2 5-Hospital Continual Stream (64x64 RGB, 39 classes, 0 replay)",
        "modalities": [m[1] for m in MODALITIES],
        "modality_descriptions": [m[2] for m in MODALITIES],
        "task_class_names": TASK_CLASS_NAMES,
        "global_class_names": GLOBAL_CLASS_NAMES,
        "til_metrics": metrics,
        "woodbury_39cls_task_id_free_avg_acc": wb_39_avg,
        "woodbury_39cls_per_modality": row_wb,
        "subspace_drift_h1_after_h5": drift_t0_after_t5,
        "max_cos_observed": max_cos_seen,
    })
    print(f"  Saved downloadable 0-BP 5-Hospital checkpoint -> {ckpt_path.name} ({ckpt_path.stat().st_size / 1e6:.1f} MB)")
    print(f"  [0-BP PWTP SUMMARY] TIL Avg={metrics['avg_acc']:.2f}% | Forgetting={metrics['forgetting']:.2f}% | "
          f"BWT={metrics['bwt']:+.2f}% | Task1={metrics['task1_retention']:.2f}% | "
          f"Task-ID-Free 39-cls Woodbury={wb_39_avg:.2f}% | H1->H5 Q_cons drift={drift_t0_after_t5['max_rel_drift']:.2e}")

    if USE_2GPU:
        trainer.close()
    res = {
        "arm": "0-BP PWTP-MedContinual v0.11.0 (0-Replay)",
        "zero_backprop": True,
        "stored_patient_images": 0,
        "acc_matrix": acc_matrix,
        "metrics": metrics,
        "woodbury_39cls_avg": wb_39_avg,
        "woodbury_39cls_per_modality": row_wb,
        "subspace_drift_h1_after_h5": drift_t0_after_t5,
        "rank_history": m0.rank_history,
        "train_wall_s": round(train_sec, 2),
        "consolidate_wall_s": round(cons_sec, 2),
        "img_per_sec_2gpu": round(ips, 1),
        "peak_vram_mb": {"gpu0": vram_g0, "gpu1": vram_g1},
        "max_cos_observed": round(max_cos_seen, 4),
        "skipped_overflow_steps": m0.skipped_overflow_steps,
        "checkpoint": ckpt_path.name,
    }
    return res, m0


def run_backprop_5hospital(arm_key: str, label: str, seed: int = 42) -> dict:
    gc.collect(); torch.cuda.empty_cache()
    for gi in range(n_gpus):
        torch.cuda.reset_peak_memory_stats(gi)
    init = make_shared_med_init(CFG_5MOD, seed=seed)
    base = TorchMedResNet(CFG_5MOD, seed=seed, shared_init=init).to("cuda:0")
    model_run = nn.DataParallel(base, device_ids=[0, 1]) if USE_2GPU else base
    scaler = torch.amp.GradScaler("cuda")

    conv_p = [p for n, p in base.named_parameters() if "heads" not in n and "unified_head" not in n]
    head_p = [p for n, p in base.named_parameters() if "heads" in n or "unified_head" in n]
    ewc = OnlineEWCState(lam_ewc=800.0, gamma=0.95) if arm_key == "ewc" else None
    lwf = LwFTeacher(lam_lwf=1.5, temperature=2.0) if arm_key == "lwf" else None

    train_sec = 0.0
    cons_sec = 0.0
    acc_matrix = []

    if arm_key == "joint_oracle":
        # Privacy-violating upper bound: pools all 5 hospitals simultaneously for exact same 5*STEPS steps!
        opt = torch.optim.AdamW(base.parameters(), lr=1.5e-3, weight_decay=1e-4, fused=True)
        total_steps = STEPS_PER_HOSPITAL * len(MED_DATA)
        gen = torch.Generator().manual_seed(seed * 777)
        t0 = time.perf_counter()
        base.train()
        for st in range(total_steps):
            tid = st % len(MED_DATA)
            md = MED_DATA[tid]
            allow_flip = (md["flag"] != "organamnist")
            xb, yb = sample_train_batch(md["x_train"], md["y_train"], B_GLOBAL, gen, allow_flip=allow_flip)
            lrs = _cosine_lr_scale(st, total_steps, warmup=100)
            for pg in opt.param_groups:
                pg["lr"] = 1.5e-3 * lrs
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(model_run(xb.to("cuda:0", non_blocking=True), task_id=tid), yb.to("cuda:0", non_blocking=True))
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
        for gi in range(n_gpus):
            torch.cuda.synchronize(gi)
        train_sec = time.perf_counter() - t0
        final_accs, _ = eval_torch_all_modalities(base)
        acc_matrix = [final_accs]
        avg_acc = round(sum(final_accs) / len(final_accs), 3)
        print(f"  [JOINT ORACLE (HIPAA-Violating Pool)] Per-Hospital={final_accs} | Avg={avg_acc:.2f}%")
        ips = (total_steps * B_GLOBAL) / max(1e-6, train_sec)
        vram_g0 = round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 1)
        vram_g1 = round(torch.cuda.max_memory_allocated(1) / (1024 ** 2), 1) if USE_2GPU else 0.0
        del base, model_run, opt, scaler
        gc.collect(); torch.cuda.empty_cache()
        return {
            "arm": label, "zero_backprop": False, "stored_patient_images": sum(len(d["y_train"]) for d in MED_DATA),
            "acc_matrix": acc_matrix,
            "metrics": {"avg_acc": avg_acc, "forgetting": 0.0, "bwt": 0.0, "task1_retention": final_accs[0]},
            "train_wall_s": round(train_sec, 2), "consolidate_wall_s": 0.0,
            "img_per_sec_2gpu": round(ips, 1), "peak_vram_mb": {"gpu0": vram_g0, "gpu1": vram_g1},
        }

    for tid, md in enumerate(MED_DATA):
        # Fresh per-task optimizer state (standard continual learning practice so old momentum doesn't corrupt)
        if arm_key == "muon":
            opt_h = torch.optim.AdamW(head_p, lr=1.5e-3, weight_decay=1e-4, fused=True)
            mu_bufs = {id(p): torch.zeros((p.shape[0], p.numel() // p.shape[0]), device="cuda:0") for p in conv_p}
            opt = None
        else:
            opt = torch.optim.AdamW(base.parameters(), lr=1.5e-3, weight_decay=1e-4, fused=True)
            opt_h, mu_bufs = None, None

        gen = torch.Generator().manual_seed(seed * 100 + tid)
        allow_flip = (md["flag"] != "organamnist")
        base.train()
        t0 = time.perf_counter()
        for st in range(STEPS_PER_HOSPITAL):
            xb, yb = sample_train_batch(md["x_train"], md["y_train"], B_GLOBAL, gen, allow_flip=allow_flip)
            xb_g = xb.to("cuda:0", non_blocking=True)
            yb_g = yb.to("cuda:0", non_blocking=True)
            lrs = _cosine_lr_scale(st, STEPS_PER_HOSPITAL)
            if arm_key == "muon":
                for pg in opt_h.param_groups:
                    pg["lr"] = 1.5e-3 * lrs
                base.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = F.cross_entropy(model_run(xb_g, task_id=tid), yb_g)
                scaler.scale(loss).backward()
                scaler.unscale_(opt_h)
                inv_sc = 1.0 / max(1e-8, scaler.get_scale())
                for p in conv_p:
                    if p.grad is not None:
                        p.grad.mul_(inv_sc)
                _step_muon_5ns(conv_p, opt_h, scaler, mu_bufs, 0.015 * lrs, 1e-4)
                scaler.update()
            else:
                for pg in opt.param_groups:
                    pg["lr"] = 1.5e-3 * lrs
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = F.cross_entropy(model_run(xb_g, task_id=tid), yb_g)
                    if ewc is not None:
                        loss = loss + ewc.penalty(base)
                    if lwf is not None:
                        loss = loss + lwf.distillation_loss(base, xb_g)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(base.parameters(), 5.0)
                scaler.step(opt); scaler.update()
        for gi in range(n_gpus):
            torch.cuda.synchronize(gi)
        train_sec += (time.perf_counter() - t0)

        t_c = time.perf_counter()
        if ewc is not None:
            ewc.consolidate(
                base, iter_consolidation_batches(md["x_train"], md["y_train"], max_n=1024, batch_size=64, seed=seed + tid),
                task_id=tid, device=torch.device("cuda:0"), max_samples=1024,
            )
        if lwf is not None:
            lwf.snapshot(base, task_id=tid)
        cons_sec += (time.perf_counter() - t_c)

        row_accs, _ = eval_torch_all_modalities(base)
        acc_matrix.append(row_accs)
        print(f"  [{arm_key:10s} | After H{tid+1} {md['name']:11s}] TIL={row_accs}")

    metrics = continual_metrics_from_matrix(acc_matrix)
    total_steps = STEPS_PER_HOSPITAL * len(MED_DATA)
    ips = (total_steps * B_GLOBAL) / max(1e-6, train_sec)
    vram_g0 = round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 1)
    vram_g1 = round(torch.cuda.max_memory_allocated(1) / (1024 ** 2), 1) if USE_2GPU else 0.0
    print(f"  [{label}] Avg={metrics['avg_acc']:.2f}% | Forgetting={metrics['forgetting']:.2f}% | "
          f"BWT={metrics['bwt']:+.2f}% | Task1={metrics['task1_retention']:.2f}% | {ips:.0f} img/s")

    del base, model_run, scaler, ewc, lwf
    gc.collect(); torch.cuda.empty_cache()
    return {
        "arm": label,
        "zero_backprop": False,
        "stored_patient_images": 0,
        "acc_matrix": acc_matrix,
        "metrics": metrics,
        "train_wall_s": round(train_sec, 2),
        "consolidate_wall_s": round(cons_sec, 2),
        "img_per_sec_2gpu": round(ips, 1),
        "peak_vram_mb": {"gpu0": vram_g0, "gpu1": vram_g1},
    }


print(f"=== EXP 1: 5-HOSPITAL MULTI-MODALITY CLINICAL CONTINUAL SHOWDOWN ({STEPS_PER_HOSPITAL} st/hosp, B={B_GLOBAL}, 2xT4={USE_2GPU}) ===")
EXP1_ARMS = {}
EXP1_ARMS["pwtp_v011"], _m_pwtp_tmp = run_pwtp_5hospital(seed=42)
del _m_pwtp_tmp; gc.collect(); torch.cuda.empty_cache()
EXP1_ARMS["bp_adamw"] = run_backprop_5hospital("adamw", "Backprop AdamW (Naive Sequential, 0-Replay)", seed=42)
EXP1_ARMS["bp_muon"]  = run_backprop_5hospital("muon",  "Backprop Muon-5NS (Naive Sequential, 0-Replay)", seed=42)
EXP1_ARMS["bp_ewc"]   = run_backprop_5hospital("ewc",   "Backprop AdamW + Online EWC (0-Replay)", seed=42)
EXP1_ARMS["bp_lwf"]   = run_backprop_5hospital("lwf",   "Backprop AdamW + LwF (0-Replay)", seed=42)
EXP1_ARMS["bp_joint"] = run_backprop_5hospital("joint_oracle", "Backprop AdamW Joint Oracle (Privacy-Violating Pool)", seed=42)

(WORK_DIR / "pwtp_v011_ckpt_exp1.json").write_text(json.dumps(EXP1_ARMS, indent=2))
print("Saved Exp 1 5-Hospital checkpoint!")
"""

    c7_exp2 = """# Cell 7: EXP 2 — HARD TASK-ID-FREE CLASS-INCREMENTAL `Split-PathMNIST` (3 Phases x 3 Colon Pathology Classes = 9 Classes, 0 Replay!)
CFG_SPLIT_PATH = MedResNetConfig(
    img_size=64,
    in_channels=3,
    channels=(64, 128, 256, 512),
    gn_groups=16,
    task_num_classes=(3, 3, 3),
    task_names=("PathPhase1(0-2)", "PathPhase2(3-5)", "PathPhase3(6-8)"),
    group_size=64,
)
STEPS_CIL = 500
PATH_X_TR, PATH_Y_TR = MED_DATA[0]["x_train"], MED_DATA[0]["y_train"]
PATH_X_TE, PATH_Y_TE = MED_DATA[0]["x_test"], MED_DATA[0]["y_test"]

SPLIT_PHASES = []
for p_idx in range(3):
    c0, c1 = p_idx * 3, (p_idx + 1) * 3
    m_tr = (PATH_Y_TR >= c0) & (PATH_Y_TR < c1)
    m_te = (PATH_Y_TE >= c0) & (PATH_Y_TE < c1)
    SPLIT_PHASES.append({
        "phase": p_idx, "slice": (c0, c1),
        "x_train": PATH_X_TR[m_tr], "y_train": PATH_Y_TR[m_tr],
        "x_test": PATH_X_TE[m_te], "y_test": PATH_Y_TE[m_te],
    })


@torch.no_grad()
def eval_cil_9cls_pwtp(model: PWTPMedResNet) -> dict:
    per_phase = []
    tot_c, tot_n = 0, 0
    for sp in SPLIT_PHASES:
        r = model.eval_loader(iter_eval_batches(sp["x_test"], sp["y_test"], batch_size=256), use_woodbury=True, class_offset=0)
        per_phase.append(r["acc"])
        tot_c += r["correct"]; tot_n += r["total"]
    return {"overall_9cls_acc": round(100.0 * tot_c / max(1, tot_n), 3), "per_phase_acc": per_phase}


@torch.no_grad()
def eval_cil_9cls_torch(model: TorchMedResNet) -> dict:
    model.eval()
    per_phase = []
    tot_c, tot_n = 0, 0
    for sp in SPLIT_PHASES:
        c, n = 0, 0
        for xb, yb in iter_eval_batches(sp["x_test"], sp["y_test"], batch_size=256):
            pr = model(xb.to("cuda:0"), task_id=None).argmax(dim=-1).cpu()
            c += int((pr == yb).sum().item()); n += int(yb.numel())
        per_phase.append(round(100.0 * c / max(1, n), 3))
        tot_c += c; tot_n += n
    return {"overall_9cls_acc": round(100.0 * tot_c / max(1, tot_n), 3), "per_phase_acc": per_phase}


print(f"=== EXP 2: TASK-ID-FREE CLASS-INCREMENTAL Split-PathMNIST (3x3 = 9 Classes, 0 Replay, 0 Task ID) ===")
EXP2_CIL = {}

# 1) 0-BP PWTP-MedContinual (SP-PE Backbone + Privacy-Safe Woodbury Ridge Unified Head)
gc.collect(); torch.cuda.empty_cache()
init_cil = make_shared_med_init(CFG_SPLIT_PATH, seed=42)
tr_cil = DataParallelPWTPMed2GPU(
    CFG_SPLIT_PATH, devices=("cuda:0", "cuda:1"), seed=42, use_fp16=True,
    lr_backbone=0.015, lr_head=2.5e-3, momentum=0.90, weight_decay=1e-4,
    cos_target=0.940, cos_cap=0.955, polar_mode="pe_4ns", inv_refresh=12,
    freeze_stem_after_t0=True, lam_woodbury_head=0.25, shared_init=init_cil,
) if USE_2GPU else PWTPMedResNet(
    CFG_SPLIT_PATH, seed=42, device="cuda:0", use_fp16=True,
    lr_backbone=0.015, lr_head=2.5e-3, momentum=0.90, weight_decay=1e-4,
    cos_target=0.940, cos_cap=0.955, polar_mode="pe_4ns", inv_refresh=12,
    freeze_stem_after_t0=True, lam_woodbury_head=0.25, shared_init=init_cil,
)
m_cil0 = tr_cil.m0 if USE_2GPU else tr_cil
cil_mat_pwtp = []
for sp in SPLIT_PHASES:
    gen = torch.Generator().manual_seed(4200 + sp["phase"])
    for st in range(STEPS_CIL):
        xb, yb = sample_train_batch(sp["x_train"], sp["y_train"], B_GLOBAL, gen, allow_flip=True)
        tr_cil.train_batch(xb, yb, task_id=None, lr_scale=_cosine_lr_scale(st, STEPS_CIL), active_class_slice=sp["slice"])
    tr_cil.consolidate_task(
        iter_consolidation_batches(sp["x_train"], sp["y_train"], max_n=2500, batch_size=64, seed=42 + sp["phase"]),
        task_id=sp["phase"], energy_thresh=0.94, max_task_rank_frac=0.30, max_total_rank_frac=0.82,
        max_samples=1024, update_woodbury=True, class_offset=0,
    )
    ev = eval_cil_9cls_pwtp(m_cil0)
    cil_mat_pwtp.append(ev["per_phase_acc"])
    print(f"  [0-BP PWTP-Woodbury CIL | After Phase {sp['phase']+1}] 9-cls={ev['overall_9cls_acc']:.2f}% | phases={ev['per_phase_acc']}")
EXP2_CIL["pwtp_woodbury_cil"] = {
    "arm": "0-BP PWTP-MedContinual + Privacy-Safe Woodbury (0-Replay, 0-TaskID)",
    "overall_9cls_acc": ev["overall_9cls_acc"], "per_phase_acc": ev["per_phase_acc"],
    "acc_matrix": cil_mat_pwtp, "metrics": continual_metrics_from_matrix(cil_mat_pwtp),
    "stored_patient_images": 0, "max_cos": m_cil0.mean_credit_cosine()["all_max"],
}
m_cil0.save_checkpoint(WORK_DIR / "pwtp_medcontinual_splitpath_0bp.pt", extra_meta={
    "dataset": "Split-PathMNIST 3x3 Task-ID-Free CIL (0 replay)",
    "global_class_names": TASK_CLASS_NAMES[0],
    "cil_result": EXP2_CIL["pwtp_woodbury_cil"],
})
if USE_2GPU:
    tr_cil.close()
del tr_cil, m_cil0; gc.collect(); torch.cuda.empty_cache()

# 2) Backprop CIL Competitors: Naive AdamW, Online EWC, LwF, Joint Oracle
for key, label in [
    ("adamw", "Backprop AdamW (Naive CIL, 0-Replay)"),
    ("ewc",   "Backprop AdamW + Online EWC (CIL, 0-Replay)"),
    ("lwf",   "Backprop AdamW + LwF (CIL, 0-Replay)"),
    ("joint", "Backprop AdamW Joint Oracle (All 9 Classes Pooled)"),
]:
    gc.collect(); torch.cuda.empty_cache()
    base = TorchMedResNet(CFG_SPLIT_PATH, seed=42, shared_init=init_cil).to("cuda:0")
    m_run = nn.DataParallel(base, device_ids=[0, 1]) if USE_2GPU else base
    scaler = torch.amp.GradScaler("cuda")
    if key == "joint":
        opt = torch.optim.AdamW(base.parameters(), lr=1.5e-3, weight_decay=1e-4, fused=True)
        gen = torch.Generator().manual_seed(9901)
        base.train()
        for st in range(STEPS_CIL * 3):
            xb, yb = sample_train_batch(PATH_X_TR, PATH_Y_TR, B_GLOBAL, gen, allow_flip=True)
            for pg in opt.param_groups:
                pg["lr"] = 1.5e-3 * _cosine_lr_scale(st, STEPS_CIL * 3, warmup=60)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(m_run(xb.to("cuda:0"), task_id=None), yb.to("cuda:0"))
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        ev = eval_cil_9cls_torch(base)
        print(f"  [JOINT ORACLE CIL] 9-cls={ev['overall_9cls_acc']:.2f}% | phases={ev['per_phase_acc']}")
        EXP2_CIL[f"bp_{key}_cil"] = {"arm": label, **ev, "stored_patient_images": len(PATH_Y_TR)}
    else:
        ewc = OnlineEWCState(lam_ewc=800.0, gamma=0.95) if key == "ewc" else None
        lwf = LwFTeacher(lam_lwf=2.0, temperature=2.0) if key == "lwf" else None
        c_mat = []
        for sp in SPLIT_PHASES:
            opt = torch.optim.AdamW(base.parameters(), lr=1.5e-3, weight_decay=1e-4, fused=True)
            gen = torch.Generator().manual_seed(4200 + sp["phase"])
            c0, c1 = sp["slice"]
            base.train()
            for st in range(STEPS_CIL):
                xb, yb = sample_train_batch(sp["x_train"], sp["y_train"], B_GLOBAL, gen, allow_flip=True)
                xb_g, yb_g = xb.to("cuda:0"), yb.to("cuda:0")
                for pg in opt.param_groups:
                    pg["lr"] = 1.5e-3 * _cosine_lr_scale(st, STEPS_CIL)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = m_run(xb_g, task_id=None)
                    if key == "lwf":
                        loss = F.cross_entropy(logits[:, c0:c1], yb_g - c0) + lwf.distillation_loss(base, xb_g, unified=True)
                    else:
                        loss = F.cross_entropy(logits[:, :c1], yb_g)
                        if ewc is not None:
                            loss = loss + ewc.penalty(base)
                scaler.scale(loss).backward()
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(base.parameters(), 5.0)
                scaler.step(opt); scaler.update()
            if ewc is not None:
                ewc.consolidate(base, iter_consolidation_batches(sp["x_train"], sp["y_train"], max_n=1024, batch_size=64), task_id=None, device=torch.device("cuda:0"), active_class_slice=(0, c1))
            if lwf is not None:
                lwf.snapshot(base, past_class_end=c1)
            ev = eval_cil_9cls_torch(base)
            c_mat.append(ev["per_phase_acc"])
            print(f"  [BP-{key:5s} CIL | After Phase {sp['phase']+1}] 9-cls={ev['overall_9cls_acc']:.2f}% | phases={ev['per_phase_acc']}")
        EXP2_CIL[f"bp_{key}_cil"] = {
            "arm": label, **ev, "acc_matrix": c_mat, "metrics": continual_metrics_from_matrix(c_mat), "stored_patient_images": 0,
        }
    del base, m_run, scaler; gc.collect(); torch.cuda.empty_cache()

(WORK_DIR / "pwtp_v011_ckpt_exp2.json").write_text(json.dumps(EXP2_CIL, indent=2))
print("Saved Exp 2 Split-PathMNIST CIL checkpoint!")
"""

    c8_plots = """# Cell 8: EXP 3 — Publication-Grade Figures, Subspace Audit & Full JSON Summary
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 1) Main 4-Panel Dashboard (`pwtp_v011_med_continual_summary.png`)
fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2), dpi=180)
fig.suptitle("PWTP-MedContinual v0.11.0 (11.17M, 0 Backprop, 0 Replay) vs. Backprop Continual Baselines on 2x T4",
             fontsize=13.5, fontweight="bold", y=0.98)

# Panel A: 5-Hospital Final Avg Acc & Average Forgetting
ax = axes[0, 0]
order = [
    ("pwtp_v011", "0-BP PWTP\\n(0-Replay)", "#00897B"),
    ("bp_lwf",    "BP + LwF\\n(0-Replay)",  "#1E88E5"),
    ("bp_ewc",    "BP + EWC\\n(0-Replay)",  "#8E24AA"),
    ("bp_muon",   "BP Muon\\n(Naive)",      "#FB8C00"),
    ("bp_adamw",  "BP AdamW\\n(Naive)",     "#E53935"),
    ("bp_joint",  "BP Joint\\n(Oracle*)",   "#546E7A"),
]
x_pos = np.arange(len(order))
avg_vals = [EXP1_ARMS[k]["metrics"]["avg_acc"] for k, _, _ in order]
fgt_vals = [EXP1_ARMS[k]["metrics"]["forgetting"] for k, _, _ in order]
cols = [c for _, _, c in order]
bars = ax.bar(x_pos - 0.19, avg_vals, width=0.36, color=cols, alpha=0.92, label="Final Avg Acc (%) ↑")
bars_f = ax.bar(x_pos + 0.19, fgt_vals, width=0.36, color=cols, alpha=0.38, hatch="//", edgecolor=cols, label="Avg Forgetting (%) ↓")
for b, v in zip(bars, avg_vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
for b, v in zip(bars_f, fgt_vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0)
ax.set_xticks(x_pos); ax.set_xticklabels([lbl for _, lbl, _ in order], fontsize=8.5)
ax.set_ylim(0, 108); ax.set_ylabel("Percentage (%)"); ax.grid(axis="y", alpha=0.25)
ax.set_title("A. 5-Hospital MedMNIST (39 Classes): Accuracy vs. Forgetting", fontweight="bold")
ax.legend(loc="upper right", fontsize=8.5)

# Panel B: Task-1 (PathMNIST Colon Pathology) Retention Curve H1 -> H5
ax = axes[0, 1]
hops = [1, 2, 3, 4, 5]
hop_labels = ["H1\\nPath", "H2\\nBlood", "H3\\nDerma", "H4\\nOrganCT", "H5\\nOCT"]
for k, lbl, col in order[:-1]:
    traj = [EXP1_ARMS[k]["acc_matrix"][t][0] for t in range(5)]
    lw = 3.0 if k == "pwtp_v011" else 2.0
    mk = "o" if k == "pwtp_v011" else "s"
    ax.plot(hops, traj, marker=mk, linewidth=lw, color=col, label=f"{lbl.replace(chr(10), ' ')} ({traj[-1]:.1f}%)")
ax.axhline(EXP1_ARMS["bp_joint"]["acc_matrix"][0][0], linestyle="--", color="#546E7A", linewidth=1.6, label=f"Joint Oracle ({EXP1_ARMS['bp_joint']['acc_matrix'][0][0]:.1f}%)")
ax.set_xticks(hops); ax.set_xticklabels(hop_labels, fontsize=9)
ax.set_ylim(0, 102); ax.set_ylabel("PathMNIST Unseen Test Accuracy (%)"); ax.grid(alpha=0.25)
ax.set_title("B. Hospital 1 (Colon Pathology) Retention Across 5 Modalities", fontweight="bold")
ax.legend(loc="lower left", fontsize=8.0)

# Panel C: Final Per-Hospital Breakdown (After Hospital 5)
ax = axes[1, 0]
m_names = [m[1] for m in MODALITIES]
xm = np.arange(len(m_names))
w_bar = 0.16
show_keys = [("pwtp_v011", "0-BP PWTP", "#00897B"), ("bp_lwf", "BP+LwF", "#1E88E5"),
             ("bp_ewc", "BP+EWC", "#8E24AA"), ("bp_muon", "BP Muon", "#FB8C00"), ("bp_adamw", "BP AdamW", "#E53935")]
for idx_k, (k, lbl, col) in enumerate(show_keys):
    vals = EXP1_ARMS[k]["acc_matrix"][-1]
    ax.bar(xm + (idx_k - 2) * w_bar, vals, width=w_bar, color=col, alpha=0.9, label=lbl)
ax.set_xticks(xm); ax.set_xticklabels(m_names, fontsize=9)
ax.set_ylim(0, 105); ax.set_ylabel("Final Test Accuracy After H5 (%)"); ax.grid(axis="y", alpha=0.25)
ax.set_title("C. Final Accuracy on Every Clinical Modality After Hospital 5", fontweight="bold")
ax.legend(loc="upper right", ncol=3, fontsize=8.0)

# Panel D: Exp 2 Hard Task-ID-Free Split-PathMNIST 9-Class CIL
ax = axes[1, 1]
cil_order = [
    ("pwtp_woodbury_cil", "0-BP PWTP\\n+Woodbury\\n(0-Replay)", "#00897B"),
    ("bp_lwf_cil",        "BP + LwF\\n(0-Replay)",              "#1E88E5"),
    ("bp_ewc_cil",        "BP + EWC\\n(0-Replay)",              "#8E24AA"),
    ("bp_adamw_cil",      "BP AdamW\\n(Naive CIL)",             "#E53935"),
    ("bp_joint_cil",      "BP Joint\\n(Oracle*)",               "#546E7A"),
]
xc = np.arange(len(cil_order))
cvals = [EXP2_CIL[k]["overall_9cls_acc"] for k, _, _ in cil_order]
ccols = [c for _, _, c in cil_order]
cbars = ax.bar(xc, cvals, width=0.55, color=ccols, alpha=0.92)
for b, v in zip(cbars, cvals):
    ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
ax.set_xticks(xc); ax.set_xticklabels([lbl for _, lbl, _ in cil_order], fontsize=8.5)
ax.set_ylim(0, 105); ax.set_ylabel("Unified 9-Class Test Accuracy (%)"); ax.grid(axis="y", alpha=0.25)
ax.set_title("D. Task-ID-Free Class-Incremental Split-PathMNIST (9 Classes)", fontweight="bold")

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(WORK_DIR / "pwtp_v011_med_continual_summary.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# 2) Subspace Rank Utilization Across 21 Conv2d Layers (`pwtp_v011_subspace_rank_and_drift.png`)
PWTP_TRAINED_MODEL, _ckpt_meta = PWTPMedResNet.load_checkpoint(WORK_DIR / "pwtp_medcontinual_11m_5mod_0bp.pt", device="cuda:0")
assert verify_zero_autograd_local(PWTP_TRAINED_MODEL)["zero_autograd_verified"]
fig, ax = plt.subplots(figsize=(13.5, 4.8), dpi=180)
layer_names = [n for n, _ in PWTP_TRAINED_MODEL.all_conv_layers()]
xl = np.arange(len(layer_names))
for t_idx, rec in enumerate(EXP1_ARMS["pwtp_v011"]["rank_history"]):
    fracs = [100.0 * rec["ranks"][ln][0] / max(1, rec["ranks"][ln][1]) for ln in layer_names]
    ax.plot(xl, fracs, marker="o", linewidth=1.8, label=f"After H{t_idx+1} ({MODALITIES[t_idx][1]})")
ax.axhline(78.0, linestyle="--", color="gray", alpha=0.7, label="3x3 Cap (78%)")
ax.set_xticks(xl); ax.set_xticklabels(layer_names, rotation=45, ha="right", fontsize=8)
ax.set_ylim(0, 105); ax.set_ylabel("Consolidated Orthogonal Subspace Rank (%)")
ax.set_title(f"PWTP-MedContinual Q_cons Subspace Utilization (H1->H5 Max Rel Drift = {EXP1_ARMS['pwtp_v011']['subspace_drift_h1_after_h5']['max_rel_drift']:.2e})", fontweight="bold")
ax.grid(alpha=0.25); ax.legend(loc="upper right", ncol=3, fontsize=8.5)
plt.tight_layout()
plt.savefig(WORK_DIR / "pwtp_v011_subspace_rank_and_drift.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# 3) Visual Clinical Prediction Gallery Across All 5 Unseen Hospitals (`pwtp_v011_med_sample_predictions.png`)
fig, axes = plt.subplots(5, 4, figsize=(13.0, 14.5), dpi=160)
fig.suptitle("0-BP PWTP-MedContinual v0.11.0 — Unseen Clinical Test Predictions After Learning All 5 Hospitals (0 Backprop, 0 Replay)",
             fontsize=12.5, fontweight="bold", y=0.995)
for tid, md in enumerate(MED_DATA):
    xs = md["x_test"][:4]
    ys = md["y_test"][:4]
    logits = PWTP_TRAINED_MODEL.forward(_u8_to_norm_float(xs), task_id=tid)
    probs = F.softmax(logits, dim=-1).cpu()
    for col_i in range(4):
        ax = axes[tid, col_i]
        img_np = xs[col_i].permute(1, 2, 0).numpy()
        ax.imshow(img_np)
        pred_c = int(probs[col_i].argmax().item())
        conf = float(probs[col_i, pred_c].item()) * 100.0
        true_c = int(ys[col_i].item())
        ok = (pred_c == true_c)
        t_lbl = md["class_names"][true_c][:22]
        p_lbl = md["class_names"][pred_c][:22]
        ax.set_title(f"{'OK' if ok else 'ERR'} P:{p_lbl} ({conf:.0f}%)\\nT:{t_lbl}",
                     fontsize=7.5, color=("#00695C" if ok else "#C62828"), fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
        if col_i == 0:
            ax.set_ylabel(md["name"], fontsize=9.5, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.975])
plt.savefig(WORK_DIR / "pwtp_v011_med_sample_predictions.png", dpi=160, bbox_inches="tight")
plt.close(fig)

FINAL_REPORT = {
    "version": "PWTP-MedContinual v0.11.0",
    "hardware": GPU_INFO,
    "preflight": PREFLIGHT,
    "exp0_micro_profiler": EXP0_RESULTS,
    "exp1_5hospital_medmnist": EXP1_ARMS,
    "exp2_split_pathmnist_cil": EXP2_CIL,
}
(WORK_DIR / "pwtp_v011_med_continual_kaggle_2xt4.json").write_text(json.dumps(FINAL_REPORT, indent=2))
print("ALL EXPERIMENTS, CHECKPOINTS & PUBLICATION FIGURES COMPLETE!")
"""

    nb = {
        "cells": [
            _md_cell(c0_md, "cell_0_md"),
            _code_cell(c1_env, "cell_1_env"),
            _code_cell(c2_pkg, "cell_2_pkg"),
            _code_cell(c3_data, "cell_3_data"),
            _code_cell(c4_preflight, "cell_4_preflight"),
            _code_cell(c5_exp0, "cell_5_exp0"),
            _code_cell(c6_exp1, "cell_6_exp1"),
            _code_cell(c7_exp2, "cell_7_exp2"),
            _code_cell(c8_plots, "cell_8_plots"),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Generated {OUT_NB} ({OUT_NB.stat().st_size / 1024:.1f} KB, {len(nb['cells'])} cells)")
    return OUT_NB


if __name__ == "__main__":
    build_notebook()
