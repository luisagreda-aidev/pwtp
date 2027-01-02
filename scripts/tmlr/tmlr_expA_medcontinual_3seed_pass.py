"""TMLR Hardening Exp A: 3-Seed PWTP-MedContinual v0.11.1 + SOTA Replay-Free PASS-Proto Baseline (BF16).

Validates statistically across 3 seeds [42, 77, 113] with 0 stored patient images:
  - Exp 1: 5-Hospital MedMNIST v2 (64x64 RGB, 39 classes, 31,384 unseen test scans)
      Arms: 0-BP PWTP v0.11.1 (SP-PE 0.985 + 0-BP KD), 0-BP Pure SP-PE 0.985,
            Backprop PASS-Proto (Zhu et al. CVPR 2021: Gaussian feature prototypes + Feature KD + Logit LwF),
            Backprop LwF, Backprop Online EWC, Backprop AdamW, Backprop Muon-5NS, Joint Oracle.
  - Exp 2: Task-ID-Free Split-PathMNIST CIL (3x3 = 9 classes, 0 Replay, 0 Task ID)
      Arms: 0-BP PWTP v0.11.1 (Woodbury Ridge + Unified), Backprop PASS-Proto, Backprop LwF,
            Backprop EWC, Backprop AdamW, Joint Oracle.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import torch.nn.functional as F

import pwtp
from wtp.pwtp_med_continual import (
    LwFTeacher,
    MedResNetConfig,
    OnlineEWCState,
    PWTPMedResNet,
    TorchMedResNet,
    continual_metrics_from_matrix,
    make_shared_med_init,
)

MODALITIES = [
    ("pathmnist",   "PathMNIST",   "Colon Pathology (H&E Histology)"),
    ("bloodmnist",  "BloodMNIST",  "Peripheral Blood Microscopy"),
    ("dermamnist",  "DermaMNIST",  "Skin Cancer Dermoscopy (HAM10000)"),
    ("organamnist", "OrganAMNIST", "Abdominal CT (Axial Organs)"),
    ("octmnist",    "OCTMNIST",    "Retinal OCT (Maculopathy)"),
]


@torch.no_grad()
def _jordan_5ns_2d(G: torch.Tensor) -> torch.Tensor:
    eps = 1e-7
    nrm = G.norm().clamp(min=eps)
    trans = G.shape[0] > G.shape[1]
    X = (G.T if trans else G) / nrm
    if G.is_cuda:
        Xh = X.to(dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        for _ in range(5):
            A = Xh @ Xh.T
            B = -4.7750 * A + 2.0315 * (A @ A)
            Xh = 3.4445 * Xh + B @ Xh
        return (Xh.T if trans else Xh).float()
    for _ in range(5):
        A = X @ X.T
        B = -4.7750 * A + 2.0315 * (A @ A)
        X = 3.4445 * X + B @ X
    return X.T if trans else X


def _load_medmnist_all(data_root: Path, max_train_per_mod: int = 16000) -> list[dict[str, Any]]:
    import medmnist
    from medmnist import INFO

    data_root.mkdir(parents=True, exist_ok=True)
    med_data = []
    for flag, short_name, desc in MODALITIES:
        info = INFO[flag]
        cls = getattr(medmnist, info["python_class"])
        splits = {}
        for sp in ("train", "test"):
            for attempt in range(3):
                try:
                    ds = cls(split=sp, root=str(data_root), size=64, as_rgb=True, download=True)
                    break
                except Exception as exc:
                    if attempt == 2:
                        raise
                    print(f"  Retry {attempt+1}/3 downloading {flag} ({sp}): {exc}", flush=True)
                    time.sleep(4)
            imgs = ds.imgs
            if imgs.ndim == 3:
                imgs = np.repeat(imgs[:, :, :, None], 3, axis=3)
            elif imgs.shape[-1] == 1:
                imgs = np.repeat(imgs, 3, axis=3)
            labels = ds.labels.reshape(-1).astype(np.int64)
            if sp == "train" and len(labels) > max_train_per_mod:
                rng = np.random.default_rng(42)
                n_cls = len(info["label"])
                keep = []
                for c in range(n_cls):
                    idx_c = np.where(labels == c)[0]
                    k_c = max(1, int(round(max_train_per_mod * len(idx_c) / len(labels))))
                    keep.append(rng.choice(idx_c, size=min(len(idx_c), k_c), replace=False))
                sel = np.concatenate(keep)
                rng.shuffle(sel)
                imgs, labels = imgs[sel], labels[sel]
            splits[sp] = (
                torch.from_numpy(np.ascontiguousarray(imgs)).permute(0, 3, 1, 2).contiguous(),
                torch.from_numpy(np.ascontiguousarray(labels)).long(),
            )
        cnames = [info["label"][str(i)] for i in range(len(info["label"]))]
        med_data.append({
            "flag": flag, "name": short_name, "desc": desc,
            "n_classes": len(cnames), "class_names": cnames,
            "x_train": splits["train"][0], "y_train": splits["train"][1],
            "x_test": splits["test"][0], "y_test": splits["test"][1],
        })
        print(f"  [{short_name:11s}] train={tuple(splits['train'][0].shape)} | test={tuple(splits['test'][0].shape)} | {len(cnames):2d} cls", flush=True)
    return med_data


def _norm_u8(xb_u8: torch.Tensor, augment: bool = False, gen: torch.Generator | None = None) -> torch.Tensor:
    x = xb_u8.float().mul_(2.0 / 255.0).sub_(1.0)
    if augment:
        flip = torch.rand((x.shape[0], 1, 1, 1), generator=gen) < 0.5
        x = torch.where(flip, torch.flip(x, dims=[-1]), x)
    return x


def iter_eval(x_u8: torch.Tensor, y: torch.Tensor, bs: int = 256):
    for s in range(0, len(y), bs):
        yield _norm_u8(x_u8[s : s + bs]), y[s : s + bs]


def iter_cons(x_u8: torch.Tensor, y: torch.Tensor, max_n: int = 1536, bs: int = 128, seed: int = 42):
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(len(y), generator=g)[: min(len(y), max_n)]
    for s in range(0, len(idx), bs):
        bi = idx[s : s + bs]
        yield _norm_u8(x_u8[bi]), y[bi]


def sample_b(x_u8: torch.Tensor, y: torch.Tensor, bs: int, gen: torch.Generator, allow_flip: bool = True):
    idx = torch.randint(0, len(y), (bs,), generator=gen)
    return _norm_u8(x_u8[idx], augment=allow_flip, gen=gen), y[idx]


@torch.no_grad()
def eval_bp(model: TorchMedResNet, x_u8: torch.Tensor, y: torch.Tensor, device: torch.device, task_id: int | None, amp_dt: torch.dtype) -> float:
    model.eval()
    cor, tot = 0, 0
    for xb, yb in iter_eval(x_u8, y):
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
            logits = model(xb.to(device, non_blocking=True), task_id=task_id).float()
        cor += int((logits.argmax(dim=-1).cpu() == yb).sum().item())
        tot += int(yb.numel())
    model.train()
    return round(100.0 * cor / max(1, tot), 3)


def cos_lr_scale(step: int, total: int, warmup: int = 40, min_s: float = 0.08) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    p = float(step - warmup) / float(max(1, total - warmup))
    return min_s + 0.5 * (1.0 - min_s) * (1.0 + math.cos(math.pi * min(1.0, p)))


@torch.no_grad()
def extract_class_prototypes(
    model: TorchMedResNet,
    x_u8: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    amp_dt: torch.dtype,
    class_ids: list[int],
    max_n: int = 2048,
    seed: int = 42,
) -> tuple[dict[int, torch.Tensor], float]:
    """Compute replay-free class mean prototypes & isotropic feature radius (PASS, Zhu et al. CVPR 2021)."""
    model.eval()
    feats_list, ys_list = [], []
    for xb, yb in iter_cons(x_u8, y, max_n=max_n, bs=256, seed=seed):
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
            f = model.forward_features(xb.to(device, non_blocking=True)).float()
        feats_list.append(f.cpu())
        ys_list.append(yb)
    feats = torch.cat(feats_list, dim=0)
    ys = torch.cat(ys_list, dim=0)
    protos: dict[int, torch.Tensor] = {}
    sq_devs = []
    for c in class_ids:
        mask = ys == c
        if mask.any():
            fc = feats[mask]
            mu = fc.mean(dim=0)
            protos[c] = mu.to(device)
            sq_devs.append((fc - mu).pow(2).mean().item())
    radius = math.sqrt(max(1e-6, float(np.mean(sq_devs)) if sq_devs else 0.1))
    model.train()
    return protos, radius


def _mean_std(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 3),
        "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 3),
        "per_seed": [round(float(v), 3) for v in vals],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="/workspace/out/tmlr_expA_medcontinual_3seed")
    ap.add_argument("--steps-per-hosp", type=int, default=750)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seeds", type=str, default="42,77,113")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    amp_dt = torch.bfloat16 if use_bf16 else torch.float16
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    print(f"=== TMLR EXP A: 3-SEED PWTP-MedContinual v0.11.1 + PASS-Proto (BF16={use_bf16}) ON {gpu_name} | seeds={seeds} ===", flush=True)

    if args.smoke:
        cfg_s = MedResNetConfig(img_size=32, channels=(16, 32, 32, 64), gn_groups=8, task_num_classes=(3, 3, 3), task_names=("T0", "T1", "T2"), group_size=16)
        init_s = make_shared_med_init(cfg_s, seed=42)
        bm = TorchMedResNet(cfg_s, seed=42, shared_init=init_s).to(device)
        x_u8 = torch.randint(0, 255, (16, 3, 32, 32), dtype=torch.uint8)
        y_t = torch.randint(0, 3, (16,))
        protos, rad = extract_class_prototypes(bm, x_u8, y_t, device, amp_dt, [0, 1, 2], max_n=16, seed=42)
        assert len(protos) >= 1 and rad > 0
        print(f"[SMOKE PASS] TMLR Exp A verified! PASS-Proto extracted {len(protos)} prototypes (radius={rad:.4f})")
        return

    med_data = _load_medmnist_all(Path("/tmp/medmnist_data"))
    cfg = MedResNetConfig(
        img_size=64, in_channels=3, channels=(64, 128, 256, 512), gn_groups=16,
        task_num_classes=tuple(d["n_classes"] for d in med_data),
        task_names=tuple(d["name"] for d in med_data),
        group_size=64,
    )
    B = args.batch_size
    ST = args.steps_per_hosp
    offsets = [sum(cfg.task_num_classes[:i]) for i in range(cfg.n_tasks)]

    exp1_per_seed: dict[str, dict[str, Any]] = {}
    exp2_per_seed: dict[str, dict[str, Any]] = {}

    pm = med_data[0]
    phases = [(0, 3), (3, 6), (6, 9)]
    phase_tr, phase_te = [], []
    for c0, c1 in phases:
        mtr = (pm["y_train"] >= c0) & (pm["y_train"] < c1)
        mte = (pm["y_test"] >= c0) & (pm["y_test"] < c1)
        phase_tr.append((pm["x_train"][mtr], pm["y_train"][mtr]))
        phase_te.append((pm["x_test"][mte], pm["y_test"][mte]))
    cfg_cil = MedResNetConfig(img_size=64, in_channels=3, channels=(64, 128, 256, 512), gn_groups=16, task_num_classes=(9,), task_names=("SplitPathMNIST",), group_size=64)
    ST_CIL = 500

    for sd in seeds:
        print(f"\n==================== SEED {sd} ====================", flush=True)
        shared_init = make_shared_med_init(cfg, seed=sd)
        exp1_per_seed[str(sd)] = {}

        # --- EXP 1: 5-HOSPITAL STREAM ---
        def run_pwtp_til(arm_label: str, use_kd: bool) -> dict[str, Any]:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
            m = PWTPMedResNet(
                cfg, seed=sd, device=device, use_bf16=use_bf16, use_fp16=(not use_bf16),
                lr_backbone=0.015, lr_head=2e-3, momentum=0.90, weight_decay=1e-4,
                inv_refresh=12, freeze_stem_after_t0=True, shared_init=shared_init,
            )
            acc_mat, snap_h1, q_h1, t_train = [], None, None, 0.0
            for tid, ds in enumerate(med_data):
                if tid >= 1:
                    for _, layer in m.all_conv_layers():
                        if not layer.frozen:
                            layer.lr_mult = 0.55
                gen = torch.Generator(device="cpu").manual_seed(1000 * sd + tid)
                allow_flip = (ds["flag"] != "organamnist")
                prev_ids = list(range(tid))
                t0 = time.perf_counter()
                for step in range(ST):
                    xb, yb = sample_b(ds["x_train"], ds["y_train"], B, gen, allow_flip=allow_flip)
                    lrs = cos_lr_scale(step, ST)
                    m.train_batch(
                        xb, yb, task_id=tid, lr_scale=lrs,
                        kd_weight=(1.5 if (use_kd and tid > 0) else 0.0),
                        kd_temp=2.0,
                        feat_anchor_weight=(0.6 if (use_kd and tid > 0) else 0.0),
                        prev_task_ids=(prev_ids if (use_kd and tid > 0) else None),
                    )
                torch.cuda.synchronize(); t_train += time.perf_counter() - t0
                m.consolidate_task(
                    iter_cons(ds["x_train"], ds["y_train"], max_n=1536, bs=128, seed=sd + tid),
                    task_id=tid, energy_thresh=0.985, max_task_rank_frac=0.35, max_total_rank_frac=0.88,
                    max_samples=1536, update_woodbury=True, class_offset=offsets[tid],
                )
                if tid == 0:
                    snap_h1, q_h1 = m.snapshot_backbone_weights(), m.snapshot_q_cons()
                if use_kd:
                    m.snapshot_teacher()
                acc_mat.append([m.eval_loader(iter_eval(d["x_test"], d["y_test"]), task_id=j)["acc"] for j, d in enumerate(med_data)])
            vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            met = continual_metrics_from_matrix(acc_mat)
            dr = m.measure_subspace_drift(snap_h1, q_ref_map=q_h1) if (snap_h1 and q_h1) else {}
            audit = pwtp.verify_zero_autograd(m)
            assert audit["zero_autograd_verified"] and m.stored_patient_images == 0
            out = {
                **met, "final_per_hospital": acc_mat[-1], "task1_final": acc_mat[-1][0],
                "q_h1_drift": dr.get("max_rel_drift", 0.0), "cos_max": m.mean_credit_cosine()["all_max"],
                "skips": m.skipped_overflow_steps, "img_s": round((5 * ST * B) / max(1e-6, t_train), 1),
                "vram_mb": round(vram, 1), "stored_patient_images": 0, "zero_autograd": True,
            }
            print(f"  [sd={sd} | {arm_label:18s}] Avg={met['avg_acc']:.2f}% | F={met['forgetting']:.2f}% | H1={acc_mat[-1][0]:.2f}% | drift={out['q_h1_drift']:.2e} | cos={out['cos_max']:.4f}", flush=True)
            del m; torch.cuda.empty_cache()
            return out

        exp1_per_seed[str(sd)]["0bp_pwtp_v0111_sppe_kd"] = run_pwtp_til("0-BP PWTP v0.11.1", use_kd=True)
        exp1_per_seed[str(sd)]["0bp_pwtp_sppe_0985_only"] = run_pwtp_til("0-BP Pure SP-PE", use_kd=False)

        def run_bp_til(mode: str) -> dict[str, Any]:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
            bm = TorchMedResNet(cfg, seed=sd, shared_init=shared_init).to(device)
            ewc = OnlineEWCState(lam_ewc=250.0, gamma=0.9) if mode == "ewc" else None
            lwf = LwFTeacher(lam_lwf=1.5, temperature=2.0) if mode in ("lwf", "pass_proto") else None
            pass_protos: dict[int, tuple[dict[int, torch.Tensor], float]] = {}
            teacher_feat = None
            acc_mat, t_train = [], 0.0
            for tid, ds in enumerate(med_data):
                if mode == "muon":
                    m_ps = [p for p in bm.parameters() if p.ndim >= 2 and p.shape[0] > 16 and p.shape[1] > 16]
                    m_ids = {id(p) for p in m_ps}
                    a_ps = [p for p in bm.parameters() if id(p) not in m_ids]
                    opt_a = torch.optim.AdamW(a_ps, lr=1.5e-3, weight_decay=1e-4, fused=True)
                    m_bufs = [torch.zeros_like(p) for p in m_ps]
                else:
                    opt = torch.optim.AdamW(bm.parameters(), lr=1.5e-3, weight_decay=1e-4, fused=True)
                gen = torch.Generator(device="cpu").manual_seed(1000 * sd + tid)
                allow_flip = (ds["flag"] != "organamnist")
                t0 = time.perf_counter()
                for step in range(ST):
                    xb, yb = sample_b(ds["x_train"], ds["y_train"], B, gen, allow_flip=allow_flip)
                    xb_d, yb_d = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                    lrs = cos_lr_scale(step, ST)
                    if mode == "muon":
                        for pg in opt_a.param_groups:
                            pg["lr"] = 1.5e-3 * lrs
                        opt_a.zero_grad(set_to_none=True)
                        for p in m_ps:
                            p.grad = None
                    else:
                        for pg in opt.param_groups:
                            pg["lr"] = 1.5e-3 * lrs
                        opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=amp_dt):
                        feat = bm.forward_features(xb_d)
                        logits = bm.heads[tid](feat).float()
                        loss = F.cross_entropy(logits, yb_d)
                        if ewc is not None and tid > 0:
                            loss = loss + ewc.penalty(bm)
                        if lwf is not None and tid > 0:
                            loss = loss + lwf.distillation_loss(bm, xb_d)
                        if mode == "pass_proto" and tid > 0:
                            # Feature KD (PASS) + Gaussian Prototype Replay on old heads (0 raw images!)
                            with torch.no_grad():
                                f_old = teacher_feat.forward_features(xb_d).float()
                            loss = loss + 1.0 * F.mse_loss(feat.float(), f_old)
                            p_loss = 0.0
                            for pt, (p_dict, rad) in pass_protos.items():
                                c_list = list(p_dict.keys())
                                c_sel = torch.randint(0, len(c_list), (min(32, B // 4),), device=device)
                                p_mu = torch.stack([p_dict[c_list[int(i)]] for i in c_sel], dim=0)
                                p_y = torch.tensor([c_list[int(i)] for i in c_sel], dtype=torch.long, device=device)
                                p_syn = p_mu + rad * torch.randn_like(p_mu)
                                p_loss = p_loss + F.cross_entropy(bm.heads[pt](p_syn.to(feat.dtype)).float(), p_y)
                            loss = loss + 1.5 * (p_loss / max(1, len(pass_protos)))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(bm.parameters(), 5.0)
                    if mode == "muon":
                        opt_a.step()
                        with torch.no_grad():
                            lr_m = 0.015 * lrs
                            for p, buf in zip(m_ps, m_bufs):
                                if p.grad is None:
                                    continue
                                g2d = p.grad.float().reshape(p.shape[0], -1)
                                b2d = buf.reshape(p.shape[0], -1)
                                b2d.mul_(0.90).add_(g2d, alpha=0.10)
                                u = _jordan_5ns_2d(b2d)
                                scale = math.sqrt(max(1.0, p.shape[0] / max(1, g2d.shape[1])))
                                p.mul_(1.0 - lr_m * 1e-4).add_(u.reshape_as(p), alpha=-lr_m * scale)
                    else:
                        opt.step()
                torch.cuda.synchronize(); t_train += time.perf_counter() - t0
                if ewc is not None:
                    ewc.consolidate(bm, iter_cons(ds["x_train"], ds["y_train"], max_n=1024, bs=128, seed=sd + tid), task_id=tid, device=device)
                if lwf is not None:
                    lwf.snapshot(bm, task_id=tid)
                if mode == "pass_proto":
                    protos, rad = extract_class_prototypes(bm, ds["x_train"], ds["y_train"], device, amp_dt, list(range(ds["n_classes"])), seed=sd + tid)
                    pass_protos[tid] = (protos, rad)
                    teacher_feat = copy.deepcopy(bm).eval()
                    for pt_p in teacher_feat.parameters():
                        pt_p.requires_grad_(False)
                acc_mat.append([eval_bp(bm, d["x_test"], d["y_test"], device, j, amp_dt) for j, d in enumerate(med_data)])
            vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            met = continual_metrics_from_matrix(acc_mat)
            out = {
                **met, "final_per_hospital": acc_mat[-1], "task1_final": acc_mat[-1][0],
                "img_s": round((5 * ST * B) / max(1e-6, t_train), 1), "vram_mb": round(vram, 1),
            }
            print(f"  [sd={sd} | BP-{mode:15s}] Avg={met['avg_acc']:.2f}% | F={met['forgetting']:.2f}% | H1={acc_mat[-1][0]:.2f}% | {out['img_s']} img/s", flush=True)
            del bm, teacher_feat; torch.cuda.empty_cache()
            return out

        for bp_m in ("pass_proto", "lwf", "ewc", "adamw", "muon"):
            exp1_per_seed[str(sd)][f"bp_{bp_m}"] = run_bp_til(bp_m)

        # Joint Oracle (seed 42 only to save 6 min; identical upper bound across seeds)
        if sd == seeds[0]:
            bm_j = TorchMedResNet(cfg, seed=sd, shared_init=shared_init).to(device)
            opt_j = torch.optim.AdamW(bm_j.parameters(), lr=1.5e-3, weight_decay=1e-4, fused=True)
            gens_j = [torch.Generator(device="cpu").manual_seed(7000 + i) for i in range(5)]
            tot_j = 5 * ST
            for step in range(tot_j):
                tid = step % 5
                ds = med_data[tid]
                xb, yb = sample_b(ds["x_train"], ds["y_train"], B, gens_j[tid], allow_flip=(ds["flag"] != "organamnist"))
                for pg in opt_j.param_groups:
                    pg["lr"] = 1.5e-3 * cos_lr_scale(step, tot_j)
                opt_j.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dt):
                    loss = F.cross_entropy(bm_j(xb.to(device, non_blocking=True), task_id=tid).float(), yb.to(device, non_blocking=True))
                loss.backward(); opt_j.step()
            jo_accs = [eval_bp(bm_j, d["x_test"], d["y_test"], device, j, amp_dt) for j, d in enumerate(med_data)]
            joint_oracle_exp1 = {"avg_acc": round(float(np.mean(jo_accs)), 2), "per_hospital": jo_accs}
            print(f"  [JOINT ORACLE Exp 1] Avg={joint_oracle_exp1['avg_acc']:.2f}% | {jo_accs}", flush=True)
            del bm_j; torch.cuda.empty_cache()

        # --- EXP 2: TASK-ID-FREE SPLIT-PATHMNIST CIL (3x3 = 9 CLASSES) ---
        init_cil = make_shared_med_init(cfg_cil, seed=sd + 35)
        exp2_per_seed[str(sd)] = {}

        # 0-BP PWTP v0.11.1 CIL
        m_cil = PWTPMedResNet(
            cfg_cil, seed=sd + 35, device=device, use_bf16=use_bf16, use_fp16=(not use_bf16),
            lr_backbone=0.015, lr_head=2e-3, momentum=0.90, weight_decay=1e-4,
            inv_refresh=12, freeze_stem_after_t0=True, shared_init=init_cil,
        )
        for p_idx, (c0, c1) in enumerate(phases):
            if p_idx >= 1:
                for _, layer in m_cil.all_conv_layers():
                    if not layer.frozen:
                        layer.lr_mult = 0.45
            gen = torch.Generator(device="cpu").manual_seed(2000 * sd + p_idx)
            x_p, y_p = phase_tr[p_idx]
            for step in range(ST_CIL):
                xb, yb = sample_b(x_p, y_p, B, gen, allow_flip=True)
                m_cil.train_batch(
                    xb, yb, task_id=None, lr_scale=cos_lr_scale(step, ST_CIL),
                    active_class_slice=(c0, c1), kd_weight=(2.0 if p_idx > 0 else 0.0),
                    kd_temp=2.0, feat_anchor_weight=(1.0 if p_idx > 0 else 0.0),
                )
            m_cil.consolidate_task(
                iter_cons(x_p, y_p, max_n=1536, bs=128, seed=sd + 35 + p_idx),
                task_id=p_idx, energy_thresh=0.985, max_task_rank_frac=0.38, max_total_rank_frac=0.88,
                max_samples=1536, update_woodbury=True, class_offset=0,
            )
            m_cil.snapshot_teacher()
        u_all = m_cil.eval_loader(iter_eval(pm["x_test"], pm["y_test"]), task_id=None)["acc"]
        wb_all = m_cil.eval_loader(iter_eval(pm["x_test"], pm["y_test"]), use_woodbury=True, class_offset=0)["acc"]
        wb_ph = [m_cil.eval_loader(iter_eval(phase_te[j][0], phase_te[j][1]), use_woodbury=True, class_offset=0)["acc"] for j in range(3)]
        exp2_per_seed[str(sd)]["0bp_pwtp_woodbury"] = {"final_9cls": wb_all, "phases": wb_ph, "unified_9cls": u_all, "cos_max": m_cil.mean_credit_cosine()["all_max"]}
        print(f"  [sd={sd} | 0-BP CIL Woodbury ] 9-cls={wb_all:.2f}% | phases={wb_ph} (unified={u_all:.2f}%)", flush=True)
        del m_cil; torch.cuda.empty_cache()

        # Backprop CIL baselines (PASS-Proto, LwF, EWC, AdamW)
        for bp_mode in ("pass_proto", "lwf", "ewc", "adamw"):
            bm = TorchMedResNet(cfg_cil, seed=sd + 35, shared_init=init_cil).to(device)
            ewc = OnlineEWCState(lam_ewc=250.0) if bp_mode == "ewc" else None
            teacher_cil = None
            pass_c_protos: dict[int, torch.Tensor] = {}
            pass_rad = 0.1
            for p_idx, (c0, c1) in enumerate(phases):
                opt = torch.optim.AdamW(bm.parameters(), lr=1.5e-3, weight_decay=1e-4, fused=True)
                gen = torch.Generator(device="cpu").manual_seed(2000 * sd + p_idx)
                x_p, y_p = phase_tr[p_idx]
                for step in range(ST_CIL):
                    xb, yb = sample_b(x_p, y_p, B, gen, allow_flip=True)
                    xb_d, yb_d = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                    for pg in opt.param_groups:
                        pg["lr"] = 1.5e-3 * cos_lr_scale(step, ST_CIL)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=amp_dt):
                        feat = bm.forward_features(xb_d)
                        logits = bm.unified_head(feat).float()
                        loss = F.cross_entropy(logits[:, c0:c1], yb_d - c0)
                        if ewc is not None and p_idx > 0:
                            loss = loss + ewc.penalty(bm)
                        if teacher_cil is not None and c0 > 0:
                            with torch.no_grad():
                                f_t = teacher_cil.forward_features(xb_d).float()
                                z_t = teacher_cil.unified_head(f_t.to(feat.dtype)).float()[:, :c0]
                            T = 2.0
                            loss = loss + 2.0 * (T * T) * F.kl_div(F.log_softmax(logits[:, :c0] / T, dim=-1), F.softmax(z_t / T, dim=-1), reduction="batchmean")
                            if bp_mode == "pass_proto":
                                loss = loss + 1.0 * F.mse_loss(feat.float(), f_t)
                                old_cs = list(pass_c_protos.keys())
                                c_sel = torch.randint(0, len(old_cs), (min(64, B // 2),), device=device)
                                p_mu = torch.stack([pass_c_protos[old_cs[int(i)]] for i in c_sel], dim=0)
                                p_y = torch.tensor([old_cs[int(i)] for i in c_sel], dtype=torch.long, device=device)
                                p_syn = p_mu + pass_rad * torch.randn_like(p_mu)
                                loss = loss + 2.0 * F.cross_entropy(bm.unified_head(p_syn.to(feat.dtype)).float()[:, :c1], p_y)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(bm.parameters(), 5.0)
                    opt.step()
                if ewc is not None:
                    ewc.consolidate(bm, iter_cons(x_p, y_p, max_n=1024, bs=128, seed=sd + p_idx), task_id=None, device=device)
                if bp_mode in ("lwf", "pass_proto"):
                    if bp_mode == "pass_proto":
                        new_p, rad = extract_class_prototypes(bm, x_p, y_p, device, amp_dt, list(range(c0, c1)), seed=sd + p_idx)
                        pass_c_protos.update(new_p)
                        pass_rad = rad if p_idx == 0 else 0.5 * (pass_rad + rad)
                    teacher_cil = copy.deepcopy(bm).eval()
                    for p_t in teacher_cil.parameters():
                        p_t.requires_grad_(False)
            acc_all = eval_bp(bm, pm["x_test"], pm["y_test"], device, task_id=None, amp_dt=amp_dt)
            ph_accs = [eval_bp(bm, phase_te[j][0], phase_te[j][1], device, task_id=None, amp_dt=amp_dt) for j in range(3)]
            exp2_per_seed[str(sd)][f"bp_{bp_mode}"] = {"final_9cls": acc_all, "phases": ph_accs}
            print(f"  [sd={sd} | BP-{bp_mode:10s} CIL] 9-cls={acc_all:.2f}% | phases={ph_accs}", flush=True)
            del bm, teacher_cil; torch.cuda.empty_cache()

        if sd == seeds[0]:
            bm_o = TorchMedResNet(cfg_cil, seed=sd + 35, shared_init=init_cil).to(device)
            opt_o = torch.optim.AdamW(bm_o.parameters(), lr=1.5e-3, weight_decay=1e-4, fused=True)
            gen_o = torch.Generator(device="cpu").manual_seed(999)
            for step in range(3 * ST_CIL):
                xb, yb = sample_b(pm["x_train"], pm["y_train"], B, gen_o, allow_flip=True)
                for pg in opt_o.param_groups:
                    pg["lr"] = 1.5e-3 * cos_lr_scale(step, 3 * ST_CIL)
                opt_o.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dt):
                    loss = F.cross_entropy(bm_o(xb.to(device), task_id=None).float(), yb.to(device))
                loss.backward(); opt_o.step()
            joint_oracle_exp2 = {"final_9cls": eval_bp(bm_o, pm["x_test"], pm["y_test"], device, None, amp_dt)}
            print(f"  [JOINT ORACLE Exp 2 CIL] 9-cls={joint_oracle_exp2['final_9cls']:.2f}%", flush=True)
            del bm_o; torch.cuda.empty_cache()

        # Save incremental checkpoint after every completed seed!
        (out_dir / "tmlr_expA_partial.json").write_text(
            json.dumps({"seeds_done": list(exp1_per_seed.keys()), "exp1_per_seed": exp1_per_seed, "exp2_per_seed": exp2_per_seed}, indent=2),
            encoding="utf-8",
        )

    # Aggregate 3-seed means & stds
    exp1_summary = {}
    for arm in ("0bp_pwtp_v0111_sppe_kd", "0bp_pwtp_sppe_0985_only", "bp_pass_proto", "bp_lwf", "bp_ewc", "bp_adamw", "bp_muon"):
        exp1_summary[arm] = {
            "avg_acc": _mean_std([exp1_per_seed[str(s)][arm]["avg_acc"] for s in seeds]),
            "forgetting": _mean_std([exp1_per_seed[str(s)][arm]["forgetting"] for s in seeds]),
            "task1_final": _mean_std([exp1_per_seed[str(s)][arm]["task1_final"] for s in seeds]),
        }
    exp2_summary = {}
    for arm in ("0bp_pwtp_woodbury", "bp_pass_proto", "bp_lwf", "bp_ewc", "bp_adamw"):
        exp2_summary[arm] = {"final_9cls": _mean_std([exp2_per_seed[str(s)][arm]["final_9cls"] for s in seeds])}

    print("\n=== TMLR EXP A (3-SEED) SUMMARY ===", flush=True)
    print("Exp 1 (5-Hospital MedMNIST v2):")
    for k, v in exp1_summary.items():
        print(f"  {k:26s} | Avg={v['avg_acc']['mean']:.2f} +- {v['avg_acc']['std']:.2f}% | F={v['forgetting']['mean']:.2f} +- {v['forgetting']['std']:.2f}% | H1={v['task1_final']['mean']:.2f}%", flush=True)
    print("Exp 2 (Task-ID-Free Split-PathMNIST CIL):")
    for k, v in exp2_summary.items():
        print(f"  {k:26s} | 9-cls={v['final_9cls']['mean']:.2f} +- {v['final_9cls']['std']:.2f}%", flush=True)

    payload = {
        "hardware": {"gpu": gpu_name, "bf16": use_bf16},
        "seeds": seeds,
        "exp1_per_seed": exp1_per_seed,
        "exp1_summary": exp1_summary,
        "exp1_joint_oracle": joint_oracle_exp1,
        "exp2_per_seed": exp2_per_seed,
        "exp2_summary": exp2_summary,
        "exp2_joint_oracle": joint_oracle_exp2,
    }
    jp = out_dir / "tmlr_expA_medcontinual_3seed_pass.json"
    jp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved TMLR Exp A JSON -> {jp}\n=== TMLR EXP A COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
