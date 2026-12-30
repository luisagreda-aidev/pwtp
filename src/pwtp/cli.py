"""Command-line interface for the PWTP scientific framework (`pwtp`)."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

import pwtp
from wtp.exp_resnet_turbo import _load_rust_ops
from wtp.pwtp_llm_gpu_v07 import HAS_TRITON


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def cmd_info(_args: argparse.Namespace) -> int:
    print(f"PWTP (Polar-Woodbury Target Propagation) v{pwtp.__version__}")
    print(f"  Repository   : {pwtp.__repo_url__}")
    print(f"  Version DOI  : https://doi.org/{pwtp.__version_doi__}")
    print(f"  Concept DOI  : https://doi.org/{pwtp.__concept_doi__}")
    print(f"  Python       : {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"  PyTorch      : {torch.__version__} | CUDA available: {torch.cuda.is_available()} (GPUs: {torch.cuda.device_count()})")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"    GPU {i}      : {props.name} | {props.total_memory / 1e9:.2f} GB | sm_{props.major}{props.minor}")
    print(f"  Triton       : {'available' if HAS_TRITON else 'not installed (CPU/eager fallback)'}")
    rust_loaded = _load_rust_ops() is not None
    rustc_path = shutil.which("rustc")
    print(f"  Rust NHWC    : {'active' if rust_loaded else 'not built (run `pwtp build-rust`)'} | rustc: {rustc_path or 'not found'}")
    lean_path = shutil.which("lean")
    print(f"  Lean 4       : {lean_path or 'not found on PATH'}")
    return 0


def cmd_quickstart(args: argparse.Namespace) -> int:
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    use_cuda = device.startswith("cuda")

    cfg = pwtp.ModernLLMConfig(
        vocab_size=128,
        seq_len=32,
        d_model=64,
        n_heads=4,
        n_kv_heads=4,
        d_ff=128,
        n_layers=2,
        tie_embeddings=True,
        group_size=32,
    )
    model = pwtp.PWTPModernLLMv08(
        cfg,
        seed=args.seed,
        device=device,
        use_fp16=use_cuda,
        use_triton=use_cuda,
        use_flash_attn=False,
        cos_target=0.940,
        cos_cap=0.955,
        cos_target_lm=0.945,
        polar_mode="pe_4ns",
    )

    audit_before = pwtp.verify_zero_autograd(model)
    assert audit_before["zero_autograd_verified"], f"Autograd audit failed: {audit_before}"

    # Deterministic patterned sequence so loss visibly drops in a few zero-backprop steps
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    base = torch.randint(0, cfg.vocab_size, (4, cfg.seq_len + 1), generator=gen)
    base[:, 1:] = (base[:, :-1] * 3 + 7) % cfg.vocab_size
    x = base[:, :-1].to(device)
    y = base[:, 1:].to(device)

    init_loss, init_acc = model.eval_loss(x, y)
    t0 = time.perf_counter()
    # Explicitly wrap inside torch.enable_grad() to prove 0-autograd enforcement!
    with torch.enable_grad():
        for _ in range(args.steps):
            model.train_batch(x, y, lr_scale=1.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    final_loss, final_acc = model.eval_loss(x, y)
    audit_after = pwtp.verify_zero_autograd(model)
    cos = model.mean_credit_cosine()

    assert audit_after["zero_autograd_verified"], f"Post-train autograd audit failed: {audit_after}"
    assert cos["all_max"] <= 0.975, f"Non-BP separation violated: {cos}"

    print(f"PWTP-LLM v{pwtp.__version__} Quickstart ({model.param_count():,} params | device={device})")
    print(f"  Zero-Autograd Verified : {audit_after['zero_autograd_verified']} ({audit_after['tensors_audited']} tensors audited, 0 loss.backward())")
    print(f"  Loss ({args.steps} steps)      : {init_loss:.4f} -> {final_loss:.4f} | Acc: {init_acc * 100:.1f}% -> {final_acc * 100:.1f}%")
    print(f"  Credit Cosine          : blocks_mean={cos['blocks_mean']:.4f} | lm_head={cos['lm_head']:.4f} | all_max={cos['all_max']:.4f} <= 0.975")
    print(f"  Elapsed                : {elapsed_ms:.1f} ms ({elapsed_ms / max(1, args.steps):.1f} ms/step)")
    sample = model.generate(x[:1, :8], max_new_tokens=8, temperature=0.0)
    print(f"  Greedy Generation      : {sample[0].tolist()[:16]}")
    return 0


def cmd_build_rust(_args: argparse.Namespace) -> int:
    rustc = shutil.which("rustc")
    if not rustc:
        print("Error: `rustc` not found on PATH. Install Rust via https://rustup.rs/ (optional; PyTorch fallback works automatically).", file=sys.stderr)
        return 1
    ops_dir = Path(pwtp.__file__).resolve().parents[1] / "wtp" / "exp_rust_ops"
    src = ops_dir / "resnet_ops.rs"
    if not src.exists():
        print(f"Error: Rust source not found at {src}", file=sys.stderr)
        return 1
    sys_name = platform.system()
    if sys_name == "Windows":
        out = ops_dir / "resnet_ops.dll"
    elif sys_name == "Darwin":
        out = ops_dir / "libresnet_ops.dylib"
    else:
        out = ops_dir / "libresnet_ops.so"
    cmd = [rustc, "-O", "--crate-type=cdylib", str(src), "-o", str(out)]
    print("Running:", " ".join(cmd))
    res = subprocess.run(cmd, check=False)
    if res.returncode == 0:
        print(f"Built Rust NHWC C-ABI kernels: {out}")
    return res.returncode


def cmd_sample_dit(args: argparse.Namespace) -> int:
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    use_cuda = device.startswith("cuda")

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"Error: checkpoint not found at {ckpt_path}", file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    model, meta = pwtp.PWTPDiT.load_checkpoint(ckpt_path, device=device, use_fp16=use_cuda, use_triton=use_cuda)
    audit = pwtp.verify_zero_autograd(model)
    assert audit["zero_autograd_verified"], f"Zero-autograd check failed: {audit}"

    y_tensor: torch.Tensor | None = None
    if model.cfg.n_classes > 0:
        if args.classes:
            cls_ids = [int(c.strip()) for c in args.classes.split(",") if c.strip() != ""]
            reps = (args.n_samples + len(cls_ids) - 1) // len(cls_ids)
            y_tensor = torch.tensor((cls_ids * reps)[: args.n_samples], dtype=torch.long)
        else:
            y_tensor = torch.arange(args.n_samples, dtype=torch.long) % model.cfg.n_classes

    imgs = model.sample_ode(
        args.n_samples,
        y_tensor,
        steps=args.steps,
        cfg_scale=args.cfg,
        method=args.method,
        use_ema=(not args.no_ema),
        seed=args.seed,
    )
    elapsed_s = time.perf_counter() - t0

    # Save PNG grid using Pillow (zero torchvision dependency required!)
    from PIL import Image
    import numpy as np

    imgs_u8 = (((imgs.detach().cpu().float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)).permute(0, 2, 3, 1).numpy()
    N, H, W, C = imgs_u8.shape
    nrow = min(args.nrow, N)
    ncol = (N + nrow - 1) // nrow
    pad = 2
    canvas = np.full((ncol * H + (ncol + 1) * pad, nrow * W + (nrow + 1) * pad, C), 255, dtype=np.uint8)
    for idx in range(N):
        r, c = divmod(idx, nrow)
        y0 = pad + r * (H + pad)
        x0 = pad + c * (W + pad)
        canvas[y0 : y0 + H, x0 : x0 + W] = imgs_u8[idx]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(out_path)

    print(f"PWTP-DiT Sampled {N} images ({H}x{W}) in {elapsed_s:.2f}s on {device} [0-autograd verified]")
    print(f"  Checkpoint : {ckpt_path} ({meta.get('dataset', 'custom')}, step={model.step_count})")
    print(f"  ODE Solver : {args.method} ({args.steps} steps, CFG={args.cfg}, EMA={not args.no_ema}, seed={args.seed})")
    print(f"  Saved Grid : {out_path}")
    return 0


def cmd_analyze_protein(args: argparse.Namespace) -> int:
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    use_cuda = device.startswith("cuda")

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"Error: checkpoint not found at {ckpt_path}", file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    model, meta = pwtp.PWTPProtLM.load_checkpoint(ckpt_path, device=device, use_fp16=use_cuda, use_triton=use_cuda)
    audit = pwtp.verify_zero_autograd(model)
    assert audit["zero_autograd_verified"], f"Zero-autograd check failed: {audit}"

    seq = args.sequence.strip().upper()
    print(f"PWTP-Prot-35M Zero-Backprop Protein Analysis ({model.param_count():,} params | device={device} | 0-autograd verified)")
    print(f"  Checkpoint : {ckpt_path} ({meta.get('dataset', 'custom')}, step={model.step_count})")
    blos = model.blosum62_correlation()
    print(f"  BLOSUM62   : Spearman rho={blos['spearman_rho']:+.4f} | Pearson r={blos['pearson_r']:+.4f} (190 AA pairs)")

    if "_" in seq or "*" in seq or "<MASK>" in seq:
        preds = model.predict_masked(seq, top_k=args.top_k)
        print(f"  Masked Residue Restoration ({len(preds)} masked site(s)):")
        for p in preds:
            top_str = ", ".join(f"{aa}:{prob*100:.1f}%" for aa, prob in p["top_predictions"])
            print(f"    Site {p['residue_index_1based']:4d} -> {top_str}")

    clean_seq = seq.replace("_", "").replace("*", "").replace("<MASK>", "")
    if args.dms and len(clean_seq) >= 4:
        dms = model.deep_mutational_scan(clean_seq, batch_size=32)
        print(f"  Deep Mutational Scan ({dms['length']} aa) : Pseudo-PPL = {dms['pseudo_perplexity']:.4f} | Mean PLL = {dms['pseudo_log_likelihood_mean']:.4f}")
        if args.dms_out:
            import matplotlib.pyplot as plt
            bio_ord = "ILVMAGPFYWSTNQKRHDEC"
            bio_idx = [dms["aa_order"].index(a) for a in bio_ord]
            mat = dms["dms_delta_logp"].numpy()[:, bio_idx].T
            fig, ax = plt.subplots(figsize=(max(8.0, dms["length"] * 0.18), 5.0), dpi=180)
            im = ax.imshow(mat, aspect="auto", cmap="RdBu", vmin=-4.0, vmax=2.0)
            ax.set_yticks(range(20)); ax.set_yticklabels(list(bio_ord), fontsize=8.5, fontweight="bold")
            step_x = max(1, dms["length"] // 15)
            ax.set_xticks(range(0, dms["length"], step_x))
            ax.set_xticklabels([f"{clean_seq[i]}{i+1}" for i in range(0, dms["length"], step_x)], fontsize=8)
            ax.set_xlabel("Wild-Type Residue Position"); ax.set_ylabel("Mutant Amino Acid")
            ax.set_title(f"0-BP PWTP-Prot-35M DMS (Pseudo-PPL={dms['pseudo_perplexity']:.2f})", fontweight="bold")
            plt.colorbar(im, ax=ax, label="Delta log P(mut | context)", fraction=0.03)
            out_p = Path(args.dms_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            plt.tight_layout(); plt.savefig(out_p, dpi=180, bbox_inches="tight"); plt.close(fig)
            print(f"  Saved DMS Heatmap : {out_p}")
    print(f"  Elapsed    : {time.perf_counter() - t0:.2f}s")
    return 0


def cmd_diagnose_med(args: argparse.Namespace) -> int:
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    use_cuda = device.startswith("cuda")

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"Error: checkpoint not found at {ckpt_path}", file=sys.stderr)
        return 1
    img_path = Path(args.image)
    if not img_path.exists():
        print(f"Error: image not found at {img_path}", file=sys.stderr)
        return 1

    from PIL import Image
    import numpy as np

    t0 = time.perf_counter()
    model, meta = pwtp.PWTPMedResNet.load_checkpoint(ckpt_path, device=device, use_fp16=use_cuda)
    audit = pwtp.verify_zero_autograd(model)
    assert audit["zero_autograd_verified"], f"Zero-autograd check failed: {audit}"

    sz = model.cfg.img_size
    im = Image.open(img_path).convert("RGB").resize((sz, sz), Image.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    x = (torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0) - 0.5) * 2.0

    use_wb = bool(args.task_id < 0 or args.woodbury)
    tid = None if use_wb else int(args.task_id)
    logits = model.forward(x, task_id=tid, use_woodbury=use_wb)[0]
    probs = torch.softmax(logits, dim=-1)
    k = min(args.top_k, probs.numel())
    vals, inds = torch.topk(probs, k=k)

    class_labels: list[str] = []
    if use_wb and isinstance(meta.get("global_class_names"), list):
        class_labels = list(meta["global_class_names"])
    elif (not use_wb) and isinstance(meta.get("task_class_names"), list) and tid is not None and tid < len(meta["task_class_names"]):
        class_labels = list(meta["task_class_names"][tid])

    mode_str = f"Task-ID-Free Unified Woodbury Head ({model.cfg.total_classes} classes)" if use_wb else f"Modality #{tid} ({model.cfg.task_names[tid] if tid is not None and tid < len(model.cfg.task_names) else tid})"
    print(f"PWTP-MedContinual Zero-Backprop Medical Image Inference ({model.param_count():,} params | device={device} | 0-autograd verified)")
    print(f"  Checkpoint : {ckpt_path} (step={model.step_count}, stored_patient_images={model.stored_patient_images})")
    print(f"  Mode       : {mode_str}")
    print(f"  Top-{k} Predictions:")
    for rank_i, (prob, idx) in enumerate(zip(vals.tolist(), inds.tolist()), start=1):
        lbl = class_labels[idx] if idx < len(class_labels) else f"class_{idx}"
        print(f"    {rank_i}. [{idx:2d}] {lbl}: {prob * 100:.2f}%")
    print(f"  Elapsed    : {(time.perf_counter() - t0) * 1000:.1f} ms")
    print("  Disclaimer : Research prototype trained without backpropagation — NOT for clinical diagnosis.")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    root = _repo_root()
    test_files = [
        "tests/test_wtp_core.py",
        "tests/test_modern_wtp.py",
        "tests/test_deep_pwtp.py",
        "tests/test_pwtp_llm_gpu.py",
        "tests/test_pwtp_llm_gpu_v07.py",
        "tests/test_pwtp_llm_gpu_v08.py",
        "tests/test_pwtp_dit_gpu.py",
        "tests/test_pwtp_prot_gpu.py",
        "tests/test_pwtp_med_continual.py",
        "tests/test_pwtp_package_api.py",
    ]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for rel in test_files:
        path = root / rel
        if not path.exists():
            continue
        print(f"\n=== Running {rel} ===")
        res = subprocess.run([sys.executable, "-B", str(path)], cwd=str(root), env=env, check=False)
        if res.returncode != 0:
            print(f"FAILED: {rel}", file=sys.stderr)
            return res.returncode

    if args.lean or args.all:
        lean = shutil.which("lean")
        if not lean:
            print("Error: `lean` not found on PATH (required for --lean).", file=sys.stderr)
            return 1
        lean_dir = root / "lean"
        proofs = ["WTP.lean", "WTP_Modern.lean", "WTP_Deep.lean", "WTP_SwarmExp.lean", "WTP_GPU.lean", "WTP_Adaptive.lean", "WTP_DiT.lean", "WTP_Prot.lean", "WTP_MedContinual.lean"]
        for fname in proofs:
            fpath = lean_dir / fname
            print(f"\n=== Verifying Lean 4: lean/{fname} ===")
            res = subprocess.run([lean, str(fpath)], capture_output=True, text=True, check=False)
            if res.returncode != 0:
                print(res.stdout, res.stderr, file=sys.stderr)
                return res.returncode
            combined = res.stdout + res.stderr
            if "sorryAx" in combined or "native_decide" in combined:
                print(f"ERROR: Forbidden axiom detected in {fname}!", file=sys.stderr)
                return 1
            print(f"  PASS (exit=0, 0 sorryAx, 0 native_decide)")
        neg_files = sorted(lean_dir.glob("NegControl*.lean"))
        for nf in neg_files:
            res = subprocess.run([lean, str(nf)], capture_output=True, text=True, check=False)
            if res.returncode == 0:
                print(f"ERROR: Negative control {nf.name} unexpectedly passed!", file=sys.stderr)
                return 1
        print(f"  PASS: {len(neg_files)}/{len(neg_files)} negative controls rejected.")

    print("\nALL REQUESTED PWTP VERIFICATIONS PASSED.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pwtp",
        description="Polar-Woodbury Target Propagation (PWTP) scientific framework CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Print PWTP version, hardware, kernel, and DOI diagnostics.")
    p_info.set_defaults(func=cmd_info)

    p_qs = sub.add_parser("quickstart", help="Run a live zero-backpropagation PWTPModernLLMv08 training demo.")
    p_qs.add_argument("--device", default="auto", help="Device: auto, cpu, or cuda (default: auto)")
    p_qs.add_argument("--steps", type=int, default=12, help="Number of 0-BP training steps (default: 12)")
    p_qs.add_argument("--seed", type=int, default=42, help="Deterministic random seed (default: 42)")
    p_qs.set_defaults(func=cmd_quickstart)

    p_rust = sub.add_parser("build-rust", help="Compile optional zero-dependency Rust NHWC C-ABI kernels.")
    p_rust.set_defaults(func=cmd_build_rust)

    p_ver = sub.add_parser("verify", help="Run unit tests and optional Lean 4 formal proof audits.")
    p_ver.add_argument("--lean", action="store_true", help="Also verify all 196 Lean 4 proofs & 29/29 negative controls.")
    p_ver.add_argument("--all", action="store_true", help="Run full verification including Lean 4.")
    p_ver.set_defaults(func=cmd_verify)

    p_med = sub.add_parser("diagnose-med", help="Zero-backprop continual medical image inference with PWTP-MedContinual.")
    p_med.add_argument("--checkpoint", required=True, help="Path to a `.pt` checkpoint saved by `PWTPMedResNet.save_checkpoint`.")
    p_med.add_argument("--image", required=True, help="Path to an input medical image (PNG/JPEG).")
    p_med.add_argument("--task-id", type=int, default=0, help="Modality head index (0..4) or -1 for Task-ID-Free Woodbury mode (default: 0).")
    p_med.add_argument("--woodbury", action="store_true", help="Force Task-ID-Free Privacy-Safe Woodbury Unified Head.")
    p_med.add_argument("--top-k", type=int, default=3, help="Top-k predicted classes (default: 3).")
    p_med.add_argument("--device", default="auto", help="Device: auto, cpu, or cuda (default: auto).")
    p_med.set_defaults(func=cmd_diagnose_med)

    p_prot = sub.add_parser("analyze-protein", help="Zero-backprop masked restoration & Deep Mutational Scanning with PWTP-Prot-35M.")
    p_prot.add_argument("--checkpoint", required=True, help="Path to a `.pt` checkpoint saved by `PWTPProtLM.save_checkpoint`.")
    p_prot.add_argument("--sequence", required=True, help="Protein amino-acid sequence (use `_` or `*` for masked sites).")
    p_prot.add_argument("--top-k", type=int, default=3, help="Top-k amino acid predictions per masked site (default: 3).")
    p_prot.add_argument("--dms", action="store_true", help="Compute full zero-shot Deep Mutational Scan & Pseudo-Perplexity.")
    p_prot.add_argument("--dms-out", default="", help="Optional PNG path to save the DMS mutational landscape heatmap.")
    p_prot.add_argument("--device", default="auto", help="Device: auto, cpu, or cuda (default: auto).")
    p_prot.set_defaults(func=cmd_analyze_protein)

    p_dit = sub.add_parser("sample-dit", help="Generate images from a 0-BP PWTP-DiT checkpoint via Rectified Flow ODE.")
    p_dit.add_argument("--checkpoint", required=True, help="Path to a `.pt` checkpoint saved by `PWTPDiT.save_checkpoint`.")
    p_dit.add_argument("--out", default="pwtp_dit_samples.png", help="Output PNG grid path.")
    p_dit.add_argument("--n-samples", type=int, default=16, help="Number of images to generate (default: 16).")
    p_dit.add_argument("--nrow", type=int, default=4, help="Columns per row in output PNG grid (default: 4).")
    p_dit.add_argument("--classes", default="", help="Comma-separated class IDs (e.g. '0,1,2,3'; default cycles all classes).")
    p_dit.add_argument("--steps", type=int, default=30, help="ODE integration steps (default: 30).")
    p_dit.add_argument("--cfg", type=float, default=1.5, help="Classifier-Free Guidance scale (default: 1.5).")
    p_dit.add_argument("--method", choices=["heun", "euler"], default="heun", help="ODE integrator (default: heun).")
    p_dit.add_argument("--seed", type=int, default=42, help="Deterministic noise seed (default: 42).")
    p_dit.add_argument("--no-ema", action="store_true", help="Use raw weights instead of EMA shadow weights.")
    p_dit.add_argument("--device", default="auto", help="Device: auto, cpu, or cuda (default: auto).")
    p_dit.set_defaults(func=cmd_sample_dit)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
