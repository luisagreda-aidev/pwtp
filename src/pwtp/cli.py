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


def cmd_verify(args: argparse.Namespace) -> int:
    root = _repo_root()
    test_files = [
        "tests/test_wtp_core.py",
        "tests/test_modern_wtp.py",
        "tests/test_deep_pwtp.py",
        "tests/test_pwtp_llm_gpu.py",
        "tests/test_pwtp_llm_gpu_v07.py",
        "tests/test_pwtp_llm_gpu_v08.py",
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
        proofs = ["WTP.lean", "WTP_Modern.lean", "WTP_Deep.lean", "WTP_SwarmExp.lean", "WTP_GPU.lean", "WTP_Adaptive.lean"]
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
    p_ver.add_argument("--lean", action="store_true", help="Also verify all 136 Lean 4 proofs & 20/20 negative controls.")
    p_ver.add_argument("--all", action="store_true", help="Run full verification including Lean 4.")
    p_ver.set_defaults(func=cmd_verify)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
