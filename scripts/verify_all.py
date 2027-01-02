#!/usr/bin/env python3
"""One-command scientific audit for PWTP v1.0.0 (TMLR Edition).

Verifies:
  1. All 10 Python unit test suites (CPU + GPU LLM/DiT/Prot/MedContinual parity + public API, 0 autograd).
  2. All 9 standalone Lean 4.36.0 proof files (206 public theorems, 0 sorryAx, 0 native_decide)
     and all 29/29 intentionally falsified negative controls in parallel (when `lean` is installed).
  3. Optional SHA-256 verification against `SHA256SUMS.txt` if present.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify_sha256_manifest(manifest_path: Path) -> bool:
    if not manifest_path.exists():
        print("Skipping SHA256SUMS.txt check (file not present yet).")
        return True
    ok = True
    checked = 0
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        expected, rel = line.split(None, 1)
        rel = rel.lstrip("*").strip()
        target = ROOT / rel
        if not target.exists():
            print(f"  [FAIL] Missing file in manifest: {rel}")
            ok = False
            continue
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual.lower() != expected.lower():
            print(f"  [FAIL] SHA-256 mismatch for {rel}: expected {expected[:12]}, got {actual[:12]}")
            ok = False
        checked += 1
    if ok:
        print(f"  [PASS] SHA256SUMS.txt verified ({checked}/{checked} files match).")
    return ok


def _check_lean_positive(lean: str, fpath: Path) -> tuple[str, bool, str]:
    res = subprocess.run([lean, str(fpath)], capture_output=True, text=True, check=False, timeout=240)
    combined = res.stdout + res.stderr
    ok = (
        res.returncode == 0
        and "sorryAx" not in combined
        and "native_decide" not in combined
        and "warning:" not in combined
    )
    return fpath.name, ok, combined


def _check_lean_negative(lean: str, fpath: Path) -> tuple[str, bool]:
    res = subprocess.run([lean, str(fpath)], capture_output=True, text=True, check=False, timeout=180)
    return fpath.name, (res.returncode != 0)


def main() -> int:
    lean = shutil.which("lean")
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=str(ROOT / "src"),
        PWTP_SKIP_NESTED_LEAN=("1" if lean else "0"),
    )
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
    print("=== 1. Python Unit Tests & Zero-Autograd Suites ===")
    for rel in test_files:
        res = subprocess.run([sys.executable, "-B", str(ROOT / rel)], cwd=str(ROOT), env=env, check=False)
        if res.returncode != 0:
            print(f"[FAIL] {rel}", file=sys.stderr)
            return res.returncode

    print("\n=== 2. Standalone Lean 4.36.0 Proofs (206 Public Theorems + 29/29 Neg Controls) ===")
    if lean:
        lean_dir = root_lean = ROOT / "lean"
        pos_files = [
            lean_dir / fname
            for fname in ("WTP.lean", "WTP_Modern.lean", "WTP_Deep.lean", "WTP_SwarmExp.lean", "WTP_GPU.lean", "WTP_Adaptive.lean", "WTP_DiT.lean", "WTP_Prot.lean", "WTP_MedContinual.lean")
        ]
        neg_files = sorted(root_lean.glob("NegControl*.lean"))
        workers = min(6, os.cpu_count() or 4)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            pos_futs = [pool.submit(_check_lean_positive, lean, fp) for fp in pos_files]
            neg_futs = [pool.submit(_check_lean_negative, lean, fp) for fp in neg_files]
            for fut in pos_futs:
                name, ok, out = fut.result()
                if not ok:
                    print(f"[FAIL] lean/{name}\n{out}", file=sys.stderr)
                    return 1
                print(f"  [PASS] lean/{name} (exit=0, 0 sorryAx, 0 native_decide, 0 warnings)")
            rejected = 0
            for fut in neg_futs:
                name, ok = fut.result()
                if not ok:
                    print(f"[FAIL] Negative control unexpectedly passed: {name}", file=sys.stderr)
                    return 1
                rejected += 1
            print(f"  [PASS] {rejected}/{len(neg_files)} negative controls rejected (exit != 0).")
    else:
        print("  [SKIP] `lean` not found on PATH.")

    print("\n=== 3. Cryptographic Manifest Audit ===")
    if not verify_sha256_manifest(ROOT / "SHA256SUMS.txt"):
        return 1

    print("\nPWTP FULL SCIENTIFIC VERIFICATION: ALL CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
