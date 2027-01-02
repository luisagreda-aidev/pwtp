"""Master orchestrator for the TMLR v1.0.0 GPU Hardening Suite on RunPod (Exp A -> Exp B -> Exp C + auto HF upload)."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def upload_hf(local_dir: Path, path_in_repo: str) -> None:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        print(f"  [HF] No HF_TOKEN set, skipping upload for {path_in_repo}", flush=True)
        return
    from huggingface_hub import HfApi

    api = HfApi(token=tok)
    repo = os.environ.get("HF_VAULT_REPO", "luisagreda-aidev/pwtp-rtx4090-runs")
    t0 = time.perf_counter()
    api.upload_folder(
        folder_path=str(local_dir),
        path_in_repo=path_in_repo,
        repo_id=repo,
        repo_type="dataset",
        commit_message=f"TMLR v1.0.0 hardening upload: {path_in_repo}",
    )
    print(f"  [HF] Uploaded {local_dir} -> dataset:{repo}/{path_in_repo} in {time.perf_counter() - t0:.1f}s!", flush=True)


def run_step(name: str, cmd: list[str], out_dir: Path, hf_sub: str) -> None:
    import torch

    assert torch.cuda.is_available(), f"FATAL: CUDA lost before {name}! Aborting."
    print(f"\n============================================================\nSTARTING {name} @ {time.strftime('%H:%M:%S UTC', time.gmtime())}\n============================================================", flush=True)
    subprocess.run(cmd, check=True)
    upload_hf(out_dir, hf_sub)
    print(f"FINISHED {name} @ {time.strftime('%H:%M:%S UTC', time.gmtime())}", flush=True)


def main() -> None:
    base = Path("/workspace/out/tmlr_v100")
    base.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    run_step(
        "tmlr_expA_medcontinual_3seed_pass",
        [py, "-u", str(ROOT / "scripts/tmlr/tmlr_expA_medcontinual_3seed_pass.py"), "--out-dir", str(base / "expA_medcontinual_3seed"), "--steps-per-hosp", "750", "--batch-size", "128", "--seeds", "42,77,113"],
        base / "expA_medcontinual_3seed",
        "tmlr_v100/expA_medcontinual_3seed",
    )
    run_step(
        "tmlr_expB_0bp_baselines_124m",
        [py, "-u", str(ROOT / "scripts/tmlr/tmlr_expB_0bp_baselines_124m.py"), "--out-dir", str(base / "expB_0bp_baselines"), "--sec-per-arm", "180", "--batch-size", "24", "--seq-len", "256"],
        base / "expB_0bp_baselines",
        "tmlr_v100/expB_0bp_baselines",
    )
    run_step(
        "tmlr_expC_124m_long_convergence",
        [py, "-u", str(ROOT / "scripts/tmlr/tmlr_expC_124m_long_convergence.py"), "--out-dir", str(base / "expC_124m_long_finewebedu"), "--sec-per-arm", "2100", "--batch-size", "24", "--seq-len", "256", "--train-tokens", "160000000"],
        base / "expC_124m_long_finewebedu",
        "tmlr_v100/expC_124m_long_finewebedu",
    )
    print(f"\n=== ALL TMLR v1.0.0 HARDENING EXPERIMENTS COMPLETE @ {time.strftime('%c UTC', time.gmtime())} ===", flush=True)


if __name__ == "__main__":
    main()
