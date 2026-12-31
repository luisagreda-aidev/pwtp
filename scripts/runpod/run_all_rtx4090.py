"""Master RunPod RTX 4090 BF16 Orchestrator: Run 1 -> Run 2 -> Run 3 with instant per-run HF backup.

Executes all 3 definitive PWTP scientific validations sequentially, uploading each completed run's
artifacts (JSON audits, PNG figures, downloadable `.pt` checkpoints) immediately to a private
Hugging Face staging dataset repo so zero work is ever lost even on Community Cloud hardware.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = Path("/workspace/out")
HF_STAGING_REPO = os.environ.get("PWTP_HF_STAGING_REPO", "luisagreda-aidev/pwtp-rtx4090-runs")


def upload_folder_to_hf(local_dir: Path, path_in_repo: str) -> bool:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        print(f"  [HF] HF_TOKEN not set; skipping upload for {path_in_repo}", flush=True)
        return False
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=tok)
        api.create_repo(repo_id=HF_STAGING_REPO, repo_type="dataset", private=True, exist_ok=True)
        t0 = time.perf_counter()
        api.upload_folder(
            folder_path=str(local_dir),
            path_in_repo=path_in_repo,
            repo_id=HF_STAGING_REPO,
            repo_type="dataset",
            commit_message=f"Upload RTX 4090 BF16 artifacts: {path_in_repo}",
        )
        print(f"  [HF] Uploaded {local_dir} -> dataset:{HF_STAGING_REPO}/{path_in_repo} in {time.perf_counter()-t0:.1f}s!", flush=True)
        return True
    except Exception as exc:
        print(f"  [HF WARN] Upload failed for {path_in_repo}: {exc}", flush=True)
        return False


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    runs = [
        (
            "run1_dit_cifar10",
            [sys.executable, "-u", str(ROOT / "scripts/runpod/run1_dit_cifar10_90ep_bf16.py"), "--out-dir", str(OUT_ROOT / "run1_dit_cifar10"), "--showdown-sec", "600", "--long-steps", "35000", "--batch-size", "128"],
        ),
        (
            "run2_medcontinual_v0111",
            [sys.executable, "-u", str(ROOT / "scripts/runpod/run2_medcontinual_v0111_bf16.py"), "--out-dir", str(OUT_ROOT / "run2_medcontinual_v0111"), "--steps-per-hosp", "750", "--batch-size", "128"],
        ),
        (
            "run3_llm_124m_finewebedu",
            [sys.executable, "-u", str(ROOT / "scripts/runpod/run3_llm_124m_finewebedu_3seed_bf16.py"), "--out-dir", str(OUT_ROOT / "run3_llm_124m_finewebedu"), "--sec-per-arm", "300", "--batch-size", "32", "--seq-len", "256", "--seeds", "42,77,113"],
        ),
    ]

    summary = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "runs": {}}
    t_all = time.perf_counter()

    for name, cmd in runs:
        print(f"\n======================================================================", flush=True)
        print(f"STARTING {name} @ {time.strftime('%H:%M:%S UTC', time.gmtime())}", flush=True)
        print(f"======================================================================", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(ROOT))
        el = time.perf_counter() - t0
        run_dir = OUT_ROOT / name
        uploaded = upload_folder_to_hf(run_dir, name) if run_dir.exists() else False
        summary["runs"][name] = {"returncode": proc.returncode, "elapsed_s": round(el, 1), "uploaded_hf": uploaded}
        (OUT_ROOT / "master_summary.json").write_text(json.dumps(summary, indent=2))
        print(f"FINISHED {name} | rc={proc.returncode} | elapsed={el/60:.1f} min | hf_backup={uploaded}", flush=True)

    summary["total_elapsed_s"] = round(time.perf_counter() - t_all, 1)
    summary["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    summary_path = OUT_ROOT / "master_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        try:
            from huggingface_hub import HfApi
            HfApi(token=tok).upload_file(
                path_or_fileobj=str(summary_path),
                path_in_repo="master_summary.json",
                repo_id=HF_STAGING_REPO,
                repo_type="dataset",
                commit_message="Upload final RTX 4090 BF16 master_summary.json",
            )
        except Exception as exc:
            print(f"  [HF WARN] Summary upload failed: {exc}", flush=True)
    print(f"\n=== ALL 3 RUNS COMPLETE in {summary['total_elapsed_s']/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
