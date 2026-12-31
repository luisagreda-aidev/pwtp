"""Unit tests for the public `pwtp` scientific package API and CLI."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch
import pwtp
from pwtp.cli import main as cli_main


def test_public_exports_and_metadata() -> None:
    assert pwtp.__version__ == "0.12.0"
    assert pwtp.__concept_doi__ == "10.5281/zenodo.25641480"
    assert pwtp.__version_doi__ == "10.5281/zenodo.25706322"
    assert pwtp.__repo_url__ == "https://github.com/luisagreda-aidev/pwtp"
    for sym in (
        "ModernLLMConfig",
        "PWTPModernLLMv08",
        "DataParallelPWTP2GPUv08",
        "PWTPModernLLMv07",
        "PWTPModernLLM",
        "DiTConfig",
        "PWTPDiT",
        "DataParallelPWTPDiT2GPU",
        "TorchDiT",
        "make_shared_dit_init",
        "ProtConfig",
        "PWTPProtLM",
        "DataParallelPWTPProt2GPU",
        "TorchProtLM",
        "encode_protein",
        "decode_protein",
        "make_shared_prot_init",
        "MedResNetConfig",
        "PWTPMedResNet",
        "DataParallelPWTPMed2GPU",
        "TorchMedResNet",
        "OnlineEWCState",
        "LwFTeacher",
        "make_shared_med_init",
        "ExpCreditTransformer",
        "TurboDeepPWTPResNet",
        "FwdOnlyTransformer",
        "ContinualRGBNet",
        "WTPNetwork",
        "verify_zero_autograd",
    ):
        assert hasattr(pwtp, sym), f"Missing public export: {sym}"


def test_zero_autograd_and_quickstart_learning() -> None:
    cfg = pwtp.ModernLLMConfig(
        vocab_size=64,
        seq_len=16,
        d_model=32,
        n_heads=2,
        n_kv_heads=2,
        d_ff=64,
        n_layers=2,
        tie_embeddings=True,
        group_size=16,
    )
    model = pwtp.PWTPModernLLMv08(cfg, seed=42, device="cpu", use_fp16=False, use_triton=False)
    audit = pwtp.verify_zero_autograd(model)
    assert audit["zero_autograd_verified"] is True
    assert audit["tensors_audited"] > 10

    g = torch.Generator().manual_seed(42)
    seq = torch.randint(0, cfg.vocab_size, (2, cfg.seq_len + 1), generator=g)
    seq[:, 1:] = (seq[:, :-1] + 5) % cfg.vocab_size
    x, y = seq[:, :-1], seq[:, 1:]
    l0, _ = model.eval_loss(x, y)
    with torch.enable_grad():
        for _ in range(8):
            model.train_batch(x, y, lr_scale=1.0)
    l1, _ = model.eval_loss(x, y)
    assert l1 < l0, f"Expected 0-BP loss drop, got {l0:.4f} -> {l1:.4f}"
    cos = model.mean_credit_cosine()
    assert cos["all_max"] <= 0.975, f"Non-BP separation breached: {cos}"
    assert pwtp.verify_zero_autograd(model)["zero_autograd_verified"] is True
    out = model.generate(x[:1, :4], max_new_tokens=4, temperature=0.0)
    assert out.shape == (1, 8)


def test_cli_info_and_quickstart() -> None:
    assert cli_main(["info"]) == 0
    assert cli_main(["quickstart", "--device", "cpu", "--steps", "4", "--seed", "7"]) == 0


def main() -> None:
    tests = [
        test_public_exports_and_metadata,
        test_zero_autograd_and_quickstart_learning,
        test_cli_info_and_quickstart,
    ]
    for fn in tests:
        fn()
        print(f"  [PASS] {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} PWTP PACKAGE API TESTS PASSED.")


if __name__ == "__main__":
    main()
