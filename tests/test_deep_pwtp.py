"""Suite de pruebas unitarias para Deep-PWTP (`v0.4`: Transformer 6L 1,2M params, ResNet-8 y Lean 4 WTP_Deep)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wtp.deep_pwtp import (
    DeepPWTPResNet,
    DeepPWTPTransformer,
    TorchMuonResNet8,
    TorchResNet8,
    make_shared_resnet8_init,
)
from wtp.wtp_transformer import TorchCausalTransformer, make_shared_transformer_init


def test_1_deep_6layer_transformer_zero_autograd_and_exact_forward() -> None:
    sh = make_shared_transformer_init(vocab_size=65, seq_len=64, d_model=128, n_heads=4, d_ff=384, n_layers=6, seed=42)
    deep = DeepPWTPTransformer(vocab_size=65, seq_len=64, d_model=128, n_heads=4, d_ff=384, n_layers=6, seed=42, shared_init=sh)
    ref = TorchCausalTransformer(vocab_size=65, seq_len=64, d_model=128, n_heads=4, d_ff=384, n_layers=6, seed=42, shared_init=sh)

    assert deep.param_count() == ref.param_count(), f"Parámetros difieren: {deep.param_count()} vs {ref.param_count()}"
    assert deep.param_count() > 1_000_000, f"Esperábamos >1M parámetros, dio {deep.param_count()}"

    g = torch.Generator().manual_seed(7)
    idx = torch.randint(0, 65, (8, 64), generator=g)
    tgt = torch.randint(0, 65, (8, 64), generator=g)

    with torch.no_grad():
        diff = float((deep.forward(idx) - ref.forward(idx)).abs().max().item())
    assert diff < 1e-5, f"Forward 6L Transformer difiere: {diff}"

    l0 = deep.train_batch(idx, tgt)
    for _ in range(10):
        l1 = deep.train_batch(idx, tgt)
    assert l1 < l0 * 0.70, f"Deep 6L Transformer no descendió suficiente: {l0:.3f}->{l1:.3f}"
    assert not deep.tok_emb.requires_grad and deep.tok_emb.grad is None
    for blk in deep.blocks:
        for k in ("q", "k", "v", "o", "f1", "f2"):
            assert not blk[k].W.requires_grad and blk[k].W.grad is None

    gen = deep.generate([1, 2, 3, 4], max_new_tokens=16)
    assert len(gen) == 20
    print(f"[OK] test_1_deep_6layer_transformer (params={deep.param_count():,}, diff={diff:.2e}, loss {l0:.3f}->{l1:.3f})")


def test_2_deep_resnet8_zero_autograd_and_exact_forward() -> None:
    sh = make_shared_resnet8_init(in_channels=3, stages=(32, 64, 96, 128), num_classes=10, seed=42)
    deep = DeepPWTPResNet(in_channels=3, stages=(32, 64, 96, 128), num_classes=10, seed=42, shared_init=sh)
    ref = TorchResNet8(in_channels=3, stages=(32, 64, 96, 128), num_classes=10, seed=42, shared_init=sh)
    mu = TorchMuonResNet8(in_channels=3, stages=(32, 64, 96, 128), num_classes=10, seed=42, shared_init=sh)

    assert deep.param_count() == ref.param_count() == mu.param_count()
    assert deep.param_count() > 400_000

    g = torch.Generator().manual_seed(19)
    x = torch.randn(16, 3, 32, 32, generator=g)
    y = torch.randint(0, 10, (16,), generator=g)

    with torch.no_grad():
        diff_ref = float((deep.forward(x) - ref.forward(x)).abs().max().item())
        diff_mu = float((deep.forward(x) - mu.forward(x)).abs().max().item())
    assert diff_ref < 1e-5 and diff_mu < 1e-5, f"Forward ResNet-8 difiere: {diff_ref}, {diff_mu}"

    l0 = deep.train_batch(x, y)
    for _ in range(10):
        l1 = deep.train_batch(x, y)
    assert l1 < l0 * 0.50, f"ResNet-8 no descendió suficiente: {l0:.3f}->{l1:.3f}"
    assert not deep.stem.W.requires_grad and deep.stem.W.grad is None
    assert not deep.fc.W.requires_grad and deep.fc.W.grad is None
    for blk in deep.blocks:
        assert not blk["c1"].W.requires_grad and blk["c1"].W.grad is None
        assert not blk["c2"].W.requires_grad and blk["c2"].W.grad is None
        if blk["skip"] is not None:
            assert not blk["skip"].W.requires_grad and blk["skip"].W.grad is None
    print(f"[OK] test_2_deep_resnet8 (params={deep.param_count():,}, diff={diff_ref:.2e}, loss {l0:.3f}->{l1:.3f})")


def test_3_lean4_wtp_deep_and_negative_controls() -> None:
    lean_main = ROOT / "lean" / "WTP_Deep.lean"
    proc = subprocess.run(["lean", str(lean_main)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"WTP_Deep.lean falló:\n{proc.stdout}\n{proc.stderr}"
    assert "sorryAx" not in proc.stdout and "sorryAx" not in proc.stderr
    assert "native_decide" not in proc.stdout and "native_decide" not in proc.stderr
    assert "warning:" not in proc.stdout and "warning:" not in proc.stderr, f"Warnings Lean:\n{proc.stdout}\n{proc.stderr}"

    log_lines = [
        "=== Lean 4.36.0 Verification: lean/WTP_Deep.lean ===",
        proc.stdout.strip(),
        "",
        "=== Negative Controls (all 3 MUST fail with non-zero exit code) ===",
    ]
    for i in (1, 2, 3):
        nc = ROOT / "lean" / f"NegControlDeep{i}.lean"
        p_nc = subprocess.run(["lean", str(nc)], capture_output=True, text=True, check=False)
        assert p_nc.returncode != 0, f"Control negativo {nc.name} NO fue rechazado!"
        log_lines.append(f"[REJECTED exit={p_nc.returncode}] {nc.name}")
    (ROOT / "lean" / "lean_verificado_wtp_deep.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print("[OK] test_3_lean4_wtp_deep_and_negative_controls (8 teoremas, 0 warnings, 3/3 neg controls rechazados)")


if __name__ == "__main__":
    test_1_deep_6layer_transformer_zero_autograd_and_exact_forward()
    test_2_deep_resnet8_zero_autograd_and_exact_forward()
    test_3_lean4_wtp_deep_and_negative_controls()
    print("\nALL 3 DEEP-PWTP UNIT TESTS PASSED.")
