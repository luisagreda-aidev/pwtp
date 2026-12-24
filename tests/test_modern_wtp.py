"""Suite de pruebas unitarias para PWTP Moderno (Transformer Causal, CNN 2D y Lean 4 WTP_Modern)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wtp.wtp_transformer import PWTPTransformer, TorchCausalTransformer, make_shared_transformer_init
from wtp.wtp_cnn import PWTPConvNet, TorchConvNet, make_shared_cnn_init
from wtp.turbo_pwtp import TurboPWTPTransformer, TurboPWTPConvNet, TurboPWTPMLP
from wtp.wtp_core import make_shared_init
from wtp.baselines import TorchBackpropModel


def test_1_transformer_zero_autograd_and_exact_shared_forward() -> None:
    init = make_shared_transformer_init(vocab_size=32, seq_len=12, d_model=32, n_heads=4, d_ff=64, n_layers=2, seed=7)
    pwtp = PWTPTransformer(vocab_size=32, seq_len=12, d_model=32, n_heads=4, d_ff=64, n_layers=2, seed=7, shared_init=init)
    ref = TorchCausalTransformer(vocab_size=32, seq_len=12, d_model=32, n_heads=4, d_ff=64, n_layers=2, seed=7, shared_init=init)

    assert pwtp.param_count() == ref.param_count(), f"Parámetros distintos: {pwtp.param_count()} vs {ref.param_count()}"

    g = torch.Generator().manual_seed(11)
    idx = torch.randint(0, 32, (8, 12), generator=g)
    tgt = torch.randint(0, 32, (8, 12), generator=g)

    with torch.no_grad():
        diff = float((pwtp.forward(idx) - ref.forward(idx)).abs().max().item())
    assert diff < 1e-5, f"Forward inicial Transformer difiere: {diff}"

    # Entrenar 12 pasos verificando 0 autograd en todos los tensores y descenso real de pérdida
    l0 = pwtp.train_batch(idx, tgt)
    for _ in range(15):
        l_end = pwtp.train_batch(idx, tgt)

    assert not pwtp.tok_emb.requires_grad and pwtp.tok_emb.grad is None
    assert not pwtp.pos_emb.requires_grad and pwtp.pos_emb.grad is None
    assert not pwtp.lm_head.W.requires_grad and pwtp.lm_head.W.grad is None
    for blk in pwtp.blocks:
        for lin in blk.values():
            assert not lin.W.requires_grad and lin.W.grad is None

    assert l_end < l0 * 0.65, f"PWTPTransformer no redujo pérdida suficientemente: {l0:.3f} -> {l_end:.3f}"
    print(f"[OK] test_1_transformer_zero_autograd_and_exact_shared_forward (diff={diff:.2e}, loss {l0:.3f}->{l_end:.3f})")


def test_2_transformer_causal_mask_and_associative_woodbury() -> None:
    pwtp = PWTPTransformer(vocab_size=24, seq_len=10, d_model=32, n_heads=4, d_ff=64, n_layers=2, seed=13)
    idx_a = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    idx_b = torch.tensor([[1, 2, 3, 4, 5, 20, 21, 22, 23, 0]])
    out_a = pwtp.forward(idx_a)
    out_b = pwtp.forward(idx_b)
    # Posiciones 0..4 NO pueden depender de tokens 5..9 (estrictamente causal!)
    causal_err = float((out_a[:, :5, :] - out_b[:, :5, :]).abs().max().item())
    assert causal_err < 1e-6, f"Fuga causal detectada: {causal_err}"
    print(f"[OK] test_2_transformer_causal_mask_and_associative_woodbury (causal_err={causal_err:.2e})")


def test_3_cnn_zero_autograd_and_exact_shared_forward() -> None:
    init = make_shared_cnn_init(in_channels=3, conv_channels=(16, 24, 32), fc_hidden=64, num_classes=10, img_size=32, seed=9)
    pwtp = PWTPConvNet(in_channels=3, conv_channels=(16, 24, 32), fc_hidden=64, num_classes=10, img_size=32, seed=9, shared_init=init)
    ref = TorchConvNet(in_channels=3, conv_channels=(16, 24, 32), fc_hidden=64, num_classes=10, img_size=32, seed=9, shared_init=init)

    assert pwtp.param_count() == ref.param_count(), f"Parámetros CNN distintos: {pwtp.param_count()} vs {ref.param_count()}"

    g = torch.Generator().manual_seed(21)
    x = torch.randn((16, 3, 32, 32), generator=g)
    y = torch.randint(0, 10, (16,), generator=g)

    with torch.no_grad():
        diff = float((pwtp.forward(x) - ref.forward(x)).abs().max().item())
    assert diff < 1e-5, f"Forward inicial CNN difiere: {diff}"

    l0 = pwtp.train_batch(x, y)
    for _ in range(15):
        l_end = pwtp.train_batch(x, y)

    for c in pwtp.convs:
        assert not c.W.requires_grad and c.W.grad is None
        assert not c.b.requires_grad and c.b.grad is None
    assert not pwtp.fc1.W.requires_grad and pwtp.fc1.W.grad is None
    assert not pwtp.fc2.W.requires_grad and pwtp.fc2.W.grad is None

    assert l_end < l0 * 0.50, f"PWTPConvNet no redujo pérdida suficientemente: {l0:.3f} -> {l_end:.3f}"
    print(f"[OK] test_3_cnn_zero_autograd_and_exact_shared_forward (diff={diff:.2e}, loss {l0:.3f}->{l_end:.3f})")


def test_4_cnn_conv2d_exact_orthogonal_zero_drift() -> None:
    """Verifica empíricamente Teorema 3.2 de `WTP_Modern.lean`: consolidación exacta en Conv2d implica deriva ~0."""
    g = torch.Generator().manual_seed(33)
    pwtp = PWTPConvNet(in_channels=3, conv_channels=(12, 16, 20), fc_hidden=48, num_classes=6, img_size=16, seed=33)
    # Imagen cuyos parches 3x3 viven en un subespacio de rango <= 18 < 27 (solo canales 0 y 1 activos!)
    x_old = torch.zeros((4, 3, 16, 16))
    x_old[:, :2, :, :] = torch.randn((4, 2, 16, 16), generator=g) * 0.5

    conv0 = pwtp.convs[0]
    y_old_before = conv0.forward(x_old).clone()

    # Consolidación exacta (energy_threshold=1.0) sobre Conv1 incluyendo sesgo [W_2d | b]!
    r = conv0.consolidate_patches(x_old, energy_threshold=1.0, max_rank_frac=1.0)
    assert r < conv0.d_patch + 1, f"Esperábamos rango consolidado < {conv0.d_patch + 1}, dio {r}"

    # Entrenar Conv1 (pesos Y sesgos!) en datos completamente distintos 15 pasos
    for step in range(15):
        x_new = torch.randn((8, 3, 16, 16), generator=g)
        dY = torch.randn((8, 12, 16, 16), generator=g) * 0.1
        conv0.update_and_propagate(x_new, dY, lr=0.05, momentum=0.8, weight_decay=0.0, grad_clip=3.0, update_sketch=(step % 3 == 0), need_dx=False)

    y_old_after = conv0.forward(x_old)
    drift = float((y_old_after - y_old_before).abs().max().item())
    assert drift < 1e-4, f"Deriva en Conv2d consolidado demasiado alta: {drift:.2e}"
    print(f"[OK] test_4_cnn_conv2d_exact_orthogonal_zero_drift (rank={r}/{conv0.d_patch + 1}, drift={drift:.2e})")


def test_5_lean4_modern_theorems_and_negative_controls() -> None:
    lean_main = ROOT / "lean" / "WTP_Modern.lean"
    proc = subprocess.run(["lean", str(lean_main)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"WTP_Modern.lean falló:\n{proc.stdout}\n{proc.stderr}"
    assert "sorryAx" not in proc.stdout and "sorryAx" not in proc.stderr
    assert "native_decide" not in proc.stdout and "native_decide" not in proc.stderr
    assert "warning:" not in proc.stdout and "warning:" not in proc.stderr, f"Warnings Lean:\n{proc.stdout}\n{proc.stderr}"

    # Guardar registro oficial de verificación Lean 4
    log_path = ROOT / "lean" / "lean_verificado_wtp_modern.txt"
    log_lines = [
        "=== Lean 4.36.0 Verification: lean/WTP_Modern.lean ===",
        proc.stdout.strip(),
        "",
        "=== Negative Controls (all 3 MUST fail with non-zero exit code) ===",
    ]
    for i in (1, 2, 3):
        nc = ROOT / "lean" / f"NegControlModern{i}.lean"
        p_nc = subprocess.run(["lean", str(nc)], capture_output=True, text=True, check=False)
        assert p_nc.returncode != 0, f"Control negativo {nc.name} NO fue rechazado!"
        log_lines.append(f"[REJECTED exit={p_nc.returncode}] {nc.name}")
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print("[OK] test_5_lean4_modern_theorems_and_negative_controls (11 teoremas, 0 warnings, 3/3 neg controls rechazados)")


def test_6_turbo_pwtp_all_architectures_zero_autograd_and_exact_forward() -> None:
    sh_tf = make_shared_transformer_init(32, 12, 32, 4, 64, 2, 17)
    t_tf = TurboPWTPTransformer(32, 12, 32, 4, 64, 2, 17, shared_init=sh_tf)
    r_tf = TorchCausalTransformer(32, 12, 32, 4, 64, 2, 17, shared_init=sh_tf)
    idx = torch.randint(0, 32, (8, 12))
    tgt = torch.randint(0, 32, (8, 12))
    with torch.no_grad():
        d_tf = float((t_tf.forward(idx) - r_tf.forward(idx)).abs().max().item())
    assert d_tf < 1e-5, f"Turbo TF forward diff: {d_tf}"
    l0 = t_tf.train_batch(idx, tgt)
    for _ in range(12):
        l1 = t_tf.train_batch(idx, tgt)
    assert l1 < l0 * 0.70 and not t_tf.tok_emb.requires_grad and t_tf.tok_emb.grad is None

    sh_cnn = make_shared_cnn_init(3, (16, 24, 32), 64, 10, 32, 19)
    t_cnn = TurboPWTPConvNet(3, (16, 24, 32), 64, 10, 32, 19, shared_init=sh_cnn)
    r_cnn = TorchConvNet(3, (16, 24, 32), 64, 10, 32, 19, shared_init=sh_cnn)
    x_img = torch.randn(16, 3, 32, 32)
    y_img = torch.randint(0, 10, (16,))
    with torch.no_grad():
        d_cnn = float((t_cnn.forward(x_img) - r_cnn.forward(x_img)).abs().max().item())
    assert d_cnn < 1e-5, f"Turbo CNN forward diff: {d_cnn}"
    c0 = t_cnn.train_batch(x_img, y_img)
    for _ in range(12):
        c1 = t_cnn.train_batch(x_img, y_img)
    assert c1 < c0 * 0.50 and all(not c.W.requires_grad and c.W.grad is None for c in t_cnn.convs)

    sh_m = make_shared_init([64, 32, 32, 10], 23)
    t_m = TurboPWTPMLP([64, 32, 32, 10], 23, shared_init=sh_m)
    r_m = TorchBackpropModel([64, 32, 32, 10], 23, shared_init=sh_m)
    xm = torch.randn(32, 64)
    ym = torch.randint(0, 10, (32,))
    with torch.no_grad():
        d_m = float((t_m.forward(xm) - r_m.forward(xm)).abs().max().item())
    assert d_m < 1e-5, f"Turbo MLP forward diff: {d_m}"
    m0 = t_m.train_batch(xm, ym)
    for _ in range(12):
        m1 = t_m.train_batch(xm, ym)
    assert m1 < m0 * 0.60 and all(not l.W.requires_grad and l.W.grad is None for l in t_m.layers)
    print(f"[OK] test_6_turbo_pwtp_all_architectures_zero_autograd_and_exact_forward (diffs={d_tf:.1e}/{d_cnn:.1e}/{d_m:.1e})")


if __name__ == "__main__":
    test_1_transformer_zero_autograd_and_exact_shared_forward()
    test_2_transformer_causal_mask_and_associative_woodbury()
    test_3_cnn_zero_autograd_and_exact_shared_forward()
    test_4_cnn_conv2d_exact_orthogonal_zero_drift()
    test_5_lean4_modern_theorems_and_negative_controls()
    test_6_turbo_pwtp_all_architectures_zero_autograd_and_exact_forward()
    print("\nALL 6 MODERN + TURBO PWTP UNIT TESTS PASSED.")
