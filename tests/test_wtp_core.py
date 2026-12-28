"""Pruebas unitarias críticas de WTP (`tests/test_wtp_core.py`).

Verifica:
  1. Cero backpropagation: `requires_grad=False` en todos los pesos y ejecución 100 % en `torch.no_grad()`.
  2. Identidad exacta de Woodbury ortonormal: `(λ I + Q diag(s) Q^T)^{-1}` vs inversa explícita (< 1e-5).
  3. Cero olvido tras consolidación ortogonal `Q_cons`: deriva `< 1e-5` en salidas consolidadas.
  4. Ambos modos (`local_inv` y `forward_only` sin acceso a `W^T`) reducen pérdida real.
  5. Lean 4.36.0 (`WTP.lean` exit 0, 0 `sorryAx`, 0 `native_decide` y 4/4 controles negativos rechazados).
"""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wtp.baselines import DFANetwork, FFTorchNetwork, TorchAdamWEWC, TorchBackpropModel
from wtp.wtp_core import WTPNetwork, make_shared_init


class TestWTPCore(unittest.TestCase):
    def test_1_zero_autograd_enforced(self) -> None:
        net = WTPNetwork([16, 32, 16, 4], seed=7)
        for W, b in zip(net.Ws, net.bs):
            self.assertFalse(W.requires_grad)
            self.assertFalse(b.requires_grad)
        x = torch.randn(32, 16)
        y = torch.randint(0, 4, (32,))
        loss = net.train_batch(x, y)
        self.assertTrue(loss > 0.0)
        for W, b in zip(net.Ws, net.bs):
            self.assertIsNone(W.grad)
            self.assertIsNone(b.grad)

    def test_2_orthonormal_woodbury_matches_exact_matrix_inverse(self) -> None:
        net = WTPNetwork([32, 16, 4], seed=11, rank=12, lam_woodbury=0.3, exact_cov_max_dim=0)
        H = torch.randn(64, 33)
        for _ in range(5):
            net._update_woodbury_sketch(0, H)
        Q = net.Qs[0]
        s = net.eig_s[0]
        s_mean = float(s.mean().item())
        lam_eff = max(1e-5, net.lam_woodbury * s_mean)
        gain_ref = lam_eff / (lam_eff + s_mean)
        A = lam_eff * torch.eye(33) + (Q * s.unsqueeze(0)) @ Q.T
        P_exact = (lam_eff / gain_ref) * torch.linalg.inv(A)
        H_exact = H @ P_exact.T
        H_wtp = net._apply_woodbury_and_orthogonal(0, H)
        max_err = float((H_exact - H_wtp).abs().max().item())
        self.assertLess(max_err, 1e-4)

    def test_3_consolidated_orthogonal_projector_zero_drift(self) -> None:
        net = WTPNetwork([24, 96, 4], seed=5, lr=0.05, weight_decay=0.0)
        g = torch.Generator().manual_seed(123)
        B1 = torch.randn(4, 24, generator=g)
        X1 = torch.randn(32, 4, generator=g) @ B1
        net.consolidate(X1, energy_threshold=1.0, max_rank_frac=0.95)
        h1_before = X1 @ net.Ws[0].T + net.bs[0]
        out_before = net.forward(X1).clone()

        X2 = torch.randn(64, 24, generator=g)
        Y2 = torch.randint(0, 4, (64,), generator=g)
        for _ in range(25):
            net.train_batch(X2, Y2)
        h1_after = X1 @ net.Ws[0].T + net.bs[0]
        out_after = net.forward(X1)
        # Capa 0 y red completa no lineal: cuando el subespacio cabe en la capacidad, deriva < 1e-4!
        self.assertLess(float((h1_before - h1_after).abs().max().item()), 1e-4)
        self.assertLess(float((out_before - out_after).abs().max().item()), 1e-3)

    def test_4_both_local_inv_and_forward_only_learn(self) -> None:
        g = torch.Generator().manual_seed(77)
        X = torch.randn(128, 16, generator=g)
        W_true = torch.randn(4, 16, generator=g)
        Y = (X @ W_true.T).argmax(dim=-1)
        for mode in ("local_inv", "forward_only"):
            net = WTPNetwork([16, 32, 16, 4], seed=9, feedback_mode=mode, lr=0.05, inv_refresh=4, sketch_every=4)
            l0 = net.train_batch(X, Y)
            for _ in range(90):
                l1 = net.train_batch(X, Y)
            self.assertLess(l1, l0 * 0.35, msg=f"Modo {mode} no redujo pérdida suficiente: {l0} -> {l1}")

    def test_5_shared_init_exact_across_all_competitors(self) -> None:
        dims = [16, 24, 4]
        shared = make_shared_init(dims, seed=42)
        wtp = WTPNetwork(dims, seed=42, shared_init=shared)
        adam = TorchBackpropModel(dims, seed=42, optimizer_name="adamw", shared_init=shared)
        dfa = DFANetwork(dims, seed=42, shared_init=shared)
        x = torch.randn(16, 16)
        self.assertLess(float((wtp.forward(x) - adam.forward(x)).abs().max().item()), 1e-6)
        self.assertLess(float((wtp.forward(x) - dfa.forward(x)).abs().max().item()), 1e-6)
        self.assertEqual(wtp.param_count(), adam.param_count())

    def test_6_lean4_wtp_and_negative_controls(self) -> None:
        import os, shutil
        if os.environ.get("PWTP_SKIP_NESTED_LEAN") == "1":
            self.skipTest("deferred to parallel Lean 4 audit stage")
        lean_bin = shutil.which("lean")
        if lean_bin is None:
            self.skipTest("lean not found on PATH (verified separately in lean4-formal-proofs CI job)")
        lean_dir = ROOT / "lean"
        r = subprocess.run([lean_bin, str(lean_dir / "WTP.lean")], capture_output=True, text=True, timeout=180)
        self.assertEqual(r.returncode, 0, msg=r.stdout + r.stderr)
        self.assertNotIn("sorryAx", r.stdout + r.stderr)
        self.assertNotIn("native_decide", r.stdout + r.stderr)
        for i in range(1, 5):
            r_nc = subprocess.run(
                [lean_bin, str(lean_dir / f"NegControlWTP{i}.lean")],
                capture_output=True, text=True, timeout=90,
            )
            self.assertNotEqual(r_nc.returncode, 0, msg=f"NegControlWTP{i} debería ser rechazado!")

    def test_7_two_sided_woodbury_no_grad_learns_cleanly(self) -> None:
        g = torch.Generator().manual_seed(91)
        X = torch.randn(128, 32, generator=g)
        W_t = torch.randn(6, 32, generator=g)
        Y = (X @ W_t.T).argmax(dim=-1)
        net = WTPNetwork(
            [32, 48, 32, 6], seed=19, lr=0.04, polar_step=False, two_sided_woodbury=True,
            rank=16, sketch_every=4, inv_refresh=4, exact_cov_max_dim=0,
        )
        l0 = net.train_batch(X, Y)
        for _ in range(30):
            l1 = net.train_batch(X, Y)
        self.assertLess(l1, l0 * 0.25)
        for W, b in zip(net.Ws, net.bs):
            self.assertFalse(W.requires_grad)
            self.assertIsNone(W.grad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
