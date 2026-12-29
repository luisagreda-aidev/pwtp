/- NegControlProt2.lean — Intentionally FALSE claim: RoPE forward is self-adjoint (R(theta)^T = R(theta)) instead of R(-theta). Must FAIL. -/
theorem neg_control_rope_self_adjoint :
    ∀ (c s a b d1 d2 : Int),
      (c * a - s * b) * d1 + (s * a + c * b) * d2 =
      a * (c * d1 - s * d2) + b * (s * d1 + c * d2) := by
  intro c s a b d1 d2
  omega
