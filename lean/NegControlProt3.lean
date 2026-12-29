/- NegControlProt3.lean — Intentionally FALSE claim: Delta PLL is symmetric instead of anti-symmetric. Must FAIL. -/
theorem neg_control_dms_symmetric :
    ∀ (z_a z_b : Int), (z_a - z_b) = (z_b - z_a) := by
  intro z_a z_b
  omega
