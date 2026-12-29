/- NegControlProt1.lean — Intentionally FALSE claim: MLM credit without masking ignores unmasked zero-credit. Must FAIL. -/
theorem neg_control_unmasked_nonzero :
    ∀ (p_v isTarget : Int), p_v - isTarget = 0 := by
  intro p_v isTarget
  omega
