/-
  NegControlMed1.lean — Intentionally FALSE claim (MUST be rejected by Lean 4).
  Falsely asserts that unprotected weight decay causes zero drift on consolidated vectors.
-/
theorem false_unprotected_wd_zero_drift :
    ∀ (S lam w q : Int), (S - lam) * w * q = S * w * q := by
  intro S lam w q
  omega
