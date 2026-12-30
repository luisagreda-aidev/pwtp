/-
  NegControlMed2.lean — Intentionally FALSE claim (MUST be rejected by Lean 4).
  Falsely asserts that GroupNorm credit sums to 1 instead of 0 on a zero-mean group.
-/
theorem false_groupnorm_credit_sums_to_one :
    ∀ (dy0 dy1 : Int), (2 * dy0 - (dy0 + dy1)) + (2 * dy1 - (dy0 + dy1)) = 1 := by
  intro dy0 dy1
  omega
