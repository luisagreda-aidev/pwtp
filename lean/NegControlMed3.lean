/-
  NegControlMed3.lean — Intentionally FALSE claim (MUST be rejected by Lean 4).
  Falsely asserts that continual forgetting can be strictly negative when rBest > rFinal.
-/
theorem false_forgetting_can_be_negative :
    ∀ (rBest rFinal : Int), rBest > rFinal -> (if rBest >= rFinal then rBest - rFinal else 0) < 0 := by
  intro rBest rFinal h
  omega
