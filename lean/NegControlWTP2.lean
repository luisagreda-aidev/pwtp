-- Control Negativo 2: afirma compresión estricta del número de condición cuando λ = 0 (debe fallar).
theorem neg_wtp_2_zero_damping_strict :
    ∀ (a b : Int), a > b → b > 0 → a * (b + 0) * b < a * (b * (a + 0)) → a * b * b < a * b * a ∧ (a = b) := by
  intro a b hab hb _
  omega
