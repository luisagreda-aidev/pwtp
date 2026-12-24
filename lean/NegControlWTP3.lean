-- Control Negativo 3: afirma descenso estricto sin condición de paso 2*D*p > q (debe fallar).
theorem neg_wtp_3_descent_without_step :
    ∀ (e_sq p q D : Int), p > 0 → q > 0 → D * D * e_sq - 2 * D * p + q < D * D * e_sq := by
  intro e_sq p q D hp hq
  omega
