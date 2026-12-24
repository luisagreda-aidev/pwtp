-- Control Negativo 1: afirma que Woodbury pasa sin atenuación incluso cuando u·v ≠ 0 (debe fallar).
theorem neg_wtp_1_no_orthogonality :
    ∀ (lam s d v u : Int), (lam + s) * v - d * u = (lam + s) * v := by
  intro lam s d v u
  omega
