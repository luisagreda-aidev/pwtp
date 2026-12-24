-- Control Negativo Moderno 2: afirma suma cero en atención cuando se usa un escalar S arbitrario != sumList a (debe fallar).
theorem neg_modern_2_wrong_softmax_sum :
    ∀ (a1 a2 d1 d2 S : Int), a1 * (S * d1 - (a1 * d1 + a2 * d2)) + a2 * (S * d2 - (a1 * d1 + a2 * d2)) = 0 := by
  intro a1 a2 d1 d2 S
  omega
