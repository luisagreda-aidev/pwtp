-- Control Negativo Moderno 3: afirma invariancia convolucional en parches SIN ortogonalidad dot k p = 0 (debe fallar).
theorem neg_modern_3_conv_without_orthogonality :
    ∀ (w g k p : Int), (w + g * k) * p = w * p := by
  intro w g k p
  omega
