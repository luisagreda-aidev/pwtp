-- Control Negativo Moderno 1: afirma que el producto sin conexión residual (0^L) es siempre >= 1 (falla en L=1).
theorem neg_modern_1_no_residual_vanishes :
    ∀ (L : Nat), (0 : Nat) ^ L ≥ 1 := by
  intro L
  omega
