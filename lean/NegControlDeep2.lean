-- Control negativo 2 (DEBE fallar): sin atajo residual identidad (0 + g)^L no garantiza >= 1 para g = 0.
theorem neg_deep_2 (g L : Nat) : 1 ≤ g ^ L := by
  omega
