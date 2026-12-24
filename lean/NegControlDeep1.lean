-- Control negativo 1 (DEBE fallar): sin u > 0 (cabeza muerta u = 0), no hay orden estricto a2*u < a1*u.
theorem neg_deep_1 (a1 a2 u : Nat) (hord : a2 < a1) : a2 * u < a1 * u := by
  omega
