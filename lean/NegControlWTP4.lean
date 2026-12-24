-- Control Negativo 4: afirma que 2*d*r + r*r < d*d sin cota sobre r (falla cuando r = d).
theorem neg_wtp_4_unbounded_rank :
    ∀ (d r : Nat), r > 0 → 2 * d * r + r * r < d * d := by
  intro d r hr
  omega
