-- Control negativo 3 (DEBE fallar): con factor erróneo K ≠ 1, d_pix * sum ≠ d_tot * sum sin reescalado.
theorem neg_deep_3 (K d_pix s : Int) : d_pix * s = (K * d_pix) * s := by
  omega
