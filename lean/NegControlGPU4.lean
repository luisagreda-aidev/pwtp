-- Control negativo GPU 4 (DEBE fallar): sin ortonormalidad `u² = 1` (`U^T U = I`),
-- es FALSO que `(g - g·u·u)·u = 0` para todo `g, u`!
theorem neg_gpu_4 (g u : Int) :
    (g - g * u * u) * u = 0 := by
  omega
