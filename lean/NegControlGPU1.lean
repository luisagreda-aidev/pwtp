-- Control negativo GPU 1 (DEBE fallar): sin la condición de rotación unitaria `c² + s² = 1`
-- (p. ej. `c = 2, s = 0, x1 = 1`), es FALSO que `R(-θ)(R(θ) x) = x`!
theorem neg_gpu_1 (c s x1 x2 : Int) :
    c * (c * x1 - s * x2) + s * (s * x1 + c * x2) = x1 := by
  omega
