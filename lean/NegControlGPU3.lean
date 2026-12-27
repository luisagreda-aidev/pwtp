-- Control negativo GPU 3 (DEBE fallar): signo erróneo en Hotelling-Schultz `P(2I + A P)`
-- NO produce la contracción cuadrática `(1 - a·p)²`!
theorem neg_gpu_3 (a p : Int) :
    1 - a * (p * (2 + a * p)) = (1 - a * p) * (1 - a * p) := by
  omega
