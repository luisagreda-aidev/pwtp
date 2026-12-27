-- Control negativo GPU 2 (DEBE fallar): Woodbury NO normalizado (con `lam` fijo, sin `μ_tr`)
-- NO es invariante a escala bajo `c = 1024`: `lam/(lam + sig2) ≠ lam/(lam + c²·sig2)`!
theorem neg_gpu_2 (lam sig2 c : Nat) :
    lam * (lam + sig2) = lam * (lam + c * c * sig2) := by
  omega
