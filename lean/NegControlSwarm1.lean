-- Control negativo 1 (DEBE fallar): sin la condición de inversa `(Z^T Z) · invZZ = det · I`
-- (p. ej. si `invZZ = 0` y `det = 1`), es FALSO que `W · G_fwd = det · I`!
theorem neg_swarm_1 (W_val H_val inv_val det : Int) :
    W_val * ((H_val * (H_val * W_val)) * inv_val) = det := by
  omega
