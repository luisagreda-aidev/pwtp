-- Control negativo 2 (DEBE fallar): sin añadir al menos una unidad nueva (`d_add > 0`),
-- es FALSO que el rango ortogonal libre crezca estrictamente (`d_old - r_cons < d_old + d_add - r_cons`)!
theorem neg_swarm_2 (d_old d_add r_cons : Nat) (hr : r_cons ≤ d_old) :
    (d_old - r_cons) < (d_old + d_add - r_cons) := by
  omega
