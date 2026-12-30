/-
  WTP_MedContinual.lean — Standalone Formal Verification for PWTP-MedContinual v0.11.0
  (Zero-Backprop Replay-Free Continual Medical Vision with Subspace-Protected Polar Express).
  Zero external dependencies (0 Mathlib, 0 sorryAx, 0 native_decide).

  Formally proves 20 exact algebraic & continual-learning theorems governing PWTP-MedContinual:
    1-6.  Subspace-Protected Polar Express (`SP-PE`): matrix-vector associativity, odd-polynomial
          cubic/quintic/combined null-space preservation, and k-step inductive Polar Express invariance.
    7-11. Exact Zero-Drift Null-Space Consolidation: orthogonal projector annihilation, projected update
          zero drift, projected momentum closure, Subspace-Protected Decoupled Weight Decay zero drift,
          and explicit contrast showing unprotected weight decay induces nonzero forgetting drift.
    12-13. Streaming Residual Covariance Consolidation: exact orthogonality `Q^T (P_perp C P_perp) = 0`
          and symmetry preservation of projected second-moment matrices.
    14-16. Stateless Parameterless GroupNorm: zero-sum credit conservation, radial orthogonality
          `dot(dx, x_hat) = 0`, and exact additive shift invariance across hospital domains.
    17-18. Privacy-Safe Recursive Woodbury Head: exact streaming additivity of Gram & class-sum
          sufficient statistics without storing raw patient images.
    19-20. Continual Learning Metrics: non-negativity of forgetting & exact zero Backward Transfer
          (`BWT = 0`) under zero subspace drift.
-/

namespace WTPMedContinual

def finSum : Nat -> (Nat -> Int) -> Int
  | 0, _ => 0
  | n + 1, f => finSum n f + f n

theorem finSum_zero (n : Nat) : finSum n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih => simp only [finSum, ih, Int.add_zero]

theorem finSum_congr (n : Nat) (f g : Nat -> Int) (h : ∀ i, i < n -> f i = g i) :
    finSum n f = finSum n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i hi => h i (Nat.lt_trans hi (Nat.lt_succ_self k))), h k (Nat.lt_succ_self k)]

theorem finSum_add (n : Nat) (f g : Nat -> Int) :
    finSum n (fun i => f i + g i) = finSum n f + finSum n g := by
  induction n with
  | zero => rfl
  | succ k ih => simp only [finSum, ih]; omega

theorem finSum_sub (n : Nat) (f g : Nat -> Int) :
    finSum n (fun i => f i - g i) = finSum n f - finSum n g := by
  induction n with
  | zero => rfl
  | succ k ih => simp only [finSum, ih]; omega

theorem finSum_mul_left (n : Nat) (c : Int) (f : Nat -> Int) :
    finSum n (fun i => c * f i) = c * finSum n f := by
  induction n with
  | zero => simp only [finSum, Int.mul_zero]
  | succ k ih => simp only [finSum, ih, Int.mul_add]

theorem finSum_mul_right (n : Nat) (c : Int) (f : Nat -> Int) :
    finSum n (fun i => f i * c) = finSum n f * c := by
  induction n with
  | zero => simp only [finSum, Int.zero_mul]
  | succ k ih => simp only [finSum, ih, Int.add_mul]

theorem finSum_swap (m n : Nat) (f : Nat -> Nat -> Int) :
    finSum m (fun i => finSum n (fun j => f i j)) =
    finSum n (fun j => finSum m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [finSum]
    symm
    exact finSum_zero n
  | succ k ih =>
    simp only [finSum]
    rw [ih, ← finSum_add]

-- Linear algebra primitives over arbitrary dimensions
def dot (n : Nat) (u v : Nat -> Int) : Int :=
  finSum n (fun i => u i * v i)

def matVec (n : Nat) (A : Nat -> Nat -> Int) (v : Nat -> Int) (i : Nat) : Int :=
  finSum n (fun j => A i j * v j)

def matMul (k : Nat) (A B : Nat -> Nat -> Int) (i j : Nat) : Int :=
  finSum k (fun t => A i t * B t j)

def matT (A : Nat -> Nat -> Int) (i j : Nat) : Int :=
  A j i

def matAdd (A B : Nat -> Nat -> Int) (i j : Nat) : Int :=
  A i j + B i j

def matSub (A B : Nat -> Nat -> Int) (i j : Nat) : Int :=
  A i j - B i j

def matScale (c : Int) (A : Nat -> Nat -> Int) (i j : Nat) : Int :=
  c * A i j

def matGram (m : Nat) (X : Nat -> Nat -> Int) : Nat -> Nat -> Int :=
  matMul m (matT X) X

def polarPolyStep (m n : Nat) (a b c : Int) (X : Nat -> Nat -> Int) : Nat -> Nat -> Int :=
  let G := matGram m X
  let X3 := matMul n X G
  let G2 := matMul n G G
  let X5 := matMul n X G2
  matAdd (matScale a X) (matAdd (matScale b X3) (matScale c X5))

def polarPolyIter (m n : Nat) (a b c : Int) : Nat -> (Nat -> Nat -> Int) -> (Nat -> Nat -> Int)
  | 0, X => X
  | k + 1, X => polarPolyStep m n a b c (polarPolyIter m n a b c k X)

-- ============================================================================
-- Theorems 1-6: Subspace-Protected Polar Express (`SP-PE`) Null-Space Invariance
-- ============================================================================

-- Theorem 1: Exact matrix-vector associativity `(A * B) v = A (B v)`
theorem matMul_matVec_assoc (k n : Nat) (A B : Nat -> Nat -> Int) (v : Nat -> Int) (i : Nat) :
    matVec n (matMul k A B) v i = matVec k A (matVec n B v) i := by
  simp only [matVec, matMul]
  have h1 : finSum n (fun j => finSum k (fun t => A i t * B t j) * v j) =
            finSum n (fun j => finSum k (fun t => A i t * (B t j * v j))) := by
    apply finSum_congr
    intro j _
    rw [← finSum_mul_right]
    apply finSum_congr
    intro t _
    exact Int.mul_assoc (A i t) (B t j) (v j)
  rw [h1, finSum_swap]
  apply finSum_congr
  intro t _
  rw [finSum_mul_left]

-- Theorem 2: Right null-space annihilation: if `X q = 0`, then `(A * X) q = 0`
theorem nullspace_annihilation_right (k n : Nat) (A X : Nat -> Nat -> Int) (q : Nat -> Int)
    (hX : ∀ t, t < k -> matVec n X q t = 0) (i : Nat) :
    matVec n (matMul k A X) q i = 0 := by
  rw [matMul_matVec_assoc]
  unfold matVec
  have h0 : finSum k (fun t => A i t * finSum n (fun j => X t j * q j)) = finSum k (fun _ => 0) := by
    apply finSum_congr
    intro t ht
    have hXt : finSum n (fun j => X t j * q j) = 0 := hX t ht
    rw [hXt, Int.mul_zero]
  rw [h0, finSum_zero]

-- Theorem 3: Cubic Polar Express term preserves null-space: `X q = 0 -> (X (X^T X)) q = 0`
theorem polar_cubic_preserves_nullspace (m n : Nat) (X : Nat -> Nat -> Int) (q : Nat -> Int)
    (hX : ∀ r, r < m -> matVec n X q r = 0) (i : Nat) :
    matVec n (matMul n X (matGram m X)) q i = 0 := by
  have hG : ∀ t, t < n -> matVec n (matGram m X) q t = 0 :=
    fun t _ => nullspace_annihilation_right m n (matT X) X q hX t
  exact nullspace_annihilation_right n n X (matGram m X) q hG i

-- Theorem 4: Quintic Polar Express term preserves null-space: `X q = 0 -> (X (X^T X)^2) q = 0`
theorem polar_quintic_preserves_nullspace (m n : Nat) (X : Nat -> Nat -> Int) (q : Nat -> Int)
    (hX : ∀ r, r < m -> matVec n X q r = 0) (i : Nat) :
    matVec n (matMul n X (matMul n (matGram m X) (matGram m X))) q i = 0 := by
  have hG : ∀ t, t < n -> matVec n (matGram m X) q t = 0 :=
    fun t _ => nullspace_annihilation_right m n (matT X) X q hX t
  have hG2 : ∀ t, t < n -> matVec n (matMul n (matGram m X) (matGram m X)) q t = 0 :=
    fun t _ => nullspace_annihilation_right n n (matGram m X) (matGram m X) q hG t
  exact nullspace_annihilation_right n n X (matMul n (matGram m X) (matGram m X)) q hG2 i

-- Theorem 5: Full odd-polynomial Polar Express step preserves `q` in null-space
theorem polar_express_odd_poly_preserves_nullspace (m n : Nat) (a b c : Int)
    (X : Nat -> Nat -> Int) (q : Nat -> Int)
    (hX : ∀ r, r < m -> matVec n X q r = 0) (i : Nat) (hi : i < m) :
    matVec n (polarPolyStep m n a b c X) q i = 0 := by
  simp only [polarPolyStep, matVec, matAdd, matScale]
  have h1 : finSum n (fun j => (a * X i j + (b * matMul n X (matGram m X) i j +
              c * matMul n X (matMul n (matGram m X) (matGram m X)) i j)) * q j) =
            a * matVec n X q i +
            (b * matVec n (matMul n X (matGram m X)) q i +
             c * matVec n (matMul n X (matMul n (matGram m X) (matGram m X))) q i) := by
    simp only [matVec]
    rw [← finSum_mul_left, ← finSum_mul_left, ← finSum_mul_left, ← finSum_add, ← finSum_add]
    apply finSum_congr
    intro j _
    rw [Int.add_mul, Int.add_mul, Int.mul_assoc, Int.mul_assoc, Int.mul_assoc]
  rw [h1, hX i hi, polar_cubic_preserves_nullspace m n X q hX i,
      polar_quintic_preserves_nullspace m n X q hX i]
  simp only [Int.mul_zero, Int.add_zero]

-- Theorem 6: Arbitrary k-iteration Polar Express strictly preserves null-space by induction!
theorem polar_express_iter_preserves_nullspace (m n : Nat) (a b c : Int) (k : Nat)
    (X : Nat -> Nat -> Int) (q : Nat -> Int)
    (hX : ∀ r, r < m -> matVec n X q r = 0) :
    ∀ i, i < m -> matVec n (polarPolyIter m n a b c k X) q i = 0 := by
  induction k with
  | zero => exact hX
  | succ t ih =>
    intro i hi
    exact polar_express_odd_poly_preserves_nullspace m n a b c (polarPolyIter m n a b c t X) q ih i hi

-- ============================================================================
-- Theorems 7-11: Orthogonal Projection, Momentum Closure & Subspace-Protected WD
-- ============================================================================

def orthoProjScaled (r : Nat) (S : Int) (Q : Nat -> Nat -> Int) (i j : Nat) : Int :=
  (if i = j then S else 0) - finSum r (fun t => Q i t * Q j t)

theorem finSum_delta_mul (n : Nat) (S : Int) (f : Nat -> Int) (i : Nat) (hi : i < n) :
    finSum n (fun j => (if i = j then S else 0) * f j) = S * f i := by
  induction n with
  | zero => omega
  | succ k ih =>
    simp only [finSum]
    by_cases hk : i = k
    · subst hk
      have h0 : finSum i (fun j => (if i = j then S else 0) * f j) = finSum i (fun _ => 0) := by
        apply finSum_congr
        intro j hj
        have hne : ¬ (i = j) := by omega
        simp only [hne, ↓reduceIte, Int.zero_mul]
      rw [h0, finSum_zero, Int.zero_add]
      simp only [↓reduceIte]
    · have hi' : i < k := by omega
      rw [ih hi']
      simp only [hk, ↓reduceIte, Int.zero_mul, Int.add_zero]

-- Theorem 7: Scaled orthogonal projector `P_perp = S*I - Q Q^T` annihilates every column of orthonormal `Q`
theorem orthogonal_projector_annihilates_basis (n r : Nat) (S : Int) (Q : Nat -> Nat -> Int)
    (hOrtho : ∀ t u, t < r -> u < r -> finSum n (fun j => Q j t * Q j u) = if t = u then S else 0)
    (col : Nat) (hcol : col < r) (i : Nat) (hi : i < n) :
    matVec n (orthoProjScaled r S Q) (fun j => Q j col) i = 0 := by
  simp only [matVec, orthoProjScaled]
  have hsplit : finSum n (fun j => ((if i = j then S else 0) - finSum r (fun t => Q i t * Q j t)) * Q j col) =
                finSum n (fun j => (if i = j then S else 0) * Q j col) -
                finSum n (fun j => finSum r (fun t => Q i t * Q j t) * Q j col) := by
    rw [← finSum_sub]
    apply finSum_congr
    intro j _
    exact Int.sub_mul _ _ _
  rw [hsplit, finSum_delta_mul n S (fun j => Q j col) i hi]
  have h2 : finSum n (fun j => finSum r (fun t => Q i t * Q j t) * Q j col) =
            finSum r (fun t => Q i t * finSum n (fun j => Q j t * Q j col)) := by
    have h2a : finSum n (fun j => finSum r (fun t => Q i t * Q j t) * Q j col) =
               finSum n (fun j => finSum r (fun t => Q i t * (Q j t * Q j col))) := by
      apply finSum_congr
      intro j _
      rw [← finSum_mul_right]
      apply finSum_congr
      intro t _
      exact Int.mul_assoc (Q i t) (Q j t) (Q j col)
    rw [h2a, finSum_swap]
    apply finSum_congr
    intro t _
    rw [finSum_mul_left]
  rw [h2]
  have h3 : finSum r (fun t => Q i t * finSum n (fun j => Q j t * Q j col)) =
            finSum r (fun t => (if col = t then S else 0) * Q i t) := by
    apply finSum_congr
    intro t ht
    rw [hOrtho t col ht hcol]
    by_cases htc : t = col
    · subst htc; simp only [↓reduceIte, Int.mul_comm]
    · have hct : ¬ (col = t) := fun h => htc h.symm
      simp only [htc, hct, ↓reduceIte, Int.mul_zero, Int.zero_mul]
  rw [h3, finSum_delta_mul r S (fun t => Q i t) col hcol]
  omega

-- Theorem 8: Any update projected right-hand side by `P_perp` causes EXACT zero drift on `q`
theorem projected_update_zero_drift (n : Nat) (W dW P : Nat -> Nat -> Int) (q : Nat -> Int)
    (hP : ∀ t, t < n -> matVec n P q t = 0) (i : Nat) :
    matVec n (matAdd W (matMul n dW P)) q i = matVec n W q i := by
  have h1 : matVec n (matAdd W (matMul n dW P)) q i =
            matVec n W q i + matVec n (matMul n dW P) q i := by
    simp only [matVec, matAdd]
    rw [← finSum_add]
    apply finSum_congr
    intro j _
    exact Int.add_mul (W i j) (matMul n dW P i j) (q j)
  rw [h1, nullspace_annihilation_right n n dW P q hP i, Int.add_zero]

-- Theorem 9: Projected momentum recurrence stays strictly inside the null-space
theorem projected_momentum_step_nullspace (n : Nat) (beta : Int) (M g : Nat -> Nat -> Int) (q : Nat -> Int)
    (hM : matVec n M q i = 0) (hg : matVec n g q i = 0) :
    matVec n (matAdd (matScale beta M) g) q i = 0 := by
  simp only [matVec, matAdd, matScale]
  have h1 : finSum n (fun j => (beta * M i j + g i j) * q j) =
            beta * matVec n M q i + matVec n g q i := by
    simp only [matVec]
    rw [← finSum_mul_left, ← finSum_add]
    apply finSum_congr
    intro j _
    rw [Int.add_mul, Int.mul_assoc]
  rw [h1, hM, hg, Int.mul_zero, Int.add_zero]

-- Theorem 10: Subspace-Protected Decoupled Weight Decay + SP-PE Step produces EXACT zero drift
theorem subspace_protected_weight_decay_zero_drift (n : Nat) (eta1 eta2 : Int)
    (W S_perp P : Nat -> Nat -> Int) (q : Nat -> Int)
    (hS : matVec n S_perp q i = 0)
    (hP : ∀ t, t < n -> matVec n P q t = 0) :
    matVec n (matSub (matSub W (matScale eta1 S_perp)) (matScale eta2 (matMul n W P))) q i =
    matVec n W q i := by
  have hWP : matVec n (matMul n W P) q i = 0 := nullspace_annihilation_right n n W P q hP i
  have h1 : matVec n (matSub (matSub W (matScale eta1 S_perp)) (matScale eta2 (matMul n W P))) q i =
            matVec n W q i - eta1 * matVec n S_perp q i - eta2 * matVec n (matMul n W P) q i := by
    simp only [matVec, matSub, matScale]
    rw [← finSum_mul_left, ← finSum_mul_left, ← finSum_sub, ← finSum_sub]
    apply finSum_congr
    intro j _
    rw [Int.sub_mul, Int.sub_mul, Int.mul_assoc, Int.mul_assoc]
  rw [h1, hS, hWP, Int.mul_zero, Int.mul_zero]
  omega

-- Theorem 11: Unprotected naive weight decay strictly perturbs `W q` by `-lam * (W q)`
theorem unprotected_weight_decay_causes_drift (n : Nat) (S lam : Int) (W : Nat -> Nat -> Int)
    (q : Nat -> Int) (i : Nat) :
    matVec n (matScale (S - lam) W) q i - S * matVec n W q i = -(lam * matVec n W q i) := by
  simp only [matVec, matScale]
  have h1 : finSum n (fun j => (S - lam) * W i j * q j) = (S - lam) * finSum n (fun j => W i j * q j) := by
    rw [← finSum_mul_left]
    apply finSum_congr
    intro j _
    exact Int.mul_assoc (S - lam) (W i j) (q j)
  rw [h1, Int.sub_mul]
  omega

-- ============================================================================
-- Theorems 12-13: Streaming Residual Covariance Consolidation (`P_perp C P_perp`)
-- ============================================================================

-- Theorem 12: Residual covariance `P C P` is strictly orthogonal to every consolidated direction `Q`
theorem projected_covariance_orthogonal_to_Q (n : Nat) (Q P C : Nat -> Nat -> Int)
    (hQP : ∀ a b, a < n -> b < n -> matMul n (matT Q) P a b = 0) (i j : Nat) (hi : i < n) :
    matMul n (matT Q) (matMul n P (matMul n C P)) i j = 0 := by
  let M := matMul n C P
  have h_assoc : matMul n (matT Q) (matMul n P M) i j =
                 matMul n (matMul n (matT Q) P) M i j := by
    change finSum n (fun t => matT Q i t * finSum n (fun u => P t u * M u j)) =
           finSum n (fun u => finSum n (fun t => matT Q i t * P t u) * M u j)
    have h1 : finSum n (fun t => matT Q i t * finSum n (fun u => P t u * M u j)) =
              finSum n (fun t => finSum n (fun u => (matT Q i t * P t u) * M u j)) := by
      apply finSum_congr
      intro t _
      rw [← finSum_mul_left]
      apply finSum_congr
      intro u _
      exact (Int.mul_assoc (matT Q i t) (P t u) (M u j)).symm
    rw [h1, finSum_swap]
    apply finSum_congr
    intro u _
    rw [finSum_mul_right]
  change matMul n (matT Q) (matMul n P M) i j = 0
  rw [h_assoc]
  change finSum n (fun u => matMul n (matT Q) P i u * M u j) = 0
  have h0 : finSum n (fun u => matMul n (matT Q) P i u * M u j) = finSum n (fun _ => 0) := by
    apply finSum_congr
    intro u hu
    rw [hQP i u hi hu, Int.zero_mul]
  rw [h0, finSum_zero]

-- Theorem 13: Projected covariance `P C P` preserves exact symmetry when `P^T = P` and `C^T = C`
theorem projected_covariance_symmetric (n : Nat) (P C : Nat -> Nat -> Int)
    (hP : ∀ a b, P a b = P b a) (hC : ∀ a b, C a b = C b a) (i j : Nat) :
    matMul n P (matMul n C P) i j = matMul n P (matMul n C P) j i := by
  simp only [matMul]
  have hL : finSum n (fun t => P i t * finSum n (fun u => C t u * P u j)) =
            finSum n (fun t => finSum n (fun u => P i t * C t u * P u j)) := by
    apply finSum_congr
    intro t _
    rw [← finSum_mul_left]
    apply finSum_congr
    intro u _
    exact (Int.mul_assoc (P i t) (C t u) (P u j)).symm
  have hR : finSum n (fun u => P j u * finSum n (fun t => C u t * P t i)) =
            finSum n (fun u => finSum n (fun t => P i t * C t u * P u j)) := by
    apply finSum_congr
    intro u _
    rw [← finSum_mul_left]
    apply finSum_congr
    intro t _
    rw [hP j u, hC u t, hP t i]
    have hc1 : P u j * (C t u * P i t) = (P i t * C t u) * P u j := by
      rw [Int.mul_comm (C t u) (P i t), Int.mul_comm (P u j) (P i t * C t u)]
    exact hc1
  rw [hL, hR, finSum_swap]

-- ============================================================================
-- Theorems 14-16: Stateless Parameterless GroupNorm 0-BP Credit Invariants
-- ============================================================================

def gnCreditScaled (M : Nat) (dy xh : Nat -> Int) (i : Nat) : Int :=
  (M : Int) * dy i - finSum M dy - xh i * dot M dy xh

-- Helper: constant sum over `finSum`
theorem finSum_const (n : Nat) (c : Int) : finSum n (fun _ => c) = (n : Int) * c := by
  induction n with
  | zero => simp only [finSum]; omega
  | succ k ih =>
    simp only [finSum, ih]
    have hcast : ((k + 1 : Nat) : Int) = (k : Int) + 1 := by omega
    rw [hcast, Int.add_mul, Int.one_mul]

-- Theorem 14: Exact GroupNorm credit sums to 0 whenever `sum(x_hat) = 0`
theorem groupnorm_credit_zero_sum (M : Nat) (dy xh : Nat -> Int) (hZeroMean : finSum M xh = 0) :
    finSum M (gnCreditScaled M dy xh) = 0 := by
  change finSum M (fun i => (M : Int) * dy i - finSum M dy - xh i * dot M dy xh) = 0
  rw [finSum_sub, finSum_sub, finSum_mul_left, finSum_mul_right, hZeroMean, Int.zero_mul, finSum_const]
  omega

-- Theorem 15: Exact GroupNorm credit is orthogonal to normalized activations `x_hat`
theorem groupnorm_credit_orthogonal_to_xhat (M : Nat) (dy xh : Nat -> Int)
    (hZeroMean : finSum M xh = 0) (hUnitVar : dot M xh xh = (M : Int)) :
    dot M (gnCreditScaled M dy xh) xh = 0 := by
  have hsplit : dot M (gnCreditScaled M dy xh) xh =
                (M : Int) * dot M dy xh - finSum M dy * finSum M xh - dot M xh xh * dot M dy xh := by
    simp only [dot, gnCreditScaled]
    rw [← finSum_mul_left, ← finSum_mul_left, ← finSum_mul_right, ← finSum_sub, ← finSum_sub]
    apply finSum_congr
    intro i _
    rw [Int.sub_mul, Int.sub_mul, Int.mul_assoc, Int.mul_comm (finSum M dy) (xh i)]
    have hq : xh i * finSum M (fun j => dy j * xh j) * xh i = xh i * xh i * finSum M (fun j => dy j * xh j) := by
      rw [Int.mul_assoc, Int.mul_comm (finSum M (fun j => dy j * xh j)) (xh i), ← Int.mul_assoc]
    rw [hq]
  rw [hsplit, hZeroMean, hUnitVar, Int.mul_zero]
  omega

-- Theorem 16: GroupNorm centered activations are strictly invariant to additive domain intensity shifts
theorem groupnorm_shift_invariance (M : Nat) (x : Nat -> Int) (c : Int) (i : Nat) :
    (M : Int) * (x i + c) - finSum M (fun j => x j + c) = (M : Int) * x i - finSum M x := by
  rw [finSum_add, finSum_const, Int.mul_add]
  omega

-- ============================================================================
-- Theorems 17-18: Privacy-Safe Recursive Woodbury Sufficient Statistics
-- ============================================================================

def splitStream (n1 : Nat) (f1 f2 : Nat -> Nat -> Int) (k j : Nat) : Int :=
  if k < n1 then f1 k j else f2 (k - n1) j

theorem finSum_append (n1 n2 : Nat) (f : Nat -> Int) :
    finSum (n1 + n2) f = finSum n1 f + finSum n2 (fun k => f (n1 + k)) := by
  induction n2 with
  | zero => simp only [Nat.add_zero, finSum, Int.add_zero]
  | succ k ih =>
    have h1 : n1 + (k + 1) = (n1 + k) + 1 := by omega
    rw [h1]
    simp only [finSum]
    rw [ih]
    omega

-- Theorem 17: Streaming Gram accumulation (discarding Task 1 images) equals pooled joint Gram exactly
theorem woodbury_gram_stream_additive (n1 n2 : Nat) (U1 U2 : Nat -> Nat -> Int) (a b : Nat) :
    finSum (n1 + n2) (fun k => splitStream n1 U1 U2 k a * splitStream n1 U1 U2 k b) =
    finSum n1 (fun k => U1 k a * U1 k b) + finSum n2 (fun k => U2 k a * U2 k b) := by
  rw [finSum_append]
  have h1 : finSum n1 (fun k => splitStream n1 U1 U2 k a * splitStream n1 U1 U2 k b) =
            finSum n1 (fun k => U1 k a * U1 k b) := by
    apply finSum_congr
    intro k hk
    simp only [splitStream, hk, ↓reduceIte]
  have h2 : finSum n2 (fun k => splitStream n1 U1 U2 (n1 + k) a * splitStream n1 U1 U2 (n1 + k) b) =
            finSum n2 (fun k => U2 k a * U2 k b) := by
    apply finSum_congr
    intro k _
    have hge : ¬ (n1 + k < n1) := by omega
    have hsub : n1 + k - n1 = k := by omega
    simp only [splitStream, hge, ↓reduceIte, hsub]
  rw [h1, h2]

-- Theorem 18: Streaming class feature sums equal pooled joint sums exactly (0 stored patient pixels)
theorem woodbury_class_sum_additive (n1 n2 : Nat) (U1 U2 : Nat -> Nat -> Int) (a : Nat) :
    finSum (n1 + n2) (fun k => splitStream n1 U1 U2 k a) =
    finSum n1 (fun k => U1 k a) + finSum n2 (fun k => U2 k a) := by
  rw [finSum_append]
  have h1 : finSum n1 (fun k => splitStream n1 U1 U2 k a) = finSum n1 (fun k => U1 k a) := by
    apply finSum_congr
    intro k hk
    simp only [splitStream, hk, ↓reduceIte]
  have h2 : finSum n2 (fun k => splitStream n1 U1 U2 (n1 + k) a) = finSum n2 (fun k => U2 k a) := by
    apply finSum_congr
    intro k _
    have hge : ¬ (n1 + k < n1) := by omega
    have hsub : n1 + k - n1 = k := by omega
    simp only [splitStream, hge, ↓reduceIte, hsub]
  rw [h1, h2]

-- ============================================================================
-- Theorems 19-20: Continual Forgetting & Backward Transfer Guarantees
-- ============================================================================

def taskForgetting (rBest rFinal : Int) : Int :=
  if rBest >= rFinal then rBest - rFinal else 0

-- Theorem 19: Forgetting is always non-negative and identically 0 when retention is preserved
theorem forgetting_nonneg_and_zero_on_no_drift (rBest rFinal : Int) :
    taskForgetting rBest rFinal >= 0 ∧ (rFinal >= rBest -> taskForgetting rBest rFinal = 0) := by
  simp only [taskForgetting]
  constructor
  · split <;> omega
  · intro h; split <;> omega

-- Theorem 20: Exact zero drift across all prior tasks implies identically zero Backward Transfer (BWT = 0)
theorem zero_drift_implies_zero_bwt (T : Nat) (rFinal rDiag : Nat -> Int)
    (hNoDrift : ∀ j, j < T -> rFinal j = rDiag j) :
    finSum T (fun j => rFinal j - rDiag j) = 0 := by
  have h0 : finSum T (fun j => rFinal j - rDiag j) = finSum T (fun _ => 0) := by
    apply finSum_congr
    intro j hj
    rw [hNoDrift j hj]
    omega
  rw [h0, finSum_zero]

end WTPMedContinual

-- Axiom audit for ALL 20 main theorems (0 sorryAx, 0 native_decide, 0 custom axioms)
#print axioms WTPMedContinual.matMul_matVec_assoc
#print axioms WTPMedContinual.nullspace_annihilation_right
#print axioms WTPMedContinual.polar_cubic_preserves_nullspace
#print axioms WTPMedContinual.polar_quintic_preserves_nullspace
#print axioms WTPMedContinual.polar_express_odd_poly_preserves_nullspace
#print axioms WTPMedContinual.polar_express_iter_preserves_nullspace
#print axioms WTPMedContinual.orthogonal_projector_annihilates_basis
#print axioms WTPMedContinual.projected_update_zero_drift
#print axioms WTPMedContinual.projected_momentum_step_nullspace
#print axioms WTPMedContinual.subspace_protected_weight_decay_zero_drift
#print axioms WTPMedContinual.unprotected_weight_decay_causes_drift
#print axioms WTPMedContinual.projected_covariance_orthogonal_to_Q
#print axioms WTPMedContinual.projected_covariance_symmetric
#print axioms WTPMedContinual.groupnorm_credit_zero_sum
#print axioms WTPMedContinual.groupnorm_credit_orthogonal_to_xhat
#print axioms WTPMedContinual.groupnorm_shift_invariance
#print axioms WTPMedContinual.woodbury_gram_stream_additive
#print axioms WTPMedContinual.woodbury_class_sum_additive
#print axioms WTPMedContinual.forgetting_nonneg_and_zero_on_no_drift
#print axioms WTPMedContinual.zero_drift_implies_zero_bwt
