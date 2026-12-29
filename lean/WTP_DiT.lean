/-!
# WTP_DiT.lean — Standalone Lean 4.36.0 Formal Proofs for PWTP-DiT v0.9.0

Zero Mathlib, zero `sorryAx`, zero `native_decide`, zero warnings.
Mechanically verifies the 4 core algebraic invariants of zero-backpropagation
Rectified Flow Diffusion Transformers (`PWTP-DiT`):

  Block 1: 2D Axial RoPE orthogonality, norm preservation, and exact adjointness
           `⟨R(θ_y, θ_x) q, d⟩ = ⟨q, R(-θ_y, -θ_x) d⟩` across all head blocks.
  Block 2: Parameterless RMSNorm radial projection orthogonality (`⟨dX, x⟩ = 0`),
           radial target annihilation, and AdaLN-Zero exact residual identity.
  Block 3: Bidirectional Softmax zero-sum credit and constant-shift invariance.
  Block 4: Rectified Flow straight-line constant velocity, exact Heun 2nd-order
           recovery, and Classifier-Free Guidance (CFG) linear interpolation.
-/

namespace WTPDiT

-- ============================================================================
-- 0. Finite Sum Primitives over `Nat -> Int` (Zero Mathlib)
-- ============================================================================

def finSum : Nat -> (Nat -> Int) -> Int
  | 0, _ => 0
  | n + 1, f => finSum n f + f n

theorem finSum_zero (n : Nat) : finSum n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih => simp [finSum, ih]

theorem finSum_congr (n : Nat) (f g : Nat -> Int) (h : ∀ i, i < n -> f i = g i) :
    finSum n f = finSum n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h k (Nat.lt_succ_self k)]

theorem finSum_add (n : Nat) (f g : Nat -> Int) :
    finSum n (fun i => f i + g i) = finSum n f + finSum n g := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum, ih]
    omega

theorem finSum_sub (n : Nat) (f g : Nat -> Int) :
    finSum n (fun i => f i - g i) = finSum n f - finSum n g := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum, ih]
    omega

theorem finSum_mul_left (n : Nat) (c : Int) (f : Nat -> Int) :
    finSum n (fun i => c * f i) = c * finSum n f := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum, ih, Int.mul_add]

theorem finSum_mul_right (n : Nat) (c : Int) (f : Nat -> Int) :
    finSum n (fun i => f i * c) = finSum n f * c := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum, ih, Int.add_mul]

-- ============================================================================
-- 1. 2D Axial RoPE Orthogonality & Exact Adjointness
-- ============================================================================

structure Vec4 where
  y1 : Int
  y2 : Int
  x1 : Int
  x2 : Int

def rope2dFwd (cy sy cx sx : Int) (v : Vec4) : Vec4 :=
  { y1 := cy * v.y1 - sy * v.y2
    y2 := sy * v.y1 + cy * v.y2
    x1 := cx * v.x1 - sx * v.x2
    x2 := sx * v.x1 + cx * v.x2 }

def rope2dInv (cy sy cx sx : Int) (v : Vec4) : Vec4 :=
  rope2dFwd cy (-sy) cx (-sx) v

def dot4 (a b : Vec4) : Int :=
  a.y1 * b.y1 + a.y2 * b.y2 + a.x1 * b.x1 + a.x2 * b.x2

def normSq4 (v : Vec4) : Int := dot4 v v

private theorem rot2_inv_left (c s a b : Int) (h : c * c + s * s = 1) :
    c * (c * a - s * b) - (-s) * (s * a + c * b) = a := by
  have h1 : c * (c * a - s * b) - (-s) * (s * a + c * b) = (c * c + s * s) * a := by
    simp only [Int.mul_sub, Int.mul_add, Int.neg_mul, Int.add_mul]
    have hc : c * (s * b) = s * (c * b) := by
      rw [← Int.mul_assoc, Int.mul_comm c s, Int.mul_assoc]
    have ha : c * (c * a) = c * c * a := (Int.mul_assoc c c a).symm
    have hb : s * (s * a) = s * s * a := (Int.mul_assoc s s a).symm
    omega
  rw [h1, h, Int.one_mul]

private theorem rot2_inv_left2 (c s a b : Int) (h : c * c + s * s = 1) :
    (-s) * (c * a - s * b) + c * (s * a + c * b) = b := by
  have h1 : (-s) * (c * a - s * b) + c * (s * a + c * b) = (c * c + s * s) * b := by
    simp only [Int.mul_sub, Int.mul_add, Int.neg_mul, Int.add_mul]
    have hc : s * (c * a) = c * (s * a) := by
      rw [← Int.mul_assoc, Int.mul_comm s c, Int.mul_assoc]
    have ha : c * (c * b) = c * c * b := (Int.mul_assoc c c b).symm
    have hb : s * (s * b) = s * s * b := (Int.mul_assoc s s b).symm
    omega
  rw [h1, h, Int.one_mul]

private theorem rot2_norm_sq (c s a b : Int) (h : c * c + s * s = 1) :
    (c * a - s * b) * (c * a - s * b) + (s * a + c * b) * (s * a + c * b) = a * a + b * b := by
  have h1 : (c * a - s * b) * (c * a - s * b) + (s * a + c * b) * (s * a + c * b)
      = (c * c + s * s) * (a * a + b * b) := by
    simp only [Int.sub_mul, Int.mul_sub, Int.add_mul, Int.mul_add]
    have hca : c * a * (c * a) = c * c * (a * a) := by
      calc c * a * (c * a) = c * (a * (c * a)) := Int.mul_assoc _ _ _
        _ = c * (c * (a * a)) := by rw [← Int.mul_assoc a c a, Int.mul_comm a c, Int.mul_assoc c a a]
        _ = c * c * (a * a) := (Int.mul_assoc _ _ _).symm
    have hsb : s * b * (s * b) = s * s * (b * b) := by
      calc s * b * (s * b) = s * (b * (s * b)) := Int.mul_assoc _ _ _
        _ = s * (s * (b * b)) := by rw [← Int.mul_assoc b s b, Int.mul_comm b s, Int.mul_assoc s b b]
        _ = s * s * (b * b) := (Int.mul_assoc _ _ _).symm
    have hsa : s * a * (s * a) = s * s * (a * a) := by
      calc s * a * (s * a) = s * (a * (s * a)) := Int.mul_assoc _ _ _
        _ = s * (s * (a * a)) := by rw [← Int.mul_assoc a s a, Int.mul_comm a s, Int.mul_assoc s a a]
        _ = s * s * (a * a) := (Int.mul_assoc _ _ _).symm
    have hcb : c * b * (c * b) = c * c * (b * b) := by
      calc c * b * (c * b) = c * (b * (c * b)) := Int.mul_assoc _ _ _
        _ = c * (c * (b * b)) := by rw [← Int.mul_assoc b c b, Int.mul_comm b c, Int.mul_assoc c b b]
        _ = c * c * (b * b) := (Int.mul_assoc _ _ _).symm
    have hx1 : c * a * (s * b) = s * a * (c * b) := by
      calc c * a * (s * b) = (c * s) * (a * b) := by
            rw [Int.mul_assoc c a (s * b), ← Int.mul_assoc a s b, Int.mul_comm a s, Int.mul_assoc s a b, ← Int.mul_assoc c s (a * b)]
        _ = (s * c) * (a * b) := by rw [Int.mul_comm c s]
        _ = s * a * (c * b) := by
            rw [Int.mul_assoc s c (a * b), ← Int.mul_assoc c a b, Int.mul_comm c a, Int.mul_assoc a c b, ← Int.mul_assoc s a (c * b)]
    have hx2 : s * b * (c * a) = c * b * (s * a) := by
      rw [Int.mul_comm (s * b) (c * a), hx1, Int.mul_comm (s * a) (c * b)]
    omega
  rw [h1, h, Int.one_mul]

private theorem rot2_adjoint (c s a b d1 d2 : Int) :
    (c * a - s * b) * d1 + (s * a + c * b) * d2
      = a * (c * d1 - (-s) * d2) + b * ((-s) * d1 + c * d2) := by
  simp only [Int.sub_mul, Int.add_mul, Int.mul_add, Int.neg_mul, Int.mul_neg, Int.sub_neg]
  have e1 : c * a * d1 = a * (c * d1) := by rw [Int.mul_comm c a, Int.mul_assoc]
  have e2 : s * b * d1 = b * (s * d1) := by rw [Int.mul_comm s b, Int.mul_assoc]
  have e3 : s * a * d2 = a * (s * d2) := by rw [Int.mul_comm s a, Int.mul_assoc]
  have e4 : c * b * d2 = b * (c * d2) := by rw [Int.mul_comm c b, Int.mul_assoc]
  omega

theorem rope2d_inv_left_unit (cy sy cx sx : Int) (v : Vec4)
    (hy : cy * cy + sy * sy = 1) (hx : cx * cx + sx * sx = 1) :
    rope2dInv cy sy cx sx (rope2dFwd cy sy cx sx v) = v := by
  cases v with
  | mk y1 y2 x1 x2 =>
    simp only [rope2dInv, rope2dFwd]
    congr 1
    · exact rot2_inv_left cy sy y1 y2 hy
    · exact rot2_inv_left2 cy sy y1 y2 hy
    · exact rot2_inv_left cx sx x1 x2 hx
    · exact rot2_inv_left2 cx sx x1 x2 hx

theorem rope2d_inv_right_unit (cy sy cx sx : Int) (v : Vec4)
    (hy : cy * cy + sy * sy = 1) (hx : cx * cx + sx * sx = 1) :
    rope2dFwd cy sy cx sx (rope2dInv cy sy cx sx v) = v := by
  have hy' : cy * cy + (-sy) * (-sy) = 1 := by simp only [Int.neg_mul_neg]; exact hy
  have hx' : cx * cx + (-sx) * (-sx) = 1 := by simp only [Int.neg_mul_neg]; exact hx
  have h := rope2d_inv_left_unit cy (-sy) cx (-sx) v hy' hx'
  simpa only [rope2dInv, Int.neg_neg] using h

theorem rope2d_preserves_norm_sq (cy sy cx sx : Int) (v : Vec4)
    (hy : cy * cy + sy * sy = 1) (hx : cx * cx + sx * sx = 1) :
    normSq4 (rope2dFwd cy sy cx sx v) = normSq4 v := by
  simp only [normSq4, dot4, rope2dFwd]
  have h1 := rot2_norm_sq cy sy v.y1 v.y2 hy
  have h2 := rot2_norm_sq cx sx v.x1 v.x2 hx
  omega

theorem rope2d_adjoint_inner_product (cy sy cx sx : Int) (q d : Vec4) :
    dot4 (rope2dFwd cy sy cx sx q) d = dot4 q (rope2dInv cy sy cx sx d) := by
  simp only [dot4, rope2dFwd, rope2dInv]
  have h1 := rot2_adjoint cy sy q.y1 q.y2 d.y1 d.y2
  have h2 := rot2_adjoint cx sx q.x1 q.x2 d.x1 d.x2
  omega

theorem rope2d_head_block_adjoint (m : Nat) (cy sy cx sx : Nat -> Int) (q d : Nat -> Vec4) :
    finSum m (fun p => dot4 (rope2dFwd (cy p) (sy p) (cx p) (sx p) (q p)) (d p)) =
    finSum m (fun p => dot4 (q p) (rope2dInv (cy p) (sy p) (cx p) (sx p) (d p))) := by
  apply finSum_congr
  intro p _
  exact rope2d_adjoint_inner_product (cy p) (sy p) (cx p) (sx p) (q p) (d p)

-- ============================================================================
-- 2. Parameterless RMSNorm Radial Orthogonality & AdaLN-Zero Identity
-- ============================================================================

def rmsNormCreditScaled (D : Nat) (x dxh : Nat -> Int) (i : Nat) : Int :=
  finSum D (fun j => x j * x j) * dxh i - finSum D (fun j => dxh j * x j) * x i

theorem rmsnorm_credit_orthogonal_to_input (D : Nat) (x dxh : Nat -> Int) :
    finSum D (fun i => rmsNormCreditScaled D x dxh i * x i) = 0 := by
  simp only [rmsNormCreditScaled]
  have h1 : finSum D (fun i => (finSum D (fun j => x j * x j) * dxh i - finSum D (fun j => dxh j * x j) * x i) * x i) =
      finSum D (fun i => finSum D (fun j => x j * x j) * (dxh i * x i) - finSum D (fun j => dxh j * x j) * (x i * x i)) := by
    apply finSum_congr
    intro i _
    simp only [Int.sub_mul, Int.mul_assoc]
  rw [h1, finSum_sub, finSum_mul_left, finSum_mul_left, Int.mul_comm (finSum D (fun j => x j * x j))]
  omega

theorem rmsnorm_credit_annihilates_radial_target (D : Nat) (x : Nat -> Int) (c : Int) (i : Nat) :
    rmsNormCreditScaled D x (fun j => c * x j) i = 0 := by
  simp only [rmsNormCreditScaled]
  have h1 : finSum D (fun j => c * x j * x j) = c * finSum D (fun j => x j * x j) := by
    have h2 : finSum D (fun j => c * x j * x j) = finSum D (fun j => c * (x j * x j)) := by
      apply finSum_congr; intro j _; exact Int.mul_assoc c (x j) (x j)
    rw [h2, finSum_mul_left]
  rw [h1]
  have hc : finSum D (fun j => x j * x j) * (c * x i) = c * finSum D (fun j => x j * x j) * x i := by
    calc finSum D (fun j => x j * x j) * (c * x i)
        = (finSum D (fun j => x j * x j) * c) * x i := (Int.mul_assoc _ _ _).symm
      _ = (c * finSum D (fun j => x j * x j)) * x i := by rw [Int.mul_comm (finSum D (fun j => x j * x j)) c]
  omega

theorem adaln_zero_init_residual_identity (x_in a_out : Int) :
    x_in + 0 * a_out = x_in := by
  omega

-- ============================================================================
-- 3. Bidirectional Softmax Zero-Sum Credit & Constant-Shift Invariance
-- ============================================================================

def bidirSoftmaxCreditScaled (N : Nat) (a d : Nat -> Int) (j : Nat) : Int :=
  a j * (finSum N a * d j - finSum N (fun k => a k * d k))

theorem bidir_softmax_credit_zero_sum (N : Nat) (a d : Nat -> Int) :
    finSum N (bidirSoftmaxCreditScaled N a d) = 0 := by
  have h1 : finSum N (bidirSoftmaxCreditScaled N a d) =
      finSum N (fun j => finSum N a * (a j * d j) - a j * finSum N (fun k => a k * d k)) := by
    apply finSum_congr
    intro j _
    simp only [bidirSoftmaxCreditScaled]
    rw [Int.mul_sub, ← Int.mul_assoc (a j) (finSum N a) (d j), Int.mul_comm (a j) (finSum N a), Int.mul_assoc]
  rw [h1, finSum_sub, finSum_mul_left, finSum_mul_right]
  omega

theorem bidir_softmax_constant_shift_invariant (N : Nat) (a d : Nat -> Int) (c : Int) (j : Nat) :
    bidirSoftmaxCreditScaled N a (fun k => d k + c) j = bidirSoftmaxCreditScaled N a d j := by
  simp only [bidirSoftmaxCreditScaled]
  have h1 : finSum N (fun k => a k * (d k + c)) = finSum N (fun k => a k * d k) + finSum N a * c := by
    have h2 : finSum N (fun k => a k * (d k + c)) = finSum N (fun k => a k * d k + a k * c) := by
      apply finSum_congr; intro k _; exact Int.mul_add (a k) (d k) c
    rw [h2, finSum_add, finSum_mul_right]
  rw [h1, Int.mul_add]
  congr 1
  omega

-- ============================================================================
-- 4. Rectified Flow Straight-Line Velocity, Exact Heun Step, & CFG Interpolation
-- ============================================================================

def flowStateScaled (T t x0 x1 : Int) : Int := (T - t) * x0 + t * x1

theorem rectified_flow_secant_exact (T t1 t2 x0 x1 : Int) :
    flowStateScaled T t2 x0 x1 - flowStateScaled T t1 x0 x1 = (t2 - t1) * (x1 - x0) := by
  simp only [flowStateScaled, Int.sub_mul, Int.mul_sub]
  omega

theorem heun_exact_on_constant_velocity (x0 dt v : Int) :
    2 * x0 + dt * (v + v) = 2 * (x0 + dt * v) := by
  simp only [Int.mul_add]
  omega

theorem heun_recovers_x1_exact (x0 x1 : Int) :
    2 * x0 + 1 * ((x1 - x0) + (x1 - x0)) = 2 * x1 := by
  omega

def cfgVelocity (v_u v_c w : Int) : Int := v_u + w * (v_c - v_u)

theorem cfg_interpolation_identities (v_u v_c w : Int) :
    cfgVelocity v_u v_c 0 = v_u ∧
    cfgVelocity v_u v_c 1 = v_c ∧
    cfgVelocity v_u v_c w - v_u = w * (v_c - v_u) := by
  simp only [cfgVelocity]
  refine ⟨by omega, by omega, by omega⟩

-- ============================================================================
-- Explicit Axiom Audits (All 20 Declarations: 0 sorryAx, 0 native_decide)
-- ============================================================================

#print axioms finSum_zero
#print axioms finSum_congr
#print axioms finSum_add
#print axioms finSum_sub
#print axioms finSum_mul_left
#print axioms finSum_mul_right
#print axioms rope2d_inv_left_unit
#print axioms rope2d_inv_right_unit
#print axioms rope2d_preserves_norm_sq
#print axioms rope2d_adjoint_inner_product
#print axioms rope2d_head_block_adjoint
#print axioms rmsnorm_credit_orthogonal_to_input
#print axioms rmsnorm_credit_annihilates_radial_target
#print axioms adaln_zero_init_residual_identity
#print axioms bidir_softmax_credit_zero_sum
#print axioms bidir_softmax_constant_shift_invariant
#print axioms rectified_flow_secant_exact
#print axioms heun_exact_on_constant_velocity
#print axioms heun_recovers_x1_exact
#print axioms cfg_interpolation_identities

end WTPDiT
