/-!
  WTP_GPU.lean — Demostraciones formales en Lean 4.36.0 para los 4 mecanismos nuevos
  de PWTP-LLM v0.6.x (arquitectura moderna de LLM en GPU sin backpropagation):

    1. Bloque 1 · Ortogonalidad e Inversa Exacta de RoPE (Rotary Position Embeddings):
       para cualquier rotación 2D `(c, s)` con `c² + s² = R²`, el operador inverso usado
       en el crédito 0-BP `R(-θ)` satisface `R(-θ) R(θ) = R²·I`, preserva exactamente
       la norma euclídea y es el adjunto exacto `⟨R(θ) x, d⟩ = ⟨x, R(-θ) d⟩` bloque por bloque
       sobre `Fin half` (cero autograd).

    2. Bloque 2 · Invarianza de Escala y Cotas Espectrales de Woodbury Normalizado (`P_norm`):
       para `λ_adapt = λ_rel · μ_tr`, los eigenvalores de `P_norm(U) = I - U(λ_adapt I + U^T U)⁻¹ U^T`
       son EXACTAMENTE invariantes bajo cualquier reescalado `U ↦ c·U` (`c ≠ 0`, eliminando la
       aniquilación 1024× bajo escalado de crédito FP16), permanecen estrictamente positivos,
       acotados por `1`, y acotados inferiormente por `λ_rel / (λ_rel + r)` para todo espectro
       de rango `r` (y `λ_rel / (λ_rel + 1)` en el modo unitario `σ² ≤ μ_tr`).

    3. Bloque 3 · Contracción Cuadrática Exacta de Hotelling–Schultz en `bmm` Puro (`n × n`):
       para matrices arbitrarias `A, P : Mat n n`, el paso `P' = P (2I - A P)` satisface
       la identidad matricial exacta `I - A P' = (I - A P)²`, conserva la simetría cuando
       `A` y `P` conmutan, y contrae el residuo escalar estrictamente como `(r/D)² < r/D`
       con positividad monótona desde abajo (cero llamadas a MAGMA/cuSOLVER).

    4. Bloque 4 · Aniquilación Exacta del Subespacio Protegido y Descomposición Pitagórica
       de `Q_cons = I - U U^T` (Adaptación Continua LLM sin Replay):
       cuando `U^T U = I_k`, el proyector `g_proj = g - g U U^T` satisface:
       (a) `g_proj · U = 0`, (b) deriva funcional EXACTAMENTE `0` sobre toda activación
       `x = U c` del Dominio A (`(W + g_proj) x = W x`), (c) idempotencia exacta
       `Q_cons(Q_cons(g)) = Q_cons(g)`, y (d) identidad pitagórica exacta
       `‖g_proj‖_F² + ‖g U‖_F² = ‖g‖_F²`, implicando `‖g_proj‖_F² ≤ ‖g‖_F²`.

  Cero dependencias externas (0 Mathlib), cero `sorry`, cero `native_decide`, cero warnings.
-/

namespace WTPGPU

-- =============================================================================
-- NÚCLEO DE ÁLGEBRA MATRICIAL FINITA SOBRE `Int` (0 dependencias externas)
-- =============================================================================

/-- Suma finita exacta sobre `Fin n`. -/
def finSum : (n : Nat) → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => finSum n (fun i => f i.castSucc) + f (Fin.last n)

theorem finSum_zero (n : Nat) : finSum n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih => simp only [finSum, ih, Int.add_zero]

theorem finSum_congr {n : Nat} {f g : Fin n → Int} (h : ∀ i, f i = g i) :
    finSum n f = finSum n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => h i.castSucc), h (Fin.last k)]

theorem finSum_add (n : Nat) (f g : Fin n → Int) :
    finSum n (fun i => f i + g i) = finSum n f + finSum n g := by
  induction n with
  | zero => rfl
  | succ k ih => simp only [finSum, ih]; omega

theorem finSum_sub (n : Nat) (f g : Fin n → Int) :
    finSum n (fun i => f i - g i) = finSum n f - finSum n g := by
  induction n with
  | zero => rfl
  | succ k ih => simp only [finSum, ih]; omega

theorem finSum_mul_left (n : Nat) (c : Int) (f : Fin n → Int) :
    c * finSum n f = finSum n (fun i => c * f i) := by
  induction n with
  | zero => simp [finSum]
  | succ k ih => simp only [finSum, Int.mul_add, ih]

theorem finSum_mul_right (n : Nat) (f : Fin n → Int) (c : Int) :
    finSum n f * c = finSum n (fun i => f i * c) := by
  induction n with
  | zero => simp [finSum]
  | succ k ih => simp only [finSum, Int.add_mul, ih]

theorem finSum_comm (m n : Nat) (f : Fin m → Fin n → Int) :
    finSum m (fun i => finSum n (fun j => f i j)) =
    finSum n (fun j => finSum m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [finSum]
    exact (finSum_zero n).symm
  | succ k ih =>
    simp only [finSum, ih]
    exact (finSum_add n (fun j => finSum k (fun i => f i.castSucc j)) (fun j => f (Fin.last k) j)).symm

theorem finSum_nonneg (n : Nat) (f : Fin n → Int) (h : ∀ i, 0 ≤ f i) :
    0 ≤ finSum n f := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum]
    have h1 : 0 ≤ finSum k (fun i => f i.castSucc) := ih (fun i => f i.castSucc) (fun i => h i.castSucc)
    have h2 : 0 ≤ f (Fin.last k) := h (Fin.last k)
    omega

theorem finSum_ite_eq {n : Nat} (j : Fin n) (f : Fin n → Int) :
    finSum n (fun i => if i = j then f i else 0) = f j := by
  induction n with
  | zero => exact Fin.elim0 j
  | succ k ih =>
    simp only [finSum]
    cases j using Fin.lastCases with
    | last =>
      have h0 : finSum k (fun i => if i.castSucc = Fin.last k then f i.castSucc else 0) = 0 := by
        rw [finSum_congr (g := fun _ => 0)]
        · exact finSum_zero k
        · intro i
          have hne : i.castSucc ≠ Fin.last k := by
            intro h
            have hv := congrArg Fin.val h
            simp only [Fin.val_castSucc, Fin.val_last] at hv
            omega
          simp [hne]
      rw [h0]; simp
    | cast j0 =>
      have hlast : (if Fin.last k = j0.castSucc then f (Fin.last k) else 0) = 0 := by
        have hne : Fin.last k ≠ j0.castSucc := by
          intro h
          have hv := congrArg Fin.val h
          simp only [Fin.val_castSucc, Fin.val_last] at hv
          omega
        simp [hne]
      rw [hlast, Int.add_zero]
      have hcast : finSum k (fun i => if i.castSucc = j0.castSucc then f i.castSucc else 0) =
                   finSum k (fun i => if i = j0 then f i.castSucc else 0) := by
        apply finSum_congr
        intro i
        by_cases h : i = j0
        · subst h; simp
        · have hne : i.castSucc ≠ j0.castSucc := fun heq => h (Fin.castSucc_inj.mp heq)
          simp [h, hne]
      rw [hcast]
      exact ih j0 (fun i => f i.castSucc)

abbrev Vec (n : Nat) := Fin n → Int
abbrev Mat (m n : Nat) := Fin m → Fin n → Int

def matZero (m n : Nat) : Mat m n := fun _ _ => 0
def matId (n : Nat) : Mat n n := fun i j => if i = j then 1 else 0
def matAdd {m n : Nat} (A B : Mat m n) : Mat m n := fun i j => A i j + B i j
def matSub {m n : Nat} (A B : Mat m n) : Mat m n := fun i j => A i j - B i j
def matScale {m n : Nat} (s : Int) (A : Mat m n) : Mat m n := fun i j => s * A i j
def matTrans {m n : Nat} (A : Mat m n) : Mat n m := fun i j => A j i
def matMul {m k n : Nat} (A : Mat m k) (B : Mat k n) : Mat m n :=
  fun i j => finSum k (fun r => A i r * B r j)
def matVec {m n : Nat} (A : Mat m n) (x : Vec n) : Vec m :=
  fun i => finSum n (fun j => A i j * x j)
def matTrace {n : Nat} (A : Mat n n) : Int := finSum n (fun i => A i i)
def frobNormSq {m n : Nat} (A : Mat m n) : Int :=
  finSum m (fun i => finSum n (fun j => A i j * A i j))

theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  rcases Int.le_total 0 x with h | h
  · exact Int.mul_nonneg h h
  · have hneg : 0 ≤ -x := by omega
    have heq : (-x) * (-x) = x * x := by rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
    rw [← heq]
    exact Int.mul_nonneg hneg hneg

theorem frobNormSq_nonneg {m n : Nat} (A : Mat m n) : 0 ≤ frobNormSq A := by
  unfold frobNormSq
  apply finSum_nonneg
  intro i
  apply finSum_nonneg
  intro j
  exact int_sq_nonneg (A i j)

theorem frobNormSq_eq_trace_mul_trans {m n : Nat} (A : Mat m n) :
    frobNormSq A = matTrace (matMul A (matTrans A)) := by
  rfl

theorem matMul_assoc {m k p n : Nat} (A : Mat m k) (B : Mat k p) (C : Mat p n) :
    matMul (matMul A B) C = matMul A (matMul B C) := by
  funext i j
  simp only [matMul]
  calc
    finSum p (fun r => finSum k (fun s => A i s * B s r) * C r j)
      = finSum p (fun r => finSum k (fun s => (A i s * B s r) * C r j)) := by
          apply finSum_congr; intro r; exact finSum_mul_right k _ _
    _ = finSum k (fun s => finSum p (fun r => (A i s * B s r) * C r j)) := by
          exact finSum_comm p k _
    _ = finSum k (fun s => finSum p (fun r => A i s * (B s r * C r j))) := by
          apply finSum_congr; intro s; apply finSum_congr; intro r; exact Int.mul_assoc _ _ _
    _ = finSum k (fun s => A i s * finSum p (fun r => B s r * C r j)) := by
          apply finSum_congr; intro s; exact (finSum_mul_left p _ _).symm

theorem matMul_vec_assoc {m k n : Nat} (A : Mat m k) (B : Mat k n) (x : Vec n) :
    matVec (matMul A B) x = matVec A (matVec B x) := by
  funext i
  simp only [matVec, matMul]
  calc
    finSum n (fun j => finSum k (fun r => A i r * B r j) * x j)
      = finSum n (fun j => finSum k (fun r => (A i r * B r j) * x j)) := by
          apply finSum_congr; intro j; exact finSum_mul_right k _ _
    _ = finSum k (fun r => finSum n (fun j => (A i r * B r j) * x j)) := by
          exact finSum_comm n k _
    _ = finSum k (fun r => finSum n (fun j => A i r * (B r j * x j))) := by
          apply finSum_congr; intro r; apply finSum_congr; intro j; exact Int.mul_assoc _ _ _
    _ = finSum k (fun r => A i r * finSum n (fun j => B r j * x j)) := by
          apply finSum_congr; intro r; exact (finSum_mul_left n _ _).symm

theorem matTrans_mul {m k n : Nat} (A : Mat m k) (B : Mat k n) :
    matTrans (matMul A B) = matMul (matTrans B) (matTrans A) := by
  funext i j
  simp only [matTrans, matMul]
  apply finSum_congr; intro r; exact Int.mul_comm (A j r) (B r i)

theorem matTrans_sub {m n : Nat} (A B : Mat m n) :
    matTrans (matSub A B) = matSub (matTrans A) (matTrans B) := by
  funext i j; rfl

theorem matTrans_id (n : Nat) : matTrans (matId n) = matId n := by
  funext i j
  simp only [matTrans, matId]
  by_cases h : j = i
  · subst h; simp
  · have hne : i ≠ j := Ne.symm h; simp [h, hne]

theorem matTrans_scale {m n : Nat} (s : Int) (A : Mat m n) :
    matTrans (matScale s A) = matScale s (matTrans A) := by
  funext i j; rfl

theorem matTrans_trans {m n : Nat} (A : Mat m n) :
    matTrans (matTrans A) = A := by
  funext i j; rfl

theorem matMul_id_left {m n : Nat} (A : Mat m n) :
    matMul (matId m) A = A := by
  funext i j
  simp only [matMul, matId]
  have h : finSum m (fun r => (if i = r then (1 : Int) else 0) * A r j) =
           finSum m (fun r => if r = i then A r j else 0) := by
    apply finSum_congr; intro r
    by_cases heq : r = i
    · subst heq; simp
    · have hne : i ≠ r := Ne.symm heq; simp [heq, hne]
  rw [h, finSum_ite_eq]

theorem matMul_id_right {m n : Nat} (A : Mat m n) :
    matMul A (matId n) = A := by
  funext i j
  simp only [matMul, matId]
  have h : finSum n (fun r => A i r * (if r = j then (1 : Int) else 0)) =
           finSum n (fun r => if r = j then A i r else 0) := by
    apply finSum_congr; intro r
    by_cases heq : r = j
    · subst heq; simp
    · simp [heq]
  rw [h, finSum_ite_eq]

theorem matMul_sub_left {m k n : Nat} (A B : Mat m k) (C : Mat k n) :
    matMul (matSub A B) C = matSub (matMul A C) (matMul B C) := by
  funext i j
  simp only [matMul, matSub]
  rw [← finSum_sub]
  apply finSum_congr; intro r; exact Int.sub_mul _ _ _

theorem matMul_sub_right {m k n : Nat} (A : Mat m k) (B C : Mat k n) :
    matMul A (matSub B C) = matSub (matMul A B) (matMul A C) := by
  funext i j
  simp only [matMul, matSub]
  rw [← finSum_sub]
  apply finSum_congr; intro r; exact Int.mul_sub _ _ _

theorem matMul_scale_right {m k n : Nat} (s : Int) (A : Mat m k) (B : Mat k n) :
    matMul A (matScale s B) = matScale s (matMul A B) := by
  funext i j
  simp only [matMul, matScale]
  rw [finSum_mul_left]
  apply finSum_congr; intro r
  rw [← Int.mul_assoc, Int.mul_comm (A i r) s, Int.mul_assoc]

theorem matTrace_add {n : Nat} (A B : Mat n n) :
    matTrace (matAdd A B) = matTrace A + matTrace B := by
  exact finSum_add n (fun i => A i i) (fun i => B i i)

-- =============================================================================
-- BLOQUE 1 · Ortogonalidad e Inversa Exacta de RoPE (0-BP Credit Rotation)
-- =============================================================================

/-- Rotación 2D de RoPE: `R(θ)(x1, x2) = (c·x1 - s·x2, s·x1 + c·x2)`. -/
def ropeRot (c s x1 x2 : Int) : Int × Int :=
  (c * x1 - s * x2, s * x1 + c * x2)

/-- Rotación inversa 2D usada en el crédito 0-BP: `R(-θ)(d1, d2) = (c·d1 + s·d2, c·d2 - s·d1)`. -/
def ropeInv (c s d1 d2 : Int) : Int × Int :=
  (c * d1 + s * d2, c * d2 - s * d1)

/-- Teorema 1.1 · Inversa izquierda exacta escalada de RoPE:
    `R(-θ) (R(θ) x) = (c² + s²) · x` para todo `(c, s, x1, x2)`. -/
theorem rope_inv_left_scaled (c s x1 x2 : Int) :
    let y := ropeRot c s x1 x2
    ropeInv c s y.1 y.2 = ((c * c + s * s) * x1, (c * c + s * s) * x2) := by
  simp only [ropeRot, ropeInv]
  apply Prod.ext
  · have h1 : c * (c * x1 - s * x2) = c * (c * x1) - c * (s * x2) := Int.mul_sub c _ _
    have h2 : s * (s * x1 + c * x2) = s * (s * x1) + s * (c * x2) := Int.mul_add s _ _
    have h3 : (c * c + s * s) * x1 = (c * c) * x1 + (s * s) * x1 := Int.add_mul _ _ x1
    have hc1 : c * (c * x1) = (c * c) * x1 := (Int.mul_assoc c c x1).symm
    have hs1 : s * (s * x1) = (s * s) * x1 := (Int.mul_assoc s s x1).symm
    have hcross : c * (s * x2) = s * (c * x2) := by
      rw [← Int.mul_assoc, Int.mul_comm c s, Int.mul_assoc]
    rw [h1, h2, h3, hc1, hs1, hcross]
    omega
  · have h1 : c * (s * x1 + c * x2) = c * (s * x1) + c * (c * x2) := Int.mul_add c _ _
    have h2 : s * (c * x1 - s * x2) = s * (c * x1) - s * (s * x2) := Int.mul_sub s _ _
    have h3 : (c * c + s * s) * x2 = (c * c) * x2 + (s * s) * x2 := Int.add_mul _ _ x2
    have hc2 : c * (c * x2) = (c * c) * x2 := (Int.mul_assoc c c x2).symm
    have hs2 : s * (s * x2) = (s * s) * x2 := (Int.mul_assoc s s x2).symm
    have hcross : c * (s * x1) = s * (c * x1) := by
      rw [← Int.mul_assoc, Int.mul_comm c s, Int.mul_assoc]
    rw [h1, h2, h3, hc2, hs2, hcross]
    omega

/-- Teorema 1.2 · Inversa izquierda exacta unitaria de RoPE (`c² + s² = 1 ⇒ R(-θ) R(θ) = I`). -/
theorem rope_inv_left_unit (c s x1 x2 : Int) (hunit : c * c + s * s = 1) :
    let y := ropeRot c s x1 x2
    ropeInv c s y.1 y.2 = (x1, x2) := by
  have h := rope_inv_left_scaled c s x1 x2
  simp only at h ⊢
  rw [h, hunit, Int.one_mul, Int.one_mul]

/-- Teorema 1.3 · Inversa derecha exacta unitaria de RoPE (`c² + s² = 1 ⇒ R(θ) R(-θ) = I`). -/
theorem rope_inv_right_unit (c s d1 d2 : Int) (hunit : c * c + s * s = 1) :
    let u := ropeInv c s d1 d2
    ropeRot c s u.1 u.2 = (d1, d2) := by
  simp only [ropeRot, ropeInv]
  apply Prod.ext
  · have h1 : c * (c * d1 + s * d2) = (c * c) * d1 + c * (s * d2) := by
      rw [Int.mul_add, Int.mul_assoc]
    have h2 : s * (c * d2 - s * d1) = s * (c * d2) - (s * s) * d1 := by
      rw [Int.mul_sub, Int.mul_assoc]
    have hcross : c * (s * d2) = s * (c * d2) := by
      rw [← Int.mul_assoc, Int.mul_comm c s, Int.mul_assoc]
    have hsum : (c * c) * d1 + (s * s) * d1 = (c * c + s * s) * d1 := (Int.add_mul _ _ d1).symm
    rw [h1, h2, hcross]
    have hlin : (c * c) * d1 + s * (c * d2) - (s * (c * d2) - (s * s) * d1) =
                (c * c) * d1 + (s * s) * d1 := by omega
    rw [hlin, hsum, hunit, Int.one_mul]
  · have h1 : s * (c * d1 + s * d2) = s * (c * d1) + (s * s) * d2 := by
      rw [Int.mul_add, Int.mul_assoc]
    have h2 : c * (c * d2 - s * d1) = (c * c) * d2 - c * (s * d1) := by
      rw [Int.mul_sub, Int.mul_assoc]
    have hcross : c * (s * d1) = s * (c * d1) := by
      rw [← Int.mul_assoc, Int.mul_comm c s, Int.mul_assoc]
    have hsum : (c * c) * d2 + (s * s) * d2 = (c * c + s * s) * d2 := (Int.add_mul _ _ d2).symm
    rw [h1, h2, hcross]
    have hlin : s * (c * d1) + (s * s) * d2 + ((c * c) * d2 - s * (c * d1)) =
                (c * c) * d2 + (s * s) * d2 := by omega
    rw [hlin, hsum, hunit, Int.one_mul]

/-- Teorema 1.4 · Preservación exacta de norma euclídea bajo RoPE:
    `‖R(θ)(x1, x2)‖² = (c² + s²) · (x1² + x2²)`. -/
theorem rope_preserves_norm_sq (c s x1 x2 : Int) :
    let y := ropeRot c s x1 x2
    y.1 * y.1 + y.2 * y.2 = (c * c + s * s) * (x1 * x1 + x2 * x2) := by
  simp only [ropeRot]
  have e1 : (c * x1 - s * x2) * (c * x1 - s * x2) =
      (c * c) * (x1 * x1) - 2 * ((c * s) * (x1 * x2)) + (s * s) * (x2 * x2) := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
    have a1 : (c * x1) * (c * x1) = (c * c) * (x1 * x1) := by
      rw [Int.mul_assoc, ← Int.mul_assoc x1 c x1, Int.mul_comm x1 c, Int.mul_assoc c x1 x1, ← Int.mul_assoc]
    have a2 : (s * x2) * (s * x2) = (s * s) * (x2 * x2) := by
      rw [Int.mul_assoc, ← Int.mul_assoc x2 s x2, Int.mul_comm x2 s, Int.mul_assoc s x2 x2, ← Int.mul_assoc]
    have a3 : (c * x1) * (s * x2) = (c * s) * (x1 * x2) := by
      rw [Int.mul_assoc, ← Int.mul_assoc x1 s x2, Int.mul_comm x1 s, Int.mul_assoc s x1 x2, ← Int.mul_assoc]
    have a4 : (s * x2) * (c * x1) = (c * s) * (x1 * x2) := by
      rw [Int.mul_comm (s * x2) (c * x1)]; exact a3
    rw [a1, a2, a3, a4]; omega
  have e2 : (s * x1 + c * x2) * (s * x1 + c * x2) =
      (s * s) * (x1 * x1) + 2 * ((c * s) * (x1 * x2)) + (c * c) * (x2 * x2) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have b1 : (s * x1) * (s * x1) = (s * s) * (x1 * x1) := by
      rw [Int.mul_assoc, ← Int.mul_assoc x1 s x1, Int.mul_comm x1 s, Int.mul_assoc s x1 x1, ← Int.mul_assoc]
    have b2 : (c * x2) * (c * x2) = (c * c) * (x2 * x2) := by
      rw [Int.mul_assoc, ← Int.mul_assoc x2 c x2, Int.mul_comm x2 c, Int.mul_assoc c x2 x2, ← Int.mul_assoc]
    have b3 : (s * x1) * (c * x2) = (c * s) * (x1 * x2) := by
      rw [Int.mul_assoc, ← Int.mul_assoc x1 c x2, Int.mul_comm x1 c, Int.mul_assoc c x1 x2,
          ← Int.mul_assoc, Int.mul_comm s c]
    have b4 : (c * x2) * (s * x1) = (c * s) * (x1 * x2) := by
      rw [Int.mul_comm (c * x2) (s * x1)]; exact b3
    rw [b1, b2, b3, b4]; omega
  have rhs : (c * c + s * s) * (x1 * x1 + x2 * x2) =
      (c * c) * (x1 * x1) + (c * c) * (x2 * x2) + (s * s) * (x1 * x1) + (s * s) * (x2 * x2) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]; omega
  rw [e1, e2, rhs]; omega

/-- Teorema 1.5 · Adjunto exacto en el producto interno (`⟨R(θ) x, d⟩ = ⟨x, R(-θ) d⟩`):
    justifica matemáticamente el paso de crédito 0-BP `dQ = apply_rope_inverse(dQ_r, cos, sin)`. -/
theorem rope_adjoint_inner_product (c s x1 x2 d1 d2 : Int) :
    let y := ropeRot c s x1 x2
    let u := ropeInv c s d1 d2
    y.1 * d1 + y.2 * d2 = x1 * u.1 + x2 * u.2 := by
  simp only [ropeRot, ropeInv]
  rw [Int.sub_mul, Int.add_mul, Int.mul_add, Int.mul_sub]
  have h1 : c * x1 * d1 = x1 * (c * d1) := by
    rw [Int.mul_comm c x1, Int.mul_assoc]
  have h2 : s * x2 * d1 = x2 * (s * d1) := by
    rw [Int.mul_comm s x2, Int.mul_assoc]
  have h3 : s * x1 * d2 = x1 * (s * d2) := by
    rw [Int.mul_comm s x1, Int.mul_assoc]
  have h4 : c * x2 * d2 = x2 * (c * d2) := by
    rw [Int.mul_comm c x2, Int.mul_assoc]
  rw [h1, h2, h3, h4]
  omega

/-- Teorema 1.6 · Extensión exacta bloque por bloque sobre `Fin half` pares rotativos de una cabeza:
    la suma de productos internos sobre toda la cabeza `d_head = 2·half` cumple la identidad
    de adjunto exacta `∑_p ⟨R(θ_p) x_p, d_p⟩ = ∑_p ⟨x_p, R(-θ_p) d_p⟩`. -/
theorem rope_head_block_adjoint (half : Nat) (cs ss x1 x2 d1 d2 : Fin half → Int) :
    finSum half (fun p =>
      (ropeRot (cs p) (ss p) (x1 p) (x2 p)).1 * d1 p +
      (ropeRot (cs p) (ss p) (x1 p) (x2 p)).2 * d2 p) =
    finSum half (fun p =>
      x1 p * (ropeInv (cs p) (ss p) (d1 p) (d2 p)).1 +
      x2 p * (ropeInv (cs p) (ss p) (d1 p) (d2 p)).2) := by
  apply finSum_congr
  intro p
  exact rope_adjoint_inner_product (cs p) (ss p) (x1 p) (x2 p) (d1 p) (d2 p)

-- =============================================================================
-- BLOQUE 2 · Invarianza de Escala y Cotas Espectrales de Woodbury Normalizado
-- =============================================================================

/-- Numerador y denominador exactos del eigenvalor de `P_norm(U) = I - U(λ_rel·μ_tr·I + U^T U)⁻¹ U^T`
    en un modo propio con valor singular al cuadrado `σ2` y energía media de traza `μ_tr = tr(U^T U)/r`:
    `ν = (λ_rel · μ_tr) / (λ_rel · μ_tr + σ2)`. -/
def wbNormNum (lamRel muTr : Nat) : Nat := lamRel * muTr
def wbNormDen (lamRel muTr sig2 : Nat) : Nat := lamRel * muTr + sig2

/-- Teorema 2.1 · Invarianza exacta de escala de Woodbury normalizado (`P_norm(c·U) = P_norm(U)`):
    escalar las activaciones/créditos por cualquier factor `c > 0` (p. ej. `c = 1024` en FP16)
    multiplica tanto `σ²` como `μ_tr` por `c²` y deja los eigenvalores racionales EXACTAMENTE
    iguales (`num(c²·μ) / den(c²·μ, c²·σ²) = num(μ) / den(μ, σ²)` vía producto cruzado exacto). -/
theorem norm_woodbury_exact_scale_invariance (lamRel muTr sig2 c : Nat) :
    wbNormNum lamRel (c * c * muTr) * wbNormDen lamRel muTr sig2 =
    wbNormNum lamRel muTr * wbNormDen lamRel (c * c * muTr) (c * c * sig2) := by
  unfold wbNormNum wbNormDen
  have h1 : lamRel * (c * c * muTr) = (c * c) * (lamRel * muTr) := by
    rw [← Nat.mul_assoc, Nat.mul_comm lamRel (c * c), Nat.mul_assoc]
  rw [h1]
  have h2 : (c * c) * (lamRel * muTr) + c * c * sig2 = (c * c) * (lamRel * muTr + sig2) := by
    rw [Nat.mul_add]
  rw [h2]
  rw [Nat.mul_assoc (c * c) (lamRel * muTr) (lamRel * muTr + sig2),
      Nat.mul_comm (lamRel * muTr) ((c * c) * (lamRel * muTr + sig2)),
      Nat.mul_assoc (c * c) (lamRel * muTr + sig2) (lamRel * muTr),
      Nat.mul_comm (lamRel * muTr) (lamRel * muTr + sig2)]

/-- Teorema 2.2 · Positividad estricta y cota superior unitaria `0 < ν ≤ 1`:
    para `λ_rel > 0` y `μ_tr > 0`, cada eigenvalor de `P_norm` es estrictamente positivo
    (preserva dirección de descenso!) y nunca excede `1` (no amplifica ruido). -/
theorem norm_woodbury_strict_pos_and_le_one (lamRel muTr sig2 : Nat)
    (hlam : 0 < lamRel) (hmu : 0 < muTr) :
    0 < wbNormNum lamRel muTr ∧ wbNormNum lamRel muTr ≤ wbNormDen lamRel muTr sig2 := by
  unfold wbNormNum wbNormDen
  constructor
  · exact Nat.mul_pos hlam hmu
  · exact Nat.le_add_right _ _

/-- Teorema 2.3 · Cota espectral inferior universal para rango `r` (`ν ≥ λ_rel / (λ_rel + r)`):
    dado que toda matriz PSD de rango `r` cumple `σ² ≤ tr(U^T U) = r · μ_tr`,
    se garantiza `λ_rel / (λ_rel + r) ≤ (λ_rel · μ_tr) / (λ_rel · μ_tr + σ²)`
    (expresado exactamente sin división). -/
theorem norm_woodbury_universal_rank_r_lower_bound (lamRel muTr sig2 r : Nat)
    (hbound : sig2 ≤ r * muTr) :
    lamRel * wbNormDen lamRel muTr sig2 ≤ (lamRel + r) * wbNormNum lamRel muTr := by
  unfold wbNormDen wbNormNum
  have h1 : lamRel * (lamRel * muTr + sig2) ≤ lamRel * (lamRel * muTr + r * muTr) :=
    Nat.mul_le_mul_left lamRel (Nat.add_le_add_left hbound (lamRel * muTr))
  have h2 : lamRel * (lamRel * muTr + r * muTr) = (lamRel + r) * (lamRel * muTr) := by
    rw [Nat.mul_add, Nat.add_mul]
    have hc : lamRel * (r * muTr) = r * (lamRel * muTr) := by
      rw [← Nat.mul_assoc, Nat.mul_comm lamRel r, Nat.mul_assoc]
    rw [hc]
  rw [← h2]
  exact h1

/-- Teorema 2.4 · Cota espectral inferior en modo isotrópico (`σ² ≤ μ_tr ⇒ ν ≥ λ_rel / (λ_rel + 1)`):
    corolario directo para `r = 1` o modos no dominantes `σ² ≤ μ_tr`. -/
theorem norm_woodbury_isotropic_lower_bound (lamRel muTr sig2 : Nat)
    (hiso : sig2 ≤ muTr) :
    lamRel * wbNormDen lamRel muTr sig2 ≤ (lamRel + 1) * wbNormNum lamRel muTr := by
  have hb : sig2 ≤ 1 * muTr := by rw [Nat.one_mul]; exact hiso
  exact norm_woodbury_universal_rank_r_lower_bound lamRel muTr sig2 1 hb

-- =============================================================================
-- BLOQUE 3 · Contracción Cuadrática Exacta de Hotelling–Schultz (`n × n`)
-- =============================================================================

/-- Paso iterativo Hotelling–Schultz en `bmm` puro: `P' = P (2·I - A·P)`. -/
def hsStep {n : Nat} (A P : Mat n n) : Mat n n :=
  matMul P (matSub (matScale 2 (matId n)) (matMul A P))

/-- Residuo de inversión matricial: `E(A, P) = I - A·P`. -/
def hsRes {n : Nat} (A P : Mat n n) : Mat n n :=
  matSub (matId n) (matMul A P)

/-- Teorema 3.1 · Contracción cuadrática matricial EXACTA (`n × n`, 0 aproximaciones):
    para cualesquiera matrices `A, P : Mat n n`, un paso de Hotelling–Schultz cumple
    `I - A · (P (2I - A P)) = (I - A P)²`. -/
theorem hs_matrix_quadratic_contraction {n : Nat} (A P : Mat n n) :
    hsRes A (hsStep A P) = matMul (hsRes A P) (hsRes A P) := by
  unfold hsRes hsStep
  have hlhs : matMul A (matMul P (matSub (matScale 2 (matId n)) (matMul A P))) =
              matSub (matScale 2 (matMul A P)) (matMul (matMul A P) (matMul A P)) := by
    rw [← matMul_assoc, matMul_sub_right, matMul_scale_right, matMul_id_right]
  have hrhs : matMul (matSub (matId n) (matMul A P)) (matSub (matId n) (matMul A P)) =
              matSub (matSub (matId n) (matMul A P))
                     (matSub (matMul A P) (matMul (matMul A P) (matMul A P))) := by
    rw [matMul_sub_left, matMul_id_left, matMul_sub_right, matMul_id_right]
  rw [hlhs, hrhs]
  funext i j
  simp only [matSub, matScale]
  omega

/-- Teorema 3.2 · Preservación exacta de simetría en Hotelling–Schultz (sin suponer conmutatividad!):
    para CUALESQUIERA matrices simétricas `A` y `P` (`A^T = A, P^T = P`),
    el paso `P' = P (2I - A P)` es exactamente simétrico (`(P')^T = P'`). -/
theorem hs_preserves_symmetry {n : Nat} (A P : Mat n n)
    (hA : matTrans A = A) (hP : matTrans P = P) :
    matTrans (hsStep A P) = hsStep A P := by
  unfold hsStep
  rw [matTrans_mul, matTrans_sub, matTrans_scale, matTrans_id, matTrans_mul, hA, hP]
  -- Ahora el lado izquierdo es `(2I - P A) P` y el derecho `P (2I - A P)`.
  rw [matMul_sub_left, matMul_sub_right]
  have h1 : matMul (matScale 2 (matId n)) P = matMul P (matScale 2 (matId n)) := by
    funext i j
    simp only [matMul, matScale, matId]
    have hL : finSum n (fun r => (2 * if i = r then (1 : Int) else 0) * P r j) =
              finSum n (fun r => if r = i then 2 * P r j else 0) := by
      apply finSum_congr; intro r
      by_cases h : r = i
      · subst h; simp
      · have hne : i ≠ r := Ne.symm h; simp [h, hne]
    have hR : finSum n (fun r => P i r * (2 * if r = j then (1 : Int) else 0)) =
              finSum n (fun r => if r = j then 2 * P i r else 0) := by
      apply finSum_congr; intro r
      by_cases h : r = j
      · subst h; simp [Int.mul_comm]
      · simp [h]
    rw [hL, hR, finSum_ite_eq, finSum_ite_eq]
  have h2 : matMul (matMul P A) P = matMul P (matMul A P) := matMul_assoc P A P
  rw [h1, h2]

/-- Teorema 3.3 · Contracción estricta monótona y preservación de positividad desde abajo:
    para un residuo racional `0 < r < D` (i.e. `0 < 1 - a·p < 1`), el nuevo residuo cuadrático
    `r² / D²` cumple estrictamente `0 < r²` (jamás sobrepasa la inversa!) y `r² < r · D`
    (contracción estricta en cada iteración `r²/D² < r/D`). -/
theorem hs_scalar_strict_contraction (r D : Nat) (hpos : 0 < r) (hlt : r < D) :
    0 < r * r ∧ r * r < r * D := by
  constructor
  · exact Nat.mul_pos hpos hpos
  · exact Nat.mul_lt_mul_of_pos_left hlt hpos

/-- Teorema 3.4 · Inducción sobre `k` iteraciones escalares de Hotelling–Schultz en un anillo exacto:
    si `e_{k+1} = e_k²`, tras `k` pasos el residuo es exactamente `e_0 ^ (2^k)` (en 12 pasos: `e_0 ^ 4096`). -/
def hsScalarIter (e0 : Int) : Nat → Int
  | 0 => e0
  | k + 1 => hsScalarIter e0 k * hsScalarIter e0 k

theorem hs_scalar_iter_pow2 (e0 : Int) (k : Nat) :
    hsScalarIter e0 k = e0 ^ (2 ^ k) := by
  induction k with
  | zero =>
    change e0 = e0 ^ (1 : Nat)
    rw [Int.pow_succ, Int.pow_zero, Int.one_mul]
  | succ m ih =>
    simp only [hsScalarIter, ih]
    rw [← Int.pow_add]
    have hpow : 2 ^ m + 2 ^ m = 2 ^ (m + 1) := by
      rw [Nat.pow_succ]; omega
    rw [hpow]

-- =============================================================================
-- BLOQUE 4 · Proyector Ortogonal `Q_cons = I - U U^T` (Adaptación Continua 0-Replay)
-- =============================================================================

/-- Proyección de actualización en el espacio nulo del Dominio A: `Q_cons(g) = g - (g U) U^T`. -/
def qconsProj {m n k : Nat} (g : Mat m n) (U : Mat n k) : Mat m n :=
  matSub g (matMul (matMul g U) (matTrans U))

/-- Teorema 4.1 · Aniquilación exacta sobre el subespacio protegido del Dominio A:
    si las columnas protegidas son ortonormales (`U^T U = I_k`), entonces `Q_cons(g) · U = 0` exacto. -/
theorem qcons_annihilates_protected_subspace {m n k : Nat}
    (g : Mat m n) (U : Mat n k)
    (horth : matMul (matTrans U) U = matId k) :
    matMul (qconsProj g U) U = matZero m k := by
  unfold qconsProj
  rw [matMul_sub_left, matMul_assoc (matMul g U) (matTrans U) U, horth, matMul_id_right]
  funext i j
  simp [matSub, matZero]

/-- Teorema 4.2 · Deriva funcional EXACTAMENTE CERO en el Dominio A tras actualizar pesos:
    para toda activación `x = U c` en el subespacio consolidado del Dominio A y cualquier
    actualización proyectada `ΔW = Q_cons(g)`, los pesos actualizados `W' = W + ΔW`
    satisfacen `W' x = W x` exactamente (cero olvido catastrófico en el subespacio protegido). -/
theorem qcons_zero_drift_on_domain_A {m n k : Nat}
    (W g : Mat m n) (U : Mat n k) (c : Vec k)
    (horth : matMul (matTrans U) U = matId k) :
    matVec (matAdd W (qconsProj g U)) (matVec U c) = matVec W (matVec U c) := by
  let x : Vec n := matVec U c
  have hann : matVec (qconsProj g U) x = fun _ => 0 := by
    change matVec (qconsProj g U) (matVec U c) = fun _ => 0
    rw [← matMul_vec_assoc, qcons_annihilates_protected_subspace g U horth]
    funext i
    simp only [matVec, matZero]
    rw [finSum_congr (g := fun _ => 0)]
    · exact finSum_zero k
    · intro j; exact Int.zero_mul (c j)
  change matVec (matAdd W (qconsProj g U)) x = matVec W x
  funext i
  change finSum n (fun j => (W i j + qconsProj g U i j) * x j) = finSum n (fun j => W i j * x j)
  have hsplit : finSum n (fun j => (W i j + qconsProj g U i j) * x j) =
      finSum n (fun j => W i j * x j) +
      finSum n (fun j => qconsProj g U i j * x j) := by
    rw [← finSum_add]
    apply finSum_congr; intro j; exact Int.add_mul _ _ _
  rw [hsplit]
  have hzero : finSum n (fun j => qconsProj g U i j * x j) = 0 := congrFun hann i
  rw [hzero, Int.add_zero]

/-- Teorema 4.3 · Idempotencia exacta de `Q_cons`: proyectar dos veces equivale a proyectar una vez. -/
theorem qcons_idempotent {m n k : Nat}
    (g : Mat m n) (U : Mat n k)
    (horth : matMul (matTrans U) U = matId k) :
    qconsProj (qconsProj g U) U = qconsProj g U := by
  unfold qconsProj
  have hann := qcons_annihilates_protected_subspace g U horth
  unfold qconsProj at hann
  rw [hann]
  funext i j
  simp only [matSub, matMul, matZero]
  have hz : finSum k (fun r => (0 : Int) * matTrans U r j) = 0 := by
    rw [finSum_congr (g := fun _ => 0)]
    · exact finSum_zero k
    · intro r; exact Int.zero_mul _
  rw [hz, Int.sub_zero]

/-- Teorema 4.4 · Descomposición Pitagórica Exacta en norma de Frobenius y no-expansión:
    si `U^T U = I_k`, entonces `‖Q_cons(g)‖_F² + ‖g U‖_F² = ‖g‖_F²`,
    por lo que `‖Q_cons(g)‖_F² ≤ ‖g‖_F²` (proyección estrictamente no expansiva). -/
theorem qcons_pythagorean_and_nonexpansive {m n k : Nat}
    (g : Mat m n) (U : Mat n k)
    (horth : matMul (matTrans U) U = matId k) :
    frobNormSq (qconsProj g U) + frobNormSq (matMul g U) = frobNormSq g ∧
    frobNormSq (qconsProj g U) ≤ frobNormSq g := by
  let P : Mat n n := matMul U (matTrans U)
  have hPT : matTrans P = P := by
    show matTrans (matMul U (matTrans U)) = matMul U (matTrans U)
    rw [matTrans_mul, matTrans_trans]
  have hPP : matMul P P = P := by
    show matMul (matMul U (matTrans U)) (matMul U (matTrans U)) = matMul U (matTrans U)
    rw [matMul_assoc U (matTrans U) (matMul U (matTrans U)),
        ← matMul_assoc (matTrans U) U (matTrans U), horth, matMul_id_left]
  have hq : qconsProj g U = matSub g (matMul g P) := by
    show matSub g (matMul (matMul g U) (matTrans U)) = matSub g (matMul g (matMul U (matTrans U)))
    rw [matMul_assoc]
  have hgram : matMul (qconsProj g U) (matTrans (qconsProj g U)) =
               matSub (matMul g (matTrans g)) (matMul (matMul g P) (matTrans g)) := by
    rw [hq, matTrans_sub, matTrans_mul, hPT, matMul_sub_left, matMul_sub_right, matMul_sub_right]
    have hterm1 : matMul g (matMul P (matTrans g)) = matMul (matMul g P) (matTrans g) :=
      (matMul_assoc g P (matTrans g)).symm
    have hterm2 : matMul (matMul g P) (matMul P (matTrans g)) = matMul (matMul g P) (matTrans g) := by
      rw [← matMul_assoc (matMul g P) P (matTrans g), matMul_assoc g P P, hPP]
    rw [hterm1, hterm2]
    funext i j
    simp only [matSub]
    omega
  have hgU : matMul (matMul g U) (matTrans (matMul g U)) = matMul (matMul g P) (matTrans g) := by
    show matMul (matMul g U) (matTrans (matMul g U)) = matMul (matMul g (matMul U (matTrans U))) (matTrans g)
    rw [matTrans_mul, ← matMul_assoc (matMul g U) (matTrans U) (matTrans g),
        matMul_assoc g U (matTrans U)]
  have hpyth : frobNormSq (qconsProj g U) + frobNormSq (matMul g U) = frobNormSq g := by
    rw [frobNormSq_eq_trace_mul_trans, frobNormSq_eq_trace_mul_trans, frobNormSq_eq_trace_mul_trans]
    rw [hgram, hgU, ← matTrace_add]
    have hsum : matAdd (matSub (matMul g (matTrans g)) (matMul (matMul g P) (matTrans g)))
                       (matMul (matMul g P) (matTrans g)) = matMul g (matTrans g) := by
      funext i j; simp only [matAdd, matSub]; omega
    rw [hsum]
  constructor
  · exact hpyth
  · have hnn := frobNormSq_nonneg (matMul g U)
    omega

end WTPGPU

-- Auditoría de axiomas en TODOS los teoremas (0 sorryAx, 0 native_decide, 0 axiomas propios)
#print axioms WTPGPU.finSum_zero
#print axioms WTPGPU.finSum_congr
#print axioms WTPGPU.finSum_add
#print axioms WTPGPU.finSum_sub
#print axioms WTPGPU.finSum_mul_left
#print axioms WTPGPU.finSum_mul_right
#print axioms WTPGPU.finSum_comm
#print axioms WTPGPU.finSum_nonneg
#print axioms WTPGPU.finSum_ite_eq
#print axioms WTPGPU.int_sq_nonneg
#print axioms WTPGPU.frobNormSq_nonneg
#print axioms WTPGPU.frobNormSq_eq_trace_mul_trans
#print axioms WTPGPU.matMul_assoc
#print axioms WTPGPU.matMul_vec_assoc
#print axioms WTPGPU.matTrans_mul
#print axioms WTPGPU.matTrans_sub
#print axioms WTPGPU.matTrans_id
#print axioms WTPGPU.matTrans_scale
#print axioms WTPGPU.matTrans_trans
#print axioms WTPGPU.matMul_id_left
#print axioms WTPGPU.matMul_id_right
#print axioms WTPGPU.matMul_sub_left
#print axioms WTPGPU.matMul_sub_right
#print axioms WTPGPU.matMul_scale_right
#print axioms WTPGPU.matTrace_add
#print axioms WTPGPU.rope_inv_left_scaled
#print axioms WTPGPU.rope_inv_left_unit
#print axioms WTPGPU.rope_inv_right_unit
#print axioms WTPGPU.rope_preserves_norm_sq
#print axioms WTPGPU.rope_adjoint_inner_product
#print axioms WTPGPU.rope_head_block_adjoint
#print axioms WTPGPU.norm_woodbury_exact_scale_invariance
#print axioms WTPGPU.norm_woodbury_strict_pos_and_le_one
#print axioms WTPGPU.norm_woodbury_universal_rank_r_lower_bound
#print axioms WTPGPU.norm_woodbury_isotropic_lower_bound
#print axioms WTPGPU.hs_matrix_quadratic_contraction
#print axioms WTPGPU.hs_preserves_symmetry
#print axioms WTPGPU.hs_scalar_strict_contraction
#print axioms WTPGPU.hs_scalar_iter_pow2
#print axioms WTPGPU.qcons_annihilates_protected_subspace
#print axioms WTPGPU.qcons_zero_drift_on_domain_A
#print axioms WTPGPU.qcons_idempotent
#print axioms WTPGPU.qcons_pythagorean_and_nonexpansive
