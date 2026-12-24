/-!
  WTP_SwarmExp.lean — Demostraciones formales en Lean 4.36.0 para las extensiones del enjambre WTP:
    1. Bloque 1 · Identificación Exacta por Covarianza Forward-Only (`0` lectura de `W`):
       álgebra matricial exacta `m × n` sobre `Int` demostrando que en régimen lineal `Z = H W^T`,
       el estimador puramente forward `G_fwd = (H^T Z) (Z^T Z)^{-1}` recupera la inversa derecha
       exacta de `W` sin leer `W`, recupera `W^T` en entradas isotrópicas y conserva la identidad
       exacta de energía `d_in * tr(Z^T Z) = tr(H^T H) * ||W||_F^2`.
    2. Bloque 2 · Expansión Dinámica de Capacidad con Cero Olvido Exacto:
       añadir `d_add > 0` nuevas unidades/canales con pesos de salida nulos sobre características
       consolidadas preserva deriva exactamente `0` en tareas previas mientras incrementa
       estrictamente el rango ortogonal disponible (`d_new > d_old`).
    3. Bloque 3 · Consistencia de Punto Fijo Exacta de Difference Target Propagation (DTP):
       para cualquier inversor arbitrario `g` (lineal o no lineal), `dz = 0` implica desplazamiento
       exacto `0` (`g(z) - g(z - 0) = 0`), si `g(z) = G z` lineal entonces DTP reduce exactamente
       a `G dz`, y si `g ∘ f = id` entonces DTP recupera el objetivo exacto `h*` en un paso.

  Cero `sorry`, cero `native_decide`, cero axiomas propios, cero warnings.
-/

namespace WTPSwarmExp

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
  | succ k ih =>
    simp only [finSum, ih, Int.add_zero]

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
  | succ k ih =>
    simp only [finSum, ih]
    omega

theorem finSum_sub (n : Nat) (f g : Fin n → Int) :
    finSum n (fun i => f i - g i) = finSum n f - finSum n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum, ih]
    omega

theorem finSum_mul_left (n : Nat) (c : Int) (f : Fin n → Int) :
    c * finSum n f = finSum n (fun i => c * f i) := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum, Int.mul_add, ih]

theorem finSum_mul_right (n : Nat) (f : Fin n → Int) (c : Int) :
    finSum n f * c = finSum n (fun i => f i * c) := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum, Int.add_mul, ih]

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
      rw [h0]
      simp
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

def matMul {m k n : Nat} (A : Mat m k) (B : Mat k n) : Mat m n :=
  fun i j => finSum k (fun r => A i r * B r j)

def matTrans {m n : Nat} (A : Mat m n) : Mat n m :=
  fun i j => A j i

def matId (n : Nat) : Mat n n :=
  fun i j => if i = j then 1 else 0

def matScale {m n : Nat} (s : Int) (A : Mat m n) : Mat m n :=
  fun i j => s * A i j

def matVec {m n : Nat} (A : Mat m n) (x : Vec n) : Vec m :=
  fun i => finSum n (fun j => A i j * x j)

def matTrace {n : Nat} (A : Mat n n) : Int :=
  finSum n (fun i => A i i)

def frobNormSq {m n : Nat} (A : Mat m n) : Int :=
  finSum m (fun i => finSum n (fun j => A i j * A i j))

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

theorem matTrans_mul {m k n : Nat} (A : Mat m k) (B : Mat k n) :
    matTrans (matMul A B) = matMul (matTrans B) (matTrans A) := by
  funext i j
  simp only [matTrans, matMul]
  apply finSum_congr
  intro r
  exact Int.mul_comm (A j r) (B r i)

theorem matTrans_trans {m n : Nat} (A : Mat m n) :
    matTrans (matTrans A) = A := by
  funext i j; rfl

theorem matMul_scale_left {m k n : Nat} (s : Int) (A : Mat m k) (B : Mat k n) :
    matMul (matScale s A) B = matScale s (matMul A B) := by
  funext i j
  simp only [matMul, matScale]
  rw [finSum_mul_left]
  apply finSum_congr
  intro r
  exact Int.mul_assoc s (A i r) (B r j)

theorem matMul_id_left {m n : Nat} (A : Mat m n) :
    matMul (matId m) A = A := by
  funext i j
  simp only [matMul, matId]
  have h : finSum m (fun r => (if i = r then (1 : Int) else 0) * A r j) =
           finSum m (fun r => if r = i then A r j else 0) := by
    apply finSum_congr; intro r
    by_cases heq : r = i
    · subst heq; simp
    · have hne : i ≠ r := Ne.symm heq
      simp [heq, hne]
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

-- =============================================================================
-- BLOQUE 1 · Identificación Exacta por Covarianza Forward-Only (0 lectura de W)
-- =============================================================================

/-- Estimador puramente forward-only: `G_fwd(H, Z, invZZ) = (H^T Z) · invZZ`.
    Nótese que `W` NO figura como argumento: jamás se lee ni se transpone `W`. -/
def fwdOnlyEstimator {N d_in d_out : Nat}
    (H : Mat N d_in) (Z : Mat N d_out) (invZZ : Mat d_out d_out) : Mat d_in d_out :=
  matMul (matMul (matTrans H) Z) invZZ

/-- Teorema 1.1 · Identidades exactas de covarianza en régimen lineal `Z = H W^T`:
    `H^T Z = (H^T H) W^T` y `Z^T Z = W (H^T H) W^T`. -/
theorem fwd_only_covariance_identities {N d_in d_out : Nat}
    (H : Mat N d_in) (W : Mat d_out d_in) :
    let Z := matMul H (matTrans W)
    let C := matMul (matTrans H) H
    matMul (matTrans H) Z = matMul C (matTrans W) ∧
    matMul (matTrans Z) Z = matMul W (matMul C (matTrans W)) := by
  intro Z C
  constructor
  · exact (matMul_assoc (matTrans H) H (matTrans W)).symm
  · calc
      matMul (matTrans (matMul H (matTrans W))) (matMul H (matTrans W))
        = matMul (matMul (matTrans (matTrans W)) (matTrans H)) (matMul H (matTrans W)) := by
            rw [matTrans_mul]
      _ = matMul (matMul W (matTrans H)) (matMul H (matTrans W)) := by
            rw [matTrans_trans]
      _ = matMul W (matMul (matTrans H) (matMul H (matTrans W))) := by
            rw [matMul_assoc]
      _ = matMul W (matMul (matMul (matTrans H) H) (matTrans W)) := by
            rw [matMul_assoc (matTrans H) H (matTrans W)]

/-- Teorema 1.2 · Recuperación exacta de la inversa derecha sin leer `W`:
    en el régimen lineal exacto `Z = H W^T`, si `invZZ` satisface `(Z^T Z) · invZZ = det · I`
    (cubriendo tanto la inversa exacta `det = 1` como la adjunta entera para cualquier `det`),
    entonces el estimador puramente forward `G_fwd = (H^T Z) · invZZ` satisface exactamente:
    `W · G_fwd = det · I`. -/
theorem fwd_only_exact_right_inverse {N d_in d_out : Nat}
    (H : Mat N d_in) (W : Mat d_out d_in) (invZZ : Mat d_out d_out) (det : Int)
    (hinv : matMul (matMul (matTrans (matMul H (matTrans W))) (matMul H (matTrans W))) invZZ =
            matScale det (matId d_out)) :
    matMul W (fwdOnlyEstimator H (matMul H (matTrans W)) invZZ) = matScale det (matId d_out) := by
  unfold fwdOnlyEstimator
  have hcov := (fwd_only_covariance_identities H W).2
  calc
    matMul W (matMul (matMul (matTrans H) (matMul H (matTrans W))) invZZ)
      = matMul (matMul W (matMul (matTrans H) (matMul H (matTrans W)))) invZZ := by
          rw [← matMul_assoc W (matMul (matTrans H) (matMul H (matTrans W))) invZZ]
    _ = matMul (matMul W (matMul (matMul (matTrans H) H) (matTrans W))) invZZ := by
          rw [matMul_assoc (matTrans H) H (matTrans W)]
    _ = matMul (matMul (matTrans (matMul H (matTrans W))) (matMul H (matTrans W))) invZZ := by
          rw [← hcov]
    _ = matScale det (matId d_out) := hinv

/-- Teorema 1.3 · Recuperación exacta de `W^T` bajo activaciones isotrópicas sin leer `W`:
    si `H^T H = s · I`, entonces la covarianza cruzada forward satisface `H^T Z = s · W^T`. -/
theorem fwd_only_isotropic_recovers_W_transpose {N d_in d_out : Nat}
    (H : Mat N d_in) (W : Mat d_out d_in) (s : Int)
    (hiso : matMul (matTrans H) H = matScale s (matId d_in)) :
    matMul (matTrans H) (matMul H (matTrans W)) = matScale s (matTrans W) := by
  rw [(fwd_only_covariance_identities H W).1, hiso, matMul_scale_left, matMul_id_left]

/-- Teorema 1.4 · Identidad exacta de calibración de norma Frobenius sin leer `W`:
    si `H^T H = s · I`, entonces `tr(Z^T Z) = s · ||W||_F^2` y `tr(H^T H) = d_in · s`,
    por lo que `d_in · tr(Z^T Z) = tr(H^T H) · ||W||_F^2` (permite calibrar la energía de `G_fwd`
    exclusivamente desde activaciones forward `(H, Z)`!). -/
theorem fwd_only_frobenius_energy_calibration {N d_in d_out : Nat}
    (H : Mat N d_in) (W : Mat d_out d_in) (s : Int)
    (hiso : matMul (matTrans H) H = matScale s (matId d_in)) :
    let Z := matMul H (matTrans W)
    (d_in : Int) * matTrace (matMul (matTrans Z) Z) =
    matTrace (matMul (matTrans H) H) * frobNormSq W := by
  intro Z
  have hzz : matMul (matTrans Z) Z = matScale s (matMul W (matTrans W)) := by
    rw [(fwd_only_covariance_identities H W).2, hiso, matMul_scale_left, matMul_id_left]
    funext i j
    simp only [matMul, matScale]
    rw [finSum_mul_left]
    apply finSum_congr; intro r
    rw [← Int.mul_assoc, Int.mul_comm (W i r) s, Int.mul_assoc]
  have htr_zz : matTrace (matMul (matTrans Z) Z) = s * frobNormSq W := by
    rw [hzz]
    unfold matTrace frobNormSq matScale matMul matTrans
    rw [finSum_mul_left]
  have htr_hh : matTrace (matMul (matTrans H) H) = (d_in : Int) * s := by
    rw [hiso]
    unfold matTrace matScale matId
    have hconst : ∀ n : Nat, finSum n (fun _ => s) = (n : Int) * s := by
      intro n
      induction n with
      | zero => simp [finSum]
      | succ k ih =>
        simp only [finSum]
        rw [ih, Int.natCast_add, Int.add_mul]
        simp
    have heq : finSum d_in (fun i => s * (if i = i then (1 : Int) else 0)) =
               finSum d_in (fun _ => s) := by
      apply finSum_congr; intro i; simp
    rw [heq, hconst]
  rw [htr_zz, htr_hh, Int.mul_assoc]

-- =============================================================================
-- BLOQUE 2 · Expansión Dinámica de Capacidad con Cero Olvido Exacto
-- =============================================================================

/-- Concatena un vector antiguo de dimensión `d_old` con un bloque nuevo de dimensión `d_add`. -/
def vecAppend {d_old d_add : Nat} (u : Vec d_old) (v : Vec d_add) : Vec (d_old + d_add) :=
  fun k =>
    if h : k.val < d_old then u ⟨k.val, h⟩
    else v ⟨k.val - d_old, by omega⟩

/-- Concatena horizontalmente pesos `W_old : Mat d_out d_old` y `W_new : Mat d_out d_add`. -/
def matAppendCols {d_out d_old d_add : Nat} (W_old : Mat d_out d_old) (W_new : Mat d_out d_add) :
    Mat d_out (d_old + d_add) :=
  fun i k =>
    if h : k.val < d_old then W_old i ⟨k.val, h⟩
    else W_new i ⟨k.val - d_old, by omega⟩

theorem finSum_add_split (m n : Nat) (f : Fin (m + n) → Int) :
    finSum (m + n) f =
    finSum m (fun i => f ⟨i.val, by omega⟩) + finSum n (fun j => f ⟨m + j.val, by omega⟩) := by
  induction n with
  | zero =>
    simp only [Nat.add_zero, finSum, Int.add_zero]
    rfl
  | succ k ih =>
    have hstep : finSum (m + (k + 1)) f =
        finSum (m + k) (fun t => f ⟨t.val, by omega⟩) + f ⟨m + k, by omega⟩ := by
      rfl
    rw [hstep, ih (fun t => f ⟨t.val, by omega⟩)]
    have hlast_eq : finSum (k + 1) (fun j => f ⟨m + j.val, by omega⟩) =
        finSum k (fun j => f ⟨m + j.val, by omega⟩) + f ⟨m + k, by omega⟩ := by
      simp only [finSum, Fin.val_castSucc, Fin.val_last]
    rw [hlast_eq]
    dsimp only []
    omega

/-- Teorema 2.1 · Descomposición aditiva exacta de la capa expandida:
    `(W_exp · h_exp) = (W_old · h_old) + (W_new · h_new)`. -/
theorem dynamic_expansion_output_split {d_out d_old d_add : Nat}
    (W_old : Mat d_out d_old) (W_new : Mat d_out d_add)
    (h_old : Vec d_old) (h_new : Vec d_add) :
    matVec (matAppendCols W_old W_new) (vecAppend h_old h_new) =
    fun i => matVec W_old h_old i + matVec W_new h_new i := by
  funext i
  unfold matVec
  rw [finSum_add_split d_old d_add]
  congr 1
  · apply finSum_congr; intro j
    simp only [matAppendCols, vecAppend, j.isLt, dite_true]
  · apply finSum_congr; intro j
    have hnot : ¬ (d_old + j.val < d_old) := by omega
    simp only [matAppendCols, vecAppend, hnot, dite_false]
    have hsub : d_old + j.val - d_old = j.val := by omega
    have hfin : (⟨d_old + j.val - d_old, by omega⟩ : Fin d_add) = j := Fin.ext hsub
    rw [hfin]

/-- Teorema 2.2 · Cero olvido exacto al expandir la capacidad de salida:
    si las nuevas columnas de salida `W_new` se inicializan en `0` (`∀ i j, W_new i j = 0`),
    la salida sobre TODAS las características consolidadas previas `h_old` tiene deriva EXACTA `0`,
    sin importar qué activaciones `h_new` generen las nuevas unidades/canales. -/
theorem dynamic_expansion_exact_zero_drift {d_out d_old d_add : Nat}
    (W_old : Mat d_out d_old) (W_new : Mat d_out d_add)
    (h_old : Vec d_old) (h_new : Vec d_add)
    (hzero : ∀ i j, W_new i j = 0) :
    matVec (matAppendCols W_old W_new) (vecAppend h_old h_new) = matVec W_old h_old := by
  rw [dynamic_expansion_output_split]
  funext i
  have hnew0 : matVec W_new h_new i = 0 := by
    unfold matVec
    rw [finSum_congr (g := fun _ => 0)]
    · exact finSum_zero d_add
    · intro j; rw [hzero i j, Int.zero_mul]
  rw [hnew0, Int.add_zero]

/-- Teorema 2.3 · Invarianza post-entrenamiento tras actualización ortogonal en espacio expandido:
    si tras entrenar la tarea nueva se cumple `ΔW_old · h_old = 0` (protección `Q_cons`) y
    `W_new · h_new = 0` sobre entradas antiguas, la deriva acumulada en tareas previas es EXACTA `0`. -/
theorem dynamic_expansion_post_update_zero_drift {d_out d_old d_add : Nat}
    (W_old dW_old : Mat d_out d_old) (W_new : Mat d_out d_add)
    (h_old : Vec d_old) (h_new : Vec d_add)
    (horth_old : ∀ i, matVec dW_old h_old i = 0)
    (horth_new : ∀ i, matVec W_new h_new i = 0) :
    let W_old' : Mat d_out d_old := fun i j => W_old i j + dW_old i j
    matVec (matAppendCols W_old' W_new) (vecAppend h_old h_new) = matVec W_old h_old := by
  intro W_old'
  rw [dynamic_expansion_output_split]
  funext i
  rw [horth_new i, Int.add_zero]
  unfold matVec
  have hsplit : finSum d_old (fun j => (W_old i j + dW_old i j) * h_old j) =
      finSum d_old (fun j => W_old i j * h_old j) + finSum d_old (fun j => dW_old i j * h_old j) := by
    rw [← finSum_add]
    apply finSum_congr; intro j; exact Int.add_mul _ _ _
  change finSum d_old (fun j => (W_old i j + dW_old i j) * h_old j) =
         finSum d_old (fun j => W_old i j * h_old j)
  rw [hsplit]
  have ho := horth_old i
  unfold matVec at ho
  rw [ho, Int.add_zero]

/-- Teorema 2.4 · Incremento estricto de dimensión y rango ortogonal libre:
    al añadir `d_add > 0` unidades cuando el subespacio consolidado ocupa rango `r_cons ≤ d_old`,
    tanto la dimensión total `d_new = d_old + d_add` como el rango ortogonal libre `d_new - r_cons`
    crecen ESTRICTAMENTE. -/
theorem dynamic_expansion_strictly_increases_rank (d_old d_add r_cons : Nat)
    (hadd : 0 < d_add) (hr : r_cons ≤ d_old) :
    d_old < d_old + d_add ∧ (d_old - r_cons) < (d_old + d_add - r_cons) := by
  omega

-- =============================================================================
-- BLOQUE 3 · Consistencia de Punto Fijo Exacta de Difference Target Propagation (DTP)
-- =============================================================================

def vecZero (n : Nat) : Vec n := fun _ => 0

def vecSub {n : Nat} (u v : Vec n) : Vec n := fun i => u i - v i

/-- Desplazamiento de objetivo de Difference Target Propagation: `Δt = g(z) - g(z - dz)`. -/
def dtpTargetShift {d_in d_out : Nat}
    (g : Vec d_out → Vec d_in) (z dz : Vec d_out) : Vec d_in :=
  vecSub (g z) (g (vecSub z dz))

/-- Objetivo propagado hacia la capa previa en DTP: `t_prev = h - (g(z) - g(z - dz))`. -/
def dtpPrevTarget {d_in d_out : Nat}
    (g : Vec d_out → Vec d_in) (h : Vec d_in) (z dz : Vec d_out) : Vec d_in :=
  vecSub h (dtpTargetShift g z dz)

/-- Teorema 3.1 · Consistencia exacta de punto fijo de DTP (para CUALQUIER inversor no lineal `g`):
    si la perturbación objetivo es nula (`dz = 0`), entonces `g(z) - g(z - 0) = 0` y
    `t_prev = h` exactamente (cero sesgo de reconstrucción en el punto fijo!). -/
theorem dtp_exact_fixed_point_zero_shift {d_in d_out : Nat}
    (g : Vec d_out → Vec d_in) (h : Vec d_in) (z : Vec d_out) :
    dtpTargetShift g z (vecZero d_out) = vecZero d_in ∧
    dtpPrevTarget g h z (vecZero d_out) = h := by
  have hz0 : vecSub z (vecZero d_out) = z := by
    funext j; simp [vecSub, vecZero]
  have hshift : dtpTargetShift g z (vecZero d_out) = vecZero d_in := by
    unfold dtpTargetShift
    rw [hz0]
    funext i; simp [vecSub, vecZero]
  constructor
  · exact hshift
  · unfold dtpPrevTarget
    rw [hshift]
    funext i; simp [vecSub, vecZero]

/-- Teorema 3.2 · Reducción exacta de DTP a propagación lineal `G · dz`:
    cuando el inversor local es lineal `g(z) = G z`, el desplazamiento DTP `g(z) - g(z - dz)`
    es EXACTAMENTE `G dz` para todo `z` y todo `dz`. -/
theorem dtp_linear_inverse_reduces_to_G_dz {d_in d_out : Nat}
    (G : Mat d_in d_out) (z dz : Vec d_out) :
    dtpTargetShift (matVec G) z dz = matVec G dz := by
  funext i
  unfold dtpTargetShift vecSub matVec
  rw [← finSum_sub]
  apply finSum_congr
  intro j
  rw [Int.mul_sub]
  omega

/-- Teorema 3.3 · Recuperación exacta no lineal en 1 paso bajo inversor izquierdo exacto:
    si `g` es inversor izquierdo de la capa `f` (`∀ u, g (f u) = u`), entonces para `z = f h`
    y objetivo `z* = f h*` (`dz = f h - f h*`), DTP recupera EXACTAMENTE `t_prev = h*`. -/
theorem dtp_exact_left_inverse_recovers_target {d_in d_out : Nat}
    (f : Vec d_in → Vec d_out) (g : Vec d_out → Vec d_in)
    (h h_star : Vec d_in)
    (hleft : ∀ u, g (f u) = u) :
    dtpPrevTarget g h (f h) (vecSub (f h) (f h_star)) = h_star := by
  unfold dtpPrevTarget dtpTargetShift
  have hsub : vecSub (f h) (vecSub (f h) (f h_star)) = f h_star := by
    funext j; unfold vecSub; omega
  rw [hsub, hleft h, hleft h_star]
  funext i; unfold vecSub; omega

end WTPSwarmExp

#print axioms WTPSwarmExp.finSum_zero
#print axioms WTPSwarmExp.finSum_congr
#print axioms WTPSwarmExp.finSum_add
#print axioms WTPSwarmExp.finSum_sub
#print axioms WTPSwarmExp.finSum_mul_left
#print axioms WTPSwarmExp.finSum_mul_right
#print axioms WTPSwarmExp.finSum_comm
#print axioms WTPSwarmExp.finSum_ite_eq
#print axioms WTPSwarmExp.matMul_assoc
#print axioms WTPSwarmExp.matTrans_mul
#print axioms WTPSwarmExp.matTrans_trans
#print axioms WTPSwarmExp.matMul_scale_left
#print axioms WTPSwarmExp.matMul_id_left
#print axioms WTPSwarmExp.matMul_id_right
#print axioms WTPSwarmExp.finSum_add_split
#print axioms WTPSwarmExp.fwd_only_covariance_identities
#print axioms WTPSwarmExp.fwd_only_exact_right_inverse
#print axioms WTPSwarmExp.fwd_only_isotropic_recovers_W_transpose
#print axioms WTPSwarmExp.fwd_only_frobenius_energy_calibration
#print axioms WTPSwarmExp.dynamic_expansion_output_split
#print axioms WTPSwarmExp.dynamic_expansion_exact_zero_drift
#print axioms WTPSwarmExp.dynamic_expansion_post_update_zero_drift
#print axioms WTPSwarmExp.dynamic_expansion_strictly_increases_rank
#print axioms WTPSwarmExp.dtp_exact_fixed_point_zero_shift
#print axioms WTPSwarmExp.dtp_linear_inverse_reduces_to_G_dz
#print axioms WTPSwarmExp.dtp_exact_left_inverse_recovers_target
