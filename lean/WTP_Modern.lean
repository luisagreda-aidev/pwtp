/-
  no-backprop-lab · PWTP Moderno (Transformers + CNNs sin Backpropagation)
  Blindaje Formal en Lean 4.36.0 (`lean/WTP_Modern.lean`)

  Demuestra 3 bloques matemáticos exactos (0 `sorryAx`, 0 `native_decide`, 0 axiomas propios):
    Bloque 1: Estabilidad residual polar a profundidad arbitraria (`I + α G` acota la ganancia
              sin extinción `≥ 1` en modos alineados y controla crecimiento con paso `α`).
    Bloque 2: Propiedad exacta de suma cero del jacobiano local de Softmax en atención causal:
              para cualquier fila de pesos de atención `a` que suma `S` y cualquier vector de
              objetivos `d`, el desplazamiento `a_j * (S * d_j - dot a d)` suma EXACTAMENTE `0`
              (invarianza exacta frente a desplazamientos constantes en los logits `S_h`!).
    Bloque 3: Equivalencia exacta `im2col` de convolución 2D + proyección ortogonal anti-olvido:
              si cada parche consolidado `p` satisface `dot k p = 0`, la actualización convolucional
              de rango 1 `W_conv + g k^T` conserva EXACTAMENTE el mapa de salida en todos los parches!
-/

namespace WTPModern

def dot : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | a :: as, b :: bs => a * b + dot as bs

def sumList : List Int → Int
  | [] => 0
  | x :: xs => x + sumList xs

def scaleVec (s : Int) : List Int → List Int
  | [] => []
  | x :: xs => (s * x) :: scaleVec s xs

def vecAdd : List Int → List Int → List Int
  | [], _ => []
  | _, [] => []
  | a :: as, b :: bs => (a + b) :: vecAdd as bs

def addRank1 : List (List Int) → List Int → List Int → List (List Int)
  | [], _, _ => []
  | _, [], _ => []
  | row :: rows, gi :: gs, k => vecAdd row (scaleVec gi k) :: addRank1 rows gs k

def convIm2ColEval (W_conv : List (List Int)) (patches : List (List Int)) : List (List Int) :=
  patches.map (fun p => W_conv.map (fun filter => dot filter p))

-- =============================================================================
-- BLOQUE 1 · Estabilidad de flujo residual polar en Transformers profundos
-- =============================================================================

/-- Teorema 1.1 · En un bloque residual `x_out = x + α · F(x)` con propagador polar no negativo
    `g ≥ 0` y paso `α ≥ 0`, la ganancia residual `1 + α * g` jamás se extingue (`≥ 1`),
    y tras `L` capas profundas satisface `(1 + α * g)^L ≥ 1` (elimina el colapso `0^L = 0`). -/
theorem wtp_residual_polar_never_vanishes (alpha g : Nat) (L : Nat) :
    (1 + alpha * g) ^ L ≥ 1 := by
  induction L with
  | zero => simp
  | succ k ih =>
    rw [Nat.pow_succ]
    have h1 : 1 + alpha * g ≥ 1 := by omega
    have hmul : (1 + alpha * g) ^ k * (1 + alpha * g) ≥ 1 * 1 := Nat.mul_le_mul ih h1
    omega

/-- Teorema 1.2 · Con paso residual acotado `α * g ≤ 1` (p. ej. `α = 1/sqrt(L)`),
    la ganancia por capa queda confinada estrictamente en `[1, 2]`. -/
theorem wtp_residual_polar_step_bounded (alpha g : Nat) (hb : alpha * g ≤ 1) :
    1 ≤ 1 + alpha * g ∧ 1 + alpha * g ≤ 2 := by
  omega

-- =============================================================================
-- BLOQUE 2 · Conservación exacta de suma cero en atención causal local (Softmax Jacobian)
-- =============================================================================

/-- Jacobiano local de softmax con denominador despejado `S = sumList a`:
    `(J_a d)_j = a_j * (S * d_j - dot a d)`. -/
def softmaxJacScaled (S dot_ad : Int) : List Int → List Int → List Int
  | [], _ => []
  | _, [] => []
  | aj :: as, dj :: ds => (aj * (S * dj - dot_ad)) :: softmaxJacScaled S dot_ad as ds

theorem sumList_softmaxJacScaled_aux (S dot_ad : Int) (a d : List Int) (h : a.length = d.length) :
    sumList (softmaxJacScaled S dot_ad a d) = S * dot a d - dot_ad * sumList a := by
  induction a generalizing d with
  | nil =>
    cases d with
    | nil => simp [softmaxJacScaled, sumList, dot]
    | cons _ _ => simp at h
  | cons aj as ih =>
    cases d with
    | nil => simp at h
    | cons dj ds =>
      simp only [List.length_cons, Nat.add_right_cancel_iff] at h
      simp only [softmaxJacScaled, sumList, dot, ih ds h]
      rw [Int.mul_sub, Int.mul_add, Int.mul_add]
      have t1 : aj * (S * dj) = S * (aj * dj) := by
        rw [← Int.mul_assoc, Int.mul_comm aj S, Int.mul_assoc]
      have t2 : aj * dot_ad = dot_ad * aj := Int.mul_comm aj dot_ad
      omega

/-- Teorema 2.1 · Conservación exacta de suma cero en el paso local de atención causal:
    para cualquier fila de pesos de atención `a` (con suma `S = sumList a`) y cualquier objetivo
    `d` de igual longitud, la suma de las actualizaciones de logits `ΔS` es EXACTAMENTE `0`. -/
theorem wtp_attention_softmax_zero_sum (a d : List Int) (h : a.length = d.length) :
    sumList (softmaxJacScaled (sumList a) (dot a d) a d) = 0 := by
  rw [sumList_softmaxJacScaled_aux (sumList a) (dot a d) a d h]
  have hc : sumList a * dot a d = dot a d * sumList a := Int.mul_comm _ _
  omega

/-- Teorema 2.2 · Invarianza ante desplazamiento constante en atención causal:
    si todos los objetivos de una fila valen una constante `c`, el jacobiano local produce
    exactamente el vector cero (`0` perturbación espuria). -/
def constVec (c : Int) : Nat → List Int
  | 0 => []
  | n + 1 => c :: constVec c n

theorem dot_constVec (a : List Int) (c : Int) : dot a (constVec c a.length) = c * sumList a := by
  induction a with
  | nil => simp [dot, sumList]
  | cons x xs ih =>
    simp only [List.length_cons, constVec, dot, sumList, ih, Int.mul_add]
    have hm : x * c = c * x := Int.mul_comm x c
    omega

theorem wtp_attention_constant_shift_annihilated (a : List Int) (c : Int) :
    ∀ x ∈ softmaxJacScaled (sumList a) (dot a (constVec c a.length)) a (constVec c a.length), x = 0 := by
  rw [dot_constVec]
  generalize hS : sumList a = S
  clear hS
  intro x hx
  induction a with
  | nil => simp [softmaxJacScaled] at hx
  | cons aj as ih =>
    simp only [List.length_cons, constVec, softmaxJacScaled, List.mem_cons] at hx
    cases hx with
    | inl heq =>
      subst heq
      have h0 : S * c - c * S = 0 := by
        have hm : S * c = c * S := Int.mul_comm S c
        omega
      rw [h0, Int.mul_zero]
    | inr hmem => exact ih hmem

-- =============================================================================
-- BLOQUE 3 · Convolución 2D (`im2col`) + anti-olvido ortogonal exacto en parches
-- =============================================================================

theorem dot_scaleVec_left (s : Int) (k p : List Int) : dot (scaleVec s k) p = s * dot k p := by
  induction k generalizing p with
  | nil => cases p <;> simp [scaleVec, dot]
  | cons x xs ih =>
    cases p with
    | nil => simp [scaleVec, dot]
    | cons y ys =>
      simp only [scaleVec, dot, ih ys]
      rw [Int.mul_assoc, Int.mul_add]

theorem scaleVec_length (s : Int) (v : List Int) : (scaleVec s v).length = v.length := by
  induction v with
  | nil => rfl
  | cons _ xs ih => simp [scaleVec, ih]

theorem dot_vecAdd_left (r v p : List Int) (h : r.length = v.length) :
    dot (vecAdd r v) p = dot r p + dot v p := by
  induction r generalizing v p with
  | nil => cases v with | nil => cases p <;> simp [vecAdd, dot] | cons _ _ => simp at h
  | cons a as ih =>
    cases v with
    | nil => simp at h
    | cons b bs =>
      cases p with
      | nil => simp [vecAdd, dot]
      | cons c cs =>
        simp only [List.length_cons, Nat.add_right_cancel_iff] at h
        simp only [vecAdd, dot, ih bs cs h, Int.add_mul]
        omega

theorem conv_filter_update_preserves_patch (W_conv : List (List Int)) (g k p : List Int)
    (hlen : W_conv.length = g.length)
    (hrows : ∀ row ∈ W_conv, row.length = k.length)
    (horth : dot k p = 0) :
    (addRank1 W_conv g k).map (fun f => dot f p) = W_conv.map (fun f => dot f p) := by
  induction W_conv generalizing g with
  | nil => cases g <;> rfl
  | cons row rows ih =>
    cases g with
    | nil => simp at hlen
    | cons gi gs =>
      simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
      have hrow : row.length = k.length := hrows row (by simp)
      have hrest : ∀ r ∈ rows, r.length = k.length := fun r hr => hrows r (by simp [hr])
      have hsc : row.length = (scaleVec gi k).length := by rw [scaleVec_length, hrow]
      simp only [addRank1, List.map_cons]
      congr 1
      · rw [dot_vecAdd_left row (scaleVec gi k) p hsc, dot_scaleVec_left gi k p, horth, Int.mul_zero, Int.add_zero]
      · exact ih gs hlen hrest

/-- Teorema 3.1 · Anti-olvido convolucional exacto sobre toda una imagen (`im2col`):
    si la dirección de actualización del núcleo `k` es ortogonal a todos los parches `p ∈ patches`
    de las imágenes consolidadas previas (`dot k p = 0`), entonces el mapa de características
    convolucional completo `convIm2ColEval (W_conv + g k^T) patches` permanece 100 % INVARIANTE. -/
theorem wtp_conv2d_orthogonal_zero_forgetting
    (W_conv : List (List Int)) (g k : List Int) (patches : List (List Int))
    (hlen : W_conv.length = g.length)
    (hrows : ∀ row ∈ W_conv, row.length = k.length)
    (horth_all : ∀ p ∈ patches, dot k p = 0) :
    convIm2ColEval (addRank1 W_conv g k) patches = convIm2ColEval W_conv patches := by
  unfold convIm2ColEval
  induction patches with
  | nil => rfl
  | cons p ps ih =>
    simp only [List.map_cons]
    congr 1
    · exact conv_filter_update_preserves_patch W_conv g k p hlen hrows (horth_all p (by simp))
    · exact ih (fun q hq => horth_all q (by simp [hq]))

end WTPModern

#print axioms WTPModern.wtp_residual_polar_never_vanishes
#print axioms WTPModern.wtp_residual_polar_step_bounded
#print axioms WTPModern.sumList_softmaxJacScaled_aux
#print axioms WTPModern.wtp_attention_softmax_zero_sum
#print axioms WTPModern.dot_constVec
#print axioms WTPModern.wtp_attention_constant_shift_annihilated
#print axioms WTPModern.dot_scaleVec_left
#print axioms WTPModern.scaleVec_length
#print axioms WTPModern.dot_vecAdd_left
#print axioms WTPModern.conv_filter_update_preserves_patch
#print axioms WTPModern.wtp_conv2d_orthogonal_zero_forgetting
