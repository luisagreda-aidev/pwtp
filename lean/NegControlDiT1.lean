-- NegControlDiT1.lean: MUST FAIL — omits unit circle hypothesis for 2D Axial RoPE norm preservation.
namespace NegDiT1

def normSq (a b : Int) : Int := a * a + b * b

theorem false_rope2d_norm_without_unit (c s a b : Int) :
    normSq (c * a - s * b) (s * a + c * b) = normSq a b := by
  omega

end NegDiT1
