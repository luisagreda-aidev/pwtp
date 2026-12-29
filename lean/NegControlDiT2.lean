-- NegControlDiT2.lean: MUST FAIL — drops radial projection term in parameterless RMSNorm credit.
namespace NegDiT2

theorem false_rmsnorm_orthogonal_without_proj (x1 x2 d1 d2 : Int) :
    (x1 * x1 + x2 * x2) * d1 * x1 + (x1 * x1 + x2 * x2) * d2 * x2 = 0 := by
  omega

end NegDiT2
