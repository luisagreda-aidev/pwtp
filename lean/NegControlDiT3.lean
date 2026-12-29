-- NegControlDiT3.lean: MUST FAIL — wrong sign in Rectified Flow velocity recovery.
namespace NegDiT3

theorem false_heun_wrong_sign (x0 x1 : Int) :
    2 * x0 - ((x1 - x0) + (x1 - x0)) = 2 * x1 := by
  omega

end NegDiT3
