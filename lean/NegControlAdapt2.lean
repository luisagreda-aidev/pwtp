-- Negative Control 2 (MUST BE REJECTED): Reversed monotonicity (lam1 < lam2 implies cos²(lam2) < cos²(lam1)) is FALSE!
theorem neg_adapt_2 :
    let a : Int := 2
    let b : Int := 6
    let lam1 : Int := 1
    let lam2 : Int := 4
    let num1 := a * (b + lam1) + b * (a + lam1)
    let den1 := a * ((b + lam1) * (b + lam1)) + b * ((a + lam1) * (a + lam1))
    let num2 := a * (b + lam2) + b * (a + lam2)
    let den2 := a * ((b + lam2) * (b + lam2)) + b * ((a + lam2) * (a + lam2))
    (num2 * num2) * den1 < (num1 * num1) * den2 := by
  omega
