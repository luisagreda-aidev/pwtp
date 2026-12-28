-- Negative Control 1 (MUST BE REJECTED): Strict non-BP separation fails on an isotropic block (a = b)!
theorem neg_adapt_1 :
    let a : Int := 5
    let b : Int := 5
    let lam : Int := 3
    let x := a + lam
    let y := b + lam
    (a * y + b * x) * (a * y + b * x) < (a + b) * (a * (y * y) + b * (x * x)) := by
  omega
