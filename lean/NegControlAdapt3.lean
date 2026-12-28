-- Negative Control 3 (MUST BE REJECTED): Flash-Credit zero-sum FAILS when A does NOT sum to S!
theorem neg_adapt_3 :
    let A0 : Int := 2
    let A1 : Int := 3
    let S : Int := 10
    let dA0 : Int := 4
    let dA1 : Int := 1
    let delta : Int := A0 * dA0 + A1 * dA1
    A0 * (S * dA0 - delta) + A1 * (S * dA1 - delta) = 0 := by
  omega
