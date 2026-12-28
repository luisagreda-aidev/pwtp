-- Negative Control 4 (MUST BE REJECTED): Wrong sign in tied embedding scatter-add fails!
theorem neg_adapt_4 :
    let g_lm : Int := 7
    let g_tok : Int := 3
    g_lm - g_tok = g_lm + g_tok := by
  omega
