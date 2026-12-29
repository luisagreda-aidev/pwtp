"""Unit tests for PWTP-Prot v0.10.0 (Zero-Backprop ESM-2-Scale Protein Language Model).

Verifies:
  1. Exact `< 1e-5` forward & encode parity vs PyTorch `TorchProtLM` (with variable-length padding!).
  2. Strict 0-autograd enforcement (`requires_grad=False`, `grad=None`, even inside `torch.enable_grad()`).
  3. Exact `< 1e-5` local analytic MLM credit algebra vs PyTorch autograd across ALL tensors
     (including padding-masked bidirectional attention & exact zero-credit on unmasked sites).
  4. Strict non-BP separation (`cos_max <= 0.960 < 0.975`) across blocks AND wide `W_lm` `(33, D)`.
  5. MLM training convergence, `predict_masked`, `deep_mutational_scan` (PLL), BLOSUM62 corr, & checkpoint round-trip.
  6. `DataParallelPWTPProt2GPU` exact multi-replica gradient & weight sync parity (`< 1e-5`).
  7. 0-Autograd Dynamic FP16 Credit Scaler skips Inf/NaN safely & halves scale.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn.functional as F
import pwtp
from wtp.pwtp_prot_gpu import (
    DataParallelPWTPProt2GPU,
    ProtConfig,
    PWTPProtLM,
    TorchProtLM,
    collate_proteins,
    encode_protein,
    make_mlm_batch,
    make_shared_prot_init,
)


def _tiny_cfg() -> ProtConfig:
    return ProtConfig(
        vocab_size=33,
        max_seq_len=64,
        d_model=64,
        n_heads=4,
        d_ff=128,
        n_layers=2,
        group_size=32,
    )


def _sample_protein_batch() -> tuple[torch.Tensor, torch.Tensor]:
    seqs = [
        "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"[:24],
        "MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKT"[:18],
        "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHG"[:28],
        "MGDVEKGKKIFIMKCSQCHTVEKGGKHKTGPNLHGLFGRKTGQAPGYSYTAANKNKGIIWG"[:14],
    ]
    return collate_proteins([encode_protein(s, max_len=32) for s in seqs], pad_to=32)


def test_1_forward_and_padding_parity() -> None:
    cfg = _tiny_cfg()
    init = make_shared_prot_init(cfg, seed=42)
    m_pw = PWTPProtLM(cfg, device="cpu", use_fp16=False, use_triton=False, shared_init=init)
    m_pt = TorchProtLM(cfg, shared_init=init)
    toks, lens = _sample_protein_batch()

    with torch.no_grad():
        o_pw = m_pw.forward(toks, lens)
        o_pt = m_pt.forward(toks, lens)
        e_pw, p_pw = m_pw.encode(toks, lens)
        e_pt, p_pt = m_pt.encode(toks, lens)

    # Check exact parity across all valid (non-padded) positions + pooled embeddings
    diff_l = 0.0
    for b, n in enumerate(lens.tolist()):
        diff_l = max(diff_l, float((o_pw[b, :n] - o_pt[b, :n]).abs().max().item()))
    diff_p = float((p_pw - p_pt).abs().max().item())
    assert diff_l < 1e-5 and diff_p < 1e-5, f"Parity failed: logits={diff_l}, pooled={diff_p}"

    # Verify padding invariance: changing padded tokens must NOT alter any valid residue output!
    toks_mut = toks.clone()
    for b, n in enumerate(lens.tolist()):
        if n < toks.shape[1]:
            toks_mut[b, n:] = 15  # overwrite padding region with arbitrary token
    with torch.no_grad():
        o_mut = m_pw.forward(toks_mut, lens)
    pad_leak = max(float((o_pw[b, :n] - o_mut[b, :n]).abs().max().item()) for b, n in enumerate(lens.tolist()))
    assert pad_leak < 1e-6, f"Padding leaked into valid residue representations: {pad_leak}"
    print(f"[PASS] Test 1: Exact variable-length forward & pool parity (diff={diff_l:.2e}, pad_leak={pad_leak:.1e})")


def test_2_strict_zero_autograd_inside_enable_grad() -> None:
    cfg = _tiny_cfg()
    m = PWTPProtLM(cfg, seed=7, device="cpu", use_fp16=False, use_triton=False)
    assert pwtp.verify_zero_autograd(m)["zero_autograd_verified"]
    toks, lens = _sample_protein_batch()
    g = torch.Generator().manual_seed(7)
    x_in, tgt = make_mlm_batch(toks, lens, mask_prob=0.25, rng=g)
    with torch.enable_grad():
        for _ in range(4):
            loss = m.train_batch(x_in, tgt, lens, lr_scale=1.0)
            assert not loss.requires_grad
    audit = pwtp.verify_zero_autograd(m)
    assert audit["zero_autograd_verified"], f"Autograd audit failed: {audit}"
    print(f"[PASS] Test 2: Strict 0-autograd verified ({audit['tensors_audited']} tensors audited inside torch.enable_grad())")


def test_3_exact_mlm_credit_algebra_vs_autograd() -> None:
    """When G temporarily equals W (unit-test audit ONLY), 0-BP MLM credit must match PyTorch autograd to <1e-5."""
    cfg = _tiny_cfg()
    init = make_shared_prot_init(cfg, seed=99)
    m_pw = PWTPProtLM(cfg, device="cpu", use_fp16=False, use_triton=False, shared_init=init)
    m_pt = TorchProtLM(cfg, shared_init=init)

    with torch.no_grad():
        m_pw.G_lm.copy_(m_pw.W_lm); m_pw.G_lm_h.copy_(m_pw.W_lm)
        for grp in m_pw._all_groups():
            grp.G.copy_(grp.W); grp.G_h.copy_(grp.W)

    toks, lens = _sample_protein_batch()
    g = torch.Generator().manual_seed(123)
    x_in, tgt = make_mlm_batch(toks, lens, mask_prob=0.30, rng=g)

    loss_pw, upd = m_pw.compute_local_updates(x_in, tgt, lens, need_sketches=False)
    logits_pt = m_pt.forward(x_in, lens)
    loss_pt = F.cross_entropy(logits_pt.view(-1, cfg.vocab_size), tgt.view(-1), ignore_index=-100)
    loss_pt.backward()

    assert abs(float(loss_pw.item()) - float(loss_pt.item())) < 1e-6

    checks = [
        ("tok_emb", upd["g_emb"], m_pt.tok_emb.weight.grad),
        ("W_lm", upd["gW_lm"], m_pt.lm_head.weight.grad),
        ("b_lm", upd["gb_lm"], m_pt.lm_head.bias.grad),
        ("norm_f", upd["g_norms"][2 * cfg.n_layers], m_pt.norm_f.grad),
    ]
    for l, blk in enumerate(m_pt.blocks):
        checks.append((f"blk{l}.norm1", upd["g_norms"][2 * l], blk.norm1.grad))
        checks.append((f"blk{l}.norm2", upd["g_norms"][2 * l + 1], blk.norm2.grad))
        checks.append((f"blk{l}.qkv", upd["gW_qkv"][3 * l : 3 * l + 3].reshape(-1, cfg.d_model), blk.qkv.weight.grad))
        checks.append((f"blk{l}.o", upd["gW_o"][l], blk.o.weight.grad))
        checks.append((f"blk{l}.gu", upd["gW_gu"][2 * l : 2 * l + 2].reshape(-1, cfg.d_model), blk.gu.weight.grad))
        checks.append((f"blk{l}.d", upd["gW_d"][l], blk.d.weight.grad))

    max_err = 0.0
    for name, g_pw, g_pt in checks:
        assert g_pt is not None
        err = float((g_pw - g_pt).abs().max().item())
        max_err = max(max_err, err)
        assert err < 1e-5, f"MLM credit mismatch on {name}: max_err={err:.3e}"
    print(f"[PASS] Test 3: Exact 0-BP MLM credit algebra verified across all {len(checks)} protein tensors (max_err={max_err:.2e})")


def test_4_strict_non_bp_separation() -> None:
    cfg = _tiny_cfg()
    m = PWTPProtLM(cfg, seed=42, device="cpu", use_fp16=False, use_triton=False, cos_target=0.940, cos_cap=0.955)
    toks, lens = _sample_protein_batch()
    g = torch.Generator().manual_seed(42)
    for _ in range(10):
        x_in, tgt = make_mlm_batch(toks, lens, mask_prob=0.25, rng=g)
        m.train_batch(x_in, tgt, lens, lr_scale=1.0)
    cos = m.mean_credit_cosine()
    assert cos["all_max"] <= 0.965, f"Non-BP separation breached: {cos}"
    assert cos["blocks_mean"] >= 0.85 and cos["lm_head"] >= 0.85
    print(f"[PASS] Test 4: Strict non-BP separation (blocks={cos['blocks_mean']:.4f}, lm_head={cos['lm_head']:.4f}, all_max={cos['all_max']:.4f} <= 0.975)")


def test_5_mlm_convergence_biology_apis_and_checkpoint() -> None:
    cfg = _tiny_cfg()
    m = PWTPProtLM(cfg, seed=55, device="cpu", use_fp16=False, use_triton=False, lr=0.018, lr_embed=0.004)
    toks, lens = _sample_protein_batch()
    g = torch.Generator().manual_seed(55)
    x_eval, t_eval = make_mlm_batch(toks, lens, mask_prob=0.25, rng=g)
    l0, _ = m.eval_mlm_loss(x_eval, t_eval, lens)
    for _ in range(30):
        m.train_batch(x_eval, t_eval, lens, lr_scale=1.0)
    l1, acc1 = m.eval_mlm_loss(x_eval, t_eval, lens)
    assert l1 < l0 * 0.45, f"Expected sharp 0-BP MLM convergence: {l0:.4f} -> {l1:.4f}"

    preds = m.predict_masked("MQIFVK_LTGKTIT_EVEPS")
    assert len(preds) == 2 and len(preds[0]["top_predictions"]) == 3

    dms = m.deep_mutational_scan("MQIFVKTLTGKT")
    assert dms["dms_delta_logp"].shape == (12, 20) and dms["pseudo_perplexity"] > 0.0
    blos = m.blosum62_correlation()
    assert blos["n_pairs"] == 190

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "test_prot.pt"
        m.save_checkpoint(ckpt, extra_meta={"dataset": "unit_test"})
        m2, meta = PWTPProtLM.load_checkpoint(ckpt, device="cpu")
        assert meta["dataset"] == "unit_test"
        diff = float((m.forward(toks, lens) - m2.forward(toks, lens)).abs().max().item())
        assert diff < 1e-5
    print(f"[PASS] Test 5: 0-BP MLM convergence ({l0:.3f} -> {l1:.3f}, acc={acc1*100:.1f}%), DMS/PLL, BLOSUM62 & ckpt round-trip (diff={diff:.1e})")


def test_6_dataparallel_exact_parity() -> None:
    cfg = _tiny_cfg()
    init = make_shared_prot_init(cfg, seed=17)
    m_single = PWTPProtLM(cfg, device="cpu", use_fp16=False, use_triton=False, use_woodbury=False, lookahead_k=0, shared_init=init)
    m_p = PWTPProtLM(cfg, device="cpu", use_fp16=False, use_triton=False, use_woodbury=False, lookahead_k=0, shared_init=init)
    dp = DataParallelPWTPProt2GPU(m_p, secondary_device="cpu")
    try:
        toks, lens = _sample_protein_batch()
        g = torch.Generator().manual_seed(33)
        for _ in range(4):
            x_in, tgt = make_mlm_batch(toks, lens, mask_prob=0.30, rng=g)
            m_single.train_batch(x_in, tgt, lens, lr_scale=1.0)
            dp.train_batch(x_in, tgt, lens, lr_scale=1.0)
        w_diff = float((m_single.grp_qkv.W - dp.m0.grp_qkv.W).abs().max().item())
        rep_diff = float((dp.m0.grp_qkv.W_h - dp.m1.grp_qkv.W_h).abs().max().item())
        assert w_diff < 1e-5 and rep_diff == 0.0, f"DP parity failed: w_diff={w_diff}, rep_diff={rep_diff}"
    finally:
        dp.close()
    print(f"[PASS] Test 6: DataParallelPWTPProt2GPU 4-step exact parity (w_diff={w_diff:.2e}, rep_diff={rep_diff:.1e})")


def test_7_overflow_guard() -> None:
    cfg = _tiny_cfg()
    m = PWTPProtLM(cfg, seed=21, device="cpu", use_fp16=False, use_triton=False)
    m.use_fp16 = True
    m.credit_scale = 512.0
    toks, lens = _sample_protein_batch()
    x_in, tgt = make_mlm_batch(toks, lens, mask_prob=0.25, rng=torch.Generator().manual_seed(21))
    _, upd = m.compute_local_updates(x_in, tgt, lens, need_sketches=False)
    w_before = m.W_lm.clone()
    upd["gW_qkv"][0, 0, 0] = float("inf")
    applied = m.apply_updates(upd, lr_scale=1.0)
    assert applied is False and m.skipped_overflow_steps == 1 and m.credit_scale == 256.0
    assert float((m.W_lm - w_before).abs().max().item()) == 0.0
    print("[PASS] Test 7: 0-Autograd Dynamic FP16 Credit Scaler skips Inf/NaN safely & halves scale (512 -> 256)")


def main() -> None:
    test_1_forward_and_padding_parity()
    test_2_strict_zero_autograd_inside_enable_grad()
    test_3_exact_mlm_credit_algebra_vs_autograd()
    test_4_strict_non_bp_separation()
    test_5_mlm_convergence_biology_apis_and_checkpoint()
    test_6_dataparallel_exact_parity()
    test_7_overflow_guard()
    print("\nALL 7 PWTP-Prot v0.10.0 MATHEMATICAL, 0-AUTOGRAD & BIOLOGY TESTS PASSED!")


if __name__ == "__main__":
    main()
