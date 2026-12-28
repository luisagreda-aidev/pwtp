"""Strict mathematical, Adaptive-Lambda, Minimax Polar Express & 0-autograd tests for `pwtp_llm_gpu_v08.py`."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn.functional as F

from wtp.pwtp_llm_gpu import (
    ModernLLMConfig,
    TorchModernLLM,
    make_shared_modern_llm_init,
    warmup_cosine_scale,
)
from wtp.pwtp_llm_gpu_v08 import (
    DataParallelPWTP2GPUv08,
    PWTPModernLLMv08,
    _FusedTritonAdamW,
    polar_express_gpu_batched_optimal,
)


def test_1_exact_forward_parity_mha_and_gqa() -> None:
    for n_kv_heads, tie in [(4, True), (2, False)]:
        cfg = ModernLLMConfig(
            vocab_size=256, seq_len=32, d_model=64, n_heads=4, n_kv_heads=n_kv_heads,
            d_ff=128, n_layers=3, tie_embeddings=tie, group_size=16,
        )
        shared = make_shared_modern_llm_init(cfg, seed=42)
        m_pt = TorchModernLLM(cfg, seed=42, shared_init=shared)
        m_v8 = PWTPModernLLMv08(cfg, seed=42, shared_init=shared, ce_chunk_tokens=16, use_triton=False)

        assert m_v8.param_count() == m_pt.param_count()
        if tie:
            assert m_v8._g_tok_buf is m_v8._gW_lm_buf, "Expected zero-copy shared gradient buffer when tied!"
        idx = torch.randint(0, cfg.vocab_size, (3, 24), generator=torch.Generator().manual_seed(7))
        with torch.no_grad():
            d_pt = float((m_pt(idx) - m_v8.forward(idx)).abs().max().item())
        assert d_pt < 1e-5, f"Forward parity failed: {d_pt}"
    print("[PASS] Test 1: Exact forward parity (< 1e-5) & tied zero-copy gradient alias")


def test_2_strict_zero_autograd_even_under_enable_grad() -> None:
    cfg = ModernLLMConfig(
        vocab_size=128, seq_len=16, d_model=64, n_heads=4, n_kv_heads=2,
        d_ff=128, n_layers=2, tie_embeddings=True, group_size=16,
    )
    m = PWTPModernLLMv08(cfg, seed=11, ce_chunk_tokens=16)
    idx = torch.randint(0, cfg.vocab_size, (2, 16))
    tgt = torch.randint(0, cfg.vocab_size, (2, 16))

    with torch.enable_grad():
        loss_t = m.train_batch(idx, tgt, lr_scale=1.0)
        assert isinstance(loss_t, torch.Tensor) and not loss_t.requires_grad and float(loss_t.item()) > 0.0

    tensors = [m.tok_emb, m.lm_head_W, m.lm_G, m.norms]
    for grp in m._all_groups():
        tensors.extend([grp.W, grp.G, grp.M, grp.W_slow])
    for t in tensors:
        assert not t.requires_grad and t.grad is None
    print("[PASS] Test 2: Strict 0-autograd verified on all v0.8.0 3D stacks even inside torch.enable_grad()")


def test_3_exact_credit_algebra_tied_and_untied() -> None:
    for n_kv_heads, tie in [(4, True), (2, False)]:
        cfg = ModernLLMConfig(
            vocab_size=192, seq_len=20, d_model=64, n_heads=4, n_kv_heads=n_kv_heads,
            d_ff=128, n_layers=2, tie_embeddings=tie, group_size=16,
        )
        shared = make_shared_modern_llm_init(cfg, seed=99)
        m_pt = TorchModernLLM(cfg, seed=99, shared_init=shared)
        m_v8 = PWTPModernLLMv08(cfg, seed=99, shared_init=shared, ce_chunk_tokens=13)

        with torch.no_grad():
            m_v8.lm_G.copy_(m_v8.lm_head_W)
            for grp in m_v8._all_groups():
                grp.G.copy_(grp.W)
                grp.sync_views()

        idx = torch.randint(0, cfg.vocab_size, (3, 20), generator=torch.Generator().manual_seed(5))
        tgt = torch.randint(0, cfg.vocab_size, (3, 20), generator=torch.Generator().manual_seed(6))

        loss_pt = F.cross_entropy(m_pt(idx).view(-1, cfg.vocab_size), tgt.view(-1))
        loss_pt.backward()

        loss_v8, upd = m_v8.compute_local_updates(idx, tgt, need_sketches=False)
        assert abs(float(loss_pt.item()) - float(loss_v8.item())) < 1e-6
        assert float((m_pt.tok_emb.weight.grad - upd["g_tok"]).abs().max().item()) < 1e-5
        if not tie:
            assert float((m_pt.lm_head.weight.grad - upd["g_lm"]).abs().max().item()) < 1e-5
        for l, blk_pt in enumerate(m_pt.blocks):
            assert float((blk_pt.o.weight.grad - upd["gW_o"][l]).abs().max().item()) < 1e-5
            assert float((blk_pt.d.weight.grad - upd["gW_d"][l]).abs().max().item()) < 1e-5
            assert float((blk_pt.g.weight.grad - upd["gW_gu"][2 * l]).abs().max().item()) < 1e-5
    print("[PASS] Test 3: Exact 0-BP credit algebra (< 1e-5 vs autograd for tied zero-copy & untied GQA)")


def test_4_adaptive_lambda_locks_zipf_lm_head_and_125m_cos_cap() -> None:
    """Verify Adaptive-Lambda Group-GN pins Zipf-spiked lm_head near 0.945 (never sinking to 0.80!)
    AND strictly enforces cos_max <= 0.965 < 0.975 across 33.5M, 64.3M, AND 125M GPT-2 Small widths!"""
    for label, d_model, n_h, d_ff in [
        ("33.5M", 384, 6, 1024),
        ("64.3M", 512, 8, 1408),
        ("125M ", 768, 12, 2048),
    ]:
        cfg = ModernLLMConfig(
            vocab_size=512, seq_len=16, d_model=d_model, n_heads=n_h, n_kv_heads=n_h,
            d_ff=d_ff, n_layers=1, tie_embeddings=True, group_size=128,
        )
        m = PWTPModernLLMv08(cfg, seed=42, cos_target=0.945, cos_cap=0.960, cos_target_lm=0.945)
        ci0 = m.mean_credit_cosine()
        assert 0.930 <= ci0["blocks_mean"] <= 0.960, f"{label} init blocks_mean={ci0}"
        assert ci0["all_max"] <= 0.965, f"{label} init all_max > 0.965: {ci0}"

        # Inject severe Zipf rank-2 spike into lm_head + hidden rank spike and refresh!
        gen = torch.Generator().manual_seed(777)
        with torch.no_grad():
            m.lm_head_W.add_((torch.randn(512, 2, generator=gen) * 0.4) @ (torch.randn(2, d_model, generator=gen) * 0.4))
            m.grp_qkv.W.add_((torch.randn(3, d_model, 2, generator=gen) * 0.25) @ (torch.randn(3, 2, d_model, generator=gen) * 0.25))
            m.refresh_all_credit(exact=True)
        ci1 = m.mean_credit_cosine()
        assert 0.920 <= ci1["lm_head"] <= 0.965, f"{label} Zipf lm_head drifted: {ci1}"
        assert ci1["all_max"] <= 0.965, f"{label} post-spike all_max > 0.965: {ci1}"
        print(f"  [{label} Adaptive-lam] init={ci0['blocks_mean']:.4f} (max={ci0['all_max']:.4f}) | post-Zipf lm={ci1['lm_head']:.4f}, blocks={ci1['blocks_mean']:.4f} (max={ci1['all_max']:.4f})")
    print("[PASS] Test 4: Adaptive-Lambda locks Zipf lm_head & 33.5M/64.3M/125M strictly inside [0.92, 0.965]")


def test_5_minimax_polar_express_beats_jordan_3ns() -> None:
    gen = torch.Generator().manual_seed(314)
    U, _ = torch.linalg.qr(torch.randn(128, 128, generator=gen))
    V, _ = torch.linalg.qr(torch.randn(256, 128, generator=gen))
    s = torch.logspace(0, -1.7, 128)  # cond = 50
    M = ((U * s) @ V.T).unsqueeze(0).expand(3, -1, -1).contiguous()
    polar_true = U @ V.T

    out_j3 = polar_express_gpu_batched_optimal(M, mode="jordan_3ns", use_fp16=False)[0]
    out_p3 = polar_express_gpu_batched_optimal(M, mode="pe_3ns", use_fp16=False)[0]
    out_p4 = polar_express_gpu_batched_optimal(M, mode="pe_4ns", use_fp16=False)[0]

    def _cos(X):
        return float((X * polar_true).sum() / (X.norm() * polar_true.norm()))

    c_j3, c_p3, c_p4 = _cos(out_j3), _cos(out_p3), _cos(out_p4)
    assert c_p4 > c_p3 > c_j3, f"Expected pe_4ns > pe_3ns > jordan_3ns: {c_p4}, {c_p3}, {c_j3}"
    assert c_p4 > 0.985, f"Expected pe_4ns > 0.985 at cond=50: {c_p4}"
    print(f"[PASS] Test 5: Minimax Polar Express on cond=50: jordan_3ns={c_j3:.5f} < pe_3ns={c_p3:.5f} < pe_4ns={c_p4:.5f}")


def test_6_convergence_and_cos_cap_under_training() -> None:
    cfg = ModernLLMConfig(
        vocab_size=64, seq_len=16, d_model=64, n_heads=4, n_kv_heads=4,
        d_ff=128, n_layers=3, group_size=16,
    )
    m = PWTPModernLLMv08(
        cfg, seed=7, lr=0.02, lr_embed=0.005, polar_mode="pe_4ns",
        cos_target=0.940, cos_cap=0.955, inv_refresh=3, chol_refresh=9, lookahead_k=5,
    )
    base = torch.arange(17) % cfg.vocab_size
    idx = torch.stack([(base[:-1] + s) % cfg.vocab_size for s in range(8)], dim=0)
    tgt = torch.stack([(base[1:] + s) % cfg.vocab_size for s in range(8)], dim=0)

    l0, _ = m.eval_loss(idx, tgt)
    max_cos = 0.0
    for st in range(1, 51):
        m.train_batch(idx, tgt, lr_scale=warmup_cosine_scale(st, 50, warmup_steps=5))
        if st % 10 == 0:
            max_cos = max(max_cos, m.mean_credit_cosine()["all_max"])
    l1, acc1 = m.eval_loss(idx, tgt)
    ci_end = m.mean_credit_cosine()
    assert l1 < 0.66, f"Expected v0.8.0 pe_4ns to beat v0.6.2 (0.677): got {l1:.4f}"
    assert max_cos <= 0.970 and ci_end["blocks_max"] <= 0.960, f"Cos cap breached: max={max_cos}, end={ci_end}"
    print(f"[PASS] Test 6: 50-step pe_4ns + Adaptive-lam convergence ({l0:.3f} -> {l1:.4f} < v0.6.2 0.677, acc={acc1*100:.1f}%, blocks_max={ci_end['blocks_max']:.4f}, all_max={max_cos:.4f})")


def test_7_dataparallel_2gpu_v08_exact_equivalence() -> None:
    cfg = ModernLLMConfig(
        vocab_size=128, seq_len=16, d_model=64, n_heads=4, n_kv_heads=4,
        d_ff=128, n_layers=2, tie_embeddings=True, group_size=16,
    )
    sh = make_shared_modern_llm_init(cfg, seed=55)
    common = dict(
        seed=55, lr=0.015, lr_embed=0.002, use_woodbury=False,
        inv_refresh=2, chol_refresh=4, lookahead_k=3, adaptive_refresh=False,
        ce_chunk_tokens=16, shared_init=sh,
    )
    m_single = PWTPModernLLMv08(cfg, **common)
    m_dp_base = PWTPModernLLMv08(cfg, **common)
    dp = DataParallelPWTP2GPUv08(m_dp_base, secondary_device="cpu")

    rng = torch.Generator().manual_seed(19)
    for st in range(1, 5):
        idx = torch.randint(0, cfg.vocab_size, (4, 16), generator=rng)
        tgt = torch.randint(0, cfg.vocab_size, (4, 16), generator=rng)
        ls = float(m_single.train_batch(idx, tgt, lr_scale=1.0).item())
        ld = float(dp.train_batch(idx, tgt, lr_scale=1.0).item())
        assert abs(ls - ld) < 1e-5, f"Step {st} loss mismatch: {ls} vs {ld}"
    dp.close()

    w_diff = max(
        float((m_single.tok_emb - m_dp_base.tok_emb).abs().max().item()),
        float((m_single.grp_qkv.W - m_dp_base.grp_qkv.W).abs().max().item()),
        float((m_single.grp_d.W - m_dp_base.grp_d.W).abs().max().item()),
    )
    assert w_diff < 1e-5, f"DP v0.8 mismatch: w={w_diff}"
    print(f"[PASS] Test 7: DataParallelPWTP2GPUv08 4-step exact parity (w_diff={w_diff:.2e})")


if __name__ == "__main__":
    test_1_exact_forward_parity_mha_and_gqa()
    test_2_strict_zero_autograd_even_under_enable_grad()
    test_3_exact_credit_algebra_tied_and_untied()
    test_4_adaptive_lambda_locks_zipf_lm_head_and_125m_cos_cap()
    test_5_minimax_polar_express_beats_jordan_3ns()
    test_6_convergence_and_cos_cap_under_training()
    test_7_dataparallel_2gpu_v08_exact_equivalence()
    print("\nALL 7 PWTP-LLM v0.8.0 APEX-GPU MATHEMATICAL & PARITY TESTS PASSED!")
