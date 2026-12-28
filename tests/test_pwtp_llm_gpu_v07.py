"""Strict mathematical, 0-autograd, trajectory-parity & INT8 unit tests for `src/wtp/pwtp_llm_gpu_v07.py`."""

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
    PWTPModernLLM,
    TorchModernLLM,
    make_shared_modern_llm_init,
    warmup_cosine_scale,
)
from wtp.pwtp_llm_gpu_v07 import (
    DataParallelPWTP2GPUv07,
    PWTPModernLLMv07,
    int8_credit_matmul,
    quantize_int8_per_col,
)


def test_1_exact_forward_parity_vs_torch_and_v062() -> None:
    for n_kv_heads, tie in [(4, True), (2, False)]:
        cfg = ModernLLMConfig(
            vocab_size=256, seq_len=32, d_model=64, n_heads=4, n_kv_heads=n_kv_heads,
            d_ff=128, n_layers=3, tie_embeddings=tie, group_size=16,
        )
        shared = make_shared_modern_llm_init(cfg, seed=42)
        m_pt = TorchModernLLM(cfg, seed=42, shared_init=shared)
        m_v6 = PWTPModernLLM(cfg, seed=42, shared_init=shared, ce_chunk_tokens=16)
        m_v7 = PWTPModernLLMv07(cfg, seed=42, shared_init=shared, ce_chunk_tokens=16, use_triton=False)

        assert m_v7.param_count() == m_pt.param_count() == m_v6.param_count()
        idx = torch.randint(0, cfg.vocab_size, (3, 24), generator=torch.Generator().manual_seed(7))
        with torch.no_grad():
            y_pt = m_pt(idx)
            y_v6 = m_v6.forward(idx)
            y_v7 = m_v7.forward(idx)
        d_pt = float((y_pt - y_v7).abs().max().item())
        d_v6 = float((y_v6 - y_v7).abs().max().item())
        assert d_pt < 1e-5 and d_v6 < 1e-5, f"Forward parity failed (kv={n_kv_heads}, tie={tie}): pt={d_pt}, v6={d_v6}"
    print("[PASS] Test 1: Exact forward parity (< 1e-5) vs BOTH TorchModernLLM and PWTP v0.6.2 (MHA/GQA, tied/untied)")


def test_2_strict_zero_autograd_even_under_enable_grad() -> None:
    cfg = ModernLLMConfig(
        vocab_size=128, seq_len=16, d_model=64, n_heads=4, n_kv_heads=2,
        d_ff=128, n_layers=2, tie_embeddings=False, group_size=16,
    )
    m = PWTPModernLLMv07(cfg, seed=11, ce_chunk_tokens=16)
    idx = torch.randint(0, cfg.vocab_size, (2, 16))
    tgt = torch.randint(0, cfg.vocab_size, (2, 16))

    with torch.enable_grad():
        loss_t = m.train_batch(idx, tgt, lr_scale=1.0)
        assert isinstance(loss_t, torch.Tensor) and not loss_t.requires_grad and float(loss_t.item()) > 0.0

    tensors = [m.tok_emb, m.lm_head_W, m.lm_G, m.norms]
    for grp in m._all_groups():
        tensors.extend([grp.W, grp.G, grp.M, grp.W_slow])
    for t in tensors:
        assert not t.requires_grad, "Found tensor with requires_grad=True!"
        assert t.grad is None, "Found non-None .grad!"
    print("[PASS] Test 2: Strict 0-autograd verified on all 3D stacks & GPU scalar loss even inside torch.enable_grad()")


def test_3_exact_credit_algebra_vs_autograd() -> None:
    """Temporarily set G=W strictly inside this unit test to prove 0-BP RoPE/RMSNorm/SwiGLU/GQA
    credit formulas match PyTorch autograd to < 1e-5."""
    for n_kv_heads in (4, 2):
        cfg = ModernLLMConfig(
            vocab_size=192, seq_len=20, d_model=64, n_heads=4, n_kv_heads=n_kv_heads,
            d_ff=128, n_layers=2, tie_embeddings=True, group_size=16,
        )
        shared = make_shared_modern_llm_init(cfg, seed=99)
        m_pt = TorchModernLLM(cfg, seed=99, shared_init=shared)
        m_v7 = PWTPModernLLMv07(cfg, seed=99, shared_init=shared, ce_chunk_tokens=13)

        ci = m_v7.mean_credit_cosine()
        assert 0.80 < ci["blocks_mean"] < 0.96, f"Unexpected Group-GN cos: {ci}"

        with torch.no_grad():
            m_v7.lm_G.copy_(m_v7.lm_head_W)
            for grp in m_v7._all_groups():
                grp.G.copy_(grp.W)
                grp.sync_views()

        idx = torch.randint(0, cfg.vocab_size, (3, 20), generator=torch.Generator().manual_seed(5))
        tgt = torch.randint(0, cfg.vocab_size, (3, 20), generator=torch.Generator().manual_seed(6))

        loss_pt = F.cross_entropy(m_pt(idx).view(-1, cfg.vocab_size), tgt.view(-1))
        loss_pt.backward()

        loss_v7, upd = m_v7.compute_local_updates(idx, tgt, need_sketches=False)
        assert abs(float(loss_pt.item()) - float(loss_v7.item())) < 1e-6

        assert float((m_pt.tok_emb.weight.grad - upd["g_tok"]).abs().max().item()) < 1e-5
        L = cfg.n_layers
        assert float((m_pt.norm_f.weight.grad - upd["g_norms"][2 * L]).abs().max().item()) < 1e-5

        for l, blk_pt in enumerate(m_pt.blocks):
            assert float((blk_pt.norm1.weight.grad - upd["g_norms"][l]).abs().max().item()) < 1e-5
            assert float((blk_pt.norm2.weight.grad - upd["g_norms"][L + l]).abs().max().item()) < 1e-5
            assert float((blk_pt.o.weight.grad - upd["gW_o"][l]).abs().max().item()) < 1e-5
            assert float((blk_pt.g.weight.grad - upd["gW_gu"][2 * l]).abs().max().item()) < 1e-5
            assert float((blk_pt.u.weight.grad - upd["gW_gu"][2 * l + 1]).abs().max().item()) < 1e-5
            assert float((blk_pt.d.weight.grad - upd["gW_d"][l]).abs().max().item()) < 1e-5
            if m_v7.is_mha:
                assert float((blk_pt.q.weight.grad - upd["gW_qkv"][3 * l]).abs().max().item()) < 1e-5
                assert float((blk_pt.k.weight.grad - upd["gW_qkv"][3 * l + 1]).abs().max().item()) < 1e-5
                assert float((blk_pt.v.weight.grad - upd["gW_qkv"][3 * l + 2]).abs().max().item()) < 1e-5
            else:
                assert float((blk_pt.q.weight.grad - upd["gW_qkv"][l]).abs().max().item()) < 1e-5
                assert float((blk_pt.k.weight.grad - upd["gW_kv"][2 * l]).abs().max().item()) < 1e-5
                assert float((blk_pt.v.weight.grad - upd["gW_kv"][2 * l + 1]).abs().max().item()) < 1e-5
    print("[PASS] Test 3: Exact 0-BP credit algebra (< 1e-5 vs autograd across MHA & GQA 3D stacks)")


def test_4_exact_multistep_trajectory_parity_vs_v062() -> None:
    """Run 12 steps with Woodbury, 3NS Polar Express, Lookahead, HS & exact refresh on BOTH
    `PWTPModernLLM v0.6.2` and `PWTPModernLLMv07` (`adaptive_refresh=False`) and assert
    < 1e-4 trajectory parity across losses, weights, and credit cosines!"""
    for n_kv_heads in (4, 2):
        cfg = ModernLLMConfig(
            vocab_size=128, seq_len=16, d_model=64, n_heads=4, n_kv_heads=n_kv_heads,
            d_ff=128, n_layers=2, tie_embeddings=True, group_size=16,
        )
        shared = make_shared_modern_llm_init(cfg, seed=77)
        common = dict(
            seed=77, lr=0.015, lr_embed=0.002, momentum=0.95, weight_decay=0.01,
            rank=16, lam_woodbury=1.0, lam_gn=0.30, lam_gn_lm=0.35,
            use_woodbury=True, sketch_every=4, inv_refresh=3, chol_refresh=6,
            lookahead_k=4, lookahead_alpha=0.5, ce_chunk_tokens=16, shared_init=shared,
        )
        m_v6 = PWTPModernLLM(cfg, polar_mode="jordan_3ns", **common)
        m_v7 = PWTPModernLLMv07(cfg, ns_iters=3, adaptive_refresh=False, **common)

        rng = torch.Generator().manual_seed(2026)
        max_loss_diff = 0.0
        for st in range(1, 13):
            idx = torch.randint(0, cfg.vocab_size, (4, 16), generator=rng)
            tgt = torch.randint(0, cfg.vocab_size, (4, 16), generator=rng)
            sc = warmup_cosine_scale(st, 20, warmup_steps=3)
            l6 = m_v6.train_batch(idx, tgt, lr_scale=sc)
            l7 = float(m_v7.train_batch(idx, tgt, lr_scale=sc).item())
            max_loss_diff = max(max_loss_diff, abs(l6 - l7))

        w_tok_diff = float((m_v6.tok_emb - m_v7.tok_emb).abs().max().item())
        w_d_diff = max(float((m_v6.blocks[l]["d"].W - m_v7.grp_d.W[l]).abs().max().item()) for l in range(2))
        c6 = m_v6.mean_credit_cosine()
        c7 = m_v7.mean_credit_cosine()
        cos_diff = abs(c6["blocks_mean"] - c7["blocks_mean"]) + abs(c6["lm_head"] - c7["lm_head"])
        assert max_loss_diff < 1e-4, f"Loss trajectory diverged (kv={n_kv_heads}): {max_loss_diff}"
        assert w_tok_diff < 1e-4 and w_d_diff < 1e-4, f"Weight trajectory diverged: tok={w_tok_diff}, d={w_d_diff}"
        assert cos_diff < 1e-4, f"Credit cosine diverged: {c6} vs {c7}"
    print(f"[PASS] Test 4: 12-step trajectory parity vs v0.6.2 (loss_diff={max_loss_diff:.2e}, w_diff={w_d_diff:.2e}, cos_diff={cos_diff:.2e})")


def test_5_aspect_cos_cap_and_int8_credit_accuracy() -> None:
    cfg = ModernLLMConfig(
        vocab_size=256, seq_len=16, d_model=512, n_heads=8, n_kv_heads=8,
        d_ff=1408, n_layers=1, tie_embeddings=True, group_size=128,
    )
    m = PWTPModernLLMv07(cfg, seed=77, lam_gn=0.30, lam_gn_lm=0.35, use_int8_credit=True)
    ci = m.mean_credit_cosine()
    assert m.g_attn == 128 and m.g_down == 256
    assert ci["blocks_max"] < 0.960, f"64.3M cos cap exceeded: {ci}"

    # Verify per-column INT8 credit quantization + matmul preserves > 0.999 cosine vs exact FP32
    gen = torch.Generator().manual_seed(314)
    dY = torch.randn(64, 512, generator=gen) * 0.1
    G = m.grp_o.G[0]
    G_i8, G_sc = quantize_int8_per_col(G)
    ref = dY @ G
    approx = int8_credit_matmul(dY, G_i8, G_sc)
    cos_i8 = float((ref * approx).sum().item()) / (float(ref.norm().item() * approx.norm().item()) + 1e-12)
    rel_err = float((ref - approx).norm().item() / (ref.norm().item() + 1e-12))
    assert cos_i8 > 0.999 and rel_err < 0.02, f"INT8 credit inaccurate: cos={cos_i8}, rel={rel_err}"

    # Verify INT8 credit training step runs cleanly & stays strictly 0-autograd
    idx = torch.randint(0, cfg.vocab_size, (2, 16), generator=gen)
    tgt = torch.randint(0, cfg.vocab_size, (2, 16), generator=gen)
    lt = m.train_batch(idx, tgt, lr_scale=1.0)
    assert torch.isfinite(lt) and not lt.requires_grad
    print(f"[PASS] Test 5: 64.3M cos_max={ci['blocks_max']:.4f} (<0.960) | INT8 credit cos={cos_i8:.6f}, rel_err={rel_err:.4f}")


def test_6_dataparallel_2gpu_v07_exact_equivalence() -> None:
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
    m_single = PWTPModernLLMv07(cfg, **common)
    m_dp_base = PWTPModernLLMv07(cfg, **common)
    dp = DataParallelPWTP2GPUv07(m_dp_base, secondary_device="cpu")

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
    rep_diff = max(
        float((m_dp_base.grp_qkv.W_h - dp.m1.grp_qkv.W_h).abs().max().item()),
        float((m_dp_base.grp_qkv.G_h - dp.m1.grp_qkv.G_h).abs().max().item()),
    )
    assert w_diff < 1e-5 and rep_diff < 1e-6, f"DP v0.7 mismatch: w={w_diff}, rep={rep_diff}"
    print(f"[PASS] Test 6: DataParallelPWTP2GPUv07 4-step exact parity (w_diff={w_diff:.2e}, rep_diff={rep_diff:.2e})")


if __name__ == "__main__":
    test_1_exact_forward_parity_vs_torch_and_v062()
    test_2_strict_zero_autograd_even_under_enable_grad()
    test_3_exact_credit_algebra_vs_autograd()
    test_4_exact_multistep_trajectory_parity_vs_v062()
    test_5_aspect_cos_cap_and_int8_credit_accuracy()
    test_6_dataparallel_2gpu_v07_exact_equivalence()
    print("\nALL 6 PWTP-LLM v0.7.0 TURBO-GPU MATHEMATICAL & PARITY TESTS PASSED!")
