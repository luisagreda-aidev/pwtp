"""Strict mathematical & 0-autograd unit tests for `src/wtp/pwtp_llm_gpu.py` (v0.6)."""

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
    apply_rope,
    apply_rope_inverse,
    build_rope_cache,
    group_gn_cholesky,
    group_gn_hotelling_schultz,
    make_shared_modern_llm_init,
    warmup_cosine_scale,
)


def test_1_exact_forward_parity_mha_and_gqa() -> None:
    for n_kv_heads, tie in [(4, True), (2, False)]:
        cfg = ModernLLMConfig(
            vocab_size=256, seq_len=32, d_model=64, n_heads=4, n_kv_heads=n_kv_heads,
            d_ff=128, n_layers=3, tie_embeddings=tie, group_size=16,
        )
        shared = make_shared_modern_llm_init(cfg, seed=42)
        m_pt = TorchModernLLM(cfg, seed=42, shared_init=shared)
        m_pw = PWTPModernLLM(cfg, seed=42, shared_init=shared, ce_chunk_tokens=16)

        assert m_pt.param_count() == m_pw.param_count(), f"Param mismatch: {m_pt.param_count()} vs {m_pw.param_count()}"
        idx = torch.randint(0, cfg.vocab_size, (3, 24), generator=torch.Generator().manual_seed(7))
        with torch.no_grad():
            y_pt = m_pt(idx)
            y_pw = m_pw.forward(idx)
        max_diff = float((y_pt - y_pw).abs().max().item())
        assert max_diff < 1e-5, f"Forward parity failed (kv={n_kv_heads}, tie={tie}): max_diff={max_diff}"
    print("[PASS] Test 1: Exact forward parity (< 1e-5) for MHA/GQA & tied/untied embeddings")


def test_2_strict_zero_autograd_even_under_enable_grad() -> None:
    cfg = ModernLLMConfig(
        vocab_size=128, seq_len=16, d_model=64, n_heads=4, n_kv_heads=2,
        d_ff=128, n_layers=2, tie_embeddings=True, group_size=16,
    )
    m = PWTPModernLLM(cfg, seed=11, ce_chunk_tokens=16)
    idx = torch.randint(0, cfg.vocab_size, (2, 16))
    tgt = torch.randint(0, cfg.vocab_size, (2, 16))

    with torch.enable_grad():
        loss = m.train_batch(idx, tgt, lr_scale=1.0)
        assert isinstance(loss, float) and loss > 0.0

    # Verify every single tensor has requires_grad=False and grad is None
    tensors = [m.tok_emb, m.norm_f, m.lm_head_W]
    for blk in m.blocks:
        tensors.extend([blk["norm1"], blk["norm2"]])
        for k in ("q", "k", "v", "o", "g", "u", "d"):
            tensors.extend([blk[k].W, blk[k].G])
    for t in tensors:
        assert not t.requires_grad, "Found tensor with requires_grad=True!"
        assert t.grad is None, "Found non-None .grad!"
    print("[PASS] Test 2: Strict 0-autograd verified even inside torch.enable_grad()")


def test_3_exact_credit_algebra_rope_rmsnorm_swiglu_gqa() -> None:
    """Temporarily set G=W ONLY inside this unit test to prove 0-BP local credit formulas
    (RoPE inverse, Pre-RMSNorm, SwiGLU, GQA, chunked CE) have ZERO algebraic/sign bugs (< 1e-5 vs autograd),
    then verify true Group-GN maintains strict non-BP separation cos(W, G) < 0.96."""
    cfg = ModernLLMConfig(
        vocab_size=192, seq_len=20, d_model=64, n_heads=4, n_kv_heads=2,
        d_ff=128, n_layers=2, tie_embeddings=True, group_size=16,
    )
    shared = make_shared_modern_llm_init(cfg, seed=99)
    m_pt = TorchModernLLM(cfg, seed=99, shared_init=shared)
    m_pw = PWTPModernLLM(cfg, seed=99, shared_init=shared, ce_chunk_tokens=13)

    # First verify true Group-GN separation
    cos_info = m_pw.mean_credit_cosine()
    assert 0.80 < cos_info["blocks_mean"] < 0.96, f"Unexpected Group-GN cos: {cos_info}"

    # Verify RoPE orthogonality directly
    cos, sin = build_rope_cache(20, 16)
    x = torch.randn(2, 4, 20, 16)
    x_rt = apply_rope_inverse(apply_rope(x, cos, sin), cos, sin)
    assert float((x - x_rt).abs().max().item()) < 1e-6, "RoPE inverse not exact!"

    # Temporarily align G = W strictly for algebraic derivative verification
    with torch.no_grad():
        m_pw.lm_G.copy_(m_pw.lm_head_W)
        m_pw.lm_G_view = m_pw.lm_G
        for blk in m_pw.blocks:
            for k in ("q", "k", "v", "o", "g", "u", "d"):
                blk[k].G.copy_(blk[k].W)
                blk[k].G_view = blk[k].G
            m_pw._sync_block_fused_views(blk)

    idx = torch.randint(0, cfg.vocab_size, (3, 20), generator=torch.Generator().manual_seed(5))
    tgt = torch.randint(0, cfg.vocab_size, (3, 20), generator=torch.Generator().manual_seed(6))

    # PyTorch reference gradients
    logits = m_pt(idx)
    loss_pt = F.cross_entropy(logits.view(-1, cfg.vocab_size), tgt.view(-1))
    loss_pt.backward()

    # PWTP manual credit
    loss_pw, upd = m_pw.compute_local_updates(idx, tgt)
    assert abs(float(loss_pt.item()) - loss_pw) < 1e-6, f"Loss diff: {loss_pt.item()} vs {loss_pw}"

    max_err = float((m_pt.tok_emb.weight.grad - upd["g_tok"]).abs().max().item())
    assert max_err < 1e-5, f"tok_emb grad mismatch: {max_err}"
    assert float((m_pt.norm_f.weight.grad - upd["g_norm_f"]).abs().max().item()) < 1e-5

    for l_idx, blk_pt in enumerate(m_pt.blocks):
        bu = upd["blocks"][l_idx]
        assert float((blk_pt.norm1.weight.grad - bu["g_norm1"]).abs().max().item()) < 1e-5
        assert float((blk_pt.norm2.weight.grad - bu["g_norm2"]).abs().max().item()) < 1e-5
        for k in ("q", "k", "v", "o", "g", "u", "d"):
            g_pt = getattr(blk_pt, k).weight.grad
            g_pw = bu[k][0]
            diff = float((g_pt - g_pw).abs().max().item())
            assert diff < 1e-5, f"Block {l_idx}.{k} credit mismatch: {diff}"

    print(f"[PASS] Test 3: Exact 0-BP credit algebra (< 1e-5 across RoPE/RMSNorm/SwiGLU/GQA/ChunkCE) | Group-GN cos={cos_info['blocks_mean']:.4f}")


def test_4_chunked_ce_invariance() -> None:
    cfg = ModernLLMConfig(
        vocab_size=300, seq_len=16, d_model=64, n_heads=4, n_kv_heads=4,
        d_ff=128, n_layers=2, group_size=16,
    )
    shared = make_shared_modern_llm_init(cfg, seed=21)
    m_small = PWTPModernLLM(cfg, seed=21, shared_init=shared, ce_chunk_tokens=7)
    m_full = PWTPModernLLM(cfg, seed=21, shared_init=shared, ce_chunk_tokens=1024)
    idx = torch.randint(0, cfg.vocab_size, (3, 16), generator=torch.Generator().manual_seed(3))
    tgt = torch.randint(0, cfg.vocab_size, (3, 16), generator=torch.Generator().manual_seed(4))

    l1, u1 = m_small.compute_local_updates(idx, tgt)
    l2, u2 = m_full.compute_local_updates(idx, tgt)
    assert abs(l1 - l2) < 1e-6
    assert float((u1["g_tok"] - u2["g_tok"]).abs().max().item()) < 1e-6
    e1, a1 = m_small.eval_loss(idx, tgt)
    e2, a2 = m_full.eval_loss(idx, tgt)
    assert abs(e1 - e2) < 1e-6 and abs(a1 - a2) < 1e-9
    print("[PASS] Test 4: Chunked cross-entropy & lm_head exact invariance (< 1e-6)")


def test_5_hotelling_schultz_vs_cholesky() -> None:
    gen = torch.Generator().manual_seed(123)
    W = torch.randn(256, 128, generator=gen) * 0.05
    G0, P0 = group_gn_cholesky(W, group_size=64, axis="rows", lam_rel=0.75, return_inv=True)
    assert P0 is not None
    # Realistic single-step weight perturbation
    W1 = W + torch.randn(256, 128, generator=gen) * 0.002
    G_exact, P_exact = group_gn_cholesky(W1, group_size=64, axis="rows", lam_rel=0.75, return_inv=True)
    G_hs, P_hs = group_gn_hotelling_schultz(W1, P0, group_size=64, axis="rows", lam_rel=0.75)
    assert P_exact is not None
    rel_p = float(torch.linalg.norm(P_hs - P_exact).item() / (torch.linalg.norm(P_exact).item() + 1e-12))
    rel_g = float(torch.linalg.norm(G_hs - G_exact).item() / (torch.linalg.norm(G_exact).item() + 1e-12))
    assert rel_p < 5e-3 and rel_g < 5e-3, f"HS inaccuracy: rel_p={rel_p}, rel_g={rel_g}"
    print(f"[PASS] Test 5: Hotelling-Schultz O(d*g^2) tracks exact Cholesky (rel_P={rel_p:.2e}, rel_G={rel_g:.2e})")


def test_6_convergence_and_generation_smoke() -> None:
    cfg = ModernLLMConfig(
        vocab_size=64, seq_len=16, d_model=64, n_heads=4, n_kv_heads=4,
        d_ff=128, n_layers=3, group_size=16,
    )
    m = PWTPModernLLM(cfg, seed=7, lr=0.02, lr_embed=0.005, inv_refresh=3, chol_refresh=9, lookahead_k=5)
    # Learnable repeating modular pattern
    base = torch.arange(17) % cfg.vocab_size
    idx = torch.stack([(base[:-1] + s) % cfg.vocab_size for s in range(8)], dim=0)
    tgt = torch.stack([(base[1:] + s) % cfg.vocab_size for s in range(8)], dim=0)

    l0, _ = m.eval_loss(idx, tgt)
    for st in range(1, 51):
        m.train_batch(idx, tgt, lr_scale=warmup_cosine_scale(st, 50, warmup_steps=5))
    l1, acc1 = m.eval_loss(idx, tgt)
    cos_info = m.mean_credit_cosine()

    assert l1 < l0 * 0.25, f"Expected sharp loss drop: {l0:.3f} -> {l1:.3f}"
    assert cos_info["blocks_mean"] < 0.96, f"Credit drifted too close to W^T: {cos_info}"

    out = m.generate(idx[:1, :4], max_new_tokens=8, temperature=0.8, top_k=10)
    assert out.shape == (1, 12) and int(out.min().item()) >= 0 and int(out.max().item()) < cfg.vocab_size
    print(f"[PASS] Test 6: 50-step convergence ({l0:.3f} -> {l1:.3f}, acc={acc1*100:.1f}%, cos={cos_info['blocks_mean']:.4f}) & generate() OK")


if __name__ == "__main__":
    test_1_exact_forward_parity_mha_and_gqa()
    test_2_strict_zero_autograd_even_under_enable_grad()
    test_3_exact_credit_algebra_rope_rmsnorm_swiglu_gqa()
    test_4_chunked_ce_invariance()
    test_5_hotelling_schultz_vs_cholesky()
    test_6_convergence_and_generation_smoke()
    print("\nALL 6 PWTP-LLM v0.6 MATHEMATICAL & 0-AUTOGRAD TESTS PASSED!")
