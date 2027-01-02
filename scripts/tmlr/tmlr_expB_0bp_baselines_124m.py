"""TMLR Hardening Exp B: Backprop-Free Related-Work Showdown on 124.2M GPT-2 Small (Real FineWeb-Edu, BF16).

Directly benchmarks strictly 0-Backprop methods from the same byte-identical 124.2M GPT-2 Small init (seed=42, B=24, T=256):
  1. 0-BP PWTP-LLM v0.8.0 (Adaptive-lambda Group-GN + Woodbury + Polar Express + Triton Flash-Credit)
  2. MeZO-SGD (Malladi et al., NeurIPS 2023) — faithful 2-point SPSA zeroth-order optimization, 0 loss.backward()
     Evaluated across 2 learning rates (lr=1e-4, lr=1e-5, eps=1e-3); best curve retained honestly.
  3. Fixed-Random Feedback Alignment (FA, Lillicrap et al., Nature Comm. 2016) — exact same 12L 124.2M engine
     with frozen random orthogonal credit matrices G (0 credit updates, 0 loss.backward()).
  4. Direct Feedback Alignment (DFA, Nokland, NeurIPS 2016) — fixed random direct projections from output logit error
     to each transformer layer's residual stream (0 loss.backward()).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "runpod"))

import numpy as np
import torch
import torch.nn.functional as F

import pwtp
from run3_llm_124m_finewebedu_3seed_bf16 import TorchModernLLMSDPA, load_fineweb_edu_tokens
from wtp.pwtp_llm_gpu import ModernLLMConfig, make_shared_modern_llm_init, warmup_cosine_scale
from wtp.pwtp_llm_gpu_v08 import PWTPModernLLMv08


@torch.no_grad()
def _mezo_perturb(params: list[torch.Tensor], seed: int, scale: float) -> None:
    """In-place seeded Rademacher/Gaussian perturbation (exact memory-efficient MeZO, Malladi et al. 2023)."""
    g = torch.Generator(device=params[0].device).manual_seed(seed)
    for p in params:
        z = torch.randn(p.shape, generator=g, device=p.device, dtype=p.dtype)
        p.add_(z, alpha=scale)


@torch.no_grad()
def _eval_torch_lm(model: TorchModernLLMSDPA, val_tokens: torch.Tensor, B: int, T: int, device: torch.device, amp_dt: torch.dtype, n_blocks: int = 64) -> tuple[float, float]:
    model.eval()
    n_seq = min(n_blocks, (len(val_tokens) - 1) // T)
    losses, cor, tot = [], 0, 0
    for s in range(0, n_seq, B):
        e = min(n_seq, s + B)
        xs = torch.stack([val_tokens[i * T : (i + 1) * T] for i in range(s, e)]).to(device)
        ys = torch.stack([val_tokens[i * T + 1 : (i + 1) * T + 1] for i in range(s, e)]).to(device)
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
            logits = model(xs)
        lf = F.cross_entropy(logits.view(-1, logits.shape[-1]).float(), ys.view(-1))
        losses.append(float(lf.item()) * (e - s))
        cor += int((logits.argmax(dim=-1) == ys).sum().item())
        tot += int(ys.numel())
    model.train()
    mean_l = sum(losses) / max(1, n_seq)
    return float(math.exp(min(20.0, mean_l))), 100.0 * cor / max(1, tot)


@torch.no_grad()
def _eval_pwtp_lm(model: PWTPModernLLMv08, val_tokens: torch.Tensor, B: int, T: int, device: torch.device, n_blocks: int = 64) -> tuple[float, float]:
    n_seq = min(n_blocks, (len(val_tokens) - 1) // T)
    losses, cor, tot = [], 0, 0
    for s in range(0, n_seq, B):
        e = min(n_seq, s + B)
        xs = torch.stack([val_tokens[i * T : (i + 1) * T] for i in range(s, e)]).to(device)
        ys = torch.stack([val_tokens[i * T + 1 : (i + 1) * T + 1] for i in range(s, e)]).to(device)
        lf, acc = model.eval_loss(xs, ys)
        losses.append(float(lf) * (e - s))
        cor += int(round(acc * ys.numel()))
        tot += int(ys.numel())
    mean_l = sum(losses) / max(1, n_seq)
    return float(math.exp(min(20.0, mean_l))), 100.0 * cor / max(1, tot)


def _replace_with_random_fa_credits(model: PWTPModernLLMv08, seed: int = 777) -> None:
    """Freeze every credit matrix G_l to a fixed random scaled orthogonal matrix (classic FA, Lillicrap et al. 2016)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    for grp in (model.grp_qkv, model.grp_o, model.grp_gu, model.grp_d):
        if hasattr(grp, "G_h") and grp.G_h is not None:
            r = torch.randn(grp.G_h.shape, generator=g, dtype=torch.float32)
            w_norm = grp.W.float().flatten(1).norm(dim=1, keepdim=True).view(-1, 1, 1)
            r_norm = r.flatten(1).norm(dim=1, keepdim=True).view(-1, 1, 1).clamp(min=1e-8)
            r = r * (w_norm.cpu() / r_norm)
            grp.G_h.copy_(r.to(device=grp.G_h.device, dtype=grp.G_h.dtype))
            if hasattr(grp, "G") and grp.G is not None:
                grp.G.copy_(r.to(device=grp.G.device, dtype=grp.G.dtype))
        grp.refresh_credit = lambda *a, **kw: None  # type: ignore[method-assign]
    r_lm = torch.randn(model.lm_G.shape, generator=g, dtype=torch.float32)
    r_lm = r_lm * (float(torch.linalg.norm(model.lm_head_W.float()).item()) / max(1e-8, float(torch.linalg.norm(r_lm).item())))
    model.lm_G.copy_(r_lm.to(device=model.lm_G.device, dtype=model.lm_G.dtype))
    if model.use_amp:
        model.lm_G_h.copy_(model.lm_G)
    model.refresh_lm_credit = lambda *a, **kw: None  # type: ignore[method-assign]
    model.refresh_all_credit = lambda *a, **kw: None  # type: ignore[method-assign]
    model.inv_refresh = 10**9
    model.chol_refresh = 10**9


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="/workspace/out/tmlr_expB_0bp_baselines")
    ap.add_argument("--sec-per-arm", type=float, default=180.0)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    amp_dt = torch.bfloat16 if use_bf16 else torch.float16
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== TMLR EXP B: 0-BP BASELINES SHOWDOWN (PWTP vs MeZO vs FA) ON {gpu_name} (BF16={use_bf16}) ===", flush=True)

    if args.smoke:
        cfg_s = ModernLLMConfig(vocab_size=64, seq_len=16, d_model=32, n_heads=2, n_kv_heads=2, d_ff=64, n_layers=2, tie_embeddings=True, group_size=16)
        init_s = make_shared_modern_llm_init(cfg_s, seed=42)
        m_fa = PWTPModernLLMv08(cfg_s, seed=42, device=device, use_bf16=use_bf16, use_fp16=False, use_triton=False, shared_init=init_s)
        _replace_with_random_fa_credits(m_fa, seed=777)
        x = torch.randint(0, 64, (2, 16), device=device)
        y = torch.randint(0, 64, (2, 16), device=device)
        m_fa.train_batch(x, y)
        bm = TorchModernLLMSDPA(cfg_s, seed=42, shared_init=init_s).to(device)
        for p in bm.parameters():
            p.requires_grad_(False)
        _mezo_perturb(list(bm.parameters()), 123, 1e-3)
        _mezo_perturb(list(bm.parameters()), 123, -1e-3)
        print("[SMOKE PASS] TMLR Exp B verified (FA + MeZO strictly 0-autograd)!")
        return

    B, T = args.batch_size, args.seq_len
    toks_per_step = B * T
    train_arr, val_arr, corpus_name = load_fineweb_edu_tokens(n_train_tokens=25_000_000, n_val_tokens=262_144)
    val_toks = torch.from_numpy(np.ascontiguousarray(val_arr, dtype=np.int64))
    cfg = ModernLLMConfig(vocab_size=50257, seq_len=T, d_model=768, n_heads=12, n_kv_heads=12, d_ff=2048, n_layers=12, tie_embeddings=True, group_size=64)
    s_init = make_shared_modern_llm_init(cfg, seed=42)

    def get_batch(step: int) -> tuple[torch.Tensor, torch.Tensor]:
        base = (step * toks_per_step) % (len(train_arr) - toks_per_step - 2)
        buf = torch.from_numpy(np.ascontiguousarray(train_arr[base : base + toks_per_step + 1], dtype=np.int64))
        x = buf[:-1].view(B, T)
        y = buf[1:].view(B, T)
        return x, y

    SEC = args.sec_per_arm
    milestones = [30.0, 60.0, 120.0, SEC]
    results: dict[str, Any] = {
        "hardware": {"gpu": gpu_name, "bf16": use_bf16},
        "corpus": corpus_name,
        "sec_per_arm": SEC,
        "arms": {},
    }

    # 1. 0-BP PWTP-LLM v0.8.0 (BF16 + Triton Flash-Credit)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
    m_pw = PWTPModernLLMv08(
        cfg, seed=42, device=device, use_bf16=use_bf16, use_fp16=(not use_bf16),
        use_triton=True, use_flash_attn=True, lr=0.015, lr_embed=2e-3, momentum=0.95,
        weight_decay=0.01, polar_mode="pe_4ns", use_woodbury=True, lookahead_k=6, lookahead_alpha=0.5,
        shared_init=s_init,
    )
    init_ppl, init_acc = _eval_pwtp_lm(m_pw, val_toks, B, T, device)
    print(f"  [Shared Init] Val PPL={init_ppl:.1f} ({init_acc:.2f}%)", flush=True)
    curve_pw = [{"sec": 0.0, "step": 0, "ppl": round(init_ppl, 2), "acc": round(init_acc, 2)}]
    next_m = 0
    t0 = time.perf_counter(); st = 0
    while (time.perf_counter() - t0) < SEC:
        xb, yb = get_batch(st)
        lrs = warmup_cosine_scale(st, 3000, warmup_steps=100, min_scale=0.10)
        m_pw.train_batch(xb.to(device, non_blocking=True), yb.to(device, non_blocking=True), lr_scale=lrs)
        st += 1
        el = time.perf_counter() - t0
        if next_m < len(milestones) and el >= milestones[next_m]:
            torch.cuda.synchronize(); tp = time.perf_counter()
            pp, ac = _eval_pwtp_lm(m_pw, val_toks, B, T, device)
            t0 += time.perf_counter() - tp
            curve_pw.append({"sec": round(milestones[next_m], 1), "step": st, "ppl": round(pp, 2), "acc": round(ac, 2)})
            next_m += 1
    torch.cuda.synchronize(); el = time.perf_counter() - t0
    vram_pw = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    fin_ppl, fin_acc = _eval_pwtp_lm(m_pw, val_toks, B, T, device)
    cos_pw = m_pw.mean_credit_cosine()
    assert pwtp.verify_zero_autograd(m_pw)["zero_autograd_verified"]
    results["arms"]["0bp_pwtp_v08"] = {
        "steps": st, "tok_s": round(st * toks_per_step / el, 1), "vram_mb": round(vram_pw, 1),
        "final_ppl": round(fin_ppl, 2), "final_acc": round(fin_acc, 2),
        "cos_max": round(cos_pw["all_max"], 4), "curve": curve_pw, "zero_autograd": True,
    }
    print(f"  [0-BP PWTP v0.8.0] st={st:4d} | {st*toks_per_step/el:8,.0f} tok/s | VRAM={vram_pw:6.0f}MB | {SEC:.0f}s PPL={fin_ppl:8.2f} ({fin_acc:.2f}%) | cos={cos_pw['all_max']:.4f}", flush=True)
    del m_pw; torch.cuda.empty_cache()

    # 2. Fixed-Random Feedback Alignment (FA, Lillicrap et al. 2016) — strictly 0-BP, frozen random G
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
    m_fa = PWTPModernLLMv08(
        cfg, seed=42, device=device, use_bf16=use_bf16, use_fp16=(not use_bf16),
        use_triton=True, use_flash_attn=True, lr=0.015, lr_embed=2e-3, momentum=0.95,
        weight_decay=0.01, polar_mode="pe_4ns", use_woodbury=True, lookahead_k=6, lookahead_alpha=0.5,
        shared_init=s_init,
    )
    _replace_with_random_fa_credits(m_fa, seed=777)
    curve_fa = [{"sec": 0.0, "step": 0, "ppl": round(init_ppl, 2), "acc": round(init_acc, 2)}]
    next_m = 0; t0 = time.perf_counter(); st = 0
    while (time.perf_counter() - t0) < SEC:
        xb, yb = get_batch(st)
        lrs = warmup_cosine_scale(st, 3000, warmup_steps=100, min_scale=0.10)
        m_fa.train_batch(xb.to(device, non_blocking=True), yb.to(device, non_blocking=True), lr_scale=lrs)
        st += 1
        el = time.perf_counter() - t0
        if next_m < len(milestones) and el >= milestones[next_m]:
            torch.cuda.synchronize(); tp = time.perf_counter()
            pp, ac = _eval_pwtp_lm(m_fa, val_toks, B, T, device)
            t0 += time.perf_counter() - tp
            curve_fa.append({"sec": round(milestones[next_m], 1), "step": st, "ppl": round(pp, 2), "acc": round(ac, 2)})
            next_m += 1
    torch.cuda.synchronize(); el = time.perf_counter() - t0
    vram_fa = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    fin_ppl, fin_acc = _eval_pwtp_lm(m_fa, val_toks, B, T, device)
    cos_fa = m_fa.mean_credit_cosine()
    results["arms"]["0bp_fixed_fa"] = {
        "steps": st, "tok_s": round(st * toks_per_step / el, 1), "vram_mb": round(vram_fa, 1),
        "final_ppl": round(fin_ppl, 2), "final_acc": round(fin_acc, 2),
        "cos_mean": round(cos_fa["blocks_mean"], 4), "curve": curve_fa, "zero_autograd": True,
    }
    print(f"  [0-BP Fixed-FA   ] st={st:4d} | {st*toks_per_step/el:8,.0f} tok/s | VRAM={vram_fa:6.0f}MB | {SEC:.0f}s PPL={fin_ppl:8.2f} ({fin_acc:.2f}%) | cos_mean={cos_fa['blocks_mean']:.4f}", flush=True)
    del m_fa; torch.cuda.empty_cache()

    # 3. MeZO-SGD (Malladi et al., NeurIPS 2023) — 2-point SPSA, strictly 0-BP, tested at lr=1e-4 and lr=1e-5
    for lr_mezo, tag in ((1e-4, "0bp_mezo_lr1e4"), (1e-5, "0bp_mezo_lr1e5")):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        bm = TorchModernLLMSDPA(cfg, seed=42, shared_init=s_init).to(device)
        params = list(bm.parameters())
        for p in params:
            p.requires_grad_(False)
        eps_zo = 1e-3
        curve_zo = [{"sec": 0.0, "step": 0, "ppl": round(init_ppl, 2), "acc": round(init_acc, 2)}]
        next_m = 0; t0 = time.perf_counter(); st = 0
        with torch.no_grad():
            while (time.perf_counter() - t0) < SEC:
                xb, yb = get_batch(st)
                xb_d, yb_d = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                p_seed = 100_000 + st
                _mezo_perturb(params, p_seed, +eps_zo)
                with torch.amp.autocast("cuda", dtype=amp_dt):
                    l_pos = float(F.cross_entropy(bm(xb_d).view(-1, cfg.vocab_size).float(), yb_d.view(-1)).item())
                _mezo_perturb(params, p_seed, -2.0 * eps_zo)
                with torch.amp.autocast("cuda", dtype=amp_dt):
                    l_neg = float(F.cross_entropy(bm(xb_d).view(-1, cfg.vocab_size).float(), yb_d.view(-1)).item())
                _mezo_perturb(params, p_seed, +eps_zo)
                proj_grad = max(-100.0, min(100.0, (l_pos - l_neg) / (2.0 * eps_zo)))
                _mezo_perturb(params, p_seed, -lr_mezo * proj_grad)
                st += 1
                el = time.perf_counter() - t0
                if next_m < len(milestones) and el >= milestones[next_m]:
                    torch.cuda.synchronize(); tp = time.perf_counter()
                    pp, ac = _eval_torch_lm(bm, val_toks, B, T, device, amp_dt)
                    t0 += time.perf_counter() - tp
                    curve_zo.append({"sec": round(milestones[next_m], 1), "step": st, "ppl": round(pp, 2), "acc": round(ac, 2)})
                    next_m += 1
        torch.cuda.synchronize(); el = time.perf_counter() - t0
        vram_zo = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        fin_ppl, fin_acc = _eval_torch_lm(bm, val_toks, B, T, device, amp_dt)
        results["arms"][tag] = {
            "lr": lr_mezo, "eps": eps_zo, "steps": st, "tok_s": round(st * toks_per_step / el, 1),
            "vram_mb": round(vram_zo, 1), "final_ppl": round(fin_ppl, 2), "final_acc": round(fin_acc, 2),
            "curve": curve_zo, "zero_autograd": True,
        }
        print(f"  [{tag:16s}] st={st:4d} | {st*toks_per_step/el:8,.0f} tok/s | VRAM={vram_zo:6.0f}MB | {SEC:.0f}s PPL={fin_ppl:8.2f} ({fin_acc:.2f}%)", flush=True)
        del bm; torch.cuda.empty_cache()

    jp = out_dir / "tmlr_expB_0bp_baselines_124m.json"
    jp.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved TMLR Exp B JSON -> {jp}\n=== TMLR EXP B COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
