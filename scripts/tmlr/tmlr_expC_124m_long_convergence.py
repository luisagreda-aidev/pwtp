"""TMLR Hardening Exp C: Long-Horizon 124.2M GPT-2 Small FineWeb-Edu Convergence (~120M+ Real Tokens, BF16).

Closes the #1 LLM reviewer question: "Does 0-BP PWTP keep converging cleanly past 5 minutes down to low-PPL fluent text?"
  - Real `HuggingFaceFW/fineweb-edu (sample-10BT)`: 160,000,000 1-epoch zero-repetition train tokens + 524,288 val tokens (128 blocks).
  - Exact wall-clock-synchronized WarmupCosine LR schedule across ALL 3 arms (`progress = elapsed_s / SEC`, warmup 5%, min_scale 0.10)
    from byte-identical `seed=42` init (`B=24, T=256 = 6,144 tok/step`, `2,100 s = 35 min/arm` -> ~122M tokens for 0-BP PWTP!).
  - Dense wall-clock curves every 300s (`300, 600, 900, 1200, 1500, 1800, 2100 s`) + matched-token milestones (`15M, 30M, 60M, 90M` tok).
  - Paired blockwise bootstrap 95% CIs (`n=128` blocks) + downloadable `pwtp_llm_124m_finewebedu_120m_0bp.pt` + 5 fluent completions!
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
from run3_llm_124m_finewebedu_3seed_bf16 import (
    BatchedMuonLLMOptimizer,
    LookaheadAdamWWrapper,
    TorchModernLLMSDPA,
    load_fineweb_edu_tokens,
    paired_blockwise_bootstrap_ppl,
)
from wtp.pwtp_llm_gpu import ModernLLMConfig, make_shared_modern_llm_init
from wtp.pwtp_llm_gpu_v08 import PWTPModernLLMv08


def wallclock_cosine_scale(elapsed_s: float, total_s: float, warmup_frac: float = 0.05, min_scale: float = 0.10) -> float:
    p = max(0.0, min(1.0, elapsed_s / max(1e-6, total_s)))
    if p < warmup_frac:
        return max(0.02, p / max(1e-6, warmup_frac))
    q = (p - warmup_frac) / max(1e-6, 1.0 - warmup_frac)
    return min_scale + 0.5 * (1.0 - min_scale) * (1.0 + math.cos(math.pi * min(1.0, q)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="/workspace/out/tmlr_expC_124m_long_finewebedu")
    ap.add_argument("--sec-per-arm", type=float, default=2100.0)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--train-tokens", type=int, default=160_000_000)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    amp_dt = torch.bfloat16 if use_bf16 else torch.float16
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== TMLR EXP C: LONG-HORIZON 124.2M FINEWEB-EDU ({args.sec_per_arm:.0f}s/arm, BF16={use_bf16}) ON {gpu_name} ===", flush=True)

    if args.smoke:
        assert abs(wallclock_cosine_scale(0.0, 2100.0) - 0.02) < 1e-6
        assert abs(wallclock_cosine_scale(105.0, 2100.0) - 1.0) < 1e-4
        assert abs(wallclock_cosine_scale(2100.0, 2100.0) - 0.10) < 1e-4
        print("[SMOKE PASS] TMLR Exp C wallclock cosine schedule verified!")
        return

    B, T = args.batch_size, args.seq_len
    toks_per_step = B * T
    train_arr, val_arr, corpus_name = load_fineweb_edu_tokens(n_train_tokens=args.train_tokens, n_val_tokens=524_288)
    val_toks = torch.from_numpy(np.ascontiguousarray(val_arr, dtype=np.int64))
    cfg = ModernLLMConfig(vocab_size=50257, seq_len=T, d_model=768, n_heads=12, n_kv_heads=12, d_ff=2048, n_layers=12, tie_embeddings=True, group_size=64)
    s_init = make_shared_modern_llm_init(cfg, seed=42)

    val_blocks_x, val_blocks_y = [], []
    n_val_seq = (len(val_toks) - 1) // T
    n_val_blocks = min(128, n_val_seq // 16)
    for b_idx in range(n_val_blocks):
        s0 = b_idx * 16
        xs = torch.stack([val_toks[(s0 + i) * T : (s0 + i + 1) * T] for i in range(16)])
        ys = torch.stack([val_toks[(s0 + i) * T + 1 : (s0 + i + 1) * T + 1] for i in range(16)])
        val_blocks_x.append(xs)
        val_blocks_y.append(ys)

    @torch.no_grad()
    def eval_pwtp(model: PWTPModernLLMv08) -> tuple[list[float], float, float]:
        blks, cor, tot = [], 0, 0
        for bx, by in zip(val_blocks_x, val_blocks_y):
            lf, acc = model.eval_loss(bx.to(device, non_blocking=True), by.to(device, non_blocking=True))
            blks.append(float(lf))
            cor += int(round(acc * by.numel()))
            tot += int(by.numel())
        ml = float(np.mean(blks))
        return blks, float(math.exp(min(20.0, ml))), 100.0 * cor / max(1, tot)

    @torch.no_grad()
    def eval_bp(model: TorchModernLLMSDPA) -> tuple[list[float], float, float]:
        model.eval()
        blks, cor, tot = [], 0, 0
        for bx, by in zip(val_blocks_x, val_blocks_y):
            bxd, byd = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dt):
                logits = model(bxd)
            lf = float(F.cross_entropy(logits.view(-1, cfg.vocab_size).float(), byd.view(-1)).item())
            blks.append(lf)
            cor += int((logits.argmax(dim=-1) == byd).sum().item())
            tot += int(byd.numel())
        model.train()
        ml = float(np.mean(blks))
        return blks, float(math.exp(min(20.0, ml))), 100.0 * cor / max(1, tot)

    def get_batch(step: int) -> tuple[torch.Tensor, torch.Tensor]:
        base = (step * toks_per_step) % (len(train_arr) - toks_per_step - 2)
        buf = torch.from_numpy(np.ascontiguousarray(train_arr[base : base + toks_per_step + 1], dtype=np.int64))
        return buf[:-1].view(B, T), buf[1:].view(B, T)

    SEC = args.sec_per_arm
    time_marks = [300.0, 600.0, 900.0, 1200.0, 1500.0, 1800.0]
    tok_marks_m = [15, 30, 60, 90]
    tok_marks = [m * 1_000_000 for m in tok_marks_m]

    prompts = [
        "In modern physics, the conservation of energy states that",
        "Photosynthesis is the biological process by which plants convert",
        "The history of mathematics begins with ancient civilizations",
        "DNA replication is a fundamental cellular process in which",
        "During the Industrial Revolution, technological innovations transformed",
    ]

    arm_results: dict[str, Any] = {}
    final_blks: dict[str, list[float]] = {}
    tok90_blks: dict[str, list[float]] = {}

    # 1. 0-BP PWTP-LLM v0.8.0 (BF16 + Triton Flash-Credit)
    print(f"\n--- LONG ARM 1/3: 0-BP PWTP-LLM v0.8.0 ({SEC:.0f}s, wallclock-synced cosine) ---", flush=True)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
    m_pw = PWTPModernLLMv08(
        cfg, seed=42, device=device, use_bf16=use_bf16, use_fp16=(not use_bf16),
        use_triton=True, use_flash_attn=True, lr=0.015, lr_embed=2e-3, momentum=0.95,
        weight_decay=0.01, polar_mode="pe_4ns", use_woodbury=True, lookahead_k=6, lookahead_alpha=0.5,
        shared_init=s_init,
    )
    curve_t, curve_tok = [], {}
    nt, nk = 0, 0
    t0 = time.perf_counter(); st = 0
    while True:
        el = time.perf_counter() - t0
        if el >= SEC:
            break
        xb, yb = get_batch(st)
        lrs = wallclock_cosine_scale(el, SEC)
        m_pw.train_batch(xb.to(device, non_blocking=True), yb.to(device, non_blocking=True), lr_scale=lrs)
        st += 1
        toks_seen = st * toks_per_step
        el = time.perf_counter() - t0
        if nt < len(time_marks) and el >= time_marks[nt]:
            torch.cuda.synchronize(); tp = time.perf_counter()
            _, pp, ac = eval_pwtp(m_pw)
            cos = m_pw.mean_credit_cosine()
            t0 += time.perf_counter() - tp
            curve_t.append({"sec": time_marks[nt], "step": st, "tokens_m": round(toks_seen / 1e6, 2), "ppl": round(pp, 3), "acc": round(ac, 2), "cos_max": round(cos["all_max"], 4)})
            print(f"  [0-BP PWTP | t={time_marks[nt]:6.0f}s | {toks_seen/1e6:6.2f}M tok | st={st:5d}] PPL={pp:7.2f} ({ac:.2f}%) | cos_max={cos['all_max']:.4f}", flush=True)
            nt += 1
        if nk < len(tok_marks) and toks_seen >= tok_marks[nk]:
            torch.cuda.synchronize(); tp = time.perf_counter()
            bl, pp, ac = eval_pwtp(m_pw)
            t0 += time.perf_counter() - tp
            curve_tok[f"{tok_marks_m[nk]}M"] = {"step": st, "sec": round(el, 1), "ppl": round(pp, 3), "acc": round(ac, 2)}
            if tok_marks_m[nk] == 90:
                tok90_blks["pwtp"] = bl
            nk += 1
    torch.cuda.synchronize(); el = time.perf_counter() - t0
    vram_pw = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    f_bl, f_pp, f_ac = eval_pwtp(m_pw)
    cos = m_pw.mean_credit_cosine()
    assert pwtp.verify_zero_autograd(m_pw)["zero_autograd_verified"] and cos["all_max"] <= 0.975
    final_blks["pwtp"] = f_bl
    curve_t.append({"sec": round(el, 1), "step": st, "tokens_m": round(st * toks_per_step / 1e6, 2), "ppl": round(f_pp, 3), "acc": round(f_ac, 2), "cos_max": round(cos["all_max"], 4)})

    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    gens_pw = []
    for pr in prompts:
        ids = torch.tensor([enc.encode_ordinary(pr)], dtype=torch.long, device=device)
        out_ids = m_pw.generate(ids, max_new_tokens=80, temperature=0.75, top_k=40)[0].tolist()
        txt = enc.decode(out_ids)
        gens_pw.append({"prompt": pr, "completion": txt})
        print(f"    [0-BP Long Gen] {txt[:190].replace(chr(10), ' ')}...", flush=True)

    ckpt_p = out_dir / "pwtp_llm_124m_finewebedu_120m_0bp.pt"
    m_pw.save_checkpoint(ckpt_p, extra_meta={"hardware": gpu_name, "corpus": corpus_name, "tokens_seen": st * toks_per_step, "final_ppl": round(f_pp, 3), "final_acc": round(f_ac, 2), "cos_max": round(cos["all_max"], 4)})
    arm_results["pwtp"] = {
        "steps": st, "tokens_seen": st * toks_per_step, "wall_s": round(el, 2),
        "tok_s": round(st * toks_per_step / el, 1), "vram_mb": round(vram_pw, 1),
        "final_ppl": round(f_pp, 3), "final_acc": round(f_ac, 2),
        "cos_max": round(cos["all_max"], 4), "cos_lm": round(cos["lm_head"], 4),
        "curve_wallclock": curve_t, "curve_tokens": curve_tok,
        "sample_generations": gens_pw, "checkpoint": ckpt_p.name, "zero_autograd": True,
    }
    print(f"  => [0-BP PWTP FINAL] {st*toks_per_step/1e6:.2f}M tok | {st*toks_per_step/el:,.0f} tok/s | VRAM={vram_pw:.0f}MB | PPL={f_pp:.2f} ({f_ac:.2f}%) | cos={cos['all_max']:.4f}", flush=True)
    del m_pw; torch.cuda.empty_cache()

    # 2 & 3. Backprop Muon-5NS & Backprop AdamW (identical wallclock-synced cosine schedule!)
    for arm_key, label in (("muon", "BP-MUON-5NS"), ("adamw", "BP-ADAMW")):
        print(f"\n--- LONG ARM ({label}, {SEC:.0f}s, wallclock-synced cosine) ---", flush=True)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        bm = TorchModernLLMSDPA(cfg, seed=42, shared_init=s_init).to(device)
        if arm_key == "muon":
            opt = BatchedMuonLLMOptimizer(bm, lr_muon=0.015, lr_adam=2e-3, momentum=0.95, wd=0.01, la_k=6, la_alpha=0.5)
        else:
            opt = LookaheadAdamWWrapper(bm, lr=6e-4, wd=0.01, la_k=6, la_alpha=0.5)
        curve_t, curve_tok = [], {}
        nt, nk = 0, 0
        t0 = time.perf_counter(); st_b = 0
        while True:
            el = time.perf_counter() - t0
            if el >= SEC:
                break
            xb, yb = get_batch(st_b)
            xb_d, yb_d = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            lrs = wallclock_cosine_scale(el, SEC)
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=amp_dt):
                logits = bm(xb_d)
                loss = F.cross_entropy(logits.view(-1, cfg.vocab_size).float(), yb_d.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bm.parameters(), 1.0)
            opt.step(lr_scale=lrs)
            st_b += 1
            toks_seen = st_b * toks_per_step
            el = time.perf_counter() - t0
            if nt < len(time_marks) and el >= time_marks[nt]:
                torch.cuda.synchronize(); tp = time.perf_counter()
                _, pp, ac = eval_bp(bm)
                t0 += time.perf_counter() - tp
                curve_t.append({"sec": time_marks[nt], "step": st_b, "tokens_m": round(toks_seen / 1e6, 2), "ppl": round(pp, 3), "acc": round(ac, 2)})
                print(f"  [{label:11s} | t={time_marks[nt]:6.0f}s | {toks_seen/1e6:6.2f}M tok | st={st_b:5d}] PPL={pp:7.2f} ({ac:.2f}%)", flush=True)
                nt += 1
            if nk < len(tok_marks) and toks_seen >= tok_marks[nk]:
                torch.cuda.synchronize(); tp = time.perf_counter()
                bl, pp, ac = eval_bp(bm)
                t0 += time.perf_counter() - tp
                curve_tok[f"{tok_marks_m[nk]}M"] = {"step": st_b, "sec": round(el, 1), "ppl": round(pp, 3), "acc": round(ac, 2)}
                if tok_marks_m[nk] == 90:
                    tok90_blks[arm_key] = bl
                nk += 1
        torch.cuda.synchronize(); el = time.perf_counter() - t0
        vram_b = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        f_bl, f_pp, f_ac = eval_bp(bm)
        final_blks[arm_key] = f_bl
        curve_t.append({"sec": round(el, 1), "step": st_b, "tokens_m": round(st_b * toks_per_step / 1e6, 2), "ppl": round(f_pp, 3), "acc": round(f_ac, 2)})
        arm_results[arm_key] = {
            "steps": st_b, "tokens_seen": st_b * toks_per_step, "wall_s": round(el, 2),
            "tok_s": round(st_b * toks_per_step / el, 1), "vram_mb": round(vram_b, 1),
            "final_ppl": round(f_pp, 3), "final_acc": round(f_ac, 2),
            "curve_wallclock": curve_t, "curve_tokens": curve_tok,
        }
        print(f"  => [{label} FINAL] {st_b*toks_per_step/1e6:.2f}M tok | {st_b*toks_per_step/el:,.0f} tok/s | VRAM={vram_b:.0f}MB | PPL={f_pp:.2f} ({f_ac:.2f}%)", flush=True)
        del bm, opt; torch.cuda.empty_cache()

    paired = {
        "pwtp_vs_muon_final": paired_blockwise_bootstrap_ppl(final_blks["pwtp"], final_blks["muon"]),
        "pwtp_vs_adamw_final": paired_blockwise_bootstrap_ppl(final_blks["pwtp"], final_blks["adamw"]),
    }
    if "pwtp" in tok90_blks and "muon" in tok90_blks:
        paired["pwtp_vs_muon_90M_tok"] = paired_blockwise_bootstrap_ppl(tok90_blks["pwtp"], tok90_blks["muon"])
    if "pwtp" in tok90_blks and "adamw" in tok90_blks:
        paired["pwtp_vs_adamw_90M_tok"] = paired_blockwise_bootstrap_ppl(tok90_blks["pwtp"], tok90_blks["adamw"])

    print("\n=== TMLR EXP C (LONG-HORIZON 124.2M FINEWEB-EDU) SUMMARY ===", flush=True)
    for k in ("pwtp", "muon", "adamw"):
        r = arm_results[k]
        print(f"  {k:6s} | {r['tokens_seen']/1e6:6.2f}M tok | {r['tok_s']:8,.0f} tok/s | VRAM={r['vram_mb']:6.0f}MB | PPL={r['final_ppl']:6.2f} ({r['final_acc']:.2f}%)", flush=True)
    print("  Paired Bootstrap 95% CI (PWTP vs Muon, final):", paired["pwtp_vs_muon_final"], flush=True)
    print("  Paired Bootstrap 95% CI (PWTP vs AdamW, final):", paired["pwtp_vs_adamw_final"], flush=True)

    payload = {
        "hardware": {"gpu": gpu_name, "bf16": use_bf16},
        "corpus": corpus_name,
        "sec_per_arm": SEC,
        "batch_size": B,
        "seq_len": T,
        "arms": arm_results,
        "paired_bootstrap": paired,
    }
    jp = out_dir / "tmlr_expC_124m_long_finewebedu.json"
    jp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved TMLR Exp C JSON -> {jp}\n=== TMLR EXP C COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
