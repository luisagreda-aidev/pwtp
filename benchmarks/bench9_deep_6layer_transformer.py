"""Benchmark 9 · Transformer Causal Profundo de 6 Capas (>1M params, T=64) en WikiText-2 REAL.

Escala profundidad 3× (de 2 a 6 capas) y contexto 2× (de T=32 a T=64) sobre texto real de WikiText-2,
comparando en IGUALDAD exacta de arquitectura (`6L, d=128, H=4, d_ff=384, T=64`, ~1,02 M parámetros),
pesos iniciales byte-idénticos y SEGUNDOS REALES DE RELOJ en CPU MKL (3 semillas, `30,0 s` por corrida):
  - `Deep-PWTP` (`v0.4`, **0 backpropagation**: `Head-GN` por cabeza + Woodbury `addmm` + 3NS)
  - `Muon-5NS` (oficial Backprop + 5-iter NS + AdamW)
  - `AdamW-3e3` (PyTorch oficial)
  - `AdamW-1e3` (PyTorch oficial)
  - `SGD-Mom` (PyTorch oficial)

Además registra la calidad a **igual número de pasos** (`st=100`, eficiencia pura de muestra!) y
genera una muestra real de texto autoregresivo desde el Transformer de 6 capas entrenado sin backprop.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wtp.datasets import DATA_DIR, load_wikitext2_sequences
from wtp.deep_pwtp import DeepPWTPTransformer
from wtp.muon_baseline import TorchMuonTransformer
from wtp.wtp_transformer import TorchCausalTransformer, make_shared_transformer_init


@torch.no_grad()
def eval_lm(model: Any, X: torch.Tensor, Y: torch.Tensor, batch_size: int = 64) -> tuple[float, float]:
    tl = tc = tn = 0.0
    for s in range(0, X.shape[0], batch_size):
        lg = model.forward(X[s : s + batch_size])
        yb = Y[s : s + batch_size]
        V = lg.shape[-1]
        tl += float(F.cross_entropy(lg.reshape(-1, V), yb.reshape(-1), reduction="sum").item())
        tc += int((lg.argmax(dim=-1) == yb).sum().item())
        tn += int(yb.numel())
    return math.exp(min(20.0, tl / max(1.0, tn))), tc / max(1.0, tn)


def _get_vocab_maps(max_train_chars: int) -> tuple[dict[str, int], list[str]]:
    txt = (DATA_DIR / "wikitext2" / "train.txt").read_text(encoding="utf-8", errors="ignore")[:max_train_chars]
    vocab = [ch for ch, _ in Counter(txt).most_common(64)]
    ch2i = {ch: i for i, ch in enumerate(vocab)}
    i2ch = vocab + ["?"]
    return ch2i, i2ch


def main() -> None:
    seq_len = 64
    stride = 24
    max_train_seqs = 14_000
    X_tr, Y_tr, X_va, Y_va, V = load_wikitext2_sequences(seq_len=seq_len, max_train_seqs=max_train_seqs, max_val_seqs=512, stride=stride)
    d_model, n_heads, d_ff, n_layers = 128, 4, 384, 6
    seeds = [42, 77, 113]
    batch_size = 32
    wall_s = 30.0
    step_probe = 120

    comps = ["Deep-PWTP", "Muon-5NS", "AdamW-3e3", "AdamW-1e3", "SGD-Mom"]
    res_all: dict[str, list[dict[str, Any]]] = {c: [] for c in comps}
    sample_text = ""

    print(f"\n=== BENCHMARK 9 · Transformer Causal Profundo 6 Capas (d={d_model}, H={n_heads}, d_ff={d_ff}, T={seq_len}, {wall_s}s CPU, {len(seeds)} semillas) ===")
    for sd in seeds:
        sh = make_shared_transformer_init(V, seq_len, d_model, n_heads, d_ff, n_layers, sd)
        models: dict[str, Any] = {
            "Deep-PWTP": DeepPWTPTransformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd,
                lr=0.024, lr_head=0.0035, momentum=0.95, weight_decay=0.01,
                rank=20, lam_woodbury=0.25, lam_gn=0.75, sketch_every=24, inv_refresh=6,
                polar_iters=3, adaptive_step_decay=0.0004, credit_mode="head_gn", shared_init=sh,
            ),
            "Muon-5NS": TorchMuonTransformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd,
                lr_muon=0.022, lr_adam=3e-3, weight_decay=0.01, ns_iters=5, shared_init=sh,
            ),
            "AdamW-3e3": TorchCausalTransformer(V, seq_len, d_model, n_heads, d_ff, n_layers, sd, optimizer_name="adamw", lr=3e-3, shared_init=sh),
            "AdamW-1e3": TorchCausalTransformer(V, seq_len, d_model, n_heads, d_ff, n_layers, sd, optimizer_name="adamw", lr=1e-3, shared_init=sh),
            "SGD-Mom": TorchCausalTransformer(V, seq_len, d_model, n_heads, d_ff, n_layers, sd, optimizer_name="sgd", lr=0.18, shared_init=sh),
        }

        n_tr = X_tr.shape[0]
        for name, net in models.items():
            g = torch.Generator().manual_seed(sd + 909)
            t0 = time.perf_counter()
            eval_oh = 0.0
            steps = 0
            ppl_probe = None
            acc_probe = None
            while (time.perf_counter() - t0 - eval_oh) < wall_s:
                perm = torch.randperm(n_tr, generator=g)
                for i in range(0, n_tr - batch_size + 1, batch_size):
                    ix = perm[i : i + batch_size]
                    net.train_batch(X_tr[ix], Y_tr[ix])
                    steps += 1
                    if steps == step_probe:
                        te0 = time.perf_counter()
                        ppl_probe, acc_probe = eval_lm(net, X_va, Y_va)
                        eval_oh += time.perf_counter() - te0
                    if (time.perf_counter() - t0 - eval_oh) >= wall_s:
                        break
            train_s = time.perf_counter() - t0 - eval_oh
            ppl, acc = eval_lm(net, X_va, Y_va)
            if ppl_probe is None:
                ppl_probe, acc_probe = ppl, acc
            res_all[name].append({
                "ppl": ppl,
                "acc": acc,
                "ppl_st120": ppl_probe,
                "acc_st120": acc_probe,
                "steps": steps,
                "ms_per_step": 1000.0 * train_s / max(1, steps),
                "params": net.param_count(),
            })
            if name == "Deep-PWTP" and sd == seeds[0]:
                ch2i, i2ch = _get_vocab_maps(max_train_seqs * stride + seq_len + 100)
                prompt = "The history of the "
                p_ids = [ch2i.get(c, len(i2ch) - 1) for c in prompt]
                gen_ids = net.generate(p_ids, max_new_tokens=140, temperature=0.70, seed=7)
                sample_text = "".join(i2ch[i] for i in gen_ids)

    summary: dict[str, Any] = {
        "arch": f"DeepCausalTransformer({n_layers}L, d={d_model}, H={n_heads}, d_ff={d_ff}, T={seq_len}, V={V})",
        "params": res_all["Deep-PWTP"][0]["params"],
        "wall_budget_s": wall_s,
        "step_probe": step_probe,
        "n_seeds": len(seeds),
        "models": {},
        "sample_generation_deep_pwtp": sample_text,
    }
    print(f"  Parámetros exactos compartidos: {summary['params']:,}")
    for name in comps:
        rows = res_all[name]
        s = {
            "ppl_st120": round(statistics.mean(r["ppl_st120"] for r in rows), 3),
            "ppl": round(statistics.mean(r["ppl"] for r in rows), 3),
            "ppl_std": round(statistics.stdev(r["ppl"] for r in rows), 3),
            "acc": round(statistics.mean(r["acc"] for r in rows), 4),
            "steps": round(statistics.mean(r["steps"] for r in rows), 1),
            "ms_per_step": round(statistics.mean(r["ms_per_step"] for r in rows), 2),
        }
        summary["models"][name] = s
        print(
            f"  {name:12s} | st120_ppl={s['ppl_st120']:.3f} | final_ppl={s['ppl']:.3f} ± {s['ppl_std']:.3f} "
            f"| acc={s['acc']*100:.2f}% | {s['steps']:4.0f} st ({s['ms_per_step']:6.2f} ms/st)"
        )
    print(f"\n  [Muestra generada por Deep-PWTP 6L (0 backprop)]:\n  {sample_text!r}")

    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "bench9_deep_6layer_transformer.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
