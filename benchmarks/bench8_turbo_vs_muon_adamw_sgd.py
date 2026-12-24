"""Benchmark 8 · Duelo Final de Velocidad y Calidad: Turbo-PWTP (`v0.3`, 0 Backprop) vs AdamW vs SGD-Mom vs Muon oficial.

Compara en IGUALDAD exacta de arquitectura, pesos iniciales byte-idénticos y SEGUNDOS REALES DE RELOJ
en CPU MKL (3 semillas independientes por arena, 0 fugas, sin modificar baselines oficiales):
  8A. Transformer Causal Multi-Cabeza REAL en WikiText-2 (`T=32, V=65, 12.0s` CPU).
  8B. CNN 2D REAL en CIFAR-10 (`50.000/10.000` RGB `3x32x32, 20.0s` CPU).
  8C. MLP en Fashion-MNIST REAL (`60.000/10.000, 6.0s` CPU).

Comparadores en TODAS las arenas:
  - `Turbo-PWTP` (**0 backpropagation**, `@torch.no_grad()`, `requires_grad=False`)
  - `Muon-5NS` (Backprop + Nesterov + 5-iter Newton–Schulz en pesos 2D ocultos + AdamW en emb/head/sesgos)
  - `AdamW-3e3` (PyTorch oficial)
  - `AdamW-1e3` (PyTorch oficial)
  - `SGD-Mom` (PyTorch oficial)
"""

from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wtp.baselines import TorchBackpropModel
from wtp.datasets import load_cifar10, load_fashion_mnist, load_wikitext2_sequences
from wtp.muon_baseline import TorchMuonConvNet, TorchMuonMLP, TorchMuonTransformer
from wtp.turbo_pwtp import TurboPWTPConvNet, TurboPWTPMLP, TurboPWTPTransformer
from wtp.wtp_cnn import TorchConvNet, make_shared_cnn_init
from wtp.wtp_core import make_shared_init
from wtp.wtp_transformer import TorchCausalTransformer, make_shared_transformer_init


@torch.no_grad()
def eval_lm(model: Any, X: torch.Tensor, Y: torch.Tensor, batch_size: int = 128) -> tuple[float, float]:
    tl = tc = tn = 0.0
    for s in range(0, X.shape[0], batch_size):
        lg = model.forward(X[s : s + batch_size])
        yb = Y[s : s + batch_size]
        V = lg.shape[-1]
        tl += float(F.cross_entropy(lg.reshape(-1, V), yb.reshape(-1), reduction="sum").item())
        tc += int((lg.argmax(dim=-1) == yb).sum().item())
        tn += int(yb.numel())
    return math.exp(min(20.0, tl / max(1.0, tn))), tc / max(1.0, tn)


@torch.no_grad()
def eval_cls(model: Any, X: torch.Tensor, Y: torch.Tensor, batch_size: int = 256) -> float:
    c = t = 0
    for s in range(0, X.shape[0], batch_size):
        pred = model.forward(X[s : s + batch_size]).argmax(dim=-1)
        c += int((pred == Y[s : s + batch_size]).sum().item())
        t += int(pred.numel())
    return c / max(1, t)


def run_8a_transformer() -> dict[str, Any]:
    seq_len = 32
    X_tr, Y_tr, X_va, Y_va, V = load_wikitext2_sequences(seq_len=seq_len, max_train_seqs=14_000, max_val_seqs=1_024, stride=16)
    d_model, n_heads, d_ff, n_layers = 96, 4, 256, 2
    seeds = [42, 77, 113]
    batch_size = 64
    wall_s = 12.0
    comps = ["Turbo-PWTP", "Muon-5NS", "AdamW-3e3", "AdamW-1e3", "SGD-Mom"]
    res_all: dict[str, list[dict[str, Any]]] = {c: [] for c in comps}

    print(f"\n=== BENCHMARK 8A · Transformer Causal WikiText-2 ({wall_s}s CPU, {len(seeds)} semillas) ===")
    for sd in seeds:
        sh = make_shared_transformer_init(V, seq_len, d_model, n_heads, d_ff, n_layers, sd)
        models: dict[str, Any] = {
            "Turbo-PWTP": TurboPWTPTransformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd,
                lr=0.030, lr_head=0.004, momentum=0.94, weight_decay=0.01,
                rank=16, lam_woodbury=0.25, sketch_every=24, inv_refresh=8,
                polar_iters=2, adaptive_step_decay=0.0005, shared_init=sh,
            ),
            "Muon-5NS": TorchMuonTransformer(
                V, seq_len, d_model, n_heads, d_ff, n_layers, sd,
                lr_muon=0.025, lr_adam=3e-3, weight_decay=0.01, ns_iters=5, shared_init=sh,
            ),
            "AdamW-3e3": TorchCausalTransformer(V, seq_len, d_model, n_heads, d_ff, n_layers, sd, optimizer_name="adamw", lr=3e-3, shared_init=sh),
            "AdamW-1e3": TorchCausalTransformer(V, seq_len, d_model, n_heads, d_ff, n_layers, sd, optimizer_name="adamw", lr=1e-3, shared_init=sh),
            "SGD-Mom": TorchCausalTransformer(V, seq_len, d_model, n_heads, d_ff, n_layers, sd, optimizer_name="sgd", lr=0.18, shared_init=sh),
        }
        n_tr = X_tr.shape[0]
        for name, net in models.items():
            g = torch.Generator().manual_seed(sd + 900)
            t0 = time.perf_counter()
            steps = 0
            while (time.perf_counter() - t0) < wall_s:
                perm = torch.randperm(n_tr, generator=g)
                for i in range(0, n_tr - batch_size + 1, batch_size):
                    ix = perm[i : i + batch_size]
                    net.train_batch(X_tr[ix], Y_tr[ix])
                    steps += 1
                    if (time.perf_counter() - t0) >= wall_s:
                        break
            el = time.perf_counter() - t0
            ppl, acc = eval_lm(net, X_va, Y_va)
            res_all[name].append({"ppl": ppl, "acc": acc, "steps": steps, "ms_per_step": 1000.0 * el / max(1, steps)})

    summary: dict[str, Any] = {"wall_budget_s": wall_s, "n_seeds": len(seeds), "models": {}}
    for name in comps:
        rows = res_all[name]
        s = {
            "ppl": round(statistics.mean(r["ppl"] for r in rows), 3),
            "ppl_std": round(statistics.stdev(r["ppl"] for r in rows), 3),
            "acc": round(statistics.mean(r["acc"] for r in rows), 4),
            "steps": round(statistics.mean(r["steps"] for r in rows), 1),
            "ms_per_step": round(statistics.mean(r["ms_per_step"] for r in rows), 2),
        }
        summary["models"][name] = s
        print(f"  {name:14s} | ppl={s['ppl']:.3f} ± {s['ppl_std']:.3f} | acc={s['acc']*100:.2f}% | {s['steps']:5.0f} st ({s['ms_per_step']:5.2f} ms/st)")
    return summary


def run_8b_cifar10_cnn() -> dict[str, Any]:
    X_tr, Y_tr, X_te, Y_te = load_cifar10()
    seeds = [42, 77, 113]
    batch_size = 64
    wall_s = 20.0
    comps = ["Turbo-PWTP", "Muon-5NS", "AdamW-3e3", "AdamW-1e3", "SGD-Mom"]
    res_all: dict[str, list[dict[str, Any]]] = {c: [] for c in comps}

    print(f"\n=== BENCHMARK 8B · CNN 2D REAL en CIFAR-10 ({wall_s}s CPU, {len(seeds)} semillas) ===")
    for sd in seeds:
        sh = make_shared_cnn_init(3, (24, 48, 64), 128, 10, 32, seed=sd)
        models: dict[str, Any] = {
            "Turbo-PWTP": TurboPWTPConvNet(
                3, (24, 48, 64), 128, 10, 32, seed=sd,
                lr_conv=0.022, lr_fc=0.022, lr_head=0.004, momentum=0.92, weight_decay=0.01,
                rank=24, lam_woodbury=0.22, sketch_every=24, inv_refresh=10,
                polar_iters=2, adaptive_step_decay=0.0005, shared_init=sh,
            ),
            "Muon-5NS": TorchMuonConvNet(
                3, (24, 48, 64), 128, 10, 32, seed=sd,
                lr_muon=0.020, lr_adam=3e-3, weight_decay=0.01, ns_iters=5, shared_init=sh,
            ),
            "AdamW-3e3": TorchConvNet(3, (24, 48, 64), 128, 10, 32, seed=sd, optimizer_name="adamw", lr=3e-3, shared_init=sh),
            "AdamW-1e3": TorchConvNet(3, (24, 48, 64), 128, 10, 32, seed=sd, optimizer_name="adamw", lr=1e-3, shared_init=sh),
            "SGD-Mom": TorchConvNet(3, (24, 48, 64), 128, 10, 32, seed=sd, optimizer_name="sgd", lr=0.02, shared_init=sh),
        }
        n_tr = X_tr.shape[0]
        for name, net in models.items():
            g = torch.Generator().manual_seed(sd + 600)
            t0 = time.perf_counter()
            steps = 0
            while (time.perf_counter() - t0) < wall_s:
                perm = torch.randperm(n_tr, generator=g)
                for i in range(0, n_tr - batch_size + 1, batch_size):
                    ix = perm[i : i + batch_size]
                    net.train_batch(X_tr[ix], Y_tr[ix])
                    steps += 1
                    if (time.perf_counter() - t0) >= wall_s:
                        break
            el = time.perf_counter() - t0
            acc = eval_cls(net, X_te, Y_te)
            res_all[name].append({"acc": acc, "steps": steps, "ms_per_step": 1000.0 * el / max(1, steps)})

    summary: dict[str, Any] = {"wall_budget_s": wall_s, "n_seeds": len(seeds), "models": {}}
    for name in comps:
        rows = res_all[name]
        s = {
            "acc": round(statistics.mean(r["acc"] for r in rows), 4),
            "acc_std": round(statistics.stdev(r["acc"] for r in rows), 4),
            "steps": round(statistics.mean(r["steps"] for r in rows), 1),
            "ms_per_step": round(statistics.mean(r["ms_per_step"] for r in rows), 2),
        }
        summary["models"][name] = s
        print(f"  {name:14s} | acc={s['acc']*100:.2f}% ± {s['acc_std']*100:.2f}% | {s['steps']:5.0f} st ({s['ms_per_step']:5.2f} ms/st)")
    return summary


def run_8c_fashion_mnist() -> dict[str, Any]:
    X_tr, Y_tr, X_te, Y_te = load_fashion_mnist()
    dims = [784, 256, 256, 10]
    seeds = [42, 77, 113]
    batch_size = 128
    wall_s = 6.0
    comps = ["Turbo-PWTP", "Muon-5NS", "AdamW-1e3", "AdamW-3e3", "SGD-Mom"]
    res_all: dict[str, list[dict[str, Any]]] = {c: [] for c in comps}

    print(f"\n=== BENCHMARK 8C · MLP Fashion-MNIST REAL ({wall_s}s CPU, {len(seeds)} semillas) ===")
    for sd in seeds:
        sh = make_shared_init(dims, sd)
        models: dict[str, Any] = {
            "Turbo-PWTP": TurboPWTPMLP(
                dims, sd, lr=0.032, momentum=0.88, weight_decay=2e-4,
                rank=24, lam_woodbury=0.15, sketch_every=16, inv_refresh=16,
                adaptive_step_decay=0.0005, shared_init=sh,
            ),
            "Muon-5NS": TorchMuonMLP(dims, sd, lr_muon=0.020, lr_adam=2e-3, weight_decay=0.01, ns_iters=5, shared_init=sh),
            "AdamW-1e3": TorchBackpropModel(dims, sd, optimizer_name="adamw", activation="leaky_relu", lr=1e-3, shared_init=sh),
            "AdamW-3e3": TorchBackpropModel(dims, sd, optimizer_name="adamw", activation="leaky_relu", lr=3e-3, shared_init=sh),
            "SGD-Mom": TorchBackpropModel(dims, sd, optimizer_name="sgd", activation="leaky_relu", lr=0.02, momentum=0.9, shared_init=sh),
        }
        n_tr = X_tr.shape[0]
        for name, net in models.items():
            g = torch.Generator().manual_seed(sd + 500)
            t0 = time.perf_counter()
            steps = 0
            while (time.perf_counter() - t0) < wall_s:
                perm = torch.randperm(n_tr, generator=g)
                for i in range(0, n_tr - batch_size + 1, batch_size):
                    ix = perm[i : i + batch_size]
                    net.train_batch(X_tr[ix], Y_tr[ix])
                    steps += 1
                    if (time.perf_counter() - t0) >= wall_s:
                        break
            el = time.perf_counter() - t0
            acc = eval_cls(net, X_te, Y_te)
            res_all[name].append({"acc": acc, "steps": steps, "ms_per_step": 1000.0 * el / max(1, steps)})

    summary: dict[str, Any] = {"wall_budget_s": wall_s, "n_seeds": len(seeds), "models": {}}
    for name in comps:
        rows = res_all[name]
        s = {
            "acc": round(statistics.mean(r["acc"] for r in rows), 4),
            "acc_std": round(statistics.stdev(r["acc"] for r in rows), 4),
            "steps": round(statistics.mean(r["steps"] for r in rows), 1),
            "ms_per_step": round(statistics.mean(r["ms_per_step"] for r in rows), 2),
        }
        summary["models"][name] = s
        print(f"  {name:14s} | acc={s['acc']*100:.2f}% ± {s['acc_std']*100:.2f}% | {s['steps']:5.0f} st ({s['ms_per_step']:5.2f} ms/st)")
    return summary


def main() -> None:
    out = {
        "bench8a_transformer_wikitext2": run_8a_transformer(),
        "bench8b_cnn_cifar10": run_8b_cifar10_cnn(),
        "bench8c_mlp_fashion_mnist": run_8c_fashion_mnist(),
    }
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "bench8_turbo_vs_muon_adamw_sgd.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
