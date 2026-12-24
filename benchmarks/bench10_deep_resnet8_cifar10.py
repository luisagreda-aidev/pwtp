"""Benchmark 10 · ResNet-8 Profunda (9 Conv2d + 3 Skip 1x1 + Channel-RMSNorm + GAP, ~570K params) en CIFAR-10 REAL.

Escala profundidad 3× respecto a la CNN simple (de 3 a 9 capas `Conv2d` con bloques residuales reales)
sobre CIFAR-10 REAL (`50.000` train / `10.000` test RGB `3x32x32`) con aumentación estándar de CIFAR-10
(volteo horizontal + recorte aleatorio de 4 px, lotes IDÉNTICOS para todos los competidores),
en `45,0 s` reales de reloj CPU MKL (3 semillas independientes):
  - `Deep-PWTP-ResNet8` (`v0.4`, **0 backpropagation**)
  - `Muon-5NS` (oficial Backprop + 5-iter NS + AdamW)
  - `AdamW-3e3` (PyTorch oficial)
  - `AdamW-1e3` (PyTorch oficial)
  - `SGD-Mom` (PyTorch oficial)
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wtp.datasets import load_cifar10
from wtp.deep_pwtp import DeepPWTPResNet, TorchMuonResNet8, TorchResNet8, make_shared_resnet8_init


@torch.no_grad()
def augment_cifar_batch(xb: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Aumentación estándar de CIFAR-10 (flip horizontal 50% + random crop 4px), reproducible por generador."""
    B, C, H, W = xb.shape
    flip = torch.rand((B,), generator=g) < 0.5
    out = xb.clone()
    if flip.any():
        out[flip] = torch.flip(out[flip], dims=[3])
    # Random crop con padding de reflejo/cero de 4 píxeles (vectorizado por desplazamiento de bloque)
    padded = F.pad(out, (4, 4, 4, 4), mode="reflect")
    dy = int(torch.randint(0, 9, (1,), generator=g).item())
    dx = int(torch.randint(0, 9, (1,), generator=g).item())
    return padded[:, :, dy : dy + H, dx : dx + W].contiguous()


@torch.no_grad()
def eval_cls(model: Any, X: torch.Tensor, Y: torch.Tensor, batch_size: int = 256) -> float:
    c = t = 0
    for s in range(0, X.shape[0], batch_size):
        pred = model.forward(X[s : s + batch_size]).argmax(dim=-1)
        c += int((pred == Y[s : s + batch_size]).sum().item())
        t += int(pred.numel())
    return c / max(1, t)


def main() -> None:
    X_tr, Y_tr, X_te, Y_te = load_cifar10()
    stages = (32, 64, 96, 128)
    seeds = [42, 77, 113]
    batch_size = 64
    wall_s = 45.0
    step_probe = 250

    comps = ["Deep-PWTP", "Muon-5NS", "AdamW-3e3", "AdamW-1e3", "SGD-Mom"]
    res_all: dict[str, list[dict[str, Any]]] = {c: [] for c in comps}

    print(f"\n=== BENCHMARK 10 · ResNet-8 Profunda REAL en CIFAR-10 ({wall_s}s CPU + DataAug, {len(seeds)} semillas) ===")
    for sd in seeds:
        sh = make_shared_resnet8_init(3, stages, 10, seed=sd)
        models: dict[str, Any] = {
            "Deep-PWTP": DeepPWTPResNet(
                3, stages, 10, seed=sd,
                lr_conv=0.022, lr_head=0.004, momentum=0.93, weight_decay=0.01,
                rank=24, lam_woodbury=0.22, lam_gn=0.75, sketch_every=24, inv_refresh=8,
                polar_iters=3, adaptive_step_decay=0.0005, credit_mode="gn", shared_init=sh,
            ),
            "Muon-5NS": TorchMuonResNet8(
                3, stages, 10, seed=sd,
                lr_muon=0.020, lr_adam=3e-3, weight_decay=0.01, ns_iters=5, shared_init=sh,
            ),
            "AdamW-3e3": TorchResNet8(3, stages, 10, seed=sd, optimizer_name="adamw", lr=3e-3, shared_init=sh),
            "AdamW-1e3": TorchResNet8(3, stages, 10, seed=sd, optimizer_name="adamw", lr=1e-3, shared_init=sh),
            "SGD-Mom": TorchResNet8(3, stages, 10, seed=sd, optimizer_name="sgd", lr=0.025, shared_init=sh),
        }

        n_tr = X_tr.shape[0]
        for name, net in models.items():
            g = torch.Generator().manual_seed(sd + 808)
            g_aug = torch.Generator().manual_seed(sd + 1808)
            t0 = time.perf_counter()
            eval_oh = 0.0
            steps = 0
            acc_probe = None
            while (time.perf_counter() - t0 - eval_oh) < wall_s:
                perm = torch.randperm(n_tr, generator=g)
                for i in range(0, n_tr - batch_size + 1, batch_size):
                    ix = perm[i : i + batch_size]
                    xb = augment_cifar_batch(X_tr[ix], g_aug)
                    net.train_batch(xb, Y_tr[ix])
                    steps += 1
                    if steps == step_probe:
                        te0 = time.perf_counter()
                        acc_probe = eval_cls(net, X_te[:2500], Y_te[:2500])
                        eval_oh += time.perf_counter() - te0
                    if (time.perf_counter() - t0 - eval_oh) >= wall_s:
                        break
            train_s = time.perf_counter() - t0 - eval_oh
            acc = eval_cls(net, X_te, Y_te)
            if acc_probe is None:
                acc_probe = acc
            res_all[name].append({
                "acc": acc,
                "acc_st250": acc_probe,
                "steps": steps,
                "ms_per_step": 1000.0 * train_s / max(1, steps),
                "params": net.param_count(),
            })

    summary: dict[str, Any] = {
        "arch": f"ResNet-8(stages={stages}, 9 Conv2d + 3 Skip 1x1 + Channel-RMSNorm + GAP)",
        "params": res_all["Deep-PWTP"][0]["params"],
        "wall_budget_s": wall_s,
        "step_probe": step_probe,
        "n_seeds": len(seeds),
        "models": {},
    }
    print(f"  Parámetros exactos compartidos: {summary['params']:,}")
    for name in comps:
        rows = res_all[name]
        s = {
            "acc_st250": round(statistics.mean(r["acc_st250"] for r in rows), 4),
            "acc": round(statistics.mean(r["acc"] for r in rows), 4),
            "acc_std": round(statistics.stdev(r["acc"] for r in rows), 4),
            "steps": round(statistics.mean(r["steps"] for r in rows), 1),
            "ms_per_step": round(statistics.mean(r["ms_per_step"] for r in rows), 2),
        }
        summary["models"][name] = s
        print(
            f"  {name:12s} | st250={s['acc_st250']*100:.2f}% | final_10K={s['acc']*100:.2f}% ± {s['acc_std']*100:.2f}% "
            f"| {s['steps']:4.0f} st ({s['ms_per_step']:6.2f} ms/st)"
        )

    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "bench10_deep_resnet8_cifar10.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
