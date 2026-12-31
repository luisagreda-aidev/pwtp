"""Generate crisp, publication-grade, zero-overlap figures for PWTP v0.12.0 (RTX 5080 BF16).

Reads all numbers dynamically from the archived RTX 5080 BF16 JSON logs and writes:
  1) Clean replacement summary PNGs inside results/rtx5080_run*/... (for GitHub & Hugging Face)
  2) Matching vector PDF + 300-DPI PNG figures inside paper/figs/ (fig12, fig13, fig14)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "paper" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "grid.color": "#CBD5E1",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.55, zorder=0)
    ax.set_axisbelow(True)


def build_fig12_dit() -> None:
    r1_dir = ROOT / "results" / "rtx5080_run1_dit_90ep" / "run1_dit_cifar10"
    j = json.loads((r1_dir / "run1_dit_cifar10_rtx4090_bf16.json").read_text(encoding="utf-8"))
    gpu = j["hardware"]["gpu"].replace("NVIDIA GeForce ", "")
    e1a = j["exp1a_equal_wallclock"]
    e1b = j["exp1b_90ep_flagship"]
    cal = j["real_calibration"]

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.2), constrained_layout=True)

    names = ["0-BP PWTP-DiT\n(BF16)", "Backprop\nMuon-5NS", "Backprop\nAdamW"]
    cols = ["#0D9488", "#2563EB", "#DC2626"]

    # Panel A: Exp 1A 600s FID-5K
    ax = axes[0]
    _style_ax(ax)
    fids = [e1a["0bp_pwtp"]["fid_5k"], e1a["bp_muon"]["fid_5k"], e1a["bp_adamw"]["fid_5k"]]
    bars = ax.bar(names, fids, color=cols, width=0.58, edgecolor="#0F172A", linewidth=0.6, zorder=3)
    ax.set_ylim(0, max(fids) * 1.24)
    ax.set_ylabel("Inception-v3 FID-5K (lower = better)")
    ax.set_title(f"Exp 1A: 600s Equal Wall-Clock ({gpu} BF16)", pad=12)
    for b, v in zip(bars, fids):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            v + max(fids) * 0.03,
            f"{v:.2f}",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color="#0F172A",
        )

    # Panel B: Single-GPU Throughput
    ax = axes[1]
    _style_ax(ax)
    spds = [e1a["0bp_pwtp"]["img_s"], e1a["bp_muon"]["img_s"], e1a["bp_adamw"]["img_s"]]
    bars = ax.bar(names, spds, color=cols, width=0.58, edgecolor="#0F172A", linewidth=0.6, zorder=3)
    ax.set_ylim(0, max(spds) * 1.26)
    ax.set_ylabel("Training Throughput (img/s, higher = better)")
    ax.set_title(f"Single-GPU Speed ({gpu}, B=128, BF16)", pad=12)
    for b, v in zip(bars, spds):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            v + max(spds) * 0.03,
            f"{v:.0f}\nimg/s",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#0F172A",
            linespacing=1.15,
        )

    # Panel C: Exp 1B 90-epoch 0-BP scaling curve
    ax = axes[2]
    _style_ax(ax)
    ax.grid(axis="x", alpha=0.35, zorder=0)
    eps = [pt["epoch"] for pt in e1b["curve"]]
    cfids = [pt["fid_5k"] for pt in e1b["curve"]]
    ax.plot(eps, cfids, "-o", color="#0D9488", lw=2.6, ms=7.5, label="0-BP PWTP-DiT FID-5K (Heun-30)", zorder=4)
    for ep, fv in zip(eps, cfids):
        ax.annotate(
            f"{fv:.1f}",
            (ep, fv),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=9.2,
            fontweight="bold",
            color="#0F766E",
        )
    fid10k = e1b["official_fid_10k"]["fid"]
    floor = cal["fid_10k_sanity"]
    ax.axhline(fid10k, color="#047857", ls="--", lw=1.8, label=f"Final 0-BP FID-10K = {fid10k:.2f} (Heun-50, CFG=2.0)")
    ax.axhline(floor, color="#475569", ls=":", lw=1.6, label=f"Real-vs-Real Floor = {floor:.2f}")
    ax.set_xlim(5, 97)
    ax.set_ylim(0, max(cfids) * 1.24)
    ax.set_xlabel("CIFAR-10 Training Epochs (0 Backprop, 0 Skips)")
    ax.set_ylabel("Inception-v3 FID (lower = better)")
    ax.set_title("Exp 1B: 0-BP Sharpness Scaling to 90 Epochs", pad=12)
    ax.legend(loc="upper right", fontsize=8.6, frameon=True, framealpha=0.95, edgecolor="#CBD5E1")

    fig.savefig(r1_dir / "run1_dit_cifar10_summary.png", dpi=240, bbox_inches="tight")
    fig.savefig(FIGS / "fig12_v012_dit_90ep_rtx5080.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGS / "fig12_v012_dit_90ep_rtx5080.pdf", bbox_inches="tight")
    plt.close(fig)
    print("[OK] Redrew Run 1 / fig12 (PWTP-DiT 90-epoch RTX 5080 BF16)")


def build_fig13_medcontinual() -> None:
    r2_dir = ROOT / "results" / "rtx5080_run2_medcontinual_v0111" / "run2_medcontinual_v0111"
    j = json.loads((r2_dir / "run2_medcontinual_v0111_rtx4090_bf16.json").read_text(encoding="utf-8"))
    gpu = j["hardware"]["gpu"].replace("NVIDIA GeForce ", "")
    e1 = j["exp1_5hospital"]
    e2 = j["exp2_split_pathmnist_cil"]

    fig, axes = plt.subplots(1, 2, figsize=(16.8, 5.8), gridspec_kw={"width_ratios": [1.22, 1.0]}, constrained_layout=True)

    # Panel A: Exp 1 5-Hospital MedMNIST v2
    ax = axes[0]
    _style_ax(ax)
    lbl1 = [
        "0-BP PWTP\nv0.11.1\n(SP-PE+KD)",
        "0-BP PWTP\nPure SP-PE\n(0 Teacher)",
        "Backprop\nLwF\n(0-Replay)",
        "Backprop\nOnline\nEWC",
        "Backprop\nAdamW\n(Naive)",
        "Backprop\nMuon-5NS\n(Naive)",
    ]
    val1 = [
        e1["0bp_pwtp_v0111_sppe_kd"]["avg_acc"],
        e1["0bp_pwtp_sppe_0985_only"]["avg_acc"],
        e1["bp_lwf"]["avg_acc"],
        e1["bp_ewc"]["avg_acc"],
        e1["bp_adamw"]["avg_acc"],
        e1["bp_muon"]["avg_acc"],
    ]
    col1 = ["#047857", "#14B8A6", "#6366F1", "#D97706", "#DC2626", "#2563EB"]
    x1 = np.arange(len(lbl1))
    bars = ax.bar(x1, val1, color=col1, width=0.62, edgecolor="#0F172A", linewidth=0.6, zorder=3)
    jo1 = e1["joint_oracle"]["avg_acc"]
    ax.axhline(jo1, color="#1E293B", ls="--", lw=1.7, label=f"Joint Oracle Ceiling ({jo1:.2f}%, HIPAA-Violating Pool)", zorder=4)
    ax.set_xticks(x1)
    ax.set_xticklabels(lbl1, fontsize=9.2, linespacing=1.18)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Final 5-Hospital Mean Accuracy (%)")
    ax.set_title(f"Exp 1: 5-Hospital MedMNIST v2 (0 Replay, 31,384 Scans · {gpu})", pad=12)
    for b, v in zip(bars, val1):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            v + 1.8,
            f"{v:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9.8,
            fontweight="bold",
            color="#0F172A",
        )
    ax.legend(loc="upper right", fontsize=9.0, frameon=True, framealpha=0.95, edgecolor="#CBD5E1")

    # Panel B: Exp 2 Task-ID-Free Split-PathMNIST CIL (ordered cleanly with 0-BP Woodbury #1 first!)
    ax = axes[1]
    _style_ax(ax)
    lbl2 = [
        "0-BP PWTP\nv0.11.1\n(Woodbury)",
        "Backprop\nLwF\n(0-Replay)",
        "0-BP PWTP\nv0.11.1\n(Unified)",
        "Backprop\nOnline\nEWC",
        "Backprop\nAdamW\n(Naive)",
    ]
    val2 = [
        e2["0bp_pwtp_v0111"]["final_woodbury_9cls"],
        e2["bp_lwf"]["final_9cls"],
        e2["0bp_pwtp_v0111"]["final_unified_9cls"],
        e2["bp_ewc"]["final_9cls"],
        e2["bp_adamw"]["final_9cls"],
    ]
    col2 = ["#047857", "#6366F1", "#14B8A6", "#D97706", "#DC2626"]
    x2 = np.arange(len(lbl2))
    bars = ax.bar(x2, val2, color=col2, width=0.60, edgecolor="#0F172A", linewidth=0.6, zorder=3)
    jo2 = e2["joint_oracle"]["final_9cls"]
    ax.axhline(jo2, color="#1E293B", ls="--", lw=1.7, label=f"Joint Oracle Ceiling ({jo2:.2f}%)", zorder=4)
    ax.set_xticks(x2)
    ax.set_xticklabels(lbl2, fontsize=9.3, linespacing=1.18)
    ax.set_ylim(0, 102)
    ax.set_ylabel("9-Class Task-ID-Free CIL Accuracy (%)")
    ax.set_title("Exp 2: Task-ID-Free Split-PathMNIST CIL (0 Replay, 0 Task ID)", pad=12)
    for b, v in zip(bars, val2):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            v + 1.8,
            f"{v:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9.8,
            fontweight="bold",
            color="#0F172A",
        )
    ax.legend(loc="upper right", fontsize=9.0, frameon=True, framealpha=0.95, edgecolor="#CBD5E1")

    fig.savefig(r2_dir / "run2_medcontinual_v0111_summary.png", dpi=240, bbox_inches="tight")
    fig.savefig(FIGS / "fig13_v012_medcontinual_v0111.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGS / "fig13_v012_medcontinual_v0111.pdf", bbox_inches="tight")
    plt.close(fig)
    print("[OK] Redrew Run 2 / fig13 (PWTP-MedContinual v0.11.1 RTX 5080 BF16)")


def build_fig14_llm124m() -> None:
    r3_dir = ROOT / "results" / "rtx5080_run3_llm_124m_finewebedu" / "run3_llm_124m_finewebedu"
    j = json.loads((r3_dir / "run3_llm_124m_finewebedu_rtx4090_bf16.json").read_text(encoding="utf-8"))
    gpu = j["hardware"]["gpu"].replace("NVIDIA GeForce ", "")
    cfg = j["config"]
    s = j["summary"]

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.2), constrained_layout=True)

    names = ["0-BP PWTP-LLM\nv0.8.0 (BF16)", "Backprop\nMuon-5NS", "Backprop\nAdamW"]
    cols = ["#0D9488", "#2563EB", "#DC2626"]

    # Panel A: 300s Val PPL (3 seeds mean +/- std)
    ax = axes[0]
    _style_ax(ax)
    ppls = [s["pwtp"]["final_ppl_mean"], s["muon"]["final_ppl_mean"], s["adamw"]["final_ppl_mean"]]
    stds = [s["pwtp"]["final_ppl_std"], s["muon"]["final_ppl_std"], s["adamw"]["final_ppl_std"]]
    bars = ax.bar(
        names,
        ppls,
        yerr=stds,
        capsize=5,
        color=cols,
        width=0.58,
        edgecolor="#0F172A",
        linewidth=0.6,
        error_kw={"ecolor": "#0F172A", "elinewidth": 1.3},
        zorder=3,
    )
    ymax_a = max(p + e for p, e in zip(ppls, stds))
    ax.set_ylim(0, ymax_a * 1.24)
    ax.set_ylabel("Validation Perplexity (lower = better)")
    ax.set_title("124.2M FineWeb-Edu (300s Equal Wall-Clock, 3 Seeds)", pad=12)
    for b, v, e in zip(bars, ppls, stds):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            v + e + ymax_a * 0.03,
            f"{v:.2f} ± {e:.2f}",
            ha="center",
            va="bottom",
            fontsize=9.6,
            fontweight="bold",
            color="#0F172A",
        )

    # Panel B: Throughput (k tok/s)
    ax = axes[1]
    _style_ax(ax)
    toks = [s["pwtp"]["tok_s_mean"] / 1e3, s["muon"]["tok_s_mean"] / 1e3, s["adamw"]["tok_s_mean"] / 1e3]
    bars = ax.bar(names, toks, color=cols, width=0.58, edgecolor="#0F172A", linewidth=0.6, zorder=3)
    ax.set_ylim(0, max(toks) * 1.28)
    ax.set_ylabel("Throughput (k tokens / sec, higher = better)")
    ax.set_title(f"{gpu} BF16 Throughput (124.2M GPT-2 Small)", pad=12)
    for b, v in zip(bars, toks):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            v + max(toks) * 0.03,
            f"{v:.1f}k\ntok/s",
            ha="center",
            va="bottom",
            fontsize=10.0,
            fontweight="bold",
            color="#0F172A",
            linespacing=1.15,
        )

    # Panel C: Peak Allocated VRAM (GB)
    ax = axes[2]
    _style_ax(ax)
    vrams = [s["pwtp"]["vram_mb_mean"] / 1024.0, s["muon"]["vram_mb_mean"] / 1024.0, s["adamw"]["vram_mb_mean"] / 1024.0]
    bars = ax.bar(names, vrams, color=cols, width=0.58, edgecolor="#0F172A", linewidth=0.6, zorder=3)
    ax.set_ylim(0, max(vrams) * 1.24)
    ax.set_ylabel("Peak Allocated VRAM (GB, lower = better)")
    ax.set_title(f"Peak GPU Memory (124.2M, B={cfg['batch_size']}, T={cfg['seq_len']})", pad=12)
    for b, v in zip(bars, vrams):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            v + max(vrams) * 0.03,
            f"{v:.2f} GB",
            ha="center",
            va="bottom",
            fontsize=10.0,
            fontweight="bold",
            color="#0F172A",
        )

    fig.savefig(r3_dir / "run3_llm_124m_finewebedu_summary.png", dpi=240, bbox_inches="tight")
    fig.savefig(FIGS / "fig14_v012_124m_finewebedu_3seed.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGS / "fig14_v012_124m_finewebedu_3seed.pdf", bbox_inches="tight")
    plt.close(fig)
    print("[OK] Redrew Run 3 / fig14 (124.2M FineWeb-Edu 3-Seed RTX 5080 BF16)")


if __name__ == "__main__":
    build_fig12_dit()
    build_fig13_medcontinual()
    build_fig14_llm124m()
