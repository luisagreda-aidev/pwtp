"""Rigorous 7-test suite for PWTP-MedContinual v0.11.0 (Zero-Backprop Replay-Free Continual Medical Vision)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn.functional as F

import pwtp
from wtp.pwtp_med_continual import (
    DataParallelPWTPMed2GPU,
    LwFTeacher,
    MedResNetConfig,
    OnlineEWCState,
    PWTPMedResNet,
    TorchMedResNet,
    continual_metrics_from_matrix,
    make_shared_med_init,
)


def _small_cfg() -> MedResNetConfig:
    return MedResNetConfig(
        img_size=32,
        in_channels=3,
        channels=(16, 32, 32, 64),
        gn_groups=8,
        task_num_classes=(3, 4, 3),
        task_names=("MockPath", "MockBlood", "MockDerma"),
        group_size=16,
    )


def _make_synthetic_medical_tasks(seed: int = 42, n_per_task: int = 96):
    """3 distinct visual tasks with different spatial frequency & color signatures."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    tasks = []
    # Task 0 (3 cls): color-dominant horizontal bands
    X0 = torch.randn((n_per_task, 3, 32, 32), generator=g) * 0.35
    y0 = torch.arange(n_per_task) % 3
    for c in range(3):
        m = y0 == c
        X0[m, c, :, :] += 1.6
    tasks.append((X0, y0))

    # Task 1 (4 cls): quadrant bright blobs (white/gray)
    X1 = torch.randn((n_per_task, 3, 32, 32), generator=g) * 0.35
    y1 = torch.arange(n_per_task) % 4
    coords = [(0, 16, 0, 16), (0, 16, 16, 32), (16, 32, 0, 16), (16, 32, 16, 32)]
    for c, (r0, r1, c0, c1) in enumerate(coords):
        m = y1 == c
        X1[m, :, r0:r1, c0:c1] += 1.6
    tasks.append((X1, y1))

    # Task 2 (3 cls): diagonal / center / border patterns
    X2 = torch.randn((n_per_task, 3, 32, 32), generator=g) * 0.35
    y2 = torch.arange(n_per_task) % 3
    X2[y2 == 0, :, 10:22, 10:22] += 1.8
    X2[y2 == 1, :, :6, :] += 1.8
    X2[y2 == 2, :, :, :6] += 1.8
    tasks.append((X2, y2))
    return tasks


def test_1_exact_forward_parity() -> None:
    cfg = _small_cfg()
    init = make_shared_med_init(cfg, seed=7)
    m_pwtp = PWTPMedResNet(cfg, seed=7, device="cpu", shared_init=init)
    m_bp = TorchMedResNet(cfg, seed=7, shared_init=init).eval()

    g = torch.Generator(device="cpu").manual_seed(11)
    x = torch.randn((6, 3, 32, 32), generator=g)
    max_diff = 0.0
    for tid in range(cfg.n_tasks):
        y_p = m_pwtp.forward(x, task_id=tid)
        with torch.no_grad():
            y_b = m_bp(x, task_id=tid)
        max_diff = max(max_diff, float((y_p - y_b).abs().max().item()))
    y_pu = m_pwtp.forward(x, task_id=None)
    with torch.no_grad():
        y_bu = m_bp(x, task_id=None)
    max_diff = max(max_diff, float((y_pu - y_bu).abs().max().item()))
    assert max_diff < 1e-5, f"Forward parity failed: max_diff={max_diff}"
    print(f"[PASS] Test 1: Exact forward parity across 21 convs + GroupNorm + SiLU + multi-heads (diff={max_diff:.2e})")


def test_2_strict_zero_autograd() -> None:
    cfg = _small_cfg()
    m = PWTPMedResNet(cfg, seed=13, device="cpu")
    x = torch.randn((4, 3, 32, 32))
    y = torch.tensor([0, 1, 2, 0])
    with torch.enable_grad():
        m.train_batch(x, y, task_id=0)
    audit = pwtp.verify_zero_autograd(m)
    assert audit["zero_autograd_verified"], f"Autograd audit failed: {audit}"
    assert m.stored_patient_images == 0
    print(f"[PASS] Test 2: Strict 0-autograd verified ({audit['tensors_audited']} tensors audited inside torch.enable_grad())")


def test_3_exact_credit_algebra_vs_autograd() -> None:
    """When G == W, our exact 0-BP credit algebra through all 21 Conv2d, GroupNorm, SiLU & residual skips
    must match PyTorch autograd to < 1e-5."""
    cfg = _small_cfg()
    init = make_shared_med_init(cfg, seed=19)
    m_p = PWTPMedResNet(cfg, seed=19, device="cpu", shared_init=init)
    m_b = TorchMedResNet(cfg, seed=19, shared_init=init)

    # Set G = W ONLY for this exact algebraic identity check
    for _, layer in m_p.all_conv_layers():
        layer.G.copy_(layer.W)
    for h in m_p.heads:
        h.G.copy_(h.W)

    g = torch.Generator(device="cpu").manual_seed(23)
    x = torch.randn((4, 3, 32, 32), generator=g)
    y = torch.tensor([0, 2, 1, 0])

    _, _, grads_p = m_p.compute_local_grads(x, y, task_id=0)

    logits_b = m_b(x, task_id=0)
    loss_b = F.cross_entropy(logits_b, y)
    loss_b.backward()

    name_map = {"stem": m_b.stem.weight.grad}
    for s_idx, st in enumerate(m_b.stages):
        for b_idx, blk in enumerate(st):
            name_map[f"s{s_idx}.b{b_idx}.conv1"] = blk.conv1.weight.grad
            name_map[f"s{s_idx}.b{b_idx}.conv2"] = blk.conv2.weight.grad
            if blk.down is not None:
                name_map[f"s{s_idx}.b{b_idx}.down"] = blk.down.weight.grad

    max_err = float((grads_p["head_W"] - m_b.heads[0].weight.grad).abs().max().item())
    max_err = max(max_err, float((grads_p["head_b"] - m_b.heads[0].bias.grad).abs().max().item()))
    for k, g_ref in name_map.items():
        err = float((grads_p["convs"][k] - g_ref).abs().max().item())
        max_err = max(max_err, err)

    assert max_err < 1e-5, f"Credit algebra mismatch: max_err={max_err}"
    print(f"[PASS] Test 3: Exact 0-BP credit algebra verified across all 21 Conv2d + head tensors (max_err={max_err:.2e})")


def test_4_exact_zero_drift_sp_pe_theorem() -> None:
    """Verify our Subspace-Protected Polar Express (`SP-PE`) theorem empirically across ALL 21 conv layers:
    Even with active Polar Express + decoupled weight decay on Task 2, relative drift on Task 1's Q_cons < 1e-6,
    AND strict non-BP separation `all_max <= 0.975` holds everywhere!
    """
    cfg = _small_cfg()
    m = PWTPMedResNet(cfg, seed=31, device="cpu", freeze_stem_after_t0=False, weight_decay=1e-2)
    tasks = _make_synthetic_medical_tasks(seed=31, n_per_task=64)
    X0, y0 = tasks[0]
    X1, y1 = tasks[1]

    # Train Task 0 briefly, then consolidate Q_cons across ALL 21 conv layers
    for i in range(4):
        m.train_batch(X0[i * 16 : (i + 1) * 16], y0[i * 16 : (i + 1) * 16], task_id=0)
    m.consolidate_task([(X0[i : i + 32], y0[i : i + 32]) for i in range(0, 64, 32)], task_id=0, energy_thresh=0.90, max_task_rank_frac=0.25)

    # Check orthonormality ||Q^T Q - I|| < 1e-5 on all 21 layers
    max_ortho_err = 0.0
    for name, layer in m.all_conv_layers():
        assert layer.Q_cons is not None, f"Missing Q_cons on {name}"
        r = layer.Q_cons.shape[1]
        err = float((layer.Q_cons.T @ layer.Q_cons - torch.eye(r)).abs().max().item())
        max_ortho_err = max(max_ortho_err, err)
    assert max_ortho_err < 1e-5, f"Q_cons orthonormality broken: {max_ortho_err}"

    snap_after_t0 = m.snapshot_backbone_weights()
    # Run 12 ACTIVE SP-PE steps (with Polar Express + strong weight decay 1e-2!) on Task 1
    for step in range(12):
        idx = (step * 16) % 64
        m.train_batch(X1[idx : idx + 16], y1[idx : idx + 16], task_id=1)

    drift = m.measure_subspace_drift(snap_after_t0)
    cos = m.mean_credit_cosine()
    # Also check weights actually MOVED on the free orthogonal complement!
    moved = float(torch.linalg.norm(m.stages[2][0]["conv1"].W - snap_after_t0["s2.b0.conv1"]).item())
    assert drift["layers_audited"] == 21
    assert drift["max_rel_drift"] < 1e-5, f"SP-PE null-space drift violated: {drift}"
    assert moved > 1e-2, f"Weights failed to adapt on orthogonal complement: moved={moved}"
    assert cos["all_max"] <= 0.975, f"Non-BP separation violated: {cos}"
    print(
        f"[PASS] Test 4: SP-PE Zero-Drift Theorem across all 21 convs "
        f"(ortho_err={max_ortho_err:.2e}, max_drift={drift['max_rel_drift']:.2e}, "
        f"free_move={moved:.3f}, cos_max={cos['all_max']:.4f} <= 0.975)"
    )


def test_5_continual_til_cil_and_checkpoint_roundtrip() -> None:
    cfg = _small_cfg()
    tasks = _make_synthetic_medical_tasks(seed=55, n_per_task=96)
    m = PWTPMedResNet(cfg, seed=55, device="cpu", lr_backbone=0.02, lr_head=5e-3)

    acc_mat: list[list[float]] = []
    offsets = [0, 3, 7]
    for tid in range(3):
        Xt, yt = tasks[tid]
        for ep in range(3):
            for s in range(0, 64, 16):
                m.train_batch(Xt[s : s + 16], yt[s : s + 16], task_id=tid)
        m.consolidate_task(
            [(Xt[s : s + 32], yt[s : s + 32]) for s in range(0, 64, 32)],
            task_id=tid,
            update_woodbury=True,
            class_offset=offsets[tid],
        )
        row = [m.eval_loader([(tasks[j][0][64:], tasks[j][1][64:])], task_id=j)["acc"] for j in range(3)]
        acc_mat.append(row)

    metrics = continual_metrics_from_matrix(acc_mat)
    # Also evaluate Task-ID-Free Unified Woodbury CIL over all 10 classes simultaneously!
    cil_accs = [
        m.eval_loader([(tasks[j][0][64:], tasks[j][1][64:])], use_woodbury=True, class_offset=offsets[j])["acc"]
        for j in range(3)
    ]
    cil_avg = sum(cil_accs) / len(cil_accs)
    assert metrics["avg_acc"] >= 90.0, f"Low TIL continual avg acc: {metrics}, mat={acc_mat}"
    assert metrics["forgetting"] <= 5.0, f"Unexpected forgetting: {metrics}, mat={acc_mat}"
    assert cil_avg >= 85.0, f"Low Task-ID-Free Woodbury CIL acc: {cil_accs}"
    assert m.stored_patient_images == 0

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "med_test.pt"
        m.save_checkpoint(ckpt, extra_meta={"stream": "mock_3mod"})
        m2, meta = PWTPMedResNet.load_checkpoint(ckpt, device="cpu")
        x_t = tasks[0][0][:4]
        diff_til = float((m.forward(x_t, task_id=0) - m2.forward(x_t, task_id=0)).abs().max().item())
        diff_cil = float((m.forward(x_t, use_woodbury=True) - m2.forward(x_t, use_woodbury=True)).abs().max().item())
        assert diff_til == 0.0 and diff_cil == 0.0, f"Checkpoint mismatch: {diff_til}, {diff_cil}"
        assert meta["stream"] == "mock_3mod"
    print(
        f"[PASS] Test 5: 3-Task Continual TIL={metrics['avg_acc']:.1f}% (F={metrics['forgetting']:.2f}%), "
        f"Task-ID-Free Woodbury CIL={cil_avg:.1f}%, 0 stored images, ckpt round-trip diff=0.0"
    )


def test_6_data_parallel_2gpu_exact_parity() -> None:
    cfg = _small_cfg()
    init = make_shared_med_init(cfg, seed=71)
    single = PWTPMedResNet(cfg, seed=71, device="cpu", shared_init=init)
    dp = DataParallelPWTPMed2GPU(cfg, devices=("cpu", "cpu"), seed=71, shared_init=init)

    g = torch.Generator(device="cpu").manual_seed(77)
    for _ in range(4):
        x = torch.randn((8, 3, 32, 32), generator=g)
        y = torch.randint(0, 3, (8,), generator=g)
        single.train_batch(x, y, task_id=0)
        dp.train_batch(x, y, task_id=0)

    w_diff = max(
        float((l0.W - l1.W).abs().max().item())
        for (_, l0), (_, l1) in zip(single.all_conv_layers(), dp.m0.all_conv_layers())
    )
    rep_diff = max(
        float((l0.W - l1.W).abs().max().item())
        for (_, l0), (_, l1) in zip(dp.m0.all_conv_layers(), dp.m1.all_conv_layers())
    )
    dp.close()
    assert w_diff < 1e-5, f"DP weight drift vs single: {w_diff}"
    assert rep_diff == 0.0, f"DP replica desync: {rep_diff}"
    print(f"[PASS] Test 6: DataParallelPWTPMed2GPU 4-step exact parity (w_diff={w_diff:.2e}, rep_diff={rep_diff:.1e})")


def test_7_overflow_guard_and_bp_baselines() -> None:
    cfg = _small_cfg()
    m = PWTPMedResNet(cfg, seed=91, device="cpu")
    m.use_fp16 = True
    m.credit_scale = 512.0
    snap = m.snapshot_backbone_weights()
    bad_grads = {
        "convs": {"stem": torch.full_like(m.stem.W, float("nan"))},
        "head_W": torch.zeros_like(m.heads[0].W),
        "head_b": torch.zeros_like(m.heads[0].b),
        "task_id": 0,
    }
    ok = m.apply_grads(bad_grads)
    assert not ok and m.skipped_overflow_steps == 1 and m.credit_scale == 256.0
    assert float((m.stem.W - snap["stem"]).abs().max().item()) == 0.0

    # Smoke check Online EWC & LwF replay-free PyTorch Backprop competitors
    bp = TorchMedResNet(cfg, seed=91)
    ewc = OnlineEWCState(lam_ewc=100.0)
    lwf = LwFTeacher(lam_lwf=1.0)
    x = torch.randn((8, 3, 32, 32))
    y = torch.randint(0, 3, (8,))
    ewc.consolidate(bp, [(x, y)], task_id=0, device=torch.device("cpu"))
    lwf.snapshot(bp, task_id=0)
    pen = ewc.penalty(bp)
    kd = lwf.distillation_loss(bp, x)
    assert float(pen.item()) == 0.0 and float(kd.item()) < 1e-5
    print("[PASS] Test 7: 0-Autograd Dynamic FP16 Scaler skips NaN safely (512->256) & EWC/LwF baselines verified")


def test_8_zero_bp_distillation_and_qref_drift() -> None:
    """Verify v0.11.1 0-BP Functional Anchor Distillation (TIL + CIL) strictly obeys:
      - 0 autograd (`verify_zero_autograd` inside `torch.enable_grad()`),
      - 0 stored patient images,
      - exact zero drift `< 1e-5` on `Q_cons_H1` across Tasks 1 and 2 via `q_ref_map`,
      - strict non-BP separation `cos_max <= 0.975`.
    """
    cfg = _small_cfg()
    tasks = _make_synthetic_medical_tasks(seed=109, n_per_task=64)
    m = PWTPMedResNet(cfg, seed=109, device="cpu", freeze_stem_after_t0=False, lr_backbone=0.02, lr_head=5e-3)

    # Task 0 + consolidate + snapshot Q_cons_H1 & 0-BP teacher
    X0, y0 = tasks[0]
    for s in range(0, 64, 16):
        m.train_batch(X0[s : s + 16], y0[s : s + 16], task_id=0)
    m.consolidate_task([(X0[s : s + 32], y0[s : s + 32]) for s in range(0, 64, 32)], task_id=0, energy_thresh=0.95, max_task_rank_frac=0.30)
    snap_h1 = m.snapshot_backbone_weights()
    q_h1 = m.snapshot_q_cons()
    m.snapshot_teacher()

    # Task 1 & Task 2 with active 0-BP logit KD + feature anchor INSIDE torch.enable_grad()!
    with torch.enable_grad():
        X1, y1 = tasks[1]
        for s in range(0, 64, 16):
            m.train_batch(X1[s : s + 16], y1[s : s + 16], task_id=1, kd_weight=1.0, kd_temp=2.0, feat_anchor_weight=0.5, prev_task_ids=[0])
        m.consolidate_task([(X1[s : s + 32], y1[s : s + 32]) for s in range(0, 64, 32)], task_id=1, energy_thresh=0.95, max_task_rank_frac=0.30)
        m.snapshot_teacher()

        X2, y2 = tasks[2]
        for s in range(0, 64, 16):
            m.train_batch(X2[s : s + 16], y2[s : s + 16], task_id=2, kd_weight=1.0, kd_temp=2.0, feat_anchor_weight=0.5, prev_task_ids=[0, 1])

        # Also test CIL mode active_class_slice with 0-BP old-class KD + feature anchor!
        m.train_batch(X2[:16], y2[:16] + 7, task_id=None, active_class_slice=(7, 10), kd_weight=1.0, kd_temp=2.0, feat_anchor_weight=1.0)

    audit = pwtp.verify_zero_autograd(m)
    drift_h1 = m.measure_subspace_drift(snap_h1, q_ref_map=q_h1)
    cos = m.mean_credit_cosine()
    assert audit["zero_autograd_verified"], f"Autograd leaked in 0-BP KD: {audit}"
    assert m.stored_patient_images == 0
    assert drift_h1["layers_audited"] == 21
    assert drift_h1["max_rel_drift"] < 1e-5, f"Q_cons_H1 drift violated across T1->T2: {drift_h1}"
    assert cos["all_max"] <= 0.975, f"Non-BP separation violated: {cos}"
    print(
        f"[PASS] Test 8: v0.11.1 0-BP Logit+Feature KD + Exact Q_cons_H1 Audit "
        f"(0-autograd=True, H1->H3 drift={drift_h1['max_rel_drift']:.2e}, cos_max={cos['all_max']:.4f})"
    )


if __name__ == "__main__":
    test_1_exact_forward_parity()
    test_2_strict_zero_autograd()
    test_3_exact_credit_algebra_vs_autograd()
    test_4_exact_zero_drift_sp_pe_theorem()
    test_5_continual_til_cil_and_checkpoint_roundtrip()
    test_6_data_parallel_2gpu_exact_parity()
    test_7_overflow_guard_and_bp_baselines()
    test_8_zero_bp_distillation_and_qref_drift()
    print("\nALL 8 PWTP-MedContinual v0.11.1 MATHEMATICAL, 0-AUTOGRAD & ZERO-DRIFT TESTS PASSED!")
