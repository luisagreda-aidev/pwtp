"""PWTP — Polar-Woodbury Target Propagation Scientific Framework (v1.0.0 — TMLR Edition).

Strictly zero-backpropagation deep learning across CPU and multi-GPU architectures:
  - 0 `loss.backward()` calls (`requires_grad=False`, `@torch.no_grad()` globally)
  - Adaptive-Lambda Group Gauss-Newton credit (`cos_max <= 0.9477 < 0.975`)
  - Associative scale-invariant two-sided Woodbury curvature + Minimax Polar Express
  - Subspace-Protected Polar Express (`SP-PE`) & exact zero-drift continual consolidation (`Q_cons`)
  - GPU Model Zoo: Causal LLMs (`v0.8.0`), Rectified Flow DiT (`v0.9.0`), Protein LM (`v0.10.0`), Continual Medical Vision (`v0.11.0`)
  - Triton GPU kernels (including O(T) VRAM Flash-Credit attention & Fused AdamW+FP16) & 7 Rust NHWC CPU kernels
  - Pure 0-W-read Forward-Only Deep covariance probes & zero-replay continual learning
  - 206 standalone Lean 4.36.0 formal proofs (`0 Mathlib`, `0 sorryAx`, `29/29` neg controls)

Official Repository: https://github.com/luisagreda-aidev/pwtp
Zenodo Concept DOI:  https://doi.org/10.5281/zenodo.25641480
Zenodo v0.8.0 DOI:   https://doi.org/10.5281/zenodo.25706322
"""

from __future__ import annotations

from typing import Any

import torch

from wtp import (
    ContinualRGBNet,
    DEFAULT_MED_MODALITIES,
    DEFAULT_MED_NUM_CLASSES,
    DataParallelPWTP2GPU,
    DataParallelPWTP2GPUv07,
    DataParallelPWTP2GPUv08,
    DataParallelPWTPDiT2GPU,
    DataParallelPWTPMed2GPU,
    DataParallelPWTPProt2GPU,
    DeepPWTPResNet,
    DeepPWTPTransformer,
    DiTConfig,
    ExpCreditTransformer,
    FwdOnlyConvNet,
    FwdOnlyTransformer,
    LwFTeacher,
    MedResNetConfig,
    ModernLLMConfig,
    OnlineEWCState,
    ProtConfig,
    PWTPConvNet,
    PWTPDiT,
    PWTPMedResNet,
    PWTPModernLLM,
    PWTPModernLLMv07,
    PWTPModernLLMv08,
    PWTPProtLM,
    PWTPTransformer,
    TorchDiT,
    TorchMedResNet,
    TorchProtLM,
    TurboDeepPWTPResNet,
    TurboPWTPConvNet,
    TurboPWTPMLP,
    TurboPWTPTransformer,
    WTPNetwork,
    __concept_doi__,
    __repo_url__,
    __version__,
    __version_doi__,
    continual_metrics_from_matrix,
    decode_protein,
    encode_protein,
    make_shared_dit_init,
    make_shared_init,
    make_shared_med_init,
    make_shared_modern_llm_init,
    make_shared_prot_init,
    newton_schulz_polar,
    polar_express_gpu_batched_optimal,
    solve_adaptive_gram_inv,
)


def _iter_tensors(obj: Any, seen: set[int]) -> list[torch.Tensor]:
    found: list[torch.Tensor] = []
    if id(obj) in seen:
        return found
    seen.add(id(obj))
    if isinstance(obj, torch.Tensor):
        found.append(obj)
    elif isinstance(obj, (list, tuple, set)):
        for item in obj:
            found.extend(_iter_tensors(item, seen))
    elif isinstance(obj, dict):
        for v in obj.values():
            found.extend(_iter_tensors(v, seen))
    elif hasattr(obj, "__dict__"):
        for v in obj.__dict__.values():
            found.extend(_iter_tensors(v, seen))
    return found


def verify_zero_autograd(model: Any) -> dict[str, Any]:
    """Audit that every tensor owned by a PWTP model has `requires_grad=False` and `grad is None`."""
    tensors = _iter_tensors(model, set())
    bad_req = sum(1 for t in tensors if t.requires_grad)
    bad_grad = sum(1 for t in tensors if t.grad is not None)
    return {
        "tensors_audited": len(tensors),
        "requires_grad_true": bad_req,
        "non_none_grad": bad_grad,
        "zero_autograd_verified": (len(tensors) > 0 and bad_req == 0 and bad_grad == 0),
    }


__all__ = [
    "__version__",
    "__concept_doi__",
    "__version_doi__",
    "__repo_url__",
    "verify_zero_autograd",
    "WTPNetwork",
    "PWTPConvNet",
    "PWTPTransformer",
    "TurboPWTPMLP",
    "TurboPWTPConvNet",
    "TurboPWTPTransformer",
    "DeepPWTPTransformer",
    "DeepPWTPResNet",
    "ExpCreditTransformer",
    "TurboDeepPWTPResNet",
    "FwdOnlyTransformer",
    "FwdOnlyConvNet",
    "ContinualRGBNet",
    "ModernLLMConfig",
    "PWTPModernLLM",
    "DataParallelPWTP2GPU",
    "PWTPModernLLMv07",
    "DataParallelPWTP2GPUv07",
    "PWTPModernLLMv08",
    "DataParallelPWTP2GPUv08",
    "DiTConfig",
    "PWTPDiT",
    "DataParallelPWTPDiT2GPU",
    "TorchDiT",
    "make_shared_dit_init",
    "ProtConfig",
    "PWTPProtLM",
    "DataParallelPWTPProt2GPU",
    "TorchProtLM",
    "encode_protein",
    "decode_protein",
    "make_shared_prot_init",
    "DEFAULT_MED_MODALITIES",
    "DEFAULT_MED_NUM_CLASSES",
    "MedResNetConfig",
    "PWTPMedResNet",
    "DataParallelPWTPMed2GPU",
    "TorchMedResNet",
    "OnlineEWCState",
    "LwFTeacher",
    "continual_metrics_from_matrix",
    "make_shared_med_init",
    "make_shared_init",
    "make_shared_modern_llm_init",
    "newton_schulz_polar",
    "polar_express_gpu_batched_optimal",
    "solve_adaptive_gram_inv",
]
