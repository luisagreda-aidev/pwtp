"""Polar-Woodbury Target Propagation (`wtp`) — Core Zero-Backpropagation Engines.

All PWTP engines run strictly inside `@torch.no_grad()` with `requires_grad=False`
on every trainable parameter (`loss.backward()` is never invoked).
"""

from __future__ import annotations

__version__ = "0.12.0"
__concept_doi__ = "10.5281/zenodo.25641480"
__version_doi__ = "10.5281/zenodo.25706322"
__repo_url__ = "https://github.com/luisagreda-aidev/pwtp"

from .deep_pwtp import DeepPWTPResNet, DeepPWTPTransformer
from .exp_continual_rgb import ContinualRGBNet
from .exp_fwd_only_deep import FwdOnlyConvNet, FwdOnlyTransformer
from .exp_resnet_turbo import TurboDeepPWTPResNet
from .exp_tf_credit import ExpCreditTransformer
from .pwtp_llm_gpu import (
    DataParallelPWTP2GPU,
    ModernLLMConfig,
    PWTPModernLLM,
    make_shared_modern_llm_init,
)
from .pwtp_llm_gpu_v07 import DataParallelPWTP2GPUv07, PWTPModernLLMv07
from .pwtp_llm_gpu_v08 import (
    DataParallelPWTP2GPUv08,
    PWTPModernLLMv08,
    polar_express_gpu_batched_optimal,
    solve_adaptive_gram_inv,
)
from .pwtp_dit_gpu import (
    DataParallelPWTPDiT2GPU,
    DiTConfig,
    PWTPDiT,
    TorchDiT,
    make_shared_dit_init,
)
from .pwtp_prot_gpu import (
    DataParallelPWTPProt2GPU,
    ProtConfig,
    PWTPProtLM,
    TorchProtLM,
    decode_protein,
    encode_protein,
    make_shared_prot_init,
)
from .pwtp_med_continual import (
    DEFAULT_MED_MODALITIES,
    DEFAULT_MED_NUM_CLASSES,
    DataParallelPWTPMed2GPU,
    LwFTeacher,
    MedResNetConfig,
    OnlineEWCState,
    PWTPMedResNet,
    TorchMedResNet,
    continual_metrics_from_matrix,
    make_shared_med_init,
)
from .turbo_pwtp import TurboPWTPConvNet, TurboPWTPMLP, TurboPWTPTransformer
from .wtp_cnn import PWTPConvNet
from .wtp_core import WTPNetwork, make_shared_init, newton_schulz_polar
from .wtp_transformer import PWTPTransformer

__all__ = [
    "__version__",
    "__concept_doi__",
    "__version_doi__",
    "__repo_url__",
    # Core & Modern CPU engines (v0.1-v0.5.1)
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
    # Pure Forward-Only (0-W-read) & Zero-Replay Continual Learning
    "FwdOnlyTransformer",
    "FwdOnlyConvNet",
    "ContinualRGBNet",
    # GPU-Scale Modern Causal LLMs (v0.6.2-v0.8.0 Apex-GPU)
    "ModernLLMConfig",
    "PWTPModernLLM",
    "DataParallelPWTP2GPU",
    "PWTPModernLLMv07",
    "DataParallelPWTP2GPUv07",
    "PWTPModernLLMv08",
    "DataParallelPWTP2GPUv08",
    # Visual Generative Flow Matching / DiT (v0.9.0)
    "DiTConfig",
    "PWTPDiT",
    "DataParallelPWTPDiT2GPU",
    "TorchDiT",
    "make_shared_dit_init",
    # Protein Language Model (v0.10.0)
    "ProtConfig",
    "PWTPProtLM",
    "DataParallelPWTPProt2GPU",
    "TorchProtLM",
    "encode_protein",
    "decode_protein",
    "make_shared_prot_init",
    # Replay-Free Continual Medical Vision (v0.11.0)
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
    # Mathematical primitives & shared deterministic init
    "make_shared_init",
    "make_shared_modern_llm_init",
    "newton_schulz_polar",
    "polar_express_gpu_batched_optimal",
    "solve_adaptive_gram_inv",
]
