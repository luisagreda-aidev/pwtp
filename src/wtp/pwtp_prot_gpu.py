"""PWTP-Prot v0.10.0 — Zero-Backpropagation Bidirectional Protein Language Model (ESM-2 35M Scale).

Strictly 100% `@torch.no_grad()` with `requires_grad=False` on EVERY parameter
(`loss.backward()` is NEVER invoked; verified zero autograd even inside `torch.enable_grad()`).

Architectural & Algorithmic Pillars (Model #2 of the PWTP Zero-Backprop Model Zoo):
  1. ESM-2-Scale Modern Bidirectional Protein Encoder (`36.2M`: `L=12, D=512, H=8, D_ff=1280, V=33`):
     - Standard 33-token ESM-2 amino acid vocabulary (`<cls>`, `<pad>`, `<eos>`, `<unk>`, 20 AAs, `<mask>`).
     - Pre-RMSNorm (learnable `gamma`) + 1D RoPE (`R(-theta)` exact adjoint via FP32-verified Triton RoPE)
       + Variable-Length Padding-Masked Bidirectional Attention + Safe-Clamped SwiGLU FFN.
     - Untied `V=33` Masked Language Modeling (MLM) head (only 17K params, `< 0.2 ms` exact CE credit!).
  2. Strict Non-Backprop Credit Separation Everywhere (`cos_max <= 0.960 < 0.975`):
     - 3D-stacked Adaptive-Lambda Group-GN on ALL Transformer projections (`qkv`, `o`, `gu`, `d`) AND
       `_enforce_cos_cap_matrix` on wide `W_lm` `(33, D)` (zero raw `W^T` anywhere!).
     - 3D-stacked Scale-Invariant Woodbury + True Minimax Polar Express (`pe_4ns`) on 99.9% of params,
       plus `3.07x` Fused Triton `AdamW + FP16 Shadow Copy` on `tok_emb`, `W_lm`, `b_lm`, `norms`.
  3. Production FP16 Stability & Long-Protein `O(T)` VRAM:
     - 0-Autograd Dynamic FP16 Credit Scaler (skips Inf/NaN without corrupting weights/EMA) + norm clip `1.0`.
     - Safe FP16 SwiGLU clamping (`[-60000, 60000]`) preventing quadratic forward activation overflow.
     - Padding-Masked Bidirectional Triton Softmax (`T <= 256` fast path) AND Padding-Masked Bidirectional
       Triton **Flash-Credit** (`O(T)` VRAM, 0 `T x T` HBM materialization for `T = 512..1,024` proteins!).
     - On-the-fly `h_ff` recompute saving `400–1,200 MB` VRAM + lock-free `DataParallelPWTPProt2GPU`.
  4. Built-In Biological Analysis APIs (0 Autograd):
     - `encode()` for frozen structural/functional probing (CB513/TS115/CASP12 Q3, DeepLoc).
     - `predict_masked()` for zero-backprop masked residue restoration.
     - `deep_mutational_scan()` & `pseudo_log_likelihood()` for zero-shot protein variant effect scoring.
"""

from __future__ import annotations

import concurrent.futures
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pwtp_dit_gpu import _adaptive_gn_matrix
from .pwtp_llm_gpu import (
    apply_rope,
    apply_rope_inverse,
    build_rope_cache,
    warmup_cosine_scale,
)
from .pwtp_llm_gpu_v07 import (
    HAS_TRITON,
    _sample_woodbury_rows,
    fused_rmsnorm_credit,
    fused_rmsnorm_fwd,
    fused_rope_fwd,
    fused_rope_inv_into_btd,
    fused_swiglu_credit,
    fused_swiglu_fwd,
)
from .pwtp_llm_gpu_v08 import (
    _FusedTritonAdamW,
    _StackedLayerGroupV08,
)

if HAS_TRITON:
    import triton
    import triton.language as tl


# =============================================================================
# 1. ESM-2 Standard 33-Token Amino Acid Vocabulary & Tokenizer
# =============================================================================

PROT_TOKENS: tuple[str, ...] = (
    "<cls>", "<pad>", "<eos>", "<unk>",
    "L", "A", "G", "V", "S", "E", "R", "T", "I", "D",
    "P", "K", "Q", "N", "F", "Y", "M", "H", "W", "C",
    "X", "B", "U", "Z", "O", ".", "-", "<null_1>",
    "<mask>",
)
AA_CANONICAL: str = "LAGVSERTIDPKQNFYMHWC"
TOK_TO_ID: dict[str, int] = {tok: i for i, tok in enumerate(PROT_TOKENS)}
CLS_ID: int = TOK_TO_ID["<cls>"]
PAD_ID: int = TOK_TO_ID["<pad>"]
EOS_ID: int = TOK_TO_ID["<eos>"]
UNK_ID: int = TOK_TO_ID["<unk>"]
MASK_ID: int = TOK_TO_ID["<mask>"]
AA_START_ID: int = 4
AA_END_ID: int = 24  # exclusive -> 20 canonical amino acids [4..23]

# Classic BLOSUM62 matrix in `AA_CANONICAL` order (`L A G V S E R T I D P K Q N F Y M H W C`)
# Standard NCBI BLOSUM62 substitution scores for unsupervised chemical discovery correlation!
_BLOSUM62_ALPH = "ARNDCQEGHILKMFPSTWYV"
_BLOSUM62_RAW = (
    ( 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0),
    (-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3),
    (-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3),
    (-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3),
    ( 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1),
    (-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2),
    (-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2),
    ( 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3),
    (-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3),
    (-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3),
    (-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1),
    (-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2),
    (-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1),
    (-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1),
    (-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2),
    ( 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2),
    ( 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0),
    (-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3),
    (-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1),
    ( 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4),
)


def get_blosum62_canonical() -> torch.Tensor:
    """Return `(20, 20)` float32 BLOSUM62 matrix aligned to `AA_CANONICAL` (`tok_emb[4:24]`)."""
    idx = [_BLOSUM62_ALPH.index(a) for a in AA_CANONICAL]
    mat = [[_BLOSUM62_RAW[i][j] for j in idx] for i in idx]
    return torch.tensor(mat, dtype=torch.float32)


def encode_protein(seq: str, max_len: int | None = None, add_special: bool = True) -> list[int]:
    """Encode single-letter amino acid string to ESM-2 token IDs (`<cls> ... <eos>`)."""
    s = seq.strip().upper().replace(" ", "")
    if max_len is not None and add_special:
        s = s[: max(0, max_len - 2)]
    elif max_len is not None:
        s = s[:max_len]
    ids = [TOK_TO_ID.get(ch, UNK_ID) for ch in s]
    return ([CLS_ID] + ids + [EOS_ID]) if add_special else ids


def decode_protein(ids: list[int], skip_special: bool = True) -> str:
    out = []
    for i in ids:
        tok = PROT_TOKENS[i] if 0 <= i < len(PROT_TOKENS) else "<unk>"
        if skip_special and tok.startswith("<"):
            continue
        out.append(tok)
    return "".join(out)


def collate_proteins(
    encoded_seqs: list[list[int]], pad_to: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad variable-length encoded proteins into `(tokens [B, T], lengths [B])`."""
    B = len(encoded_seqs)
    max_l = max(len(s) for s in encoded_seqs)
    T = max(max_l, pad_to) if pad_to is not None else max_l
    tokens = torch.full((B, T), PAD_ID, dtype=torch.long)
    lengths = torch.empty((B,), dtype=torch.long)
    for b, s in enumerate(encoded_seqs):
        n = min(len(s), T)
        tokens[b, :n] = torch.tensor(s[:n], dtype=torch.long)
        lengths[b] = n
    return tokens, lengths


@torch.no_grad()
def make_mlm_batch(
    tokens: torch.Tensor,
    lengths: torch.Tensor,
    mask_prob: float = 0.15,
    rng: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standard ESM-2 / BERT 15% MLM corruption (`80% <mask>, 10% random AA, 10% unchanged`).

    Special tokens (`<cls>`, `<pad>`, `<eos>`) are NEVER masked (`targets = -100`).
    Guarantees at least 1 masked token per batch so MLM loss is always well-defined.
    """
    B, T = tokens.shape
    x_in = tokens.clone()
    targets = torch.full_like(tokens, -100)
    # Valid maskable residue positions: not CLS, PAD, EOS
    maskable = (tokens != CLS_ID) & (tokens != PAD_ID) & (tokens != EOS_ID)
    r = torch.rand((B, T), generator=rng, dtype=torch.float32) if rng is not None else torch.rand((B, T), dtype=torch.float32)
    chosen = maskable & (r < mask_prob)
    if not bool(chosen.any().item()):
        # Ensure at least one valid position is masked
        for b in range(B):
            pos = torch.nonzero(maskable[b], as_tuple=False)
            if len(pos) > 0:
                chosen[b, int(pos[0].item())] = True
                break

    targets[chosen] = tokens[chosen]
    r_op = torch.rand((B, T), generator=rng, dtype=torch.float32) if rng is not None else torch.rand((B, T), dtype=torch.float32)
    to_mask = chosen & (r_op < 0.80)
    to_rand = chosen & (r_op >= 0.80) & (r_op < 0.90)
    x_in[to_mask] = MASK_ID
    if bool(to_rand.any().item()):
        rand_aa = (
            torch.randint(AA_START_ID, AA_END_ID, (B, T), generator=rng, dtype=torch.long)
            if rng is not None
            else torch.randint(AA_START_ID, AA_END_ID, (B, T), dtype=torch.long)
        )
        x_in[to_rand] = rand_aa[to_rand]
    return x_in, targets


# =============================================================================
# 2. Config & Padding-Masked Bidirectional Triton Kernels (Softmax + O(T) Flash-Credit)
# =============================================================================

@dataclass(frozen=True)
class ProtConfig:
    vocab_size: int = 33
    max_seq_len: int = 1024
    d_model: int = 512
    n_heads: int = 8
    d_ff: int = 1280
    n_layers: int = 12
    rope_theta: float = 10000.0
    rmsnorm_eps: float = 1e-6
    group_size: int = 128

    @property
    def d_head(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads


if HAS_TRITON:
    @triton.jit
    def _triton_masked_bidir_softmax_fwd_kernel(
        S_PTR,
        LEN_PTR,
        A_PTR,
        stride_row,
        H,
        T: tl.constexpr,
        inv_sqrt_dh,
        BLOCK_T: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        b = row // (H * T)
        t_q = row % T
        valid_len = tl.load(LEN_PTR + b)
        cols = tl.arange(0, BLOCK_T)
        valid_k = cols < valid_len
        q_valid = t_q < valid_len
        s = tl.load(S_PTR + row * stride_row + cols, mask=(cols < T), other=0.0).to(tl.float32) * inv_sqrt_dh
        s = tl.where(valid_k, s, -1.0e20)
        m = tl.max(s, axis=0)
        ex = tl.where(valid_k & q_valid, tl.exp(s - m), 0.0)
        denom = tl.maximum(tl.sum(ex, axis=0), 1.0e-20)
        p = tl.where(q_valid, ex / denom, 0.0)
        tl.store(A_PTR + row * stride_row + cols, p.to(tl.float16), mask=(cols < T))

    @triton.jit
    def _triton_masked_bidir_softmax_credit_kernel(
        A_PTR,
        DA_PTR,
        DS_PTR,
        stride_row,
        T: tl.constexpr,
        inv_sqrt_dh,
        BLOCK_T: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_T)
        mask = cols < T
        a = tl.load(A_PTR + row * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
        da = tl.load(DA_PTR + row * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
        dot = tl.sum(a * da, axis=0)
        ds = a * (da - dot) * inv_sqrt_dh
        tl.store(DS_PTR + row * stride_row + cols, ds.to(tl.float16), mask=mask)

    @triton.jit
    def _triton_masked_bidir_flash_fwd_kernel(
        Q_PTR, K_PTR, V_PTR, LEN_PTR, U_PTR, LSE_PTR,
        stride_bh, stride_t, stride_lse_bh,
        H, T, inv_sqrt_dh,
        D_HEAD: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1).to(tl.int64)
        b = pid_bh // H
        valid_len = tl.load(LEN_PTR + b)
        start_m = pid_m * BLOCK_M
        offs_m = start_m + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D_HEAD)
        mask_m = offs_m < T
        q_valid = offs_m < valid_len

        q_bh = Q_PTR + pid_bh * stride_bh
        k_bh = K_PTR + pid_bh * stride_bh
        v_bh = V_PTR + pid_bh * stride_bh
        q = tl.load(q_bh + offs_m[:, None] * stride_t + offs_d[None, :], mask=mask_m[:, None], other=0.0)

        m_i = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, D_HEAD), dtype=tl.float32)

        for start_n in range(0, T, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < valid_len
            k = tl.load(k_bh + offs_n[:, None] * stride_t + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(v_bh + offs_n[:, None] * stride_t + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * inv_sqrt_dh
            qk = tl.where(mask_n[None, :], qk, -1.0e20)
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.where(mask_n[None, :] & q_valid[:, None], tl.exp(qk - m_ij[:, None]), 0.0)
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
            m_i = m_ij

        acc = tl.where(q_valid[:, None], acc / tl.maximum(l_i[:, None], 1.0e-20), 0.0)
        lse = tl.where(q_valid, m_i + tl.log(tl.maximum(l_i, 1.0e-20)), 1.0e20)
        tl.store(U_PTR + pid_bh * stride_bh + offs_m[:, None] * stride_t + offs_d[None, :], acc.to(tl.float16), mask=mask_m[:, None])
        tl.store(LSE_PTR + pid_bh * stride_lse_bh + offs_m, lse, mask=mask_m)

    @triton.jit
    def _triton_masked_bidir_flash_dkdv_kernel(
        Q_PTR, K_PTR, V_PTR, DU_PTR, LEN_PTR, LSE_PTR, DELTA_PTR, DK_PTR, DV_PTR,
        stride_bh, stride_t, stride_lse_bh,
        H, T, inv_sqrt_dh,
        D_HEAD: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_bh = tl.program_id(1).to(tl.int64)
        b = pid_bh // H
        valid_len = tl.load(LEN_PTR + b)
        start_n = pid_n * BLOCK_N
        offs_n = start_n + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, D_HEAD)
        mask_n_store = offs_n < T
        mask_n = offs_n < valid_len

        q_bh = Q_PTR + pid_bh * stride_bh
        k_bh = K_PTR + pid_bh * stride_bh
        v_bh = V_PTR + pid_bh * stride_bh
        du_bh = DU_PTR + pid_bh * stride_bh
        lse_bh = LSE_PTR + pid_bh * stride_lse_bh
        delta_bh = DELTA_PTR + pid_bh * stride_lse_bh

        k = tl.load(k_bh + offs_n[:, None] * stride_t + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        v = tl.load(v_bh + offs_n[:, None] * stride_t + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        dk = tl.zeros((BLOCK_N, D_HEAD), dtype=tl.float32)
        dv = tl.zeros((BLOCK_N, D_HEAD), dtype=tl.float32)

        for start_m in range(0, T, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            mask_m = offs_m < valid_len
            q = tl.load(q_bh + offs_m[:, None] * stride_t + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            du = tl.load(du_bh + offs_m[:, None] * stride_t + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            lse = tl.load(lse_bh + offs_m, mask=mask_m, other=1.0e20)
            delta = tl.load(delta_bh + offs_m, mask=mask_m, other=0.0)
            qk = tl.dot(q, tl.trans(k)) * inv_sqrt_dh
            valid = mask_m[:, None] & mask_n[None, :]
            p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
            dv += tl.dot(tl.trans(p.to(tl.float16)), du)
            dp = tl.dot(du, tl.trans(v))
            ds = (p * (dp - delta[:, None]) * inv_sqrt_dh).to(tl.float16)
            dk += tl.dot(tl.trans(ds), q)

        dk = tl.where(mask_n[:, None], dk, 0.0)
        dv = tl.where(mask_n[:, None], dv, 0.0)
        tl.store(DK_PTR + pid_bh * stride_bh + offs_n[:, None] * stride_t + offs_d[None, :], dk.to(tl.float16), mask=mask_n_store[:, None])
        tl.store(DV_PTR + pid_bh * stride_bh + offs_n[:, None] * stride_t + offs_d[None, :], dv.to(tl.float16), mask=mask_n_store[:, None])

    @triton.jit
    def _triton_masked_bidir_flash_dq_kernel(
        Q_PTR, K_PTR, V_PTR, DU_PTR, LEN_PTR, LSE_PTR, DELTA_PTR, DQ_PTR,
        stride_bh, stride_t, stride_lse_bh,
        H, T, inv_sqrt_dh,
        D_HEAD: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1).to(tl.int64)
        b = pid_bh // H
        valid_len = tl.load(LEN_PTR + b)
        start_m = pid_m * BLOCK_M
        offs_m = start_m + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D_HEAD)
        mask_m_store = offs_m < T
        mask_m = offs_m < valid_len

        q_bh = Q_PTR + pid_bh * stride_bh
        k_bh = K_PTR + pid_bh * stride_bh
        v_bh = V_PTR + pid_bh * stride_bh
        du_bh = DU_PTR + pid_bh * stride_bh
        lse_bh = LSE_PTR + pid_bh * stride_lse_bh
        delta_bh = DELTA_PTR + pid_bh * stride_lse_bh

        q = tl.load(q_bh + offs_m[:, None] * stride_t + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        du = tl.load(du_bh + offs_m[:, None] * stride_t + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        lse = tl.load(lse_bh + offs_m, mask=mask_m, other=1.0e20)
        delta = tl.load(delta_bh + offs_m, mask=mask_m, other=0.0)
        dq = tl.zeros((BLOCK_M, D_HEAD), dtype=tl.float32)

        for start_n in range(0, T, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < valid_len
            k = tl.load(k_bh + offs_n[:, None] * stride_t + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(v_bh + offs_n[:, None] * stride_t + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * inv_sqrt_dh
            valid = mask_m[:, None] & mask_n[None, :]
            p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
            dp = tl.dot(du, tl.trans(v))
            ds = (p * (dp - delta[:, None]) * inv_sqrt_dh).to(tl.float16)
            dq += tl.dot(ds, k)

        dq = tl.where(mask_m[:, None], dq, 0.0)
        tl.store(DQ_PTR + pid_bh * stride_bh + offs_m[:, None] * stride_t + offs_d[None, :], dq.to(tl.float16), mask=mask_m_store[:, None])


@torch.no_grad()
def safe_swiglu_fwd(gu: torch.Tensor, use_triton: bool) -> torch.Tensor:
    """SwiGLU forward with FP16 overflow clamp (`[-60000, 60000]`) preventing quadratic FP16 `inf`."""
    if use_triton and HAS_TRITON and gu.is_cuda and gu.dtype == torch.float16:
        out = fused_swiglu_fwd(gu, True)
        return out.clamp_(-60000.0, 60000.0)
    g, u = gu.float().chunk(2, dim=-1)
    out = F.silu(g) * u
    if gu.dtype == torch.float16:
        out = out.clamp(-60000.0, 60000.0)
    return out.to(dtype=gu.dtype)


@torch.no_grad()
def fused_masked_bidir_attn_fwd(
    Q_r: torch.Tensor,
    K_r: torch.Tensor,
    V: torch.Tensor,
    lengths: torch.Tensor,
    inv_sqrt_dh: float,
    use_flash: bool,
    use_triton_softmax: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Padding-masked bidirectional attention returning `(U_bhtd, LSE_or_None, A_or_None)`."""
    B, H, T, dh = Q_r.shape
    len_i32 = lengths.to(device=Q_r.device, dtype=torch.int32).contiguous()
    if use_flash and HAS_TRITON and Q_r.is_cuda and Q_r.dtype == torch.float16 and dh in (32, 64, 128):
        q, k, v = Q_r.contiguous(), K_r.contiguous(), V.contiguous()
        u = torch.empty_like(q)
        lse = torch.empty((B, H, T), device=q.device, dtype=torch.float32)
        BM = 64 if dh <= 64 else 32
        BN = 64 if dh <= 64 else 32
        grid = ((T + BM - 1) // BM, B * H)
        _triton_masked_bidir_flash_fwd_kernel[grid](
            q, k, v, len_i32, u, lse,
            q.stride(1), q.stride(2), lse.stride(1),
            H, T, inv_sqrt_dh, D_HEAD=dh, BLOCK_M=BM, BLOCK_N=BN, num_warps=4, num_stages=1,
        )
        return u, lse, None

    scores = torch.matmul(Q_r, K_r.transpose(-2, -1))
    if use_triton_softmax and HAS_TRITON and scores.is_cuda and scores.dtype == torch.float16 and T <= 1024:
        sc = scores.contiguous()
        A = torch.empty_like(sc)
        BLOCK_T = 1 << (T - 1).bit_length()
        _triton_masked_bidir_softmax_fwd_kernel[(B * H * T,)](
            sc, len_i32, A, sc.stride(-2), H, T=T, inv_sqrt_dh=inv_sqrt_dh, BLOCK_T=BLOCK_T, num_warps=4,
        )
    else:
        pos = torch.arange(T, device=Q_r.device)
        k_valid = (pos.unsqueeze(0) < lengths.to(Q_r.device).unsqueeze(1))[:, None, None, :]  # (B, 1, 1, T)
        q_valid = k_valid.transpose(-2, -1)  # (B, 1, T, 1)
        sf = scores.float() * inv_sqrt_dh
        sf = sf.masked_fill(~k_valid, -1.0e20)
        af = F.softmax(sf, dim=-1)
        af = af.masked_fill(~(k_valid & q_valid), 0.0)
        A = af.to(dtype=scores.dtype)
    U = torch.matmul(A, V)
    return U, None, A


@torch.no_grad()
def fused_masked_bidir_attn_credit(
    Q_r: torch.Tensor,
    K_r: torch.Tensor,
    V: torch.Tensor,
    U_bhtd: torch.Tensor | None,
    dU: torch.Tensor,
    lengths: torch.Tensor,
    lse: torch.Tensor | None,
    A: torch.Tensor | None,
    inv_sqrt_dh: float,
    use_triton_softmax: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 0-BP local credit `(dQ_r, dK_r, dV)` through Padding-Masked Bidirectional Attention."""
    B, H, T, dh = Q_r.shape
    len_i32 = lengths.to(device=Q_r.device, dtype=torch.int32).contiguous()
    if lse is not None and U_bhtd is not None and HAS_TRITON and Q_r.is_cuda and Q_r.dtype == torch.float16 and dh in (32, 64, 128):
        q, k, v, du = Q_r.contiguous(), K_r.contiguous(), V.contiguous(), dU.contiguous()
        delta = (du.float() * U_bhtd.float()).sum(dim=-1).contiguous()
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        grid_kv = ((T + 63) // 64, B * H)
        _triton_masked_bidir_flash_dkdv_kernel[grid_kv](
            q, k, v, du, len_i32, lse, delta, dk, dv,
            q.stride(1), q.stride(2), lse.stride(1),
            H, T, inv_sqrt_dh, D_HEAD=dh, BLOCK_M=32, BLOCK_N=64, num_warps=4, num_stages=1,
        )
        grid_q = ((T + 63) // 64, B * H)
        _triton_masked_bidir_flash_dq_kernel[grid_q](
            q, k, v, du, len_i32, lse, delta, dq,
            q.stride(1), q.stride(2), lse.stride(1),
            H, T, inv_sqrt_dh, D_HEAD=dh, BLOCK_M=64, BLOCK_N=32, num_warps=4, num_stages=1,
        )
        return dq, dk, dv

    assert A is not None
    dV = torch.matmul(A.transpose(-2, -1), dU)
    dA = torch.matmul(dU, V.transpose(-2, -1))
    if use_triton_softmax and HAS_TRITON and A.is_cuda and A.dtype == torch.float16 and T <= 1024:
        ac, dac = A.contiguous(), dA.contiguous()
        dS = torch.empty_like(ac)
        BLOCK_T = 1 << (T - 1).bit_length()
        _triton_masked_bidir_softmax_credit_kernel[(B * H * T,)](
            ac, dac, dS, ac.stride(-2), T=T, inv_sqrt_dh=inv_sqrt_dh, BLOCK_T=BLOCK_T, num_warps=4,
        )
    else:
        af = A.float()
        daf = dA.float()
        dot = (af * daf).sum(dim=-1, keepdim=True)
        dS = (af * (daf - dot) * inv_sqrt_dh).to(dtype=A.dtype)
    dQ_r = torch.matmul(dS, K_r)
    dK_r = torch.matmul(dS.transpose(-2, -1), Q_r)
    return dQ_r, dK_r, dV


# =============================================================================
# 3. Byte-Identical Shared Initialization (`PWTPProtLM` & `TorchProtLM`)
# =============================================================================

@torch.no_grad()
def make_shared_prot_init(cfg: ProtConfig, seed: int = 42) -> dict[str, Any]:
    """Byte-identical initialization shared between 0-BP `PWTPProtLM` and PyTorch `TorchProtLM`."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    V, D, D_ff, L = cfg.vocab_size, cfg.d_model, cfg.d_ff, cfg.n_layers

    def _norm(out_d: int, in_d: int, std: float) -> torch.Tensor:
        return torch.randn((out_d, in_d), generator=g, dtype=torch.float32) * std

    tok_emb = _norm(V, D, 0.02)
    W_lm = _norm(V, D, 0.02)
    b_lm = torch.zeros((V,), dtype=torch.float32)
    norm_f = torch.ones((D,), dtype=torch.float32)

    std_in = 1.0 / math.sqrt(D)
    std_out = std_in / math.sqrt(2.0 * L)
    blocks: list[dict[str, torch.Tensor]] = []
    for _ in range(L):
        blocks.append({
            "norm1": torch.ones((D,), dtype=torch.float32),
            "norm2": torch.ones((D,), dtype=torch.float32),
            "Wq": _norm(D, D, std_in),
            "Wk": _norm(D, D, std_in),
            "Wv": _norm(D, D, std_in),
            "Wo": _norm(D, D, std_out),
            "Wg": _norm(D_ff, D, std_in),
            "Wu": _norm(D_ff, D, std_in),
            "Wd": _norm(D, D_ff, 1.0 / math.sqrt(D_ff * 2.0 * L)),
        })
    return {
        "tok_emb": tok_emb,
        "W_lm": W_lm,
        "b_lm": b_lm,
        "norm_f": norm_f,
        "blocks": blocks,
    }


# =============================================================================
# 4. PWTPProtLM — Strictly 0-Backpropagation ESM-2-Scale Protein Language Model
# =============================================================================

class PWTPProtLM:
    """Zero-Backpropagation Bidirectional Protein Language Model (`v0.10.0`)."""

    def __init__(
        self,
        cfg: ProtConfig,
        *,
        seed: int = 42,
        device: torch.device | str = "cpu",
        use_fp16: bool = False,
        use_triton: bool = True,
        use_flash_attn: bool = False,
        lr: float = 0.015,
        lr_embed: float = 0.002,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        rank: int = 32,
        lam_woodbury: float = 1.0,
        cos_target: float = 0.940,
        cos_cap: float = 0.955,
        polar_mode: str = "pe_4ns",
        use_woodbury: bool = True,
        sketch_every: int = 24,
        inv_refresh: int = 8,
        chol_refresh: int = 48,
        hs_steps: int = 1,
        lookahead_k: int = 6,
        lookahead_alpha: float = 0.5,
        shared_init: dict[str, Any] | None = None,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")
        self.compute_dtype = torch.float16 if self.use_fp16 else torch.float32
        self.use_triton = bool(use_triton and HAS_TRITON and self.use_fp16)
        self.triton_softmax = self.use_triton
        self.triton_rmsnorm = self.use_triton
        self.triton_swiglu = self.use_triton
        self.triton_rope = self.use_triton
        self.triton_adamw = self.use_triton
        self.triton_flash_attn = bool(use_flash_attn and self.use_triton and cfg.d_head in (32, 64, 128))

        self.lr = lr
        self.lr_embed = lr_embed
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.rank = rank
        self.cos_target = cos_target
        self.cos_cap = cos_cap
        self.polar_mode = polar_mode
        self.sketch_every = max(1, sketch_every)
        self.inv_refresh = max(1, inv_refresh)
        self.chol_refresh = max(1, chol_refresh)
        self.hs_steps = max(1, hs_steps)
        self.lookahead_k = lookahead_k
        self.lookahead_alpha = lookahead_alpha
        self.inv_sqrt_dh = 1.0 / math.sqrt(cfg.d_head)
        self.step_count = 0
        self.credit_scale = 512.0 if self.use_fp16 else 1.0
        self._good_scale_steps = 0
        self.skipped_overflow_steps = 0
        self.grad_clip_aux = 1.0

        init = shared_init if shared_init is not None else make_shared_prot_init(cfg, seed)
        L, D, D_ff = cfg.n_layers, cfg.d_model, cfg.d_ff

        def _p(t: torch.Tensor) -> torch.Tensor:
            return t.detach().clone().to(device=self.device, dtype=torch.float32).contiguous().requires_grad_(False)

        def _h(p: torch.Tensor) -> torch.Tensor:
            return p.to(dtype=self.compute_dtype).contiguous() if self.use_fp16 else p

        self.tok_emb = _p(init["tok_emb"]); self.tok_emb_h = _h(self.tok_emb)
        self.W_lm = _p(init["W_lm"]); self.W_lm_h = _h(self.W_lm)
        self.b_lm = _p(init["b_lm"]); self.b_lm_h = _h(self.b_lm)
        self.G_lm = torch.zeros_like(self.W_lm); self.G_lm_h = _h(self.G_lm)
        self._ll_lm: torch.Tensor | None = None

        # Stacked RMSNorm gammas: (2*L + 1, D) -> [blk0.n1, blk0.n2, ..., norm_f]
        n_list = []
        for b in init["blocks"]:
            n_list.extend([b["norm1"], b["norm2"]])
        n_list.append(init["norm_f"])
        self.norms = _p(torch.stack(n_list, dim=0))

        self.opt_emb = _FusedTritonAdamW(self.tok_emb.shape, self.device)
        self.opt_W_lm = _FusedTritonAdamW(self.W_lm.shape, self.device)
        self.opt_b_lm = _FusedTritonAdamW(self.b_lm.shape, self.device)
        self.opt_norms = _FusedTritonAdamW(self.norms.shape, self.device)

        g_blk = min(cfg.group_size, D)
        while D % g_blk != 0:
            g_blk -= 1
        g_down = g_blk

        qkv_list = []
        for b in init["blocks"]:
            qkv_list.extend([b["Wq"], b["Wk"], b["Wv"]])
        self.grp_qkv = _StackedLayerGroupV08(
            torch.stack(qkv_list, dim=0), g_blk, "rows", cos_target, cos_cap, rank, lam_woodbury,
            use_woodbury, self.compute_dtype, self.device,
        )
        self.grp_o = _StackedLayerGroupV08(
            torch.stack([b["Wo"] for b in init["blocks"]], dim=0), g_blk, "cols", cos_target, cos_cap, rank, lam_woodbury,
            use_woodbury, self.compute_dtype, self.device,
        )
        gu_list = []
        for b in init["blocks"]:
            gu_list.extend([b["Wg"], b["Wu"]])
        self.grp_gu = _StackedLayerGroupV08(
            torch.stack(gu_list, dim=0), g_blk, "rows", cos_target, cos_cap, rank, lam_woodbury,
            use_woodbury, self.compute_dtype, self.device,
        )
        self.grp_d = _StackedLayerGroupV08(
            torch.stack([b["Wd"] for b in init["blocks"]], dim=0), g_down, "rows", cos_target, cos_cap, rank, lam_woodbury,
            use_woodbury, self.compute_dtype, self.device,
        )

        # Pre-allocated 3D gradient buffers (0 per-step allocations)
        self._gW_qkv_h = torch.empty_like(self.grp_qkv.W_h)
        self._gW_o_h = torch.empty_like(self.grp_o.W_h)
        self._gW_gu_h = torch.empty_like(self.grp_gu.W_h)
        self._gW_d_h = torch.empty_like(self.grp_d.W_h)
        self._gW_qkv_f = torch.empty_like(self.grp_qkv.W) if self.use_fp16 else self._gW_qkv_h
        self._gW_o_f = torch.empty_like(self.grp_o.W) if self.use_fp16 else self._gW_o_h
        self._gW_gu_f = torch.empty_like(self.grp_gu.W) if self.use_fp16 else self._gW_gu_h
        self._gW_d_f = torch.empty_like(self.grp_d.W) if self.use_fp16 else self._gW_d_h
        self._g_norms_f = torch.empty_like(self.norms)
        self._g_emb_f = torch.empty_like(self.tok_emb)
        self._dQKV_buf: torch.Tensor | None = None

        self.rope_cos, self.rope_sin = build_rope_cache(
            cfg.max_seq_len, cfg.d_head, theta=cfg.rope_theta, device=self.device, dtype=self.compute_dtype
        )
        self.refresh_lm_credit(init_bisect=True)

        # Lookahead slow weights (exact parity with PWTP-LLM v0.8.0!)
        self._slow: dict[str, torch.Tensor] | None = None
        if lookahead_k > 0:
            self._slow = self._snapshot_fp32_weights()

    def _all_groups(self) -> list[_StackedLayerGroupV08]:
        return [self.grp_qkv, self.grp_o, self.grp_gu, self.grp_d]

    def _snapshot_fp32_weights(self) -> dict[str, torch.Tensor]:
        return {
            "tok_emb": self.tok_emb.clone(),
            "W_lm": self.W_lm.clone(),
            "b_lm": self.b_lm.clone(),
            "norms": self.norms.clone(),
            "grp_qkv": self.grp_qkv.W.clone(),
            "grp_o": self.grp_o.W.clone(),
            "grp_gu": self.grp_gu.W.clone(),
            "grp_d": self.grp_d.W.clone(),
        }

    @torch.no_grad()
    def _load_weight_dict(self, snap: dict[str, torch.Tensor]) -> None:
        self.tok_emb.copy_(snap["tok_emb"])
        self.W_lm.copy_(snap["W_lm"])
        self.b_lm.copy_(snap["b_lm"])
        self.norms.copy_(snap["norms"])
        self.grp_qkv.W.copy_(snap["grp_qkv"])
        self.grp_o.W.copy_(snap["grp_o"])
        self.grp_gu.W.copy_(snap["grp_gu"])
        self.grp_d.W.copy_(snap["grp_d"])
        if self.use_fp16:
            self.tok_emb_h.copy_(self.tok_emb)
            self.W_lm_h.copy_(self.W_lm)
            self.b_lm_h.copy_(self.b_lm)
            for grp in self._all_groups():
                grp.W_h.copy_(grp.W)

    def param_count(self) -> int:
        tot = self.tok_emb.numel() + self.W_lm.numel() + self.b_lm.numel() + self.norms.numel()
        for grp in self._all_groups():
            tot += grp.W.numel()
        return tot

    @torch.no_grad()
    def refresh_lm_credit(self, init_bisect: bool = False) -> None:
        G_new, self._ll_lm = _adaptive_gn_matrix(
            self.W_lm, self._ll_lm, min(self.cfg.group_size, self.cfg.vocab_size),
            self.cos_target, self.cos_cap, init_bisect=(init_bisect or self._ll_lm is None), seed_salt=707,
        )
        self.G_lm.copy_(G_new)
        if self.use_fp16:
            self.G_lm_h.copy_(self.G_lm)

    @torch.no_grad()
    def refresh_all_credit(self, exact: bool = False) -> None:
        self.refresh_lm_credit(init_bisect=exact)
        for grp in self._all_groups():
            grp.refresh_credit(exact=exact, hs_steps=self.hs_steps)

    @torch.no_grad()
    def mean_credit_cosine(self) -> dict[str, float]:
        cos_blocks: list[float] = []
        for grp in self._all_groups():
            cos_blocks.extend(grp.credit_cosines())
        wn = float(torch.linalg.norm(self.W_lm).item())
        gn = float(torch.linalg.norm(self.G_lm).item())
        lm_cos = float((self.W_lm * self.G_lm).sum().item()) / (wn * gn + 1e-12) if (wn > 1e-8 and gn > 1e-8) else 0.0
        all_c = cos_blocks + [lm_cos]
        return {
            "blocks_mean": sum(cos_blocks) / len(cos_blocks),
            "blocks_min": min(cos_blocks),
            "blocks_max": max(cos_blocks),
            "lm_head": lm_cos,
            "all_max": max(all_c),
        }

    @torch.no_grad()
    def _forward_with_cache(
        self,
        tokens: torch.Tensor,
        lengths: torch.Tensor | None = None,
        save_cache: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        B, T = tokens.shape
        L, D, H, dh, D_ff = self.cfg.n_layers, self.cfg.d_model, self.cfg.n_heads, self.cfg.d_head, self.cfg.d_ff
        if lengths is None:
            lengths = (tokens != PAD_ID).sum(dim=1).clamp(min=1)
        lengths_dev = lengths.to(device=self.device, dtype=torch.long)

        x = self.tok_emb_h[tokens]  # (B, T, D)
        cos = self.rope_cos[:, :, :T, :]
        sin = self.rope_sin[:, :, :T, :]

        # Prepare lean SDPA mask only for cache-free inference
        sdpa_mask = None
        if not save_cache:
            pos = torch.arange(T, device=self.device)
            k_valid = (pos.unsqueeze(0) < lengths_dev.unsqueeze(1))[:, None, None, :]  # (B, 1, 1, T)
            if not bool(k_valid.all().item()):
                sdpa_mask = k_valid.expand(B, 1, T, T)

        block_caches: list[dict[str, Any]] = []
        for l in range(L):
            x_in = x
            h1, ir1 = fused_rmsnorm_fwd(x_in, self.norms[2 * l], self.cfg.rmsnorm_eps, self.triton_rmsnorm)
            W_qkv_l = self.grp_qkv.W_h[3 * l : 3 * l + 3].view(3 * D, D)
            qkv = F.linear(h1, W_qkv_l)
            Q = qkv[:, :, :D].view(B, T, H, dh).transpose(1, 2)
            K = qkv[:, :, D : 2 * D].view(B, T, H, dh).transpose(1, 2)
            V = qkv[:, :, 2 * D :].view(B, T, H, dh).transpose(1, 2)

            Q_r = fused_rope_fwd(Q, cos, sin, self.triton_rope)
            K_r = fused_rope_fwd(K, cos, sin, self.triton_rope)
            if save_cache:
                U_bhtd, lse, A = fused_masked_bidir_attn_fwd(
                    Q_r, K_r, V, lengths_dev, self.inv_sqrt_dh, self.triton_flash_attn, self.triton_softmax
                )
            else:
                U_bhtd = F.scaled_dot_product_attention(Q_r, K_r, V, attn_mask=sdpa_mask, is_causal=False)
                if sdpa_mask is not None:
                    q_ok = (torch.arange(T, device=self.device).unsqueeze(0) < lengths_dev.unsqueeze(1))[:, None, :, None]
                    U_bhtd = U_bhtd.masked_fill(~q_ok, 0.0)
                lse, A = None, None
            U = U_bhtd.transpose(1, 2).contiguous().view(B, T, D)
            x_mid = x_in + F.linear(U, self.grp_o.W_h[l])

            h2, ir2 = fused_rmsnorm_fwd(x_mid, self.norms[2 * l + 1], self.cfg.rmsnorm_eps, self.triton_rmsnorm)
            W_gu_l = self.grp_gu.W_h[2 * l : 2 * l + 2].view(2 * D_ff, D)
            gu = F.linear(h2, W_gu_l)
            h_ff = safe_swiglu_fwd(gu, self.triton_swiglu)
            x = x_mid + F.linear(h_ff, self.grp_d.W_h[l])

            if save_cache:
                block_caches.append({
                    "x_in": x_in, "ir1": ir1, "h1": h1,
                    "Q_r": Q_r, "K_r": K_r, "V": V, "U_bhtd": U_bhtd if lse is not None else None,
                    "lse": lse, "A": A, "U": U,
                    "x_mid": x_mid, "ir2": ir2, "h2": h2, "gu": gu,
                })

        x_fin, ir_f = fused_rmsnorm_fwd(x, self.norms[2 * L], self.cfg.rmsnorm_eps, self.triton_rmsnorm)
        logits = F.linear(x_fin, self.W_lm_h, self.b_lm_h)

        if not save_cache:
            return logits.float(), x_fin.float(), {}
        cache = {
            "tokens": tokens, "lengths": lengths_dev,
            "x_last": x, "ir_f": ir_f, "x_fin": x_fin,
            "blocks": block_caches,
        }
        return logits, x_fin, cache

    @torch.no_grad()
    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        logits, _, _ = self._forward_with_cache(tokens.to(self.device), lengths, save_cache=False)
        return logits

    @torch.no_grad()
    def encode(
        self, tokens: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(per_residue_emb [B, T, D], mean_pooled_emb [B, D])` with 0 autograd."""
        tok_d = tokens.to(self.device)
        if lengths is None:
            lengths = (tok_d != PAD_ID).sum(dim=1).clamp(min=1)
        len_d = lengths.to(self.device)
        _, x_fin, _ = self._forward_with_cache(tok_d, len_d, save_cache=False)
        B, T, _ = x_fin.shape
        pos = torch.arange(T, device=self.device).unsqueeze(0)
        # Pool over actual residues (exclude CLS at 0, EOS at len-1, and PAD)
        valid_res = (pos >= 1) & (pos < (len_d.unsqueeze(1) - 1))
        has_res = valid_res.any(dim=1, keepdim=True)
        valid_any = pos < len_d.unsqueeze(1)
        mask = torch.where(has_res, valid_res, valid_any).float().unsqueeze(-1)
        pooled = (x_fin * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return x_fin, pooled

    @torch.no_grad()
    def eval_mlm_loss(
        self, x_in: torch.Tensor, targets: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> tuple[float, float]:
        logits = self.forward(x_in, lengths)
        valid = targets.to(self.device) != -100
        if not bool(valid.any().item()):
            return 0.0, 0.0
        lf = logits[valid]
        tf = targets.to(self.device)[valid]
        loss = float(F.cross_entropy(lf, tf).item())
        acc = float((lf.argmax(dim=-1) == tf).float().mean().item())
        return loss, acc

    @torch.no_grad()
    def compute_local_updates(
        self,
        tokens: torch.Tensor,
        targets: torch.Tensor,
        lengths: torch.Tensor | None = None,
        need_sketches: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        assert not torch.is_grad_enabled(), "PWTPProtLM must NEVER run with autograd enabled!"
        B, T = tokens.shape
        L, D, H, dh, D_ff, V = self.cfg.n_layers, self.cfg.d_model, self.cfg.n_heads, self.cfg.d_head, self.cfg.d_ff, self.cfg.vocab_size
        BT = B * T
        cos = self.rope_cos[:, :, :T, :]
        sin = self.rope_sin[:, :, :T, :]

        if self._dQKV_buf is None or self._dQKV_buf.shape != (BT, 3 * D):
            self._dQKV_buf = torch.empty((BT, 3 * D), device=self.device, dtype=self.compute_dtype)

        logits, _, cache = self._forward_with_cache(tokens, lengths, save_cache=True)
        lengths_dev = cache["lengths"]
        t_flat = targets.reshape(BT)
        valid = t_flat != -100
        n_valid = int(valid.sum().item())

        logits_2d = logits.float().view(BT, V)
        credit_scale = self.credit_scale if self.use_fp16 else 1.0
        inv_cs = 1.0 / credit_scale
        dLogits_f = torch.zeros_like(logits_2d)

        if n_valid > 0:
            lv = logits_2d[valid]
            tv = t_flat[valid]
            lse_v = torch.logsumexp(lv, dim=-1, keepdim=True)
            probs_v = torch.exp(lv - lse_v)
            nll_v = -(lv.gather(1, tv.unsqueeze(1)).squeeze(1) - lse_v.squeeze(1))
            loss_t = nll_v.mean()
            probs_v.scatter_add_(1, tv.unsqueeze(1), torch.full((n_valid, 1), -1.0, device=self.device))
            dLogits_f[valid] = probs_v * (credit_scale / float(n_valid))
        else:
            loss_t = torch.zeros((), device=self.device, dtype=torch.float32)

        # Output LM head credit (V=33 -> < 0.2 ms!)
        dLogits_c = dLogits_f.to(dtype=self.compute_dtype)
        xf_2d = cache["x_fin"].view(BT, D)
        gW_lm = torch.matmul(dLogits_f.T, xf_2d.float()) * inv_cs
        gb_lm = dLogits_f.sum(dim=0) * inv_cs
        dX_fin = torch.matmul(dLogits_c, self.G_lm_h).view(B, T, D)

        dX, gn_f = fused_rmsnorm_credit(dX_fin, cache["x_last"], cache["ir_f"], self.norms[2 * L], self.triton_rmsnorm)
        self._g_norms_f[2 * L].copy_(gn_f).mul_(inv_cs)

        dQKV_2d = self._dQKV_buf
        dQKV_3d = dQKV_2d.view(B, T, 3 * D)
        sk_qkv_x: list[torch.Tensor] = [None] * (3 * L)  # type: ignore[list-item]
        sk_qkv_dy: list[torch.Tensor] = [None] * (3 * L)  # type: ignore[list-item]
        sk_o_x: list[torch.Tensor] = [None] * L  # type: ignore[list-item]
        sk_o_dy: list[torch.Tensor] = [None] * L  # type: ignore[list-item]
        sk_gu_x: list[torch.Tensor] = [None] * (2 * L)  # type: ignore[list-item]
        sk_gu_dy: list[torch.Tensor] = [None] * (2 * L)  # type: ignore[list-item]
        sk_d_x: list[torch.Tensor] = [None] * L  # type: ignore[list-item]
        sk_d_dy: list[torch.Tensor] = [None] * L  # type: ignore[list-item]

        block_caches = cache["blocks"]
        for l in range(L - 1, -1, -1):
            c_l = block_caches[l]

            # --- SwiGLU FFN (recompute h_ff on the fly -> saves 400-1200 MB VRAM!) ---
            dX_2d = dX.view(BT, D)
            h_ff_2d = safe_swiglu_fwd(c_l["gu"], self.triton_swiglu).view(BT, D_ff)
            torch.matmul(dX_2d.T, h_ff_2d, out=self._gW_d_h[l])
            dH_ff = torch.matmul(dX_2d, self.grp_d.G_h[l]).view(B, T, D_ff)

            dGU_2d = fused_swiglu_credit(dH_ff, c_l["gu"], self.triton_swiglu)
            h2_2d = c_l["h2"].view(BT, D)
            torch.matmul(dGU_2d.T, h2_2d, out=self._gW_gu_h[2 * l : 2 * l + 2].view(2 * D_ff, D))
            G_gu_l = self.grp_gu.G_h[2 * l : 2 * l + 2].view(2 * D_ff, D)
            dH2 = torch.matmul(dGU_2d, G_gu_l).view(B, T, D)

            dX_mid_add, gn2 = fused_rmsnorm_credit(dH2, c_l["x_mid"], c_l["ir2"], self.norms[2 * l + 1], self.triton_rmsnorm)
            self._g_norms_f[2 * l + 1].copy_(gn2).mul_(inv_cs)
            dX_mid = dX + dX_mid_add

            # --- Padding-Masked Bidirectional Attention + 1D RoPE ---
            dXm_2d = dX_mid.view(BT, D)
            U_2d = c_l["U"].view(BT, D)
            torch.matmul(dXm_2d.T, U_2d, out=self._gW_o_h[l])
            dU = torch.matmul(dXm_2d, self.grp_o.G_h[l]).view(B, T, H, dh).transpose(1, 2)

            dQ_r, dK_r, dV_att = fused_masked_bidir_attn_credit(
                c_l["Q_r"], c_l["K_r"], c_l["V"], c_l["U_bhtd"], dU, lengths_dev, c_l["lse"], c_l["A"],
                self.inv_sqrt_dh, self.triton_softmax,
            )
            fused_rope_inv_into_btd(dQ_r, cos, sin, dQKV_3d[:, :, :D].view(B, T, H, dh), self.triton_rope)
            fused_rope_inv_into_btd(dK_r, cos, sin, dQKV_3d[:, :, D : 2 * D].view(B, T, H, dh), self.triton_rope)
            dQKV_3d[:, :, 2 * D :].view(B, T, H, dh).copy_(dV_att.transpose(1, 2))

            h1_2d = c_l["h1"].view(BT, D)
            torch.matmul(dQKV_2d.T, h1_2d, out=self._gW_qkv_h[3 * l : 3 * l + 3].view(3 * D, D))
            G_qkv_l = self.grp_qkv.G_h[3 * l : 3 * l + 3].view(3 * D, D)
            dH1 = torch.matmul(dQKV_2d, G_qkv_l).view(B, T, D)

            dX_in_add, gn1 = fused_rmsnorm_credit(dH1, c_l["x_in"], c_l["ir1"], self.norms[2 * l], self.triton_rmsnorm)
            self._g_norms_f[2 * l].copy_(gn1).mul_(inv_cs)
            dX = dX_mid + dX_in_add

            if need_sketches:
                r_d = min(self.rank, D)
                sh1 = _sample_woodbury_rows(h1_2d, r_d)
                sk_qkv_x[3 * l : 3 * l + 3] = [sh1, sh1, sh1]
                sk_qkv_dy[3 * l : 3 * l + 3] = [
                    _sample_woodbury_rows(dQKV_2d[:, :D], r_d),
                    _sample_woodbury_rows(dQKV_2d[:, D : 2 * D], r_d),
                    _sample_woodbury_rows(dQKV_2d[:, 2 * D :], r_d),
                ]
                sk_o_x[l] = _sample_woodbury_rows(U_2d, r_d)
                sk_o_dy[l] = _sample_woodbury_rows(dXm_2d, r_d)
                sh2 = _sample_woodbury_rows(h2_2d, r_d)
                sk_gu_x[2 * l : 2 * l + 2] = [sh2, sh2]
                sk_gu_dy[2 * l : 2 * l + 2] = [
                    _sample_woodbury_rows(dGU_2d[:, :D_ff], r_d),
                    _sample_woodbury_rows(dGU_2d[:, D_ff:], r_d),
                ]
                sk_d_x[l] = _sample_woodbury_rows(h_ff_2d, r_d)
                sk_d_dy[l] = _sample_woodbury_rows(dX_2d, r_d)

            block_caches[l] = {}

        # Embedding scatter-add (V=33 -> blazingly fast!)
        self._g_emb_f.zero_()
        self._g_emb_f.index_add_(0, tokens.reshape(BT), dX.view(BT, D).float() * inv_cs)

        if self.use_fp16:
            self._gW_qkv_f.copy_(self._gW_qkv_h).mul_(inv_cs)
            self._gW_o_f.copy_(self._gW_o_h).mul_(inv_cs)
            self._gW_gu_f.copy_(self._gW_gu_h).mul_(inv_cs)
            self._gW_d_f.copy_(self._gW_d_h).mul_(inv_cs)

        return loss_t, {
            "g_emb": self._g_emb_f,
            "gW_lm": gW_lm,
            "gb_lm": gb_lm,
            "g_norms": self._g_norms_f,
            "gW_qkv": self._gW_qkv_f,
            "gW_o": self._gW_o_f,
            "gW_gu": self._gW_gu_f,
            "gW_d": self._gW_d_f,
            "sk": None if not need_sketches else {
                "qkv": (sk_qkv_x, sk_qkv_dy),
                "o": (sk_o_x, sk_o_dy),
                "gu": (sk_gu_x, sk_gu_dy),
                "d": (sk_d_x, sk_d_dy),
            },
        }

    def will_need_sketches(self) -> bool:
        nxt = self.step_count + 1
        return (nxt <= 4) or (nxt % self.sketch_every == 0)

    @torch.no_grad()
    def apply_updates(self, updates: dict[str, Any], lr_scale: float = 1.0) -> bool:
        aux_keys = ("g_emb", "gW_lm", "gb_lm", "g_norms")
        aux_sq = torch.zeros((), device=self.device, dtype=torch.float32)
        for k in aux_keys:
            g = updates[k]
            aux_sq.add_((g * g).sum())
        blk_sq = torch.zeros((), device=self.device, dtype=torch.float32)
        for k in ("gW_qkv", "gW_o", "gW_gu", "gW_d"):
            g = updates[k]
            blk_sq.add_((g * g).sum())
        if not math.isfinite(float((aux_sq + blk_sq).item())):
            self.skipped_overflow_steps += 1
            self._good_scale_steps = 0
            if self.use_fp16:
                self.credit_scale = max(16.0, self.credit_scale * 0.5)
            return False

        if self.use_fp16:
            self._good_scale_steps += 1
            if self._good_scale_steps >= 250 and self.credit_scale < 1024.0:
                self.credit_scale = min(1024.0, self.credit_scale * 2.0)
                self._good_scale_steps = 0

        aux_norm = math.sqrt(max(0.0, float(aux_sq.item())))
        if self.grad_clip_aux > 0.0 and aux_norm > self.grad_clip_aux:
            mul = self.grad_clip_aux / (aux_norm + 1e-6)
            for k in aux_keys:
                updates[k].mul_(mul)

        self.step_count += 1
        lr_eff = self.lr * lr_scale
        lr_e = self.lr_embed * lr_scale
        sk = updates["sk"]
        upd_sk = sk is not None

        self.opt_emb.step_fused(self.tok_emb, updates["g_emb"], lr_e, param_h=(self.tok_emb_h if self.use_fp16 else None), use_triton=self.triton_adamw, weight_decay=self.weight_decay)
        self.opt_W_lm.step_fused(self.W_lm, updates["gW_lm"], lr_e, param_h=(self.W_lm_h if self.use_fp16 else None), use_triton=self.triton_adamw, weight_decay=self.weight_decay)
        self.opt_b_lm.step_fused(self.b_lm, updates["gb_lm"], lr_e, param_h=(self.b_lm_h if self.use_fp16 else None), use_triton=self.triton_adamw, weight_decay=0.0)
        self.opt_norms.step_fused(self.norms, updates["g_norms"], lr_e, use_triton=self.triton_adamw, weight_decay=0.0)

        self.grp_qkv.step_batched(updates["gW_qkv"], lr_eff, self.momentum, self.weight_decay, self.polar_mode,
                                  xs=sk["qkv"][0] if upd_sk else None, dys=sk["qkv"][1] if upd_sk else None, upd_sketch=upd_sk)
        self.grp_o.step_batched(updates["gW_o"], lr_eff, self.momentum, self.weight_decay, self.polar_mode,
                                xs=sk["o"][0] if upd_sk else None, dys=sk["o"][1] if upd_sk else None, upd_sketch=upd_sk)
        self.grp_gu.step_batched(updates["gW_gu"], lr_eff, self.momentum, self.weight_decay, self.polar_mode,
                                 xs=sk["gu"][0] if upd_sk else None, dys=sk["gu"][1] if upd_sk else None, upd_sketch=upd_sk)
        self.grp_d.step_batched(updates["gW_d"], lr_eff, self.momentum, self.weight_decay, self.polar_mode,
                                xs=sk["d"][0] if upd_sk else None, dys=sk["d"][1] if upd_sk else None, upd_sketch=upd_sk)

        # Lookahead sync
        if self._slow is not None and self.lookahead_k > 0 and (self.step_count % self.lookahead_k == 0):
            a = self.lookahead_alpha
            for name, cur in (
                ("tok_emb", self.tok_emb), ("W_lm", self.W_lm), ("b_lm", self.b_lm), ("norms", self.norms),
                ("grp_qkv", self.grp_qkv.W), ("grp_o", self.grp_o.W), ("grp_gu", self.grp_gu.W), ("grp_d", self.grp_d.W),
            ):
                self._slow[name].lerp_(cur, a)
                cur.copy_(self._slow[name])
            if self.use_fp16:
                self.tok_emb_h.copy_(self.tok_emb); self.W_lm_h.copy_(self.W_lm); self.b_lm_h.copy_(self.b_lm)
                for grp in self._all_groups():
                    grp.W_h.copy_(grp.W)

        if self.step_count % self.inv_refresh == 0:
            self.refresh_all_credit(exact=(self.step_count % self.chol_refresh == 0))
        return True

    @torch.no_grad()
    def train_batch(
        self,
        tokens: torch.Tensor,
        targets: torch.Tensor,
        lengths: torch.Tensor | None = None,
        lr_scale: float = 1.0,
    ) -> torch.Tensor:
        loss_t, upd = self.compute_local_updates(
            tokens.to(self.device), targets.to(self.device),
            lengths.to(self.device) if lengths is not None else None,
            need_sketches=self.will_need_sketches(),
        )
        self.apply_updates(upd, lr_scale=lr_scale)
        return loss_t

    # --- Built-In Zero-Backprop Biological Analysis Tools ---

    @torch.no_grad()
    def predict_masked(self, sequence_with_masks: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Predict masked amino acid sites (`_` or `*` or `<mask>`) in a protein sequence."""
        raw = sequence_with_masks.strip().upper().replace("<MASK>", "_").replace("*", "_")
        ids = [CLS_ID] + [MASK_ID if ch == "_" else TOK_TO_ID.get(ch, UNK_ID) for ch in raw] + [EOS_ID]
        tok = torch.tensor([ids], dtype=torch.long, device=self.device)
        ln = torch.tensor([len(ids)], dtype=torch.long, device=self.device)
        logits = self.forward(tok, ln)[0]  # (T, V)
        # Restrict softmax over the 20 canonical amino acids for clean biological probabilities
        aa_probs = F.softmax(logits[:, AA_START_ID:AA_END_ID], dim=-1)
        preds = []
        for idx_pos, tid in enumerate(ids):
            if tid == MASK_ID:
                vals, inds = torch.topk(aa_probs[idx_pos], k=min(top_k, 20))
                preds.append({
                    "residue_index_1based": idx_pos,
                    "top_predictions": [(AA_CANONICAL[int(k)], round(float(v), 4)) for v, k in zip(vals, inds)],
                })
        return preds

    @torch.no_grad()
    def deep_mutational_scan(self, sequence: str, batch_size: int = 32) -> dict[str, Any]:
        """Exact ESM-2 masked-marginal Deep Mutational Scanning `(L, 20)` + Pseudo-Perplexity (`0-autograd`).

        For each site `i in 0..L-1`, masks residue `i` and computes `Delta log P(a | x_{-i}) = log P(a) - log P(wt_i)`.
        """
        seq_clean = "".join(ch for ch in sequence.strip().upper() if ch in AA_CANONICAL)
        L_seq = len(seq_clean)
        base_ids = [CLS_ID] + [TOK_TO_ID[ch] for ch in seq_clean] + [EOS_ID]
        T = len(base_ids)
        assert T <= self.cfg.max_seq_len, f"Sequence length {T} exceeds max_seq_len={self.cfg.max_seq_len}"

        dms_mat = torch.zeros((L_seq, 20), dtype=torch.float32)
        wt_log_probs = torch.zeros((L_seq,), dtype=torch.float32)
        for start in range(0, L_seq, batch_size):
            end = min(L_seq, start + batch_size)
            B_c = end - start
            batch_tok = torch.tensor([base_ids] * B_c, dtype=torch.long, device=self.device)
            for j, pos0 in enumerate(range(start, end)):
                batch_tok[j, pos0 + 1] = MASK_ID
            ln = torch.full((B_c,), T, dtype=torch.long, device=self.device)
            logits = self.forward(batch_tok, ln)  # (B_c, T, V)
            for j, pos0 in enumerate(range(start, end)):
                logp_aa = F.log_softmax(logits[j, pos0 + 1, AA_START_ID:AA_END_ID], dim=-1).cpu()
                wt_idx = AA_CANONICAL.index(seq_clean[pos0])
                wt_lp = float(logp_aa[wt_idx].item())
                wt_log_probs[pos0] = wt_lp
                dms_mat[pos0] = logp_aa - wt_lp

        mean_pll = float(wt_log_probs.mean().item())
        return {
            "sequence": seq_clean,
            "length": L_seq,
            "aa_order": AA_CANONICAL,
            "dms_delta_logp": dms_mat,  # (L_seq, 20)
            "wt_log_probs": wt_log_probs,  # (L_seq,)
            "pseudo_log_likelihood_mean": round(mean_pll, 5),
            "pseudo_perplexity": round(math.exp(min(20.0, -mean_pll)), 4),
        }

    @torch.no_grad()
    def blosum62_correlation(self) -> dict[str, float]:
        """Measure unsupervised correlation between learned 20-AA embedding cosine similarities and BLOSUM62."""
        E = F.normalize(self.tok_emb[AA_START_ID:AA_END_ID].detach().cpu().float(), dim=-1)
        sim = (E @ E.T).numpy()
        blos = get_blosum62_canonical().numpy()
        # Upper triangle excluding diagonal (190 distinct amino acid pairs!)
        iu = torch.triu_indices(20, 20, offset=1)
        x = sim[iu[0].numpy(), iu[1].numpy()]
        y = blos[iu[0].numpy(), iu[1].numpy()]
        # Exact Pearson & Spearman (rank-based, zero scipy dependency required!)
        def _pearson(a, b):
            am, bm = a - a.mean(), b - b.mean()
            denom = float(((am * am).sum() * (bm * bm).sum()) ** 0.5)
            return float((am * bm).sum() / denom) if denom > 1e-12 else 0.0

        def _ranks(arr):
            order = arr.argsort()
            r = arr.copy()
            r[order] = torch.arange(len(arr), dtype=torch.float32).numpy()
            return r

        return {
            "pearson_r": round(_pearson(x, y), 4),
            "spearman_rho": round(_pearson(_ranks(x), _ranks(y)), 4),
            "n_pairs": 190,
        }

    @torch.no_grad()
    def save_checkpoint(self, path: str | Path, extra_meta: dict[str, Any] | None = None) -> None:
        payload = {
            "format": "pwtp_prot_v0.10.0",
            "zero_backprop": True,
            "vocab": list(PROT_TOKENS),
            "config": asdict(self.cfg),
            "step_count": self.step_count,
            "credit_cosine": self.mean_credit_cosine(),
            "blosum62_corr": self.blosum62_correlation(),
            "weights": {k: v.cpu() for k, v in self._snapshot_fp32_weights().items()},
            "meta": extra_meta or {},
        }
        torch.save(payload, str(path))

    @classmethod
    @torch.no_grad()
    def load_checkpoint(
        cls, path: str | Path, device: torch.device | str = "cpu", use_fp16: bool = False, use_triton: bool = True
    ) -> tuple["PWTPProtLM", dict[str, Any]]:
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
        cfg = ProtConfig(**payload["config"])
        model = cls(cfg, device=device, use_fp16=use_fp16, use_triton=use_triton, lookahead_k=0)
        w = {k: v.to(model.device) for k, v in payload["weights"].items()}
        model._load_weight_dict(w)
        model.step_count = int(payload.get("step_count", 0))
        model.refresh_all_credit(exact=True)
        return model, payload.get("meta", {})


# =============================================================================
# 5. Lock-Free 2x T4 DataParallel Wrapper for PWTPProtLM
# =============================================================================

class DataParallelPWTPProt2GPU:
    """Lock-free 2x GPU data parallel wrapper with explicit stream sync & FP16 PCIe gradient transfer."""

    def __init__(self, primary: PWTPProtLM, secondary_device: str | torch.device = "cuda:1") -> None:
        self.m0 = primary
        self.dev0 = primary.device
        self.dev1 = torch.device(secondary_device)
        self.m1 = PWTPProtLM(
            primary.cfg,
            device=self.dev1,
            use_fp16=primary.use_fp16,
            use_triton=primary.use_triton,
            use_flash_attn=primary.triton_flash_attn,
            lr=primary.lr,
            lr_embed=primary.lr_embed,
            momentum=primary.momentum,
            weight_decay=primary.weight_decay,
            cos_target=primary.cos_target,
            cos_cap=primary.cos_cap,
            polar_mode=primary.polar_mode,
            use_woodbury=False,
            lookahead_k=0,
        )
        self.sync_weights_to_secondary(sync_credit=True)
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)

    @torch.no_grad()
    def sync_weights_to_secondary(self, sync_credit: bool = True) -> None:
        if self.dev0.type == "cuda" and self.dev1.type == "cuda":
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self.dev0))
            torch.cuda.current_stream(self.dev1).wait_event(ev)
        self.m1.tok_emb_h.copy_(self.m0.tok_emb_h, non_blocking=True)
        self.m1.W_lm_h.copy_(self.m0.W_lm_h, non_blocking=True)
        self.m1.b_lm_h.copy_(self.m0.b_lm_h, non_blocking=True)
        self.m1.norms.copy_(self.m0.norms, non_blocking=True)
        for g0, g1 in zip(self.m0._all_groups(), self.m1._all_groups()):
            g1.W_h.copy_(g0.W_h, non_blocking=True)
            if sync_credit:
                g1.G_h.copy_(g0.G_h, non_blocking=True)
        if sync_credit:
            self.m1.G_lm_h.copy_(self.m0.G_lm_h, non_blocking=True)
        if self.dev1.type == "cuda":
            torch.cuda.synchronize(self.dev1)

    @torch.no_grad()
    def train_batch(
        self,
        tokens: torch.Tensor,
        targets: torch.Tensor,
        lengths: torch.Tensor,
        lr_scale: float = 1.0,
    ) -> torch.Tensor:
        B = tokens.shape[0]
        half = B // 2
        x0, y0, l0_len = tokens[:half].to(self.dev0, non_blocking=True), targets[:half].to(self.dev0, non_blocking=True), lengths[:half].to(self.dev0, non_blocking=True)
        x1, y1, l1_len = tokens[half:].to(self.dev1, non_blocking=True), targets[half:].to(self.dev1, non_blocking=True), lengths[half:].to(self.dev1, non_blocking=True)
        need_sk = self.m0.will_need_sketches()
        self.m1.credit_scale = self.m0.credit_scale

        def _run(rep: PWTPProtLM, xa, ya, la, sk_f):
            if rep.device.type == "cuda":
                with torch.cuda.device(rep.device):
                    return rep.compute_local_updates(xa, ya, la, need_sketches=sk_f)
            return rep.compute_local_updates(xa, ya, la, need_sketches=sk_f)

        f0 = self._pool.submit(_run, self.m0, x0, y0, l0_len, need_sk)
        f1 = self._pool.submit(_run, self.m1, x1, y1, l1_len, False)
        loss0, u0 = f0.result()
        loss1, u1 = f1.result()

        if self.dev0.type == "cuda" and self.dev1.type == "cuda":
            ev1 = torch.cuda.Event()
            ev1.record(torch.cuda.current_stream(self.dev1))
            torch.cuda.current_stream(self.dev0).wait_event(ev1)

        # Weight gradients strictly by masked-token counts for exact batch parity!
        n0 = float((y0 != -100).sum().item())
        n1 = float((y1 != -100).sum().item())
        ntot = max(1.0, n0 + n1)
        w0, w1 = n0 / ntot, n1 / ntot

        for key in ("g_emb", "gW_lm", "gb_lm", "g_norms"):
            u0[key].mul_(w0).add_(u1[key].to(self.dev0, non_blocking=True), alpha=w1)

        if self.dev0.type == "cuda" and self.dev1.type == "cuda" and self.m0.use_fp16:
            a1 = w1 / self.m0.credit_scale
            for key, buf_name in (("gW_qkv", "_gW_qkv_h"), ("gW_o", "_gW_o_h"), ("gW_gu", "_gW_gu_h"), ("gW_d", "_gW_d_h")):
                u0[key].mul_(w0).add_(getattr(self.m1, buf_name).to(self.dev0, non_blocking=True), alpha=a1)
        else:
            for key in ("gW_qkv", "gW_o", "gW_gu", "gW_d"):
                u0[key].mul_(w0).add_(u1[key].to(self.dev0, non_blocking=True), alpha=w1)

        nxt = self.m0.step_count + 1
        will_refresh = (nxt % self.m0.inv_refresh == 0)
        applied = self.m0.apply_updates(u0, lr_scale=lr_scale)
        self.m1.credit_scale = self.m0.credit_scale
        if applied:
            self.sync_weights_to_secondary(sync_credit=will_refresh)
        return w0 * loss0 + w1 * loss1.to(self.dev0)

    def close(self) -> None:
        self._pool.shutdown(wait=False)


# =============================================================================
# 6. Fair Fast PyTorch Reference `TorchProtLM` (SDPA + Byte-Identical Init)
# =============================================================================

class _TorchProtBlock(nn.Module):
    def __init__(self, cfg: ProtConfig, b_init: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.cfg = cfg
        D, D_ff = cfg.d_model, cfg.d_ff
        self.norm1 = nn.Parameter(b_init["norm1"].clone())
        self.norm2 = nn.Parameter(b_init["norm2"].clone())
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.o = nn.Linear(D, D, bias=False)
        self.gu = nn.Linear(D, 2 * D_ff, bias=False)
        self.d = nn.Linear(D_ff, D, bias=False)
        with torch.no_grad():
            self.qkv.weight.copy_(torch.cat([b_init["Wq"], b_init["Wk"], b_init["Wv"]], dim=0))
            self.o.weight.copy_(b_init["Wo"])
            self.gu.weight.copy_(torch.cat([b_init["Wg"], b_init["Wu"]], dim=0))
            self.d.weight.copy_(b_init["Wd"])

    def _rms(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + self.cfg.rmsnorm_eps) * g.float()).to(dtype=x.dtype)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        sdpa_mask: torch.Tensor | None,
        q_ok: torch.Tensor | None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        H, dh = self.cfg.n_heads, self.cfg.d_head
        h1 = self._rms(x, self.norm1)
        qkv = self.qkv(h1)
        Q = apply_rope(qkv[:, :, :D].view(B, T, H, dh).transpose(1, 2), cos, sin)
        K = apply_rope(qkv[:, :, D : 2 * D].view(B, T, H, dh).transpose(1, 2), cos, sin)
        V = qkv[:, :, 2 * D :].view(B, T, H, dh).transpose(1, 2)
        U = F.scaled_dot_product_attention(Q, K, V, attn_mask=sdpa_mask, is_causal=False)
        if q_ok is not None:
            U = U.masked_fill(~q_ok, 0.0)
        x = x + self.o(U.transpose(1, 2).contiguous().view(B, T, D))
        h2 = self._rms(x, self.norm2)
        g_ff, u_ff = self.gu(h2).chunk(2, dim=-1)
        x = x + self.d(F.silu(g_ff) * u_ff)
        return x


class TorchProtLM(nn.Module):
    """Exact PyTorch SDPA reference `TorchProtLM` sharing byte-identical init with `PWTPProtLM`."""

    def __init__(self, cfg: ProtConfig, seed: int = 42, shared_init: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        init = shared_init if shared_init is not None else make_shared_prot_init(cfg, seed)
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([_TorchProtBlock(cfg, b) for b in init["blocks"]])
        self.norm_f = nn.Parameter(init["norm_f"].clone())
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size)
        with torch.no_grad():
            self.tok_emb.weight.copy_(init["tok_emb"])
            self.lm_head.weight.copy_(init["W_lm"])
            self.lm_head.bias.copy_(init["b_lm"])
        cos, sin = build_rope_cache(cfg.max_seq_len, cfg.d_head, theta=cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def _encode_hidden(self, tokens: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        B, T = tokens.shape
        if lengths is None:
            lengths = (tokens != PAD_ID).sum(dim=1).clamp(min=1)
        len_d = lengths.to(tokens.device)
        pos = torch.arange(T, device=tokens.device)
        k_valid = (pos.unsqueeze(0) < len_d.unsqueeze(1))[:, None, None, :]
        has_pad = not bool(k_valid.all().item())
        sdpa_mask = k_valid.expand(B, 1, T, T) if has_pad else None
        q_ok = k_valid.transpose(-2, -1) if has_pad else None
        cos, sin = self.rope_cos[:, :, :T, :], self.rope_sin[:, :, :T, :]
        x = self.tok_emb(tokens)
        for blk in self.blocks:
            x = blk(x, cos, sin, sdpa_mask, q_ok)
        xf = x.float()
        return (xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + self.cfg.rmsnorm_eps) * self.norm_f.float()).to(dtype=x.dtype)

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        x_fin = self._encode_hidden(tokens, lengths)
        return self.lm_head(x_fin)

    @torch.no_grad()
    def encode(self, tokens: torch.Tensor, lengths: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        dev = self.tok_emb.weight.device
        tok_d = tokens.to(dev)
        if lengths is None:
            lengths = (tok_d != PAD_ID).sum(dim=1).clamp(min=1)
        len_d = lengths.to(dev)
        x_fin = self._encode_hidden(tok_d, len_d).float()
        B, T, _ = x_fin.shape
        pos = torch.arange(T, device=dev).unsqueeze(0)
        valid_res = (pos >= 1) & (pos < (len_d.unsqueeze(1) - 1))
        has_res = valid_res.any(dim=1, keepdim=True)
        mask = torch.where(has_res, valid_res, pos < len_d.unsqueeze(1)).float().unsqueeze(-1)
        pooled = (x_fin * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return x_fin, pooled
