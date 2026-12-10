"""Short causal rows of FA4's dense entry point on cuDNN SDPA, padded to a fixed bucket, which runs a causal row of up
to 2,048 tokens about 1.5-1.9x faster than FA4 on Blackwell; longer rows, windowed calls and every option only FA4
offers stay on FA4."""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from halo.models.attention.fa4_entry_points import install_fa4_entry_point_wrapper

# cuDNN builds a plan per row length, at 70-90 ms each, so a row runs padded to the first bucket that holds it and the
# warm-up builds every bucket's plan. Past the last, FA4 and cuDNN tie on a causal row and FA4 alone runs a window.
CUDNN_ROW_BUCKETS = (1024, 2048)
CUDNN_SHORT_ROW_MAX_TOKENS = CUDNN_ROW_BUCKETS[-1]
CUDNN_MAX_HEAD_DIM = 128
_MARKER = "_halo_cudnn_short_rows"
# Keywords that select something only FA4 computes; a call setting any keeps FA4.
_FA4_ONLY_KWARGS = (
    "qv",
    "gather_kv_indices",
    "learnable_sink",
    "score_mod",
    "score_mod_bwd",
    "mask_mod",
    "aux_tensors",
    "aux_scalars",
    "block_sparse_tensors",
    "block_sparse_tensors_bwd",
)


def is_cudnn_short_row_call(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, kwargs: dict) -> bool:
    """True for a one-row, self-attention, causal, unsoftcapped, nondeterministic 16-bit call of at most
    :data:`CUDNN_SHORT_ROW_MAX_TOKENS` tokens and head_dim at most :data:`CUDNN_MAX_HEAD_DIM` that wants no lse, whose
    window, if any, covers the row. One row only: a batch gains nothing on cuDNN and would build a plan per size."""
    if not kwargs.get("causal", False) or kwargs.get("return_lse", False) or kwargs.get("deterministic", False):
        return False
    if kwargs.get("softcap") or any(kwargs.get(name) is not None for name in _FA4_ONLY_KWARGS):
        return False
    if q.dim() != 4 or q.dtype not in (torch.bfloat16, torch.float16) or q.shape[0] != 1:
        return False
    seq = q.shape[1]
    # Under the causal mask a window reaching back to the row's first token masks nothing more.
    left = (kwargs.get("window_size") or (None, None))[0]
    if left is not None and 0 <= left < seq - 1:
        return False
    return (
        k.shape[1] == seq
        and seq <= CUDNN_SHORT_ROW_MAX_TOKENS
        and q.shape[-1] == v.shape[-1] <= CUDNN_MAX_HEAD_DIM
        and q.shape[2] % k.shape[2] == 0
    )


def _cudnn_causal(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, softmax_scale: float | None) -> torch.Tensor:
    """Causal attention of ``(batch, seq, heads, dim)`` rows padded at the end to their bucket: no real query attends a
    padded key, so the real rows' outputs and gradients are the unpadded call's."""
    seq = q.shape[1]
    bucket = next(b for b in CUDNN_ROW_BUCKETS if seq <= b)
    if bucket != seq:
        q, k, v = (F.pad(t, (0, 0, 0, 0, 0, bucket - seq)) for t in (q, k, v))
    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=True,
            scale=softmax_scale,
            enable_gqa=q.shape[2] != k.shape[2],
        )
    return out.transpose(1, 2)[:, :seq]


def _with_cudnn_short_rows(fn, varlen: bool):
    """The varlen entry point is returned as is: cuDNN SDPA takes no cumulative sequence lengths."""
    if varlen:
        return fn

    @functools.wraps(fn)
    def wrapped(q, k, v, *args, **kwargs):
        if args or not is_cudnn_short_row_call(q, k, v, kwargs):
            return fn(q, k, v, *args, **kwargs)
        # FA4's (out, lse) pair, with no lse, as a call asking for one keeps FA4.
        return _cudnn_causal(q, k, v, kwargs.get("softmax_scale")), None

    return wrapped


def install_fa4_short_rows_on_cudnn() -> bool:
    return install_fa4_entry_point_wrapper(
        _MARKER, _with_cudnn_short_rows, f"cuDNN SDPA for causal rows of at most {CUDNN_SHORT_ROW_MAX_TOKENS} tokens"
    )


def warm_cudnn_short_rows(
    flash_fn, geometries: set[tuple[int, int, int]], *, dtype: torch.dtype, device: torch.device
) -> int:
    """Build cuDNN's plan for every bucket of every ``(heads, kv_heads, head_dim)`` the route takes, forward without and
    with gradients and backward, when ``flash_fn`` carries the route; returns how many geometries it warmed."""
    if not getattr(flash_fn, _MARKER, False) or dtype not in (torch.bfloat16, torch.float16):
        return 0
    warmed = 0
    for heads, kv_heads, head_dim in sorted(geometries):
        if head_dim > CUDNN_MAX_HEAD_DIM or heads % kv_heads:
            continue
        for bucket in CUDNN_ROW_BUCKETS:
            shapes = ((1, bucket, heads, head_dim), (1, bucket, kv_heads, head_dim), (1, bucket, kv_heads, head_dim))
            q, k, v = (torch.randn(*shape, device=device, dtype=dtype) for shape in shapes)
            with torch.no_grad():
                _cudnn_causal(q, k, v, None)
            q, k, v = (t.requires_grad_() for t in (q, k, v))
            _cudnn_causal(q, k, v, None).sum().backward()
        warmed += 1
    return warmed
