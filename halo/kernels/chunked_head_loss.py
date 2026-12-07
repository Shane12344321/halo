"""Chunked fused linear cross-entropy for causal LM heads with optional scaling and softcap, filtering ignored targets
before projection so neither a full ``[B, T, V]`` logits tensor nor masked-token GEMMs are materialized."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from liger_kernel.ops.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyFunction

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, logit_chunk_rows

# Target transient [chunk_rows, V] logits elements (~0.77 GiB bf16 at 2048 rows x 202k vocab): large enough to
# saturate Tensor Core GEMM tiles while staying ~50x below a full 16k-token logits plane.
_TARGET_CHUNK_ELEMENTS = 512 * 1024 * 1024
_MAX_CHUNK_ROWS = 2048
_MIN_CHUNK_ROWS = 256


def _resolve_chunk_mem_const(n_tokens: int, hidden_size: int, vocab_size: int) -> int:
    """Budget multiplier for ``LigerFusedLinearCrossEntropyFunction`` that keeps chunk rows near ``_MAX_CHUNK_ROWS``
    within ``_TARGET_CHUNK_ELEMENTS`` instead of Liger's default ``1`` (which splits 202k-vocab GEMMs into 128-row
    slices and re-reads ``lm_head.weight`` dozens of times)."""
    target_rows = min(_MAX_CHUNK_ROWS, max(_MIN_CHUNK_ROWS, _TARGET_CHUNK_ELEMENTS // max(vocab_size, 1)))
    if n_tokens <= target_rows:
        return max(1, (vocab_size + hidden_size - 1) // hidden_size)
    desired_chunks = (n_tokens + target_rows - 1) // target_rows
    return max(1, vocab_size // (desired_chunks * hidden_size))


def _resolve_shift_targets(
    labels: torch.Tensor | None, shift_labels: torch.Tensor | None, ignore_index: int
) -> torch.Tensor:
    if shift_labels is not None:
        return shift_labels.reshape(-1)
    if labels is None:
        raise ValueError("fused_head_cross_entropy requires either labels or shift_labels.")
    return F.pad(labels, (0, 1), value=ignore_index)[..., 1:].reshape(-1)


def _chunked_torch_head_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    logit_scale: float | None,
    softcap: float | None,
    ignore_index: int,
    return_token_accuracy: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Chunked PyTorch reference path (used on CPU or when a logit scale sits over a biased head): computes exact
    fp32 cross-entropy sum and optional token accuracy without materializing ``[N, V]`` logits."""
    chunk_rows = logit_chunk_rows(weight.shape[0])
    acc_dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
    loss_sum = hidden.new_zeros((), dtype=acc_dtype)
    correct = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, hidden.shape[0], chunk_rows):
        end = min(start + chunk_rows, hidden.shape[0])
        logits = F.linear(hidden[start:end], weight, bias)
        if logit_scale is not None:
            logits = logits * logit_scale
        if softcap is not None:
            logits = torch.tanh(logits / softcap) * softcap
        target_chunk = targets[start:end]
        logits_ce = logits if logits.dtype == torch.float64 else logits.float()
        loss_sum = loss_sum + F.cross_entropy(logits_ce, target_chunk, ignore_index=ignore_index, reduction="sum")
        if return_token_accuracy:
            with torch.no_grad():
                correct = correct + (logits.argmax(dim=-1) == target_chunk).sum().to(torch.float32)
    token_accuracy = correct / hidden.shape[0] if return_token_accuracy else None
    return loss_sum, token_accuracy


def fused_head_cross_entropy(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor | None,
    *,
    bias: torch.Tensor | None = None,
    shift_labels: torch.Tensor | None = None,
    num_items_in_batch: torch.Tensor | int | float | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    hidden_scale: float | None = None,
    logit_scale: float | None = None,
    softcap: float | None = None,
    vocab_size: int | None = None,
    return_token_accuracy: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Cross-entropy loss and optional mean token accuracy over ``softcap(logit_scale * head(hidden_scale * h))``
    without materializing ``[B, T, V]`` logits. Masked positions (``ignore_index``) are filtered out before the head
    GEMM; on CUDA without a scaled bias, Liger's Triton fused linear cross-entropy computes gradients in-place per chunk."""
    shift_targets = _resolve_shift_targets(labels, shift_labels, ignore_index).to(hidden_states.device)
    flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    if flat_hidden.shape[0] != shift_targets.shape[0]:
        raise ValueError(
            f"hidden_states has {flat_hidden.shape[0]} flattened positions but targets has {shift_targets.shape[0]}."
        )

    valid_indices = torch.nonzero(shift_targets != ignore_index, as_tuple=False).squeeze(-1)
    n_valid = valid_indices.shape[0]
    if n_valid == 0:
        zero_loss = (flat_hidden.sum() * 0.0).float()
        if weight.requires_grad:
            zero_loss = zero_loss + (weight.sum() * 0.0).float()
        if bias is not None and bias.requires_grad:
            zero_loss = zero_loss + (bias.sum() * 0.0).float()
        token_accuracy = flat_hidden.new_zeros((), dtype=torch.float32) if return_token_accuracy else None
        return zero_loss, token_accuracy

    if n_valid < flat_hidden.shape[0]:
        active_hidden = flat_hidden.index_select(0, valid_indices)
        active_targets = shift_targets.index_select(0, valid_indices)
    else:
        active_hidden = flat_hidden.contiguous()
        active_targets = shift_targets.contiguous()

    active_weight = weight if vocab_size is None else weight[:vocab_size]
    active_bias = bias if (bias is None or vocab_size is None) else bias[:vocab_size]
    if active_hidden.dtype != active_weight.dtype:
        active_hidden = active_hidden.to(active_weight.dtype)

    # Fold hidden_scale and (when bias is absent) logit_scale onto [n_valid, H] before projection.
    fold_logit_scale = logit_scale is not None and active_bias is None
    combined_scale = (1.0 if hidden_scale is None else hidden_scale) * (logit_scale if fold_logit_scale else 1.0)
    if hidden_scale is not None or fold_logit_scale:
        active_hidden = active_hidden * combined_scale

    if active_hidden.is_cuda and (active_bias is None or logit_scale is None):
        reduction = "sum" if num_items_in_batch is not None else "mean"
        chunk_mem_const = _resolve_chunk_mem_const(n_valid, active_hidden.shape[-1], active_weight.shape[0])
        loss, _, token_accuracy, _ = LigerFusedLinearCrossEntropyFunction.apply(
            active_hidden,
            active_weight,
            active_targets,
            active_bias,
            None,
            ignore_index,
            0.0,
            0.0,
            reduction,
            softcap,
            False,
            torch.float32,
            False,
            return_token_accuracy,
            False,
            None,
            None,
            chunk_mem_const,
        )
        if num_items_in_batch is not None:
            denom = num_items_in_batch.to(loss.device) if torch.is_tensor(num_items_in_batch) else num_items_in_batch
            loss = loss / denom
        return loss, token_accuracy

    loss_sum, token_accuracy = _chunked_torch_head_ce(
        active_hidden,
        active_weight,
        active_targets,
        active_bias,
        logit_scale=None if fold_logit_scale else logit_scale,
        softcap=softcap,
        ignore_index=ignore_index,
        return_token_accuracy=return_token_accuracy,
    )
    if num_items_in_batch is not None:
        denom = (
            num_items_in_batch.to(loss_sum.device) if torch.is_tensor(num_items_in_batch) else num_items_in_batch
        )
        loss = loss_sum / denom
    else:
        loss = loss_sum / n_valid
    return loss, token_accuracy


def warm_fused_head_cross_entropy(
    head: nn.Linear,
    *,
    hidden_scale: float | None = None,
    logit_scale: float | None = None,
    softcap: float | None = None,
    vocab_size: int | None = None,
) -> None:
    """Compile Liger's fused cross-entropy Triton kernel for both ``sum`` and ``mean`` reductions on two dummy rows so
    the first training step pays no JIT compilation."""
    weight = head.weight.detach()
    if not weight.is_cuda:
        return
    bias = None if head.bias is None else head.bias.detach()
    if bias is not None and logit_scale is not None:
        return
    hidden = torch.zeros((2, weight.shape[1]), device=weight.device, dtype=weight.dtype, requires_grad=True)
    targets = torch.zeros((2,), device=weight.device, dtype=torch.long)
    for num_items in (2, None):
        loss, _ = fused_head_cross_entropy(
            hidden,
            weight,
            None,
            bias=bias,
            shift_labels=targets,
            num_items_in_batch=num_items,
            hidden_scale=hidden_scale,
            logit_scale=logit_scale,
            softcap=softcap,
            vocab_size=vocab_size,
            return_token_accuracy=True,
        )
        loss.backward()
        hidden.grad = None
