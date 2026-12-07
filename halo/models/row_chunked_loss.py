"""Family-agnostic in-step row-chunked micro-batching for additive token-level causal-LM losses.

Splits independent batch rows across chunks inside a single ``torch.autograd.Function``, accumulating parameter
gradients in fp32 (or fp64 for fp64 parameters) so only one chunk's activations stay alive per step.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.moe.config_fields import has_routed_experts, resolve_active_router_aux_loss_coef

_ALLOWED_SCALAR_KWARGS = frozenset(
    {
        "ignore_index",
        "num_items_in_batch",
        "output_attentions",
        "output_hidden_states",
        "output_router_logits",
        "past_key_values",
        "return_dict",
        "return_token_accuracy",
        "shift_labels",
        "use_token_scaling",
    }
)


def _is_pipeline_stage(model: nn.Module) -> bool:
    if getattr(model, "_pp_stage_partition", None) is not None:
        return True
    return hasattr(model, "is_first") and hasattr(model, "is_last") and hasattr(model, "_layer_offset")


_INPUT_REQUIRE_GRADS_HOOK_NAMES = frozenset({"make_inputs_require_grad", "make_inputs_require_grads"})


def _is_input_require_grads_hook(hook_id: int, hook: object, model: nn.Module) -> bool:
    handle = getattr(model, "_require_grads_hook", None)
    if handle is not None and getattr(handle, "id", None) == hook_id:
        return True
    return getattr(hook, "__name__", None) in _INPUT_REQUIRE_GRADS_HOOK_NAMES


def _has_blocking_hooks(model: nn.Module) -> bool:
    """True when any module in ``model`` carries forward/backward hooks that may expect full-batch activations,
    ignoring transformers' benign ``enable_input_require_grads`` hook on input embeddings."""
    embed = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    for module in model.modules():
        if module._forward_pre_hooks or module._backward_pre_hooks or module._backward_hooks:
            return True
        if module._forward_hooks and (
            module is not embed
            or not all(_is_input_require_grads_hook(hid, h, model) for hid, h in module._forward_hooks.items())
        ):
            return True
    return False


def reject_unsupported_row_chunking(
    model: nn.Module,
    *,
    is_pipeline_parallel: bool = False,
    output_router_logits: bool = False,
) -> None:
    """Raise ``ValueError`` if ``model`` uses MoE auxiliary/load-balance losses or pipeline parallelism, whose
    objectives couple rows or stages and are not exact sums over independent row chunks."""
    if is_pipeline_parallel or _is_pipeline_stage(model):
        raise ValueError(
            f"RowChunkedLoss refuses pipeline-parallel model {type(model).__name__}: pipeline schedules own "
            "micro-batching across stages and cannot nest in-step row chunking inside a stage forward."
        )
    config = getattr(model, "config", None)
    if output_router_logits or resolve_active_router_aux_loss_coef(model) > 0.0 or has_routed_experts(config):
        raise ValueError(
            f"RowChunkedLoss refuses MoE model {type(model).__name__}: router auxiliary and load-balance losses "
            "depend on batch-wide expert counts and are not exact sums over row chunks."
        )


def resolve_row_chunk_size(
    *,
    bsz: int,
    seq_len: int,
    bytes_per_token: int,
    total_bytes: int,
    live_bytes: int,
    budget_fraction: float = 0.82,
    reserve_bytes: int = 6 * (1 << 30),
) -> int:
    """Largest row-chunk size ``<= bsz`` whose uncheckpointed activations fit inside the live VRAM budget.

    Returns ``bsz`` when the full batch already fits uncheckpointed, ``1`` when even a single row exceeds the
    uncheckpointed budget (so per-layer checkpointing handles the single row), and prefers an exact divisor of
    ``bsz`` within one extra chunk of the minimum chunk count to avoid uneven remainder chunks.
    """
    if bsz <= 1 or seq_len <= 0 or bytes_per_token <= 0 or total_bytes <= 0:
        return max(1, bsz)
    avail = int(total_bytes * budget_fraction) - live_bytes - reserve_bytes
    bytes_per_row = seq_len * bytes_per_token
    if avail <= 0 or bytes_per_row <= 0:
        return 1
    max_rows = avail // bytes_per_row
    if max_rows >= bsz:
        return bsz
    if max_rows <= 1:
        return 1
    min_chunks = (bsz + max_rows - 1) // max_rows
    for divisor in range(max_rows, 0, -1):
        if bsz % divisor == 0 and (bsz // divisor) <= min_chunks + 1:
            return divisor
    return max_rows


def supports_row_chunking(
    model: nn.Module,
    *,
    input_ids: torch.Tensor | None,
    inputs_embeds: torch.Tensor | None,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None = None,
    attention_mask: object = None,
    position_ids: object = None,
    cache: object = None,
    use_cache: bool | None = None,
    logits_to_keep: int | torch.Tensor = 0,
    pixel_values: object = None,
    pixel_values_videos: object = None,
    image_grid_thw: object = None,
    video_grid_thw: object = None,
    mm_encoder_outputs: object = None,
    return_dict: bool | None = None,
    extra_kwargs: dict[str, Any] | None = None,
) -> bool:
    """True only when in-step row chunking is safe and exact for this forward call."""
    if not model.training or not torch.is_grad_enabled():
        return False
    if labels is None or not isinstance(labels, torch.Tensor) or labels.ndim < 2:
        return False
    ref = inputs_embeds if inputs_embeds is not None else input_ids
    if ref is None or not isinstance(ref, torch.Tensor) or ref.ndim < 2:
        return False
    bsz = ref.shape[0]
    if bsz <= 1 or labels.shape[0] != bsz:
        return False
    if inputs_embeds is not None and inputs_embeds.requires_grad:
        return False
    if use_cache or cache is not None or return_dict is False:
        return False
    if not (isinstance(logits_to_keep, int) and logits_to_keep == 0):
        return False
    if (
        pixel_values is not None
        or pixel_values_videos is not None
        or image_grid_thw is not None
        or video_grid_thw is not None
        or mm_encoder_outputs is not None
    ):
        return False

    kwargs = extra_kwargs or {}
    if kwargs.get("past_key_values") is not None:
        return False
    if kwargs.get("output_attentions") or kwargs.get("output_hidden_states"):
        return False
    if kwargs.get("output_router_logits") or kwargs.get("use_token_scaling"):
        return False
    if any(k not in _ALLOWED_SCALAR_KWARGS for k in kwargs):
        return False
    if shift_labels is not None and (not isinstance(shift_labels, torch.Tensor) or shift_labels.shape[0] != bsz):
        return False
    if attention_mask is not None and (
        not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim != 2 or attention_mask.shape[0] != bsz
    ):
        return False
    if position_ids is not None and (
        not isinstance(position_ids, torch.Tensor) or position_ids.ndim != 2 or position_ids.shape[0] not in (1, bsz)
    ):
        return False
    if _is_pipeline_stage(model) or resolve_active_router_aux_loss_coef(model) > 0.0:
        return False
    if has_routed_experts(getattr(model, "config", None)):
        return False
    if _has_blocking_hooks(model):
        return False
    if any(hasattr(module, "_get_fsdp_state") for module in model.modules()):
        return False
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        return False
    return not any(getattr(p, "_backward_hooks", None) for p in trainable)


def count_valid_targets(
    labels: torch.Tensor | None,
    *,
    shift_labels: torch.Tensor | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
) -> torch.Tensor:
    """Count non-ignored target tokens across a batch without synchronizing the device."""
    if shift_labels is not None:
        return (shift_labels != ignore_index).sum()
    if labels is None:
        raise ValueError("count_valid_targets requires either labels or shift_labels.")
    return (labels[:, 1:] != ignore_index).sum()


def slice_row_tensor(tensor: torch.Tensor | None, start: int, end: int, bsz: int) -> torch.Tensor | None:
    """Slice a batch-leading tensor along dim 0, leaving ``None`` and broadcast ``shape[0] == 1`` tensors intact."""
    if tensor is None:
        return None
    if tensor.ndim >= 1 and tensor.shape[0] == bsz:
        return tensor[start:end]
    return tensor


class RowChunkedLoss(torch.autograd.Function):
    """Run row-chunks sequentially under ``torch.enable_grad()``, accumulate parameter gradients immediately into
    dedicated fp32/fp64 buffers (preventing CUDAGraph static-grad aliasing), and return scaled grads in ``backward``."""

    @staticmethod
    def forward(
        ctx,
        chunk_rows: int,
        bsz: int,
        run_chunk: Callable[[int, int], torch.Tensor],
        *params: torch.Tensor,
    ) -> torch.Tensor:
        if chunk_rows <= 0:
            raise ValueError(f"RowChunkedLoss requires positive chunk_rows, got {chunk_rows}.")
        if bsz <= 0:
            raise ValueError(f"RowChunkedLoss requires positive bsz, got {bsz}.")

        param_dtypes = tuple(p.dtype for p in params)
        acc_dtypes = tuple(torch.float64 if d == torch.float64 else torch.float32 for d in param_dtypes)
        acc: list[torch.Tensor | None] = [None] * len(params)
        total_loss: torch.Tensor | None = None

        for start in range(0, bsz, chunk_rows):
            end = min(start + chunk_rows, bsz)
            with torch.enable_grad():
                loss_c = run_chunk(start, end)
                if params and loss_c.requires_grad:
                    grads = torch.autograd.grad(loss_c, params, allow_unused=True)
                    # Accumulate into separate fp32/fp64 buffers immediately so CUDAGraph static grad buffers cannot alias.
                    for idx, grad in enumerate(grads):
                        if grad is None:
                            continue
                        target_dtype = acc_dtypes[idx]
                        if acc[idx] is None:
                            acc[idx] = grad.to(target_dtype) if grad.dtype != target_dtype else grad.clone()
                        else:
                            acc[idx].add_(grad)
                    del grads
            loss_detached = loss_c.detach()
            loss_acc_dtype = torch.float64 if loss_detached.dtype == torch.float64 else torch.float32
            if total_loss is None:
                total_loss = (
                    loss_detached.to(loss_acc_dtype)
                    if loss_detached.dtype != loss_acc_dtype
                    else loss_detached.clone()
                )
            else:
                total_loss = total_loss + loss_detached.to(loss_acc_dtype)
            del loss_c

        if total_loss is None:
            ref_device = params[0].device if params else torch.device("cpu")
            total_loss = torch.zeros((), device=ref_device, dtype=torch.float32)

        ctx.param_dtypes = param_dtypes
        ctx.save_for_backward(*acc)
        return total_loss

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        grad_params = tuple(
            None if g is None else (grad_out * g).to(dtype)
            for g, dtype in zip(ctx.saved_tensors, ctx.param_dtypes, strict=True)
        )
        return (None, None, None, *grad_params)


def row_chunked_loss(
    model: nn.Module,
    *,
    bsz: int,
    chunk_rows: int,
    run_chunk: Callable[[int, int], torch.Tensor],
    is_pipeline_parallel: bool = False,
    output_router_logits: bool = False,
) -> torch.Tensor:
    """Family-agnostic entrypoint for :class:`RowChunkedLoss`: refuses MoE and pipeline-parallel models loudly,
    collects trainable parameters once, and returns the exact summed chunk loss."""
    reject_unsupported_row_chunking(
        model,
        is_pipeline_parallel=is_pipeline_parallel,
        output_router_logits=output_router_logits,
    )
    if chunk_rows >= bsz:
        return run_chunk(0, bsz)
    trainable_params = tuple(p for p in model.parameters() if p.requires_grad)
    return RowChunkedLoss.apply(chunk_rows, bsz, run_chunk, *trainable_params)
