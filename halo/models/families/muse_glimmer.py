"""Muse Glimmer fused forwards: chunked head cross-entropy, Triton Gemma-2 ``(1 + w)`` centered RMSNorm, native
``F.rms_norm`` for ``MuseGlimmerRMSNorm``, fused vanilla PEFT LoRA ``addmm_``, Triton SwiGLU, Triton RoPE, and Triton
attention output sigmoid gating, each warmed at model load so no kernel compiles mid-run."""

from __future__ import annotations

import functools
import logging
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import (
    muse_fanin_enabled,
    muse_fold_enabled,
    muse_replay_cache_enabled,
    muse_replay_enabled,
    muse_silu_down_enabled,
)
from halo.kernels.centered_rms_norm import (
    centered_rms_norm,
    centered_rms_norm_residual_add,
    centered_rms_norm_residual_norm,
    replay_centered_norm,
)
from halo.kernels.chunked_head_loss import fused_head_cross_entropy, warm_fused_head_cross_entropy
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled, resolve_fused_glu_mul
from halo.kernels.fused_glu_fp8 import (
    FP8_SAVED_BYTES_PER_ELEMENT,
    silu_mul_fp8_saved,
    supports_fp8_saved_glu,
    warm_silu_mul_fp8_saved,
)
from halo.kernels.jit_cache import pin_liger_impls
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.lora_fanin import warm_lora_fanin
from halo.kernels.lora_linear import (
    fused_lora_linear,
    fused_sigmoid_mul,
    project_lora_group,
    resolve_lora_group,
    supports_lora_gate,
    warm_lora_fold,
    warm_lora_linear_kernels,
)
from halo.kernels.lora_replay import warm_lora_replay
from halo.kernels.lora_silu_down import silu_down, warm_silu_down
from halo.kernels.mxfp4_mm import resolve_mxfp4_dgrad, warm_mxfp4_dgrad
from halo.kernels.mxfp8_frozen_linear import (
    MXFP8_ATTN_PROJECTIONS,
    MXFP8_MLP_PROJECTIONS,
    Mxfp8FrozenLinear,
    apply_mxfp8_projection_set,
    build_safetensors_weight_map,
    has_active_peft_lora,
    is_mxfp8_frozen_base_enabled,
    quantize_mxfp8_blocked,
    supports_mxfp8_device,
    warm_mxfp8_frozen_linear,
)
from halo.kernels.qk_norm_rope import fused_qk_norm_rope, warm_fused_qk_norm_rope
from halo.models.cuda_graph_backbone import clear_backbone_graph_runner, get_backbone_graph_runner
from halo.models.families.muse_replay import build_muse_replay, resolve_replay_plan
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.row_chunked_loss import (
    count_valid_targets,
    resolve_row_chunk_size,
    row_chunked_loss,
    slice_row_tensor,
    supports_row_chunking,
)
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# The forwards transformers ships, before apply_muse_glimmer_patches replaces them.
UPSTREAM_FOR_CONDITIONAL_GENERATION_FORWARD = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration.forward
UPSTREAM_TEXT_MLP_FORWARD = modeling_muse_glimmer.MuseGlimmerTextMLP.forward
UPSTREAM_TEXT_ATTENTION_FORWARD = modeling_muse_glimmer.MuseGlimmerTextAttention.forward
UPSTREAM_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward
UPSTREAM_CENTERED_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_DECODER_LAYER_FORWARD = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer.forward
UPSTREAM_TEXT_MODEL_FORWARD = modeling_muse_glimmer.MuseGlimmerTextModel.forward

_SAC_BUDGET_FRACTION = 0.88
_SAC_MIN_RESERVE_BYTES = 6 * (1 << 30)
ATTN_ONLY_CKPT_ATTR = "_halo_checkpoint_attn_only"
FP8_SAVED_GLU_ATTR = "_halo_fp8_saved_glu"
_ROW_CHUNK_GRAPH_MODE_ATTR = "_halo_row_chunk_graph_mode"

_EXPECTED_TEXT_MODEL_PARAMETERS = (
    "self",
    "input_ids",
    "attention_mask",
    "position_ids",
    "cache",
    "inputs_embeds",
    "use_cache",
    "kwargs",
)

_EXPECTED_DECODER_LAYER_PARAMETERS = (
    "self",
    "hidden_states",
    "position_embeddings",
    "attention_mask",
    "position_ids",
    "cache",
    "kwargs",
)

_EXPECTED_FORWARD_PARAMETERS = (
    "self",
    "input_ids",
    "pixel_values",
    "image_grid_thw",
    "pixel_values_videos",
    "video_grid_thw",
    "attention_mask",
    "position_ids",
    "cache",
    "inputs_embeds",
    "labels",
    "use_cache",
    "logits_to_keep",
    "mm_encoder_outputs",
    "kwargs",
)
_EXPECTED_MLP_PARAMETERS = ("self", "x")
_EXPECTED_ATTENTION_PARAMETERS = (
    "self",
    "hidden_states",
    "position_embeddings",
    "attention_mask",
    "cache",
    "kwargs",
)


@dataclass
class _FusedMuseGlimmerCausalLMOutput(modeling_muse_glimmer.MuseGlimmerCausalLMOutputWithPast):
    token_accuracy: torch.Tensor | None = None


def _is_fusable_linear_head(model: nn.Module, vocab_size: int) -> bool:
    """True only when ``lm_head`` is a plain, unsharded, unhooked ``nn.Linear`` whose full vocabulary sits locally."""
    head = getattr(model, "lm_head", None)
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
        return False
    if head._forward_pre_hooks or head._forward_hooks:
        return False
    if type(head.weight.data) is not torch.Tensor:
        return False
    if head.weight.shape[0] != vocab_size:
        return False
    return head.bias is None or model.config.text_config.output_multiplier is None


def _should_use_fused_head_loss(
    model: nn.Module,
    *,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    use_cache: bool | None,
    skip_logits: bool | None,
    return_dict: bool | None,
    on_cuda: bool,
) -> bool:
    if skip_logits is False or use_cache or return_dict is False:
        return False
    if labels is None and shift_labels is None:
        return False
    if skip_logits is None and not (model.training and torch.is_grad_enabled() and on_cuda):
        return False
    return _is_fusable_linear_head(model, model.config.text_config.vocab_size)


def _estimate_layer_activation_bytes_per_token(
    config, elem_bytes: int, *, fp8_saved_glu: bool = False
) -> tuple[int, int]:
    """``(mlp, attention)`` bytes one token's saved activations take in one uncheckpointed layer; with
    ``fp8_saved_glu`` the GLU's two saved inputs take their MXFP8 copies' bytes instead."""
    head_dim = getattr(config, "head_dim", None) or (config.hidden_size // config.num_attention_heads)
    q_dim = config.num_attention_heads * head_dim
    kv_dim = config.num_key_value_heads * head_dim
    # Calibrated to measured Muse Glimmer 30B LoRA activation footprints (~195 KB/tok MLP, ~135 KB/tok Attn in bf16).
    mlp_elems = int(4.5 * config.hidden_size + 3.5 * config.intermediate_size)
    attn_elems = int(6.0 * config.hidden_size + 5.5 * q_dim + 2.5 * kv_dim)
    mlp_bytes = mlp_elems * elem_bytes
    if fp8_saved_glu:
        glu_elems = 2 * config.intermediate_size
        mlp_bytes += math.ceil(glu_elems * FP8_SAVED_BYTES_PER_ELEMENT) - glu_elems * elem_bytes
    return mlp_bytes, attn_elems * elem_bytes


def _resolve_muse_glimmer_chunk_rows(
    model: nn.Module,
    *,
    input_ids: torch.Tensor | None,
    inputs_embeds: torch.Tensor | None,
) -> int:
    ref = inputs_embeds if inputs_embeds is not None else input_ids
    if not isinstance(ref, torch.Tensor) or ref.ndim < 2 or ref.shape[0] <= 1 or not ref.is_cuda:
        return ref.shape[0] if isinstance(ref, torch.Tensor) and ref.ndim >= 1 else 1
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        return ref.shape[0]
    text_model = getattr(model.model, "language_model", None)
    if text_model is None:
        return ref.shape[0]
    text_cfg = model.config.text_config
    elem_bytes = (
        inputs_embeds.element_size()
        if isinstance(inputs_embeds, torch.Tensor)
        else text_model.embed_tokens.weight.element_size()
    )
    mlp_bytes, attn_bytes = _estimate_layer_activation_bytes_per_token(text_cfg, elem_bytes)
    return resolve_row_chunk_size(
        bsz=ref.shape[0],
        seq_len=ref.shape[1],
        bytes_per_token=text_cfg.num_hidden_layers * (mlp_bytes + attn_bytes),
        total_bytes=torch.cuda.get_device_properties(ref.device).total_memory,
        live_bytes=torch.cuda.memory_allocated(ref.device),
        reserve_bytes=_SAC_MIN_RESERVE_BYTES,
    )


def _maybe_prepare_row_chunk_graph(
    text_model: nn.Module | None,
    *,
    chunk_rows: int,
    bsz: int,
    input_ids: torch.Tensor | None,
    inputs_embeds: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    chunk_kwargs: dict,
) -> None:
    """Capture the CUDAGraph for ``(chunk_rows, seq_len)`` before entering ``RowChunkedLoss.apply`` so no outer
    ``AccumulateGrad`` node sits on the default stream during ``make_graphed_callables``."""
    if text_model is None:
        return
    ref = inputs_embeds if inputs_embeds is not None else input_ids
    if not isinstance(ref, torch.Tensor) or not ref.is_cuda or ref.ndim < 2:
        return
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        return
    runner = get_backbone_graph_runner(text_model)
    seq_len = ref.shape[1]
    seen_key = runner.seen_key
    if seen_key is None or seen_key[0] != chunk_rows or seen_key[1] != seq_len:
        return
    if runner.has_graph and runner.graphed_key is not None and runner.graphed_key[:2] == (chunk_rows, seq_len):
        return
    layers = list(text_model.layers[: text_model.config.num_hidden_layers])
    if (
        not layers
        or not all(getattr(layer, "gradient_checkpointing", False) for layer in layers)
        or any(hasattr(layer, "_get_fsdp_state") for layer in layers)
    ):
        return
    elem_bytes = (
        inputs_embeds.element_size()
        if isinstance(inputs_embeds, torch.Tensor)
        else text_model.embed_tokens.weight.element_size()
    )
    k_full, _ = resolve_sac_layer_counts(
        text_model.config,
        num_layers=len(layers),
        n_tokens=chunk_rows * seq_len,
        elem_bytes=elem_bytes,
        total_bytes=torch.cuda.get_device_properties(ref.device).total_memory,
        live_bytes=torch.cuda.memory_allocated(ref.device),
    )
    if k_full != len(layers):
        return
    c_input_ids = slice_row_tensor(input_ids, 0, chunk_rows, bsz)
    c_inputs_embeds = slice_row_tensor(inputs_embeds, 0, chunk_rows, bsz)
    with torch.no_grad():
        h_probe = text_model.embed_tokens(c_input_ids) if c_inputs_embeds is None else c_inputs_embeds
    embed_requires_grad = (c_inputs_embeds is not None and c_inputs_embeds.requires_grad) or (
        c_inputs_embeds is None
        and (text_model.embed_tokens.weight.requires_grad or bool(text_model.embed_tokens._forward_hooks))
    )
    h_probe = h_probe.detach().requires_grad_(embed_requires_grad)
    mlp_bytes, attn_bytes = _estimate_layer_activation_bytes_per_token(text_model.config, elem_bytes)
    est_act_bytes = len(layers) * chunk_rows * seq_len * (mlp_bytes + attn_bytes)
    for layer in layers:
        layer.gradient_checkpointing = False
    try:
        runner.try_capture(
            text_model,
            layers,
            input_ids=None,
            inputs_embeds=h_probe,
            attention_mask=slice_row_tensor(attention_mask, 0, chunk_rows, bsz),
            position_ids=slice_row_tensor(position_ids, 0, chunk_rows, bsz),
            est_activation_bytes=est_act_bytes,
            extra_kwargs=chunk_kwargs,
        )
    finally:
        for layer in layers:
            layer.gradient_checkpointing = True


def _run_row_chunked_conditional_generation(
    model: nn.Module,
    *,
    chunk_rows: int,
    input_ids: torch.LongTensor | None,
    inputs_embeds: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    position_ids: torch.LongTensor | None,
    labels: torch.LongTensor,
    shift_labels: torch.Tensor | None,
    kwargs: dict,
) -> _FusedMuseGlimmerCausalLMOutput:
    ref = inputs_embeds if inputs_embeds is not None else input_ids
    bsz = ref.shape[0]
    ignore_index = kwargs.get("ignore_index", LABEL_IGNORE_INDEX)
    num_items_in_batch = kwargs.get("num_items_in_batch")
    total_valid = count_valid_targets(labels, shift_labels=shift_labels, ignore_index=ignore_index)
    global_denom = num_items_in_batch if num_items_in_batch is not None else total_valid.clamp_min(1)
    text_cfg = model.config.text_config
    text_model = getattr(model.model, "language_model", None)

    chunk_kwargs = {k: v for k, v in kwargs.items() if k not in ("shift_labels", "num_items_in_batch", "ignore_index")}
    _maybe_prepare_row_chunk_graph(
        text_model,
        chunk_rows=chunk_rows,
        bsz=bsz,
        input_ids=input_ids,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        position_ids=position_ids,
        chunk_kwargs=chunk_kwargs,
    )
    head_device = model.lm_head.weight.device
    correct_total = torch.zeros((), device=head_device, dtype=torch.float32)

    def _run_chunk(start: int, end: int) -> torch.Tensor:
        nonlocal correct_total
        is_remainder = (end - start) < chunk_rows
        if text_model is not None:
            # Never call make_graphed_callables inside RowChunkedLoss.forward (outer AccumulateGrad nodes are live);
            # _maybe_prepare_row_chunk_graph handles capture outside RowChunkedLoss.apply.
            setattr(text_model, _ROW_CHUNK_GRAPH_MODE_ATTR, "skip" if is_remainder else "defer_capture")
        try:
            c_labels = slice_row_tensor(labels, start, end, bsz)
            c_shift_labels = slice_row_tensor(shift_labels, start, end, bsz)
            outputs = model.model(
                input_ids=slice_row_tensor(input_ids, start, end, bsz),
                attention_mask=slice_row_tensor(attention_mask, start, end, bsz),
                position_ids=slice_row_tensor(position_ids, start, end, bsz),
                inputs_embeds=slice_row_tensor(inputs_embeds, start, end, bsz),
                use_cache=False,
                **chunk_kwargs,
            )
            loss_c, acc_c = fused_head_cross_entropy(
                outputs.last_hidden_state,
                model.lm_head.weight,
                c_labels,
                bias=model.lm_head.bias,
                shift_labels=c_shift_labels,
                num_items_in_batch=global_denom,
                ignore_index=ignore_index,
                logit_scale=text_cfg.output_multiplier,
                softcap=text_cfg.final_logit_softcapping,
                return_token_accuracy=True,
            )
            if acc_c is not None:
                with torch.no_grad():
                    c_valid = count_valid_targets(c_labels, shift_labels=c_shift_labels, ignore_index=ignore_index)
                    correct_total = correct_total + acc_c.detach().to(head_device, dtype=torch.float32) * c_valid.to(
                        head_device, dtype=torch.float32
                    )
            return loss_c
        finally:
            if text_model is not None:
                setattr(text_model, _ROW_CHUNK_GRAPH_MODE_ATTR, None)

    loss = row_chunked_loss(model, bsz=bsz, chunk_rows=chunk_rows, run_chunk=_run_chunk)
    token_accuracy = correct_total / total_valid.clamp_min(1).to(head_device, dtype=torch.float32)
    return _FusedMuseGlimmerCausalLMOutput(
        loss=loss,
        logits=None,
        token_accuracy=token_accuracy,
        cache=None,
        hidden_states=None,
        attentions=None,
        image_outputs=None,
        video_outputs=None,
    )


@takes_legacy_cache_names
def _conditional_generation_forward(
    self,
    input_ids: torch.LongTensor | None = None,
    pixel_values: torch.Tensor | None = None,
    image_grid_thw: torch.LongTensor | None = None,
    pixel_values_videos: torch.Tensor | None = None,
    video_grid_thw: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    inputs_embeds: torch.Tensor | None = None,
    labels: torch.LongTensor | None = None,
    use_cache: bool | None = None,
    logits_to_keep: int | torch.Tensor = 0,
    mm_encoder_outputs=None,
    **kwargs,
):
    skip_logits = kwargs.pop("skip_logits", None)
    shift_labels = kwargs.get("shift_labels")
    return_dict = kwargs.get("return_dict")
    on_cuda = getattr(self.lm_head.weight, "is_cuda", False)
    if not _should_use_fused_head_loss(
        self,
        labels=labels,
        shift_labels=shift_labels,
        use_cache=use_cache,
        skip_logits=skip_logits,
        return_dict=return_dict,
        on_cuda=on_cuda,
    ):
        return UPSTREAM_FOR_CONDITIONAL_GENERATION_FORWARD(
            self,
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )

    if supports_row_chunking(
        self,
        input_ids=input_ids,
        inputs_embeds=inputs_embeds,
        labels=labels,
        shift_labels=shift_labels,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        use_cache=use_cache,
        logits_to_keep=logits_to_keep,
        pixel_values=pixel_values,
        pixel_values_videos=pixel_values_videos,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        mm_encoder_outputs=mm_encoder_outputs,
        return_dict=return_dict,
        extra_kwargs=kwargs,
    ):
        ref = inputs_embeds if inputs_embeds is not None else input_ids
        chunk_rows = _resolve_muse_glimmer_chunk_rows(self, input_ids=input_ids, inputs_embeds=inputs_embeds)
        if chunk_rows < ref.shape[0]:
            return _run_row_chunked_conditional_generation(
                self,
                chunk_rows=chunk_rows,
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                labels=labels,
                shift_labels=shift_labels,
                kwargs=kwargs,
            )

    outputs = self.model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        pixel_values_videos=pixel_values_videos,
        video_grid_thw=video_grid_thw,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        mm_encoder_outputs=mm_encoder_outputs,
        **kwargs,
    )

    hidden_states = modeling_muse_glimmer.slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
    text_cfg = self.config.text_config
    loss, token_accuracy = fused_head_cross_entropy(
        hidden_states,
        self.lm_head.weight,
        labels,
        bias=self.lm_head.bias,
        shift_labels=shift_labels,
        num_items_in_batch=kwargs.get("num_items_in_batch"),
        ignore_index=kwargs.get("ignore_index", LABEL_IGNORE_INDEX),
        logit_scale=text_cfg.output_multiplier,
        softcap=text_cfg.final_logit_softcapping,
        return_token_accuracy=True,
    )

    return _FusedMuseGlimmerCausalLMOutput(
        loss=loss,
        logits=None,
        token_accuracy=token_accuracy,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        image_outputs=outputs.image_outputs,
        video_outputs=outputs.video_outputs,
    )


def _has_quantized_mxfp8_forward(module: nn.Module) -> bool:
    base = getattr(module, "base_layer", module)
    return isinstance(base, Mxfp8FrozenLinear) and base.quantize_forward and not base.is_materialized


def _glu_combine(mlp: nn.Module) -> GluCombine | None:
    """The fused combine of ``mlp``'s activation, probed once and latched on the module."""
    glu = getattr(mlp, "_halo_glu_combine", None)
    if glu is None:
        glu = resolve_fused_glu_mul(mlp.act_fn)
        mlp._halo_glu_combine = glu if glu is not None else False
    return glu or None


def _supports_fp8_saved_glu(layers: list[nn.Module], dtype: torch.dtype) -> bool:
    return (
        dtype == torch.bfloat16
        and all(supports_fp8_saved_glu(layer.mlp.intermediate_size) for layer in layers)
        and all(_glu_combine(layer.mlp) == GluCombine.silu() for layer in layers)
    )


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    parts = None
    fuse, fold = getattr(self, "_halo_fanin", False), getattr(self, "_halo_fold", False)
    if self.training and x.is_cuda and (fuse or fold):
        parts = resolve_lora_group((self.gate_proj, self.up_proj), x)
    if parts is not None:
        gate, up = project_lora_group(x, parts, fuse=fuse, fold=fold)
    else:
        x_mxfp8 = None
        if (
            x.dtype == torch.bfloat16
            and _has_quantized_mxfp8_forward(self.gate_proj)
            and _has_quantized_mxfp8_forward(self.up_proj)
        ):
            x_mxfp8 = quantize_mxfp8_blocked(x.reshape(-1, x.shape[-1]))
        gate = fused_lora_linear(self.gate_proj, x, x_mxfp8=x_mxfp8)
        up = fused_lora_linear(self.up_proj, x, x_mxfp8=x_mxfp8)
    fp8 = getattr(self, FP8_SAVED_GLU_ATTR, False)
    if self.training and getattr(self, "_halo_silu_down", False):
        down = resolve_lora_group((self.down_proj,), gate)
        if down is None or _glu_combine(self) != GluCombine.silu():
            raise RuntimeError("HALO_MUSE_SILU_DOWN needs SwiGLU and a rank-64 MXFP8 down projection with dropout.")
        return silu_down(gate, up, down[0], fp8=fp8, replay=False)
    if fp8:
        activated = silu_mul_fp8_saved(gate, up)
    else:
        glu = _glu_combine(self)
        activated = glu(gate, up) if glu else self.act_fn(gate) * up
    return fused_lora_linear(self.down_proj, activated)


def _is_fusable_weightless_qk_norm(module: nn.Module) -> bool:
    return (
        type(module) is modeling_muse_glimmer.MuseGlimmerRMSNorm
        and not module.with_scale
        and not module._forward_pre_hooks
        and not module._forward_hooks
    )


@takes_legacy_cache_names
def _attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    cache=None,
    **kwargs,
):
    if cache is not None:
        return UPSTREAM_TEXT_ATTENTION_FORWARD(
            self,
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            **kwargs,
        )

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    group = gate = x_mxfp8 = None
    fused_qk = _is_fusable_weightless_qk_norm(self.qk_norm)
    fuse, fold = getattr(self, "_halo_fanin", False), getattr(self, "_halo_fold", False)
    if self.training and hidden_states.is_cuda and (fuse or fold) and fused_qk and supports_lora_gate(self.gate_proj):
        group = resolve_lora_group((self.v_proj, self.q_proj, self.k_proj), hidden_states, attention=True)
    if group is not None:
        v, q, k, gate = project_lora_group(hidden_states, group, gate=self.gate_proj, fuse=fuse, fold=fold)
    else:
        if (
            hidden_states.dtype == torch.bfloat16
            and _has_quantized_mxfp8_forward(self.q_proj)
            and _has_quantized_mxfp8_forward(self.gate_proj)
        ):
            x_mxfp8 = quantize_mxfp8_blocked(hidden_states.reshape(-1, hidden_states.shape[-1]))
        v = fused_lora_linear(self.v_proj, hidden_states)
        q = fused_lora_linear(self.q_proj, hidden_states, x_mxfp8=x_mxfp8)
        k = fused_lora_linear(self.k_proj, hidden_states)
    value_states = v.view(hidden_shape).transpose(1, 2)
    q_raw, k_raw = q.view(hidden_shape), k.view(hidden_shape)
    if fused_qk:
        cos, sin = position_embeddings if position_embeddings is not None else (None, None)
        q_out, k_out = fused_qk_norm_rope(q_raw, k_raw, cos, sin, self.qk_norm.eps, self.qk_scale_factor)
        # Transpose views over contiguous [B, T, H, D] so FA4's transpose(1, 2) is zero-copy contiguous.
        query_states = q_out.transpose(1, 2)
        key_states = k_out.transpose(1, 2)
    else:
        query_states, key_states = q_raw.transpose(1, 2), k_raw.transpose(1, 2)
        query_states = self.qk_norm(query_states) * self.qk_scale_factor
        key_states = self.qk_norm(key_states)
        if position_embeddings is not None:
            cos, sin = position_embeddings
            query_states, key_states = modeling_muse_glimmer.apply_rotary_pos_emb(query_states, key_states, cos, sin)

    attention_interface = modeling_muse_glimmer.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
    )

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    if gate is None:
        gate = fused_lora_linear(self.gate_proj, hidden_states, x_mxfp8=x_mxfp8)
    attn_output = fused_sigmoid_mul(attn_output, gate)
    attn_output = fused_lora_linear(self.o_proj, attn_output)
    return attn_output, attn_weights


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    weight = self.weight if self.with_scale else None
    shape = (hidden_states.shape[-1],)
    if weight is not None and weight.dtype != hidden_states.dtype:
        return F.rms_norm(hidden_states.float(), shape, weight.float(), self.eps).type_as(hidden_states)
    return F.rms_norm(hidden_states, shape, weight, self.eps)


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    return centered_rms_norm(x, self.weight, self.eps)


def _local_linear_weight(module: nn.Module) -> torch.Tensor | None:
    """Underlying local weight tensor of a plain or PEFT-wrapped linear, safe under TP DTensor."""
    base = getattr(module, "base_layer", module)
    if isinstance(base, Mxfp8FrozenLinear):
        return None
    weight = getattr(base, "weight", None)
    if weight is None:
        return None
    local = getattr(weight, "_local_tensor", None)
    return local if isinstance(local, torch.Tensor) else weight


def _prepare_muse_glimmer_mxfp8_frozen_linears(model: nn.Module) -> int:
    """Convert frozen BF16 MLP and large attention (``q_proj``, ``gate_proj``, ``o_proj``; excluding ``k_proj`` and
    ``v_proj``) base weights to MXFP8 on single-GPU Blackwell, preserving RNG state via ``fork_rng``."""
    if not is_mxfp8_frozen_base_enabled():
        if is_global_main_process():
            logger.info("MXFP8 frozen-base GEMMs disabled via HALO_MXFP8_FROZEN_BASE=0.")
        return 0
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        if is_global_main_process():
            logger.info("Skipping MXFP8 frozen-base GEMMs: distributed world_size > 1.")
        return 0
    if any(hasattr(m, "_get_fsdp_state") for m in model.modules()):
        if is_global_main_process():
            logger.info("Skipping MXFP8 frozen-base GEMMs: FSDP-wrapped model.")
        return 0
    if not has_active_peft_lora(model):
        if is_global_main_process():
            logger.info("Skipping MXFP8 frozen-base GEMMs: no active trainable PEFT LoRA adapters.")
        return 0

    weights_dir = getattr(model, "_halo_weights_dir", None)
    if weights_dir is None:
        cfg_path = getattr(getattr(model, "config", None), "_name_or_path", None)
        if isinstance(cfg_path, str):
            weights_dir = cfg_path
    weight_map = build_safetensors_weight_map(weights_dir)

    fp4_dgrad = resolve_mxfp4_dgrad()
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    converted_fwd = 0
    converted_dgrad = 0
    skipped_device = False
    with torch.random.fork_rng(devices=devices):
        for mod_name, module in model.named_modules():
            if isinstance(module, modeling_muse_glimmer.MuseGlimmerTextMLP):
                w = _local_linear_weight(module.gate_proj)
                if w is None:
                    continue
                if not supports_mxfp8_device(w.device):
                    skipped_device = True
                    continue
                fwd_n, dgrad_n = apply_mxfp8_projection_set(
                    module,
                    MXFP8_MLP_PROJECTIONS,
                    mod_name=mod_name,
                    weight_map=weight_map,
                    quantize_forward=True,
                    fp4_dgrad=fp4_dgrad,
                )
                converted_fwd += fwd_n
                converted_dgrad += dgrad_n
            elif isinstance(module, modeling_muse_glimmer.MuseGlimmerTextAttention):
                wq = _local_linear_weight(module.q_proj)
                if wq is None:
                    continue
                if not supports_mxfp8_device(wq.device):
                    skipped_device = True
                    continue
                # Keep k_proj and v_proj in BF16 (256 outputs, <1% of linear FLOPs, cleaner attention numerics).
                fwd_n, dgrad_n = apply_mxfp8_projection_set(
                    module,
                    MXFP8_ATTN_PROJECTIONS,
                    mod_name=mod_name,
                    weight_map=weight_map,
                    quantize_forward=True,
                )
                converted_fwd += fwd_n
                converted_dgrad += dgrad_n

    total = converted_fwd + converted_dgrad
    if muse_silu_down_enabled():
        if not converted_fwd:
            raise RuntimeError("HALO_MUSE_SILU_DOWN requires MXFP8 forward weights on Blackwell.")
        for module in model.modules():
            if isinstance(module, modeling_muse_glimmer.MuseGlimmerTextMLP):
                module._halo_silu_down = True
        logger.info("Enabled Muse SwiGLU down projection fusion.")
    fuse, fold = muse_fanin_enabled(), muse_fold_enabled()
    if fuse and fold:
        raise ValueError("HALO_MUSE_FOLD and HALO_MUSE_FANIN select different backward kernels. Set only one.")
    if total and (fuse or fold):
        for module in model.modules():
            if isinstance(
                module, (modeling_muse_glimmer.MuseGlimmerTextMLP, modeling_muse_glimmer.MuseGlimmerTextAttention)
            ):
                module._halo_fanin = fuse
                module._halo_fold = fold
        logger.info(
            "Enabled Muse %s for eligible rank-64 projection groups.", "gradient folding" if fold else "tiled fan-in"
        )
    if total > 0:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if is_global_main_process():
            logger.info(
                "Prepared MXFP8 frozen-base linears: %d fwd+dgrad (lossless-backed), %d dgrad-only.",
                converted_fwd,
                converted_dgrad,
            )
    elif skipped_device and is_global_main_process():
        logger.info("Skipping MXFP8 frozen-base GEMMs: device is not Blackwell CUDA (SM >= 10.0).")
    return total


def _warm_muse_glimmer_kernels(model: nn.Module) -> None:
    """Warm head CE, SwiGLU, sigmoid gate, and RoPE Triton kernels from live modules (including PP stages and TP)."""
    if isinstance(model, modeling_muse_glimmer.MuseGlimmerForConditionalGeneration):
        text_cfg = model.config.text_config
        head = getattr(model, "lm_head", None)
        weight = getattr(head, "weight", None)
        if weight is not None and weight.is_cuda and _is_fusable_linear_head(model, text_cfg.vocab_size):
            warm_fused_head_cross_entropy(
                head,
                logit_scale=text_cfg.output_multiplier,
                softcap=text_cfg.final_logit_softcapping,
            )

    seen_mlp: set[tuple[int, torch.dtype, torch.device]] = set()
    seen_attn: set[tuple[int, int, int, torch.dtype, torch.device]] = set()
    seen_sigmoid: set[tuple[torch.dtype, torch.device]] = set()

    for module in model.modules():
        if isinstance(module, modeling_muse_glimmer.MuseGlimmerTextMLP):
            w = _local_linear_weight(module.gate_proj)
            if w is None or not w.is_cuda or w.dtype == torch.float64:
                continue
            key = (w.shape[0], w.dtype, w.device)
            if key not in seen_mlp:
                seen_mlp.add(key)
                gate = torch.zeros((2, w.shape[0]), device=w.device, dtype=w.dtype, requires_grad=True)
                up = torch.zeros((2, w.shape[0]), device=w.device, dtype=w.dtype, requires_grad=True)
                GluCombine.silu()(gate, up).sum().backward()
                if w.dtype == torch.bfloat16:
                    warm_silu_mul_fp8_saved(w.shape[0], w.device, w.dtype)
                    if is_mxfp8_frozen_base_enabled() and supports_mxfp8_device(w.device) and resolve_mxfp4_dgrad():
                        # gate/up's and down_proj's dgrad: the weights are (intermediate, hidden) and its transpose.
                        warm_mxfp4_dgrad(w.shape[0], w.shape[1], w.device, w.dtype)
                        warm_mxfp4_dgrad(w.shape[1], w.shape[0], w.device, w.dtype)
        elif isinstance(module, modeling_muse_glimmer.MuseGlimmerTextAttention):
            wq = _local_linear_weight(module.q_proj)
            wk = _local_linear_weight(module.k_proj)
            if wq is None or wk is None or not wq.is_cuda or wq.dtype == torch.float64:
                continue
            sig_key = (wq.dtype, wq.device)
            if sig_key not in seen_sigmoid:
                seen_sigmoid.add(sig_key)
                warm_lora_linear_kernels(wq.device, wq.dtype)
            head_dim = module.head_dim
            num_q_heads = wq.shape[0] // head_dim
            num_kv_heads = wk.shape[0] // head_dim
            attn_key = (num_q_heads, num_kv_heads, head_dim, wq.dtype, wq.device)
            if attn_key not in seen_attn and num_q_heads > 0 and num_kv_heads > 0:
                seen_attn.add(attn_key)
                warm_fused_qk_norm_rope(
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    wq.device,
                    wq.dtype,
                    eps=module.qk_norm.eps,
                    qk_scale=module.qk_scale_factor,
                )

    for _dtype, device in seen_sigmoid:
        if _dtype == torch.bfloat16 and supports_mxfp8_device(device):
            warm_mxfp8_frozen_linear(device, torch.bfloat16)
            if muse_silu_down_enabled():
                warm_silu_down(device)
            if muse_fanin_enabled():
                warm_lora_fanin(device)
            if muse_fold_enabled():
                warm_lora_fold(device)
            if muse_replay_enabled():
                warm_lora_replay(device, fold=muse_fold_enabled())


def _is_fusable_centered_norm(module: nn.Module) -> bool:
    return (
        type(module) is modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
        and not module._forward_pre_hooks
        and not module._forward_hooks
        and type(module.weight.data) is torch.Tensor
    )


def _uses_non_reentrant_checkpoint(layer: nn.Module) -> bool:
    """True only when ``layer._gradient_checkpointing_func`` explicitly configures ``use_reentrant=False``."""
    fn = getattr(layer, "_gradient_checkpointing_func", None)
    while fn is not None:
        if isinstance(fn, functools.partial) and fn.keywords and fn.keywords.get("use_reentrant") is False:
            return True
        fn = getattr(fn, "__wrapped__", None) or (fn.func if isinstance(fn, functools.partial) else None)
    return False


@takes_legacy_cache_names
def _decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    replay = getattr(self, "_halo_muse_replay", None)
    if replay is not None:
        if attention_mask is not None or cache is not None:
            raise RuntimeError("Muse replay needs unpadded dense attention without a KV cache.")
        attn = self.self_attn
        interface = modeling_muse_glimmer.ALL_ATTENTION_FUNCTIONS.get_interface(
            attn.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
        )
        attend = functools.partial(
            interface,
            attn,
            attention_mask=None,
            dropout=0.0,
            scaling=attn.scaling,
            sliding_window=attn.sliding_window,
            position_ids=position_ids,
            **kwargs,
        )
        return replay.forward(self, hidden_states, position_embeddings, attend)
    residual = hidden_states

    if (
        getattr(self, ATTN_ONLY_CKPT_ATTR, False)
        and self.training
        and cache is None
        and _uses_non_reentrant_checkpoint(self)
    ):

        def _attn_block(h, pos_emb, attn_mask, pos_ids):
            h = self.input_layernorm(h)
            out, _ = self.self_attn(
                hidden_states=h,
                position_embeddings=pos_emb,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                cache=None,
                **kwargs,
            )
            return out

        hidden_states = self._gradient_checkpointing_func(
            _attn_block, hidden_states, position_embeddings, attention_mask, position_ids
        )
    else:
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )

    if _is_fusable_centered_norm(self.post_attention_layernorm) and _is_fusable_centered_norm(
        self.pre_feedforward_layernorm
    ):
        residual, hidden_states = centered_rms_norm_residual_norm(
            hidden_states,
            residual,
            self.post_attention_layernorm.weight,
            self.post_attention_layernorm.eps,
            self.pre_feedforward_layernorm.weight,
            self.pre_feedforward_layernorm.eps,
        )
    else:
        residual = residual + self.post_attention_layernorm(hidden_states)
        hidden_states = self.pre_feedforward_layernorm(residual)

    hidden_states = self.mlp(hidden_states)

    if _is_fusable_centered_norm(self.post_feedforward_layernorm):
        return centered_rms_norm_residual_add(
            hidden_states,
            residual,
            self.post_feedforward_layernorm.weight,
            self.post_feedforward_layernorm.eps,
        )
    return residual + self.post_feedforward_layernorm(hidden_states)


def resolve_sac_layer_counts(
    config,
    *,
    num_layers: int,
    n_tokens: int,
    elem_bytes: int,
    total_bytes: int,
    live_bytes: int,
    fp8_saved_glu: bool = False,
) -> tuple[int, int]:
    """Return ``(k_full, k_attn_only)`` trailing layers within the live VRAM budget: ``k_full`` layers skip all
    checkpointing and the next ``k_attn_only`` layers checkpoint only attention while keeping MLP uncheckpointed.
    ``fp8_saved_glu`` sizes those layers' GLUs as saving MXFP8 copies of their inputs."""
    if num_layers <= 0 or n_tokens <= 0 or elem_bytes <= 0 or total_bytes <= 0:
        return 0, 0
    mlp_per_tok, attn_per_tok = _estimate_layer_activation_bytes_per_token(
        config, elem_bytes, fp8_saved_glu=fp8_saved_glu
    )
    bytes_per_mlp = n_tokens * mlp_per_tok
    bytes_per_attn = n_tokens * attn_per_tok
    bytes_per_full = bytes_per_mlp + bytes_per_attn
    if bytes_per_mlp <= 0 or bytes_per_attn <= 0:
        return 0, 0
    ceiling = int(total_bytes * _SAC_BUDGET_FRACTION)
    reserve = max(_SAC_MIN_RESERVE_BYTES, 2 * bytes_per_full)
    avail = ceiling - live_bytes - reserve
    if avail <= 0:
        return 0, 0
    k_mlp = min(num_layers, avail // bytes_per_mlp)
    rem = avail - k_mlp * bytes_per_mlp
    k_full = min(k_mlp, rem // bytes_per_attn)
    return k_full, k_mlp - k_full


def resolve_uncheckpointed_layer_count(
    config,
    *,
    num_layers: int,
    n_tokens: int,
    elem_bytes: int,
    total_bytes: int,
    live_bytes: int,
) -> int:
    """How many trailing decoder layers may skip full activation checkpointing within the live device VRAM budget."""
    k_full, _ = resolve_sac_layer_counts(
        config,
        num_layers=num_layers,
        n_tokens=n_tokens,
        elem_bytes=elem_bytes,
        total_bytes=total_bytes,
        live_bytes=live_bytes,
    )
    return k_full


def _supports_replay_segments(ref, kwargs):
    """The collator also supplies FA4 offsets for one unpadded document. Forward them unchanged."""
    q, k = kwargs.get("cu_seq_lens_q"), kwargs.get("cu_seq_lens_k")
    if q is None and k is None:
        return True
    batch, length = ref.shape[:2]
    if batch != 1 or kwargs.get("max_length_q") != length or kwargs.get("max_length_k") != length:
        return False
    return all(
        isinstance(offsets, torch.Tensor)
        and offsets.dtype == torch.int32
        and offsets.device == ref.device
        and offsets.shape == (2,)
        and offsets.is_contiguous()
        and offsets.tolist() == [0, length]
        for offsets in (q, k)
    )


def _resolve_decoder_replay(model, layers, args, kwargs, ref, budget, k_total):
    if (
        model.config._attn_implementation != "flash_attention_4"
        or not fused_glu_enabled()
        or (ref.ndim == 3 and not ref.is_contiguous())
        or kwargs.get("use_cache", model.config.use_cache)
        or len(args) > 3
        or kwargs.get("output_hidden_states", model.config.output_hidden_states)
        or kwargs.get("output_attentions", model.config.output_attentions)
        or kwargs.get("cache_params") is not None
        or not _supports_replay_segments(ref, kwargs)
        or not all(_uses_non_reentrant_checkpoint(layer) for layer in layers)
    ):
        return None
    plan = resolve_replay_plan(
        model.config,
        n_tokens=budget["n_tokens"],
        total_bytes=budget["total_bytes"],
        live_bytes=budget["live_bytes"],
        fp8_layers=k_total,
        cache_qg=muse_replay_cache_enabled(),
    )
    if plan is None:
        return None
    mask = args[1] if len(args) > 1 else kwargs.get("attention_mask")
    pos = args[2] if len(args) > 2 else kwargs.get("position_ids")
    if mask is not None and (
        not isinstance(mask, torch.Tensor) or mask.shape != ref.shape[:2] or not bool((mask == 1).all())
    ):
        return None
    if pos is not None and (
        not isinstance(pos, torch.Tensor)
        or pos.ndim != 2
        or pos.shape[-1] != ref.shape[1]
        or not torch.equal(pos, torch.arange(ref.shape[1], device=pos.device, dtype=pos.dtype).expand_as(pos))
    ):
        return None
    for layer in layers:
        if (
            not _is_fusable_weightless_qk_norm(layer.self_attn.qk_norm)
            or not all(
                _is_fusable_centered_norm(norm) and not norm.weight.requires_grad
                for norm in (
                    layer.input_layernorm,
                    layer.post_attention_layernorm,
                    layer.pre_feedforward_layernorm,
                    layer.post_feedforward_layernorm,
                )
            )
            or any(
                m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks
                for m in layer.modules()
            )
        ):
            return None
    return build_muse_replay(
        layers,
        plan,
        budget["n_tokens"],
        fuse=getattr(layers[0].mlp, "_halo_fanin", False),
        fold=getattr(layers[0].mlp, "_halo_fold", False),
    )


@functools.wraps(UPSTREAM_TEXT_MODEL_FORWARD)
def _text_model_forward(self, *args, **kwargs):
    input_ids = args[0] if args else kwargs.get("input_ids")
    inputs_embeds = kwargs.get("inputs_embeds")
    use_cache = kwargs.get("use_cache")
    cache = kwargs.get("cache") if kwargs.get("cache") is not None else kwargs.get("past_key_values")
    ref_tensor = inputs_embeds if isinstance(inputs_embeds, torch.Tensor) else input_ids

    if (
        not self.training
        or not torch.is_grad_enabled()
        or use_cache
        or cache is not None
        or not isinstance(ref_tensor, torch.Tensor)
        or not ref_tensor.is_cuda
        or ref_tensor.ndim < 2
        or (torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1)
    ):
        clear_backbone_graph_runner(self)
        return UPSTREAM_TEXT_MODEL_FORWARD(self, *args, **kwargs)

    layers = list(self.layers[: self.config.num_hidden_layers])
    if not layers or any(hasattr(layer, "_get_fsdp_state") for layer in layers):
        return UPSTREAM_TEXT_MODEL_FORWARD(self, *args, **kwargs)

    if not getattr(self, "_halo_mxfp8_prepared", False):
        self._halo_mxfp8_prepared = True
        _prepare_muse_glimmer_mxfp8_frozen_linears(self)

    if not all(getattr(layer, "gradient_checkpointing", False) for layer in layers):
        return UPSTREAM_TEXT_MODEL_FORWARD(self, *args, **kwargs)

    graph_mode = getattr(self, _ROW_CHUNK_GRAPH_MODE_ATTR, None)
    runner = get_backbone_graph_runner(self)
    live_bytes = torch.cuda.memory_allocated(ref_tensor.device)
    if graph_mode == "skip" and runner.has_graph:
        live_bytes = max(live_bytes, torch.cuda.memory_reserved(ref_tensor.device))

    elem_bytes = (
        inputs_embeds.element_size()
        if isinstance(inputs_embeds, torch.Tensor)
        else self.embed_tokens.weight.element_size()
    )
    budget = {
        "num_layers": len(layers),
        "n_tokens": ref_tensor.shape[0] * ref_tensor.shape[1],
        "elem_bytes": elem_bytes,
        "total_bytes": torch.cuda.get_device_properties(ref_tensor.device).total_memory,
        "live_bytes": live_bytes,
    }
    k_full, k_attn_only = resolve_sac_layer_counts(self.config, **budget)
    # Only a step that would otherwise checkpoint layers trades the GLU's BF16 inputs for MXFP8 copies.
    act_dtype = inputs_embeds.dtype if isinstance(inputs_embeds, torch.Tensor) else self.embed_tokens.weight.dtype
    fp8_saved_glu = k_full < len(layers) and _supports_fp8_saved_glu(layers, act_dtype)
    if fp8_saved_glu:
        k_full, k_attn_only = resolve_sac_layer_counts(self.config, **budget, fp8_saved_glu=True)
    if not all(_uses_non_reentrant_checkpoint(layer) for layer in layers):
        k_attn_only = 0
    k_total = k_full + k_attn_only
    if k_total <= 0:
        return UPSTREAM_TEXT_MODEL_FORWARD(self, *args, **kwargs)

    if fp8_saved_glu and k_total < len(layers) and muse_replay_enabled():
        replay = _resolve_decoder_replay(self, layers, args, kwargs, ref_tensor, budget, k_total)
        plan = replay.plan if replay is not None else None
        if getattr(self, "_halo_last_replay_plan", False) != plan:
            self._halo_last_replay_plan = plan
            if plan is None:
                logger.info("Muse replay ineligible for this input or memory budget; using selective checkpointing.")
            else:
                logger.info(
                    "Muse replay: %d saved MLP pairs (%d MXFP8), %d attention outputs, %d Q/gate pairs, %.2f GiB payload.",
                    plan.retained_pairs,
                    plan.fp8_layers,
                    len(plan.retained_attention),
                    plan.retained_qg,
                    plan.payload_bytes / 2**30,
                )
        if replay is not None:
            clear_backbone_graph_runner(self)
            for layer in layers:
                layer.gradient_checkpointing = False
                layer._halo_muse_replay = replay
            try:
                out = UPSTREAM_TEXT_MODEL_FORWARD(self, *args, **kwargs)
                if replay.index != len(layers):
                    raise RuntimeError("Muse replay did not reach the complete decoder stack.")
                return out
            finally:
                for layer in layers:
                    del layer._halo_muse_replay
                    layer.gradient_checkpointing = True

    full_layers = layers[len(layers) - k_full :] if k_full > 0 else []
    attn_only_layers = layers[len(layers) - k_total : len(layers) - k_full] if k_attn_only > 0 else []
    for layer in full_layers:
        layer.gradient_checkpointing = False
    for layer in attn_only_layers:
        layer.gradient_checkpointing = False
        setattr(layer, ATTN_ONLY_CKPT_ATTR, True)
    # A fully checkpointed layer frees its saved tensors at once, so only the layers that keep theirs quantize.
    fp8_glu_layers = layers[len(layers) - k_total :] if fp8_saved_glu else []
    for layer in fp8_glu_layers:
        setattr(layer.mlp, FP8_SAVED_GLU_ATTR, True)
    try:
        if graph_mode == "skip":
            return UPSTREAM_TEXT_MODEL_FORWARD(self, *args, **kwargs)
        if k_full == len(layers) and not fp8_saved_glu:
            mlp_bytes, attn_bytes = _estimate_layer_activation_bytes_per_token(self.config, elem_bytes)
            est_act_bytes = len(layers) * ref_tensor.shape[0] * ref_tensor.shape[1] * (mlp_bytes + attn_bytes)
            graphed_out = runner.try_forward(
                self,
                layers,
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                attention_mask=args[1] if len(args) > 1 else kwargs.get("attention_mask"),
                position_ids=args[2] if len(args) > 2 else kwargs.get("position_ids"),
                est_activation_bytes=est_act_bytes,
                extra_kwargs=kwargs,
                allow_capture=(graph_mode != "defer_capture"),
            )
            if graphed_out is not None:
                return graphed_out
        else:
            clear_backbone_graph_runner(self)
        return UPSTREAM_TEXT_MODEL_FORWARD(self, *args, **kwargs)
    finally:
        for layer in full_layers:
            layer.gradient_checkpointing = True
        for layer in attn_only_layers:
            layer.gradient_checkpointing = True
            setattr(layer, ATTN_ONLY_CKPT_ATTR, False)
        for layer in fp8_glu_layers:
            setattr(layer.mlp, FP8_SAVED_GLU_ATTR, False)


def _warm_muse_glimmer_norms(model: nn.Module) -> None:
    """Compile centered RMSNorm and sandwich residual-norm kernels on the model's exact width and dtype at load time."""
    seen: set[tuple[int, torch.dtype, torch.device]] = set()
    for module in model.modules():
        if not isinstance(module, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm):
            continue
        weight = module.weight
        if not weight.is_cuda or weight.dtype == torch.float64:
            continue
        key = (weight.shape[0], weight.dtype, weight.device)
        if key in seen:
            continue
        seen.add(key)
        dummy_x = torch.zeros((2, weight.shape[0]), device=weight.device, dtype=weight.dtype, requires_grad=True)
        dummy_r = torch.zeros_like(dummy_x, requires_grad=True)
        if muse_replay_enabled() and supports_mxfp8_device(weight.device) and weight.numel() % 128 == 0:
            probe = dummy_x.detach().bfloat16()
            inv = torch.ones(2, device=weight.device, dtype=torch.float32)
            for residual in (probe, None):
                replay_centered_norm(probe, weight, inv, residual)
        for grad_w in (False, True):
            dummy_w = torch.zeros_like(weight, requires_grad=grad_w)
            centered_rms_norm(dummy_x, dummy_w, module.eps).sum().backward()
            centered_rms_norm_residual_add(dummy_x, dummy_r, dummy_w, module.eps).sum().backward()
            res_mid, mlp_in = centered_rms_norm_residual_norm(
                dummy_x, dummy_r, dummy_w, module.eps, dummy_w, module.eps
            )
            (res_mid.sum() + mlp_in.sum()).backward()


def apply_muse_glimmer_patches() -> None:
    """Idempotent."""
    pin_liger_impls()
    cg_cls = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration
    if cg_cls.forward is not _conditional_generation_forward:
        verify_upstream_parameters(cg_cls.forward, _EXPECTED_FORWARD_PARAMETERS, "_conditional_generation_forward")
        patch_layer_forward(cg_cls, _conditional_generation_forward)

    mlp_cls = modeling_muse_glimmer.MuseGlimmerTextMLP
    if mlp_cls.forward is not _mlp_forward:
        verify_upstream_parameters(mlp_cls.forward, _EXPECTED_MLP_PARAMETERS, "_mlp_forward")
        patch_layer_forward(mlp_cls, _mlp_forward)

    attn_cls = modeling_muse_glimmer.MuseGlimmerTextAttention
    if attn_cls.forward is not _attention_forward:
        verify_upstream_parameters(attn_cls.forward, _EXPECTED_ATTENTION_PARAMETERS, "_attention_forward")
        patch_layer_forward(attn_cls, _attention_forward)

    rms = modeling_muse_glimmer.MuseGlimmerRMSNorm
    if rms.forward is not _rms_norm_forward:
        verify_upstream_parameters(rms.forward, ("self", "hidden_states"), "_rms_norm_forward")
        patch_layer_forward(rms, _rms_norm_forward)

    centered = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    if centered.forward is not _centered_rms_norm_forward:
        verify_upstream_parameters(centered.forward, ("self", "x"), "_centered_rms_norm_forward")
        patch_layer_forward(centered, _centered_rms_norm_forward)

    layer = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer
    if layer.forward is not _decoder_layer_forward:
        verify_upstream_parameters(layer.forward, _EXPECTED_DECODER_LAYER_PARAMETERS, "_decoder_layer_forward")
        patch_layer_forward(layer, _decoder_layer_forward)

    text_model = modeling_muse_glimmer.MuseGlimmerTextModel
    if text_model.forward is not _text_model_forward:
        verify_upstream_parameters(text_model.forward, _EXPECTED_TEXT_MODEL_PARAMETERS, "_text_model_forward")
        patch_layer_forward(text_model, _text_model_forward)

    register_kernel_warmup(_warm_muse_glimmer_kernels)
    register_kernel_warmup(_warm_muse_glimmer_norms)
