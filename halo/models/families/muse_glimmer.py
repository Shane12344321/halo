"""Muse Glimmer fused forwards: chunked head cross-entropy, Triton Gemma-2 ``(1 + w)`` centered RMSNorm, and native
``F.rms_norm`` for ``MuseGlimmerRMSNorm``, each warmed at model load so no kernel compiles mid-run."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.centered_rms_norm import (
    centered_rms_norm,
    centered_rms_norm_residual_add,
    centered_rms_norm_residual_norm,
)
from halo.kernels.chunked_head_loss import fused_head_cross_entropy, warm_fused_head_cross_entropy
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# The forwards transformers ships, before apply_muse_glimmer_patches replaces them.
UPSTREAM_FOR_CONDITIONAL_GENERATION_FORWARD = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration.forward
UPSTREAM_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward
UPSTREAM_CENTERED_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_DECODER_LAYER_FORWARD = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer.forward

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


def _warm_muse_glimmer_head_ce(model: nn.Module) -> None:
    if not isinstance(model, modeling_muse_glimmer.MuseGlimmerForConditionalGeneration):
        return
    text_cfg = model.config.text_config
    if not _is_fusable_linear_head(model, text_cfg.vocab_size):
        return
    warm_fused_head_cross_entropy(
        model.lm_head,
        logit_scale=text_cfg.output_multiplier,
        softcap=text_cfg.final_logit_softcapping,
    )


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    weight = self.weight if self.with_scale else None
    shape = (hidden_states.shape[-1],)
    if weight is not None and weight.dtype != hidden_states.dtype:
        return F.rms_norm(hidden_states.float(), shape, weight.float(), self.eps).type_as(hidden_states)
    return F.rms_norm(hidden_states, shape, weight, self.eps)


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    return centered_rms_norm(x, self.weight, self.eps)


def _is_fusable_centered_norm(module: nn.Module) -> bool:
    return (
        type(module) is modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
        and not module._forward_pre_hooks
        and not module._forward_hooks
        and type(module.weight.data) is torch.Tensor
    )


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
    residual = hidden_states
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
    cls = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration
    register_kernel_warmup(_warm_muse_glimmer_head_ce)
    if cls.forward is not _conditional_generation_forward:
        verify_upstream_parameters(cls.forward, _EXPECTED_FORWARD_PARAMETERS, "_conditional_generation_forward")
        patch_layer_forward(cls, _conditional_generation_forward)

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

    register_kernel_warmup(_warm_muse_glimmer_norms)
