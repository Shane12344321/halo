"""Muse Glimmer's fused forwards: chunked fused linear cross-entropy for the 202k-vocab head, fused vanilla PEFT LoRA
projections via ``addmm_``, Triton SwiGLU, Triton RoPE, and Triton attention output sigmoid gating, keeping stock
behavior outside training and preserving every PEFT adapter key."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from liger_kernel.transformers.rope import liger_rotary_pos_emb
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.chunked_head_loss import fused_head_cross_entropy, warm_fused_head_cross_entropy
from halo.kernels.fused_glu import GluCombine, resolve_fused_glu_mul
from halo.kernels.jit_cache import pin_liger_impls
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.lora_linear import fused_lora_linear, fused_sigmoid_mul, warm_fused_sigmoid_mul
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# The forwards transformers ships, before apply_muse_glimmer_patches replaces them.
UPSTREAM_FOR_CONDITIONAL_GENERATION_FORWARD = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration.forward
UPSTREAM_TEXT_MLP_FORWARD = modeling_muse_glimmer.MuseGlimmerTextMLP.forward
UPSTREAM_TEXT_ATTENTION_FORWARD = modeling_muse_glimmer.MuseGlimmerTextAttention.forward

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


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    gate = fused_lora_linear(self.gate_proj, x)
    up = fused_lora_linear(self.up_proj, x)
    glu = getattr(self, "_halo_glu_combine", None)
    if glu is None:
        glu = resolve_fused_glu_mul(self.act_fn)
        self._halo_glu_combine = glu if glu is not None else False
    activated = glu(gate, up) if glu else self.act_fn(gate) * up
    return fused_lora_linear(self.down_proj, activated)


@takes_legacy_cache_names
def _attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    cache=None,
    **kwargs,
):
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states = fused_lora_linear(self.q_proj, hidden_states).view(hidden_shape).transpose(1, 2)
    key_states = fused_lora_linear(self.k_proj, hidden_states).view(hidden_shape).transpose(1, 2)
    value_states = fused_lora_linear(self.v_proj, hidden_states).view(hidden_shape).transpose(1, 2)

    query_states = self.qk_norm(query_states) * self.qk_scale_factor
    key_states = self.qk_norm(key_states)

    if position_embeddings is not None:
        cos, sin = position_embeddings
        if query_states.is_cuda:
            query_states, key_states = liger_rotary_pos_emb(query_states, key_states, cos, sin)
        else:
            query_states, key_states = modeling_muse_glimmer.apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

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
    attn_output = fused_sigmoid_mul(attn_output, fused_lora_linear(self.gate_proj, hidden_states))
    attn_output = fused_lora_linear(self.o_proj, attn_output)
    return attn_output, attn_weights


def _warm_muse_glimmer_kernels(model: nn.Module) -> None:
    if not isinstance(model, modeling_muse_glimmer.MuseGlimmerForConditionalGeneration):
        return
    text_cfg = model.config.text_config
    head = getattr(model, "lm_head", None)
    weight = getattr(head, "weight", None)
    if weight is None or not weight.is_cuda:
        return
    device, dtype = weight.device, weight.dtype
    if _is_fusable_linear_head(model, text_cfg.vocab_size):
        warm_fused_head_cross_entropy(
            head,
            logit_scale=text_cfg.output_multiplier,
            softcap=text_cfg.final_logit_softcapping,
        )
    # Warm Triton SwiGLU, sigmoid gate, and RoPE kernels so no JIT compilation happens mid-run.
    gate = torch.zeros((2, text_cfg.intermediate_size), device=device, dtype=dtype, requires_grad=True)
    up = torch.zeros((2, text_cfg.intermediate_size), device=device, dtype=dtype, requires_grad=True)
    GluCombine.silu()(gate, up).sum().backward()
    warm_fused_sigmoid_mul(device, dtype)
    head_dim = getattr(text_cfg, "head_dim", text_cfg.hidden_size // text_cfg.num_attention_heads)
    q = torch.zeros((1, text_cfg.num_attention_heads, 8, head_dim), device=device, dtype=dtype, requires_grad=True)
    k = torch.zeros((1, text_cfg.num_key_value_heads, 8, head_dim), device=device, dtype=dtype, requires_grad=True)
    cos = torch.ones((1, 8, head_dim), device=device, dtype=dtype)
    sin = torch.zeros((1, 8, head_dim), device=device, dtype=dtype)
    q_rot, k_rot = liger_rotary_pos_emb(q, k, cos, sin)
    (q_rot.sum() + k_rot.sum()).backward()


def apply_muse_glimmer_patches() -> None:
    """Idempotent."""
    pin_liger_impls()
    register_kernel_warmup(_warm_muse_glimmer_kernels)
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
