"""Fast-path forward for PEFT ``lora.Linear`` when base weights are frozen, a single vanilla adapter is active, and
LoRA dropout is inactive (``Identity``, ``p == 0``, or eval mode). Preserves PEFT's module tree and state dict."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from peft.tuners.lora.layer import Linear as LoraLinear

from halo.kernels.lora_linear import fused_lora_linear
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters

UPSTREAM_LORA_LINEAR_FORWARD = LoraLinear.forward


def _is_plain_unhooked_linear(module: nn.Module) -> bool:
    return (
        type(module) is nn.Linear
        and not module._forward_pre_hooks
        and not module._forward_hooks
        and type(module.weight.data) is torch.Tensor
    )


def _dropout_is_noop(dropout: nn.Module, training: bool) -> bool:
    if isinstance(dropout, nn.Identity) or not training:
        return True
    return isinstance(dropout, nn.Dropout) and dropout.p == 0.0


def _fused_lora_linear_forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
    if args or kwargs or self.disable_adapters or self.merged:
        return UPSTREAM_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)
    active_adapters = self.active_adapters
    if len(active_adapters) != 1:
        return UPSTREAM_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)
    adapter = active_adapters[0]
    if adapter not in self.lora_A or adapter in self.lora_variant:
        return UPSTREAM_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)

    base = self.base_layer
    lora_a = self.lora_A[adapter]
    lora_b = self.lora_B[adapter]
    if not (
        _is_plain_unhooked_linear(base)
        and _is_plain_unhooked_linear(lora_a)
        and _is_plain_unhooked_linear(lora_b)
        and not base.weight.requires_grad
        and (base.bias is None or not base.bias.requires_grad)
        and lora_a.bias is None
        and lora_b.bias is None
        and _dropout_is_noop(self.lora_dropout[adapter], self.training)
        and x.dtype == base.weight.dtype == lora_a.weight.dtype == lora_b.weight.dtype
        and not torch.is_autocast_enabled("cuda")
        and not torch.is_autocast_enabled("cpu")
    ):
        return UPSTREAM_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)

    return fused_lora_linear(
        x,
        base.weight,
        base.bias,
        lora_a.weight,
        lora_b.weight,
        float(self.scaling[adapter]),
    )


def apply_lora_linear_patches() -> None:
    """Idempotent."""
    if LoraLinear.forward is _fused_lora_linear_forward:
        return
    verify_upstream_parameters(LoraLinear.forward, ("self", "x", "args", "kwargs"), "_fused_lora_linear_forward")
    patch_layer_forward(LoraLinear, _fused_lora_linear_forward)
