"""Muse Glimmer fused normalization forwards: Gemma-2 ``(1 + w)`` centered RMSNorm on Triton and weightless/weighted
``MuseGlimmerRMSNorm`` on ``F.rms_norm``, warmed at model load so no kernel compiles mid-run."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.centered_rms_norm import centered_rms_norm
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters

UPSTREAM_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward
UPSTREAM_CENTERED_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    weight = self.weight if self.with_scale else None
    shape = (hidden_states.shape[-1],)
    if weight is not None and weight.dtype != hidden_states.dtype:
        return F.rms_norm(hidden_states.float(), shape, weight.float(), self.eps).type_as(hidden_states)
    return F.rms_norm(hidden_states, shape, weight, self.eps)


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    return centered_rms_norm(x, self.weight, self.eps)


def _warm_muse_glimmer_norms(model: nn.Module) -> None:
    """Compile centered RMSNorm forward and backward on the model's exact width and dtype at load time."""
    seen: set[tuple[int, torch.dtype, torch.dtype, torch.device]] = set()
    for module in model.modules():
        if not isinstance(module, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm):
            continue
        weight = module.weight
        if not weight.is_cuda or weight.dtype == torch.float64:
            continue
        key = (weight.shape[0], weight.dtype, weight.dtype, weight.device)
        if key in seen:
            continue
        seen.add(key)
        dummy_x = torch.zeros((2, weight.shape[0]), device=weight.device, dtype=weight.dtype, requires_grad=True)
        for grad_w in (False, True):
            dummy_w = torch.zeros_like(weight, requires_grad=grad_w)
            centered_rms_norm(dummy_x, dummy_w, module.eps).sum().backward()


def apply_muse_glimmer_patches() -> None:
    """Idempotent."""
    rms = modeling_muse_glimmer.MuseGlimmerRMSNorm
    if rms.forward is not _rms_norm_forward:
        verify_upstream_parameters(rms.forward, ("self", "hidden_states"), "_rms_norm_forward")
        patch_layer_forward(rms, _rms_norm_forward)

    centered = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    if centered.forward is not _centered_rms_norm_forward:
        verify_upstream_parameters(centered.forward, ("self", "x"), "_centered_rms_norm_forward")
        patch_layer_forward(centered, _centered_rms_norm_forward)

    register_kernel_warmup(_warm_muse_glimmer_norms)
