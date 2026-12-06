"""Fused LoRA linear ``x @ W.T + bias + scaling * (x @ A.T) @ B.T`` using in-place ``addmm_`` in forward and backward,
eliminating intermediate ``[N, out_features]`` scaling/addition buffers and zero-probability dropout launches."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _as_2d(tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    return tensor.reshape(-1, tensor.shape[-1])


class _FusedLoraLinear(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_weight: torch.Tensor,
        base_bias: torch.Tensor | None,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        shape = x.shape
        x2d = _as_2d(x)
        out = F.linear(x2d, base_weight, base_bias)
        hidden = F.linear(x2d, lora_a)
        out.addmm_(hidden, lora_b.t(), alpha=scaling)
        ctx.save_for_backward(x2d, hidden, base_weight, lora_a, lora_b)
        ctx.scaling = scaling
        ctx.shape = shape
        return out.view(*shape[:-1], out.shape[-1])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, hidden, base_weight, lora_a, lora_b = ctx.saved_tensors
        dy = _as_2d(grad_out)
        need_dx, _, _, need_da, need_db, _ = ctx.needs_input_grad
        scaling = ctx.scaling

        db = torch.mm(dy.t(), hidden * scaling) if need_db else None

        dh = None
        if need_dx or need_da:
            dh = torch.mm(dy, lora_b)
            dh.mul_(scaling)

        da = torch.mm(dh.t(), x2d) if need_da else None

        dx = None
        if need_dx:
            dx = torch.mm(dy, base_weight)
            dx.addmm_(dh, lora_a)
            dx = dx.view(ctx.shape)

        return dx, None, None, da, db, None


def fused_lora_linear(
    x: torch.Tensor,
    base_weight: torch.Tensor,
    base_bias: torch.Tensor | None,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """Compute ``F.linear(x, base_weight, base_bias) + scaling * F.linear(F.linear(x, lora_a), lora_b)``."""
    if x.numel() == 0:
        return F.linear(x, base_weight, base_bias)
    return _FusedLoraLinear.apply(x, base_weight, base_bias, lora_a, lora_b, scaling)
