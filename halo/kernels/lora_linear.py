"""Fused vanilla single-adapter LoRA linear (``out = x @ W.T + scaling * (drop(x) @ A.T @ B.T)`` via in-place
``addmm_``) and fused Triton ``x * sigmoid(gate)`` for gated attention outputs, eliminating intermediate ``[BT, out]``
allocations, scaling/addition kernels, and PEFT Python dispatch overhead."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels.mxfp8_frozen_linear import (
    Mxfp8FrozenLinear,
    mxfp8_scaled_mm,
    quantize_mxfp8_blocked,
)

_SIGMOID_MUL_BLOCK = 1024


@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_mul_fwd_kernel(
    x_ptr,
    gate_ptr,
    out_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    gate = tl.load(gate_ptr + offs, mask=mask).to(tl.float32)
    out = x * tl.sigmoid(gate)
    tl.store(out_ptr + offs, out, mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_mul_bwd_kernel(
    x_ptr,
    gate_ptr,
    dout_ptr,
    dx_ptr,
    dgate_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    gate = tl.load(gate_ptr + offs, mask=mask).to(tl.float32)
    dout = tl.load(dout_ptr + offs, mask=mask).to(tl.float32)
    s = tl.sigmoid(gate)
    dx = dout * s
    dgate = dx * x * (1.0 - s)
    tl.store(dx_ptr + offs, dx, mask=mask)
    tl.store(dgate_ptr + offs, dgate, mask=mask)


class _FusedSigmoidMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        x_c = x.contiguous()
        gate_c = gate.contiguous()
        out = torch.empty_like(x_c)
        n_elements = x_c.numel()
        if n_elements > 0:
            grid = (triton.cdiv(n_elements, _SIGMOID_MUL_BLOCK),)
            _sigmoid_mul_fwd_kernel[grid](x_c, gate_c, out, n_elements, BLOCK=_SIGMOID_MUL_BLOCK)
        ctx.save_for_backward(x_c, gate_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, gate_c = ctx.saved_tensors
        dout_c = grad_out.contiguous()
        dx = torch.empty_like(x_c)
        dgate = torch.empty_like(gate_c)
        n_elements = x_c.numel()
        if n_elements > 0:
            grid = (triton.cdiv(n_elements, _SIGMOID_MUL_BLOCK),)
            _sigmoid_mul_bwd_kernel[grid](x_c, gate_c, dout_c, dx, dgate, n_elements, BLOCK=_SIGMOID_MUL_BLOCK)
        return dx, dgate


def fused_sigmoid_mul(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``x * torch.sigmoid(gate)`` in a single Triton kernel on CUDA (preserving fp32 sigmoid numerics), eager on CPU
    or fp64."""
    if x.is_cuda and gate.is_cuda and x.shape == gate.shape and x.dtype == gate.dtype and x.dtype != torch.float64:
        return _FusedSigmoidMulFn.apply(x, gate)
    return x * torch.sigmoid(gate)


def warm_fused_sigmoid_mul(device: torch.device, dtype: torch.dtype) -> None:
    """Compile the forward and backward ``fused_sigmoid_mul`` Triton kernels on a tiny tensor at load time."""
    if device.type != "cuda":
        return
    x = torch.zeros((2, 64), device=device, dtype=dtype, requires_grad=True)
    gate = torch.zeros((2, 64), device=device, dtype=dtype, requires_grad=True)
    fused_sigmoid_mul(x, gate).sum().backward()


class _FusedLoraLinearFn(torch.autograd.Function):
    """Vanilla LoRA forward+backward with an external dropout tensor ``x_drop``: folds ``+ scaling * (a_out @ B.T)``
    into ``out`` via in-place ``addmm_`` so no ``[BT, out_features]`` LoRA temporary or scaling/add kernels run."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        x_drop: torch.Tensor,
        base_weight: torch.Tensor,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        x_drop_2d = x_drop.reshape(-1, orig_shape[-1])
        a_out = torch.mm(x_drop_2d, lora_a.t())
        out = torch.mm(x_2d, base_weight.t())
        out.addmm_(a_out, lora_b.t(), beta=1.0, alpha=scaling)
        ctx.save_for_backward(
            x_2d if base_weight.requires_grad else None,
            x_drop_2d,
            a_out,
            base_weight,
            lora_a,
            lora_b,
        )
        ctx.scaling = scaling
        ctx.orig_shape = orig_shape
        return out.view(*orig_shape[:-1], base_weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, x_drop_2d, a_out, base_weight, lora_a, lora_b = ctx.saved_tensors
        scaling = ctx.scaling
        g_2d = grad_out.reshape(-1, base_weight.shape[0])
        needs_x, needs_x_drop, needs_w, needs_a, needs_b, _ = ctx.needs_input_grad

        d_x = torch.mm(g_2d, base_weight).view(ctx.orig_shape) if needs_x else None
        d_w = torch.mm(g_2d.t(), x_2d) if needs_w else None
        d_a_scaled = torch.mm(g_2d, lora_b) * scaling if (needs_x_drop or needs_a) else None
        d_x_drop = torch.mm(d_a_scaled, lora_a).view(ctx.orig_shape) if needs_x_drop else None
        d_a = torch.mm(d_a_scaled.t(), x_drop_2d) if needs_a else None
        d_b = torch.mm(g_2d.t(), a_out * scaling) if needs_b else None
        return d_x, d_x_drop, d_w, d_a, d_b, None


class _FusedLoraLinearNoDropFn(torch.autograd.Function):
    """Vanilla LoRA forward+backward when dropout is inactive: folds ``d_x_lora`` into ``d_x`` via ``addmm_`` too."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_weight: torch.Tensor,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        a_out = torch.mm(x_2d, lora_a.t())
        out = torch.mm(x_2d, base_weight.t())
        out.addmm_(a_out, lora_b.t(), beta=1.0, alpha=scaling)
        ctx.save_for_backward(x_2d, a_out, base_weight, lora_a, lora_b)
        ctx.scaling = scaling
        ctx.orig_shape = orig_shape
        return out.view(*orig_shape[:-1], base_weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, a_out, base_weight, lora_a, lora_b = ctx.saved_tensors
        scaling = ctx.scaling
        g_2d = grad_out.reshape(-1, base_weight.shape[0])
        needs_x, needs_w, needs_a, needs_b, _ = ctx.needs_input_grad

        d_w = torch.mm(g_2d.t(), x_2d) if needs_w else None
        d_a_scaled = torch.mm(g_2d, lora_b) * scaling if (needs_x or needs_a) else None
        if needs_x:
            d_x = torch.mm(g_2d, base_weight)
            d_x.addmm_(d_a_scaled, lora_a)
            d_x = d_x.view(ctx.orig_shape)
        else:
            d_x = None
        d_a = torch.mm(d_a_scaled.t(), x_2d) if needs_a else None
        d_b = torch.mm(g_2d.t(), a_out * scaling) if needs_b else None
        return d_x, d_w, d_a, d_b, None


class _FusedMxfp8LoraLinearFn(torch.autograd.Function):
    """Fused vanilla LoRA over :class:`Mxfp8FrozenLinear`: frozen base fprop (optional) and dgrad run in MXFP8 while
    LoRA adapters and their gradients stay in BF16."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        x_drop: torch.Tensor,
        x_q: torch.Tensor | None,
        x_scale: torch.Tensor | None,
        weight_bf16: torch.Tensor | None,
        weight_q: torch.Tensor | None,
        weight_scale: torch.Tensor | None,
        weight_t_q: torch.Tensor,
        weight_t_scale: torch.Tensor,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float,
        out_features: int,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        x_drop_2d = x_drop.reshape(-1, orig_shape[-1])
        a_out = torch.mm(x_drop_2d, lora_a.t())
        if weight_q is not None and weight_scale is not None:
            if x_q is None or x_scale is None:
                x_q, x_scale = quantize_mxfp8_blocked(x_2d)
            out = mxfp8_scaled_mm(x_q, x_scale, weight_q.t(), weight_scale, out_dtype=x.dtype)
        else:
            out = torch.mm(x_2d, weight_bf16.t())
        out.addmm_(a_out, lora_b.t(), beta=1.0, alpha=scaling)
        ctx.save_for_backward(x_drop_2d, a_out, weight_t_q, weight_t_scale, lora_a, lora_b)
        ctx.scaling = scaling
        ctx.orig_shape = orig_shape
        ctx.out_features = out_features
        return out.view(*orig_shape[:-1], out_features)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_drop_2d, a_out, weight_t_q, weight_t_scale, lora_a, lora_b = ctx.saved_tensors
        scaling = ctx.scaling
        g_2d = grad_out.reshape(-1, ctx.out_features)
        needs_x = ctx.needs_input_grad[0]
        needs_x_drop = ctx.needs_input_grad[1]
        needs_a = ctx.needs_input_grad[9]
        needs_b = ctx.needs_input_grad[10]

        if needs_x:
            g_q, g_scale = quantize_mxfp8_blocked(g_2d)
            d_x = mxfp8_scaled_mm(g_q, g_scale, weight_t_q.t(), weight_t_scale, out_dtype=grad_out.dtype).view(
                ctx.orig_shape
            )
        else:
            d_x = None
        d_a_scaled = torch.mm(g_2d, lora_b) * scaling if (needs_x_drop or needs_a) else None
        d_x_drop = torch.mm(d_a_scaled, lora_a).view(ctx.orig_shape) if needs_x_drop else None
        d_a = torch.mm(d_a_scaled.t(), x_drop_2d) if needs_a else None
        d_b = torch.mm(g_2d.t(), a_out * scaling) if needs_b else None
        return d_x, d_x_drop, None, None, None, None, None, None, None, d_a, d_b, None, None


class _FusedMxfp8LoraLinearNoDropFn(torch.autograd.Function):
    """Fused vanilla LoRA over :class:`Mxfp8FrozenLinear` when dropout is inactive."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        x_q: torch.Tensor | None,
        x_scale: torch.Tensor | None,
        weight_bf16: torch.Tensor | None,
        weight_q: torch.Tensor | None,
        weight_scale: torch.Tensor | None,
        weight_t_q: torch.Tensor,
        weight_t_scale: torch.Tensor,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float,
        out_features: int,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        a_out = torch.mm(x_2d, lora_a.t())
        if weight_q is not None and weight_scale is not None:
            if x_q is None or x_scale is None:
                x_q, x_scale = quantize_mxfp8_blocked(x_2d)
            out = mxfp8_scaled_mm(x_q, x_scale, weight_q.t(), weight_scale, out_dtype=x.dtype)
        else:
            out = torch.mm(x_2d, weight_bf16.t())
        out.addmm_(a_out, lora_b.t(), beta=1.0, alpha=scaling)
        ctx.save_for_backward(x_2d, a_out, weight_t_q, weight_t_scale, lora_a, lora_b)
        ctx.scaling = scaling
        ctx.orig_shape = orig_shape
        ctx.out_features = out_features
        return out.view(*orig_shape[:-1], out_features)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, a_out, weight_t_q, weight_t_scale, lora_a, lora_b = ctx.saved_tensors
        scaling = ctx.scaling
        g_2d = grad_out.reshape(-1, ctx.out_features)
        needs_x = ctx.needs_input_grad[0]
        needs_a = ctx.needs_input_grad[8]
        needs_b = ctx.needs_input_grad[9]

        d_a_scaled = torch.mm(g_2d, lora_b) * scaling if (needs_x or needs_a) else None
        if needs_x:
            g_q, g_scale = quantize_mxfp8_blocked(g_2d)
            d_x = mxfp8_scaled_mm(g_q, g_scale, weight_t_q.t(), weight_t_scale, out_dtype=grad_out.dtype)
            d_x.addmm_(d_a_scaled, lora_a)
            d_x = d_x.view(ctx.orig_shape)
        else:
            d_x = None
        d_a = torch.mm(d_a_scaled.t(), x_2d) if needs_a else None
        d_b = torch.mm(g_2d.t(), a_out * scaling) if needs_b else None
        return d_x, None, None, None, None, None, None, None, d_a, d_b, None, None


def _is_plain_linear(module: object) -> bool:
    return (
        isinstance(module, nn.Linear)
        and type(module).forward is nn.Linear.forward
        and module.bias is None
        and not module._forward_pre_hooks
        and not module._forward_hooks
        and type(module.weight.data) is torch.Tensor
    )


def _is_mxfp8_base(module: object) -> bool:
    return (
        isinstance(module, Mxfp8FrozenLinear)
        and module.training
        and not module.is_materialized
        and not module._forward_pre_hooks
        and not module._forward_hooks
    )


def _extract_vanilla_lora(
    module: nn.Module, x: torch.Tensor
) -> tuple[nn.Linear | Mxfp8FrozenLinear, nn.Linear, nn.Linear, nn.Module, float] | None:
    """``(base_layer, lora_A, lora_B, dropout, scaling)`` if ``module`` is an active single-adapter vanilla PEFT LoRA
    linear with plain unhooked bias-free tensors matching ``x.dtype``; else ``None``."""
    base = getattr(module, "base_layer", None)
    if base is None or module._forward_pre_hooks or module._forward_hooks:
        return None
    if (
        getattr(module, "disable_adapters", False)
        or getattr(module, "merged", False)
        or getattr(module, "fan_in_fan_out", False)
    ):
        return None
    active = getattr(module, "active_adapters", None)
    if not active or len(active) != 1:
        return None
    adapter = active[0]
    lora_a_dict = getattr(module, "lora_A", None)
    if lora_a_dict is None or adapter not in lora_a_dict:
        return None
    if adapter in getattr(module, "lora_variant", ()):
        return None
    use_dora = getattr(module, "use_dora", None)
    if isinstance(use_dora, dict) and use_dora.get(adapter, False):
        return None
    dropout_mod = module.lora_dropout[adapter]
    if (
        not isinstance(dropout_mod, (nn.Identity, nn.Dropout))
        or dropout_mod._forward_pre_hooks
        or dropout_mod._forward_hooks
    ):
        return None
    lora_a = lora_a_dict[adapter]
    lora_b = module.lora_B[adapter]
    if not (_is_plain_linear(lora_a) and _is_plain_linear(lora_b)):
        return None
    if _is_plain_linear(base):
        base_dtype = base.weight.dtype
    elif _is_mxfp8_base(base):
        base_dtype = base.orig_dtype
    else:
        return None
    if not (x.dtype == base_dtype == lora_a.weight.dtype == lora_b.weight.dtype):
        return None
    return base, lora_a, lora_b, dropout_mod, float(module.scaling[adapter])


def fused_lora_linear(
    module: nn.Module,
    x: torch.Tensor,
    *,
    x_mxfp8: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Fast path for a vanilla single-adapter PEFT LoRA linear; falls back to ``module(x)`` for plain linears,
    disabled/merged/multi-adapter/variant LoRA, biased/sharded/hooked layers, or mismatched dtypes."""
    parts = _extract_vanilla_lora(module, x)
    if parts is None:
        return module(x)
    base, lora_a, lora_b, dropout_mod, scaling = parts
    has_drop = isinstance(dropout_mod, nn.Dropout) and dropout_mod.p > 0.0 and dropout_mod.training
    if isinstance(base, Mxfp8FrozenLinear):
        x_q, x_scale = x_mxfp8 if x_mxfp8 is not None else (None, None)
        w_bf16 = None if base.quantize_forward else base._parameters["weight"]
        if has_drop:
            x_drop = F.dropout(x, p=dropout_mod.p, training=True)
            return _FusedMxfp8LoraLinearFn.apply(
                x,
                x_drop,
                x_q,
                x_scale,
                w_bf16,
                base.weight_q,
                base.weight_scale,
                base.weight_t_q,
                base.weight_t_scale,
                lora_a.weight,
                lora_b.weight,
                scaling,
                base.out_features,
            )
        return _FusedMxfp8LoraLinearNoDropFn.apply(
            x,
            x_q,
            x_scale,
            w_bf16,
            base.weight_q,
            base.weight_scale,
            base.weight_t_q,
            base.weight_t_scale,
            lora_a.weight,
            lora_b.weight,
            scaling,
            base.out_features,
        )
    if has_drop:
        x_drop = F.dropout(x, p=dropout_mod.p, training=True)
        return _FusedLoraLinearFn.apply(x, x_drop, base.weight, lora_a.weight, lora_b.weight, scaling)
    return _FusedLoraLinearNoDropFn.apply(x, base.weight, lora_a.weight, lora_b.weight, scaling)
