"""Fused Gemma-2 centered RMSNorm ``(x / rms(x)) * (1 + w)`` in fp32, casting once at the store. Skips weight-gradient
reduction when ``weight`` is frozen (LoRA), and uses deterministic SM-striped partial sums when trainable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_MAX_FUSED_SIZE = 65536


def _num_warps(block_size: int) -> int:
    if block_size <= 1024:
        return 4
    if block_size <= 4096:
        return 8
    return 16


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rms_norm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    inv_rms_ptr,
    n_rows,
    width,
    stride_x,
    stride_y,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < width
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / width + eps)
    tl.store(inv_rms_ptr + row, inv_rms)
    y = (x * inv_rms) * (1.0 + w)
    tl.store(y_ptr + row * stride_y + cols, y, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rms_norm_bwd_dx_kernel(
    x_ptr,
    dy_ptr,
    w_ptr,
    inv_rms_ptr,
    dx_ptr,
    n_rows,
    width,
    stride_x,
    stride_dy,
    stride_dx,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < width
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    inv_rms = tl.load(inv_rms_ptr + row)
    m = dy * (1.0 + w)
    c = (tl.sum(m * x, axis=0) / width) * (inv_rms * inv_rms)
    dx = inv_rms * (m - c * x)
    tl.store(dx_ptr + row * stride_dx + cols, dx, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "num_programs"])
def _centered_rms_norm_bwd_dx_dw_kernel(
    x_ptr,
    dy_ptr,
    w_ptr,
    inv_rms_ptr,
    dx_ptr,
    partial_dw_ptr,
    n_rows,
    width,
    stride_x,
    stride_dy,
    stride_dx,
    num_programs,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < width
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    scale = 1.0 + w
    dw_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for row in range(pid, n_rows, num_programs):
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        inv_rms = tl.load(inv_rms_ptr + row)
        m = dy * scale
        c = (tl.sum(m * x, axis=0) / width) * (inv_rms * inv_rms)
        dx = inv_rms * (m - c * x)
        tl.store(dx_ptr + row * stride_dx + cols, dx, mask=mask)
        dw_acc += (dy * x) * inv_rms
    tl.store(partial_dw_ptr + pid * width + cols, dw_acc, mask=mask)


def _as_rows(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.stride(-1) != 1:
        tensor = tensor.contiguous()
    return tensor.reshape(-1, tensor.shape[-1])


class _CenteredRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        shape = x.shape
        width = shape[-1]
        x2d = _as_rows(x)
        weight_c = weight if weight.stride(-1) == 1 else weight.contiguous()
        n_rows = x2d.shape[0]
        y = torch.empty_like(x2d)
        inv_rms = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_size = triton.next_power_of_2(width)
        _centered_rms_norm_fwd_kernel[(n_rows,)](
            x2d,
            weight_c,
            y,
            inv_rms,
            n_rows,
            width,
            x2d.stride(0),
            y.stride(0),
            eps,
            BLOCK_SIZE=block_size,
            num_warps=_num_warps(block_size),
        )
        ctx.save_for_backward(x2d, weight_c, inv_rms)
        ctx.shape = shape
        ctx.block_size = block_size
        return y.view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, weight, inv_rms = ctx.saved_tensors
        dy2d = _as_rows(grad_out)
        n_rows, width = x2d.shape
        dx = torch.empty_like(x2d)
        block_size = ctx.block_size
        warps = _num_warps(block_size)
        if ctx.needs_input_grad[1]:
            sm_count = torch.cuda.get_device_properties(x2d.device).multi_processor_count
            num_programs = min(n_rows, sm_count)
            partial_dw = torch.empty((num_programs, width), device=x2d.device, dtype=torch.float32)
            _centered_rms_norm_bwd_dx_dw_kernel[(num_programs,)](
                x2d,
                dy2d,
                weight,
                inv_rms,
                dx,
                partial_dw,
                n_rows,
                width,
                x2d.stride(0),
                dy2d.stride(0),
                dx.stride(0),
                num_programs,
                BLOCK_SIZE=block_size,
                num_warps=warps,
            )
            dw = partial_dw.sum(dim=0).to(weight.dtype)
        else:
            _centered_rms_norm_bwd_dx_kernel[(n_rows,)](
                x2d,
                dy2d,
                weight,
                inv_rms,
                dx,
                n_rows,
                width,
                x2d.stride(0),
                dy2d.stride(0),
                dx.stride(0),
                BLOCK_SIZE=block_size,
                num_warps=warps,
            )
            dw = None
        return dx.view(ctx.shape), dw, None


def centered_rms_norm_eager(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x_f = x.float()
    normed = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + eps)
    return (normed * (1.0 + weight.float())).type_as(x)


def centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Gemma-2 centered RMSNorm ``(x / rms(x)) * (1 + weight)`` in fp32, cast once back to ``x.dtype``."""
    if x.numel() > 0 and x.is_cuda and x.dtype != torch.float64 and x.shape[-1] <= _MAX_FUSED_SIZE:
        return _CenteredRMSNorm.apply(x, weight, eps)
    return centered_rms_norm_eager(x, weight, eps)
