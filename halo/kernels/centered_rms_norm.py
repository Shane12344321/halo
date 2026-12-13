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


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rms_norm_res_add_fwd_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    out_ptr,
    inv_rms_ptr,
    n_rows,
    width,
    stride_x,
    stride_res,
    stride_out,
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
    y = ((x * inv_rms) * (1.0 + w)).to(out_ptr.dtype.element_ty)
    res = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0)
    out = (res.to(tl.float32) + y.to(tl.float32)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_out + cols, out, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rms_norm_res_norm_fwd_kernel(
    x_ptr,
    res_ptr,
    w_post_ptr,
    w_pre_ptr,
    res_mid_ptr,
    mlp_in_ptr,
    inv_rms_post_ptr,
    inv_rms_pre_ptr,
    n_rows,
    width,
    stride_x,
    stride_res,
    stride_res_mid,
    stride_mlp_in,
    eps_post,
    eps_pre,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < width
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    inv_rms_post = tl.rsqrt(tl.sum(x * x, axis=0) / width + eps_post)
    tl.store(inv_rms_post_ptr + row, inv_rms_post)
    y_post = ((x * inv_rms_post) * (1.0 + w_post)).to(res_mid_ptr.dtype.element_ty)
    res = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0)
    res_mid_raw = (res.to(tl.float32) + y_post.to(tl.float32)).to(res_mid_ptr.dtype.element_ty)
    tl.store(res_mid_ptr + row * stride_res_mid + cols, res_mid_raw, mask=mask)
    res_mid = res_mid_raw.to(tl.float32)
    w_pre = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    inv_rms_pre = tl.rsqrt(tl.sum(res_mid * res_mid, axis=0) / width + eps_pre)
    tl.store(inv_rms_pre_ptr + row, inv_rms_pre)
    mlp_in = (res_mid * inv_rms_pre) * (1.0 + w_pre)
    tl.store(mlp_in_ptr + row * stride_mlp_in + cols, mlp_in, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rms_norm_res_norm_bwd_dx_kernel(
    x_ptr,
    res_mid_ptr,
    d_res_mid_ptr,
    d_mlp_in_ptr,
    w_post_ptr,
    w_pre_ptr,
    inv_rms_post_ptr,
    inv_rms_pre_ptr,
    dx_ptr,
    d_res_ptr,
    n_rows,
    width,
    stride_x,
    stride_res_mid,
    stride_d_res_mid,
    stride_d_mlp_in,
    stride_dx,
    stride_d_res,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < width
    res_mid = tl.load(res_mid_ptr + row * stride_res_mid + cols, mask=mask, other=0.0).to(tl.float32)
    d_mlp_in = tl.load(d_mlp_in_ptr + row * stride_d_mlp_in + cols, mask=mask, other=0.0).to(tl.float32)
    w_pre = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    inv_rms_pre = tl.load(inv_rms_pre_ptr + row)
    m_pre = d_mlp_in * (1.0 + w_pre)
    c_pre = (tl.sum(m_pre * res_mid, axis=0) / width) * (inv_rms_pre * inv_rms_pre)
    d_res_from_pre = inv_rms_pre * (m_pre - c_pre * res_mid)
    d_res_mid = tl.load(d_res_mid_ptr + row * stride_d_res_mid + cols, mask=mask, other=0.0).to(tl.float32)
    d_total = d_res_mid + d_res_from_pre
    tl.store(d_res_ptr + row * stride_d_res + cols, d_total, mask=mask)
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    inv_rms_post = tl.load(inv_rms_post_ptr + row)
    m_post = d_total * (1.0 + w_post)
    c_post = (tl.sum(m_post * x, axis=0) / width) * (inv_rms_post * inv_rms_post)
    dx = inv_rms_post * (m_post - c_post * x)
    tl.store(dx_ptr + row * stride_dx + cols, dx, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "num_programs"])
def _centered_rms_norm_res_norm_bwd_dx_dw_kernel(
    x_ptr,
    res_mid_ptr,
    d_res_mid_ptr,
    d_mlp_in_ptr,
    w_post_ptr,
    w_pre_ptr,
    inv_rms_post_ptr,
    inv_rms_pre_ptr,
    dx_ptr,
    d_res_ptr,
    partial_dw_post_ptr,
    partial_dw_pre_ptr,
    n_rows,
    width,
    stride_x,
    stride_res_mid,
    stride_d_res_mid,
    stride_d_mlp_in,
    stride_dx,
    stride_d_res,
    num_programs,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < width
    scale_post = 1.0 + tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    scale_pre = 1.0 + tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dw_post_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    dw_pre_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for row in range(pid, n_rows, num_programs):
        res_mid = tl.load(res_mid_ptr + row * stride_res_mid + cols, mask=mask, other=0.0).to(tl.float32)
        d_mlp_in = tl.load(d_mlp_in_ptr + row * stride_d_mlp_in + cols, mask=mask, other=0.0).to(tl.float32)
        inv_rms_pre = tl.load(inv_rms_pre_ptr + row)
        m_pre = d_mlp_in * scale_pre
        c_pre = (tl.sum(m_pre * res_mid, axis=0) / width) * (inv_rms_pre * inv_rms_pre)
        d_res_from_pre = inv_rms_pre * (m_pre - c_pre * res_mid)
        d_res_mid = tl.load(d_res_mid_ptr + row * stride_d_res_mid + cols, mask=mask, other=0.0).to(tl.float32)
        d_total = d_res_mid + d_res_from_pre
        tl.store(d_res_ptr + row * stride_d_res + cols, d_total, mask=mask)
        dw_pre_acc += (d_mlp_in * res_mid) * inv_rms_pre
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        inv_rms_post = tl.load(inv_rms_post_ptr + row)
        m_post = d_total * scale_post
        c_post = (tl.sum(m_post * x, axis=0) / width) * (inv_rms_post * inv_rms_post)
        dx = inv_rms_post * (m_post - c_post * x)
        tl.store(dx_ptr + row * stride_dx + cols, dx, mask=mask)
        dw_post_acc += (d_total * x) * inv_rms_post
    tl.store(partial_dw_post_ptr + pid * width + cols, dw_post_acc, mask=mask)
    tl.store(partial_dw_pre_ptr + pid * width + cols, dw_pre_acc, mask=mask)


def _as_rows(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.stride(-1) != 1:
        tensor = tensor.contiguous()
    return tensor.reshape(-1, tensor.shape[-1])


def _contiguous_1d(weight: torch.Tensor) -> torch.Tensor:
    return weight if weight.stride(-1) == 1 else weight.contiguous()


def _centered_rms_norm_backward_impl(
    x2d: torch.Tensor,
    dy2d: torch.Tensor,
    weight: torch.Tensor,
    inv_rms: torch.Tensor,
    block_size: int,
    need_dw: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    n_rows, width = x2d.shape
    dx = torch.empty_like(x2d)
    warps = _num_warps(block_size)
    if need_dw:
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
        return dx, partial_dw.sum(dim=0).to(weight.dtype)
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
    return dx, None


class _CenteredRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, stats) -> torch.Tensor:
        shape = x.shape
        width = shape[-1]
        x2d = _as_rows(x)
        weight_c = _contiguous_1d(weight)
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
        if stats is not None:
            stats.append(inv_rms)
        ctx.shape = shape
        ctx.block_size = block_size
        return y.view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, weight, inv_rms = ctx.saved_tensors
        dx, dw = _centered_rms_norm_backward_impl(
            x2d, _as_rows(grad_out), weight, inv_rms, ctx.block_size, ctx.needs_input_grad[1]
        )
        return dx.view(ctx.shape), dw, None, None


class _CenteredRMSNormResidualAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float, stats) -> torch.Tensor:
        shape = x.shape
        width = shape[-1]
        x2d = _as_rows(x)
        res2d = _as_rows(residual)
        weight_c = _contiguous_1d(weight)
        n_rows = x2d.shape[0]
        out = torch.empty_like(x2d)
        inv_rms = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_size = triton.next_power_of_2(width)
        _centered_rms_norm_res_add_fwd_kernel[(n_rows,)](
            x2d,
            res2d,
            weight_c,
            out,
            inv_rms,
            n_rows,
            width,
            x2d.stride(0),
            res2d.stride(0),
            out.stride(0),
            eps,
            BLOCK_SIZE=block_size,
            num_warps=_num_warps(block_size),
        )
        ctx.save_for_backward(x2d, weight_c, inv_rms)
        if stats is not None:
            stats.append(inv_rms)
        ctx.shape = shape
        ctx.block_size = block_size
        return out.view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, weight, inv_rms = ctx.saved_tensors
        dx, dw = _centered_rms_norm_backward_impl(
            x2d, _as_rows(grad_out), weight, inv_rms, ctx.block_size, ctx.needs_input_grad[2]
        )
        d_res = grad_out if ctx.needs_input_grad[1] else None
        return dx.view(ctx.shape), d_res, dw, None, None


class _CenteredRMSNormResidualNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        residual: torch.Tensor,
        w_post: torch.Tensor,
        eps_post: float,
        w_pre: torch.Tensor,
        eps_pre: float,
        stats,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shape = x.shape
        width = shape[-1]
        x2d = _as_rows(x)
        res2d = _as_rows(residual)
        w_post_c = _contiguous_1d(w_post)
        w_pre_c = _contiguous_1d(w_pre)
        n_rows = x2d.shape[0]
        res_mid = torch.empty_like(x2d)
        mlp_in = torch.empty_like(x2d)
        inv_rms_post = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        inv_rms_pre = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_size = triton.next_power_of_2(width)
        _centered_rms_norm_res_norm_fwd_kernel[(n_rows,)](
            x2d,
            res2d,
            w_post_c,
            w_pre_c,
            res_mid,
            mlp_in,
            inv_rms_post,
            inv_rms_pre,
            n_rows,
            width,
            x2d.stride(0),
            res2d.stride(0),
            res_mid.stride(0),
            mlp_in.stride(0),
            eps_post,
            eps_pre,
            BLOCK_SIZE=block_size,
            num_warps=_num_warps(block_size),
        )
        ctx.save_for_backward(x2d, res_mid, w_post_c, w_pre_c, inv_rms_post, inv_rms_pre)
        if stats is not None:
            stats.extend((inv_rms_post, inv_rms_pre))
        ctx.shape = shape
        ctx.block_size = block_size
        return res_mid.view(shape), mlp_in.view(shape)

    @staticmethod
    def backward(ctx, d_res_mid: torch.Tensor | None, d_mlp_in: torch.Tensor | None):
        x2d, res_mid, w_post, w_pre, inv_rms_post, inv_rms_pre = ctx.saved_tensors
        d_res_mid_2d = _as_rows(d_res_mid) if d_res_mid is not None else torch.zeros_like(x2d)
        d_mlp_in_2d = _as_rows(d_mlp_in) if d_mlp_in is not None else torch.zeros_like(x2d)
        n_rows, width = x2d.shape
        dx = torch.empty_like(x2d)
        d_res = torch.empty_like(x2d)
        block_size = ctx.block_size
        warps = _num_warps(block_size)
        need_dw_post = ctx.needs_input_grad[2]
        need_dw_pre = ctx.needs_input_grad[4]
        if need_dw_post or need_dw_pre:
            sm_count = torch.cuda.get_device_properties(x2d.device).multi_processor_count
            num_programs = min(n_rows, sm_count)
            partial_dw_post = torch.empty((num_programs, width), device=x2d.device, dtype=torch.float32)
            partial_dw_pre = torch.empty((num_programs, width), device=x2d.device, dtype=torch.float32)
            _centered_rms_norm_res_norm_bwd_dx_dw_kernel[(num_programs,)](
                x2d,
                res_mid,
                d_res_mid_2d,
                d_mlp_in_2d,
                w_post,
                w_pre,
                inv_rms_post,
                inv_rms_pre,
                dx,
                d_res,
                partial_dw_post,
                partial_dw_pre,
                n_rows,
                width,
                x2d.stride(0),
                res_mid.stride(0),
                d_res_mid_2d.stride(0),
                d_mlp_in_2d.stride(0),
                dx.stride(0),
                d_res.stride(0),
                num_programs,
                BLOCK_SIZE=block_size,
                num_warps=warps,
            )
            dw_post = partial_dw_post.sum(dim=0).to(w_post.dtype) if need_dw_post else None
            dw_pre = partial_dw_pre.sum(dim=0).to(w_pre.dtype) if need_dw_pre else None
        else:
            _centered_rms_norm_res_norm_bwd_dx_kernel[(n_rows,)](
                x2d,
                res_mid,
                d_res_mid_2d,
                d_mlp_in_2d,
                w_post,
                w_pre,
                inv_rms_post,
                inv_rms_pre,
                dx,
                d_res,
                n_rows,
                width,
                x2d.stride(0),
                res_mid.stride(0),
                d_res_mid_2d.stride(0),
                d_mlp_in_2d.stride(0),
                dx.stride(0),
                d_res.stride(0),
                BLOCK_SIZE=block_size,
                num_warps=warps,
            )
            dw_post = None
            dw_pre = None
        return (
            dx.view(ctx.shape) if ctx.needs_input_grad[0] else None,
            d_res.view(ctx.shape) if ctx.needs_input_grad[1] else None,
            dw_post,
            None,
            dw_pre,
            None,
            None,
        )


def centered_rms_norm_eager(x: torch.Tensor, weight: torch.Tensor, eps: float, *, stats=None) -> torch.Tensor:
    calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    x_f = x.to(calc_dtype)
    inv_rms = torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + eps)
    if stats is not None:
        stats.append(inv_rms.detach().flatten())
    normed = x_f * inv_rms
    return (normed * (1.0 + weight.to(calc_dtype))).type_as(x)


def centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float, *, stats=None) -> torch.Tensor:
    """Gemma-2 centered RMSNorm ``(x / rms(x)) * (1 + weight)`` in fp32, cast once back to ``x.dtype``."""
    if x.numel() > 0 and x.is_cuda and x.dtype != torch.float64 and x.shape[-1] <= _MAX_FUSED_SIZE:
        return _CenteredRMSNorm.apply(x, weight, eps, stats)
    return centered_rms_norm_eager(x, weight, eps, stats=stats)


def centered_rms_norm_residual_add_eager(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float, *, stats=None
) -> torch.Tensor:
    return residual + centered_rms_norm_eager(x, weight, eps, stats=stats)


def centered_rms_norm_residual_add(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float, *, stats=None
) -> torch.Tensor:
    """Fused ``residual + centered_rms_norm(x, weight, eps)`` in one pass."""
    if (
        x.numel() > 0
        and x.is_cuda
        and x.dtype != torch.float64
        and x.dtype == residual.dtype
        and x.shape == residual.shape
        and x.shape[-1] <= _MAX_FUSED_SIZE
    ):
        return _CenteredRMSNormResidualAdd.apply(x, residual, weight, eps, stats)
    return centered_rms_norm_residual_add_eager(x, residual, weight, eps, stats=stats)


def centered_rms_norm_residual_norm_eager(
    x: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    eps_post: float,
    w_pre: torch.Tensor,
    eps_pre: float,
    *,
    stats=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    res_mid = residual + centered_rms_norm_eager(x, w_post, eps_post, stats=stats)
    return res_mid, centered_rms_norm_eager(res_mid, w_pre, eps_pre, stats=stats)


def centered_rms_norm_residual_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    eps_post: float,
    w_pre: torch.Tensor,
    eps_pre: float,
    *,
    stats=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``res_mid = residual + norm_post(x); mlp_in = norm_pre(res_mid)`` in one pass."""
    if (
        x.numel() > 0
        and x.is_cuda
        and x.dtype != torch.float64
        and x.dtype == residual.dtype
        and x.shape == residual.shape
        and x.shape[-1] <= _MAX_FUSED_SIZE
    ):
        return _CenteredRMSNormResidualNorm.apply(x, residual, w_post, eps_post, w_pre, eps_pre, stats)
    return centered_rms_norm_residual_norm_eager(x, residual, w_post, eps_post, w_pre, eps_pre, stats=stats)


@triton.jit(do_not_specialize=["width_blocks"])
def _replay_norm_kernel(x, w, inv, residual, out, width_blocks, BLOCK: tl.constexpr):
    width = width_blocks * 128
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    offset = row * width + col
    value = tl.load(x + offset, col < width, 0.0).to(tl.float32)
    weight = tl.load(w + col, col < width, 0.0).to(tl.float32)
    scale = tl.load(inv + row)
    # The norm result rounds before the residual addition, even when replaying several layers.
    y = ((value * scale) * (1.0 + weight)).to(tl.bfloat16)
    if residual is not None:
        old = tl.load(residual + offset, col < width, 0.0).to(tl.float32)
        y = (old + y.to(tl.float32)).to(tl.bfloat16)
    tl.store(out + offset, y, col < width)


def replay_centered_norm(x, weight, inv_rms, residual=None):
    """Rebuild contiguous BF16 activations from the original inverse RMS without another row reduction."""
    width = x.shape[-1]
    if not x.is_cuda:
        y = ((x.float() * inv_rms.view(*x.shape[:-1], 1)) * (1.0 + weight.float())).to(x.dtype)
        return y if residual is None else residual + y
    if width % 128 or not x.is_contiguous() or x.dtype != torch.bfloat16:
        raise ValueError("Norm replay requires contiguous BF16 rows of a multiple of 128 values.")
    out = torch.empty_like(x)
    block = 1024
    _replay_norm_kernel[(inv_rms.numel(), triton.cdiv(width, block))](
        x, weight.contiguous(), inv_rms, residual, out, width // 128, block
    )
    return out
