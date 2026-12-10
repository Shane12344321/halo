"""Fused weightless QK-RMSNorm, query scaling, and full-width ``rotate_half`` RoPE in one Triton kernel per tensor
operating directly on ``[B, T, H, D]`` tensors, so neither Q/K transpose copies nor intermediate QK-norm/scale/RoPE
buffers are materialized. A program covers several ``(token, head)`` rows."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# (token, head) rows per program: one row per program left each 256-byte head to its own CTA, at about 1 TB/s.
_ROWS_PER_PROGRAM = 16


@triton.jit(do_not_specialize=["n_rows", "T", "cos_batch", "scale", "eps"])
def _qk_norm_rope_fwd_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    T,
    cos_batch,
    scale,
    eps,
    stride_bt,
    stride_h,
    stride_cos_bt,
    stride_sin_bt,
    H: tl.constexpr,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    ROWS: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    row_mask = r < n_rows
    bt = r // H
    offs = tl.arange(0, BLOCK_HALF)
    mask = row_mask[:, None] & (offs < HALF_D)[None, :]

    base_in = x_ptr + (bt * stride_bt + (r % H) * stride_h)[:, None] + offs[None, :]
    x0 = tl.load(base_in, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(base_in + HALF_D, mask=mask, other=0.0).to(tl.float32)

    mean_sq = (tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)) / D
    rstd = tl.rsqrt(mean_sq + eps)
    tl.store(rstd_ptr + r, rstd, mask=row_mask)

    s = (rstd * scale)[:, None]
    y0 = x0 * s
    y1 = x1 * s

    if HAS_ROPE:
        cos_bt = tl.where(cos_batch > 1, bt, bt % T)
        base_cos = cos_ptr + (cos_bt * stride_cos_bt)[:, None] + offs[None, :]
        base_sin = sin_ptr + (cos_bt * stride_sin_bt)[:, None] + offs[None, :]
        c0 = tl.load(base_cos, mask=mask, other=1.0).to(tl.float32)
        c1 = tl.load(base_cos + HALF_D, mask=mask, other=1.0).to(tl.float32)
        s0 = tl.load(base_sin, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(base_sin + HALF_D, mask=mask, other=0.0).to(tl.float32)
        out0 = y0 * c0 - y1 * s0
        out1 = y1 * c1 + y0 * s1
    else:
        out0 = y0
        out1 = y1

    base_out = out_ptr + r[:, None] * D + offs[None, :]
    tl.store(base_out, out0, mask=mask)
    tl.store(base_out + HALF_D, out1, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "T", "cos_batch", "scale"])
def _qk_norm_rope_bwd_kernel(
    dout_ptr,
    x_ptr,
    cos_ptr,
    sin_ptr,
    rstd_ptr,
    dx_ptr,
    n_rows,
    T,
    cos_batch,
    scale,
    stride_bt,
    stride_h,
    stride_dout_bt,
    stride_dout_h,
    stride_cos_bt,
    stride_sin_bt,
    H: tl.constexpr,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    ROWS: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    row_mask = r < n_rows
    bt = r // H
    h = r % H
    offs = tl.arange(0, BLOCK_HALF)
    mask = row_mask[:, None] & (offs < HALF_D)[None, :]

    base_x = x_ptr + (bt * stride_bt + h * stride_h)[:, None] + offs[None, :]
    base_do = dout_ptr + (bt * stride_dout_bt + h * stride_dout_h)[:, None] + offs[None, :]
    x0 = tl.load(base_x, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(base_x + HALF_D, mask=mask, other=0.0).to(tl.float32)
    do0 = tl.load(base_do, mask=mask, other=0.0).to(tl.float32)
    do1 = tl.load(base_do + HALF_D, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + r, mask=row_mask, other=0.0)

    if HAS_ROPE:
        cos_bt = tl.where(cos_batch > 1, bt, bt % T)
        base_cos = cos_ptr + (cos_bt * stride_cos_bt)[:, None] + offs[None, :]
        base_sin = sin_ptr + (cos_bt * stride_sin_bt)[:, None] + offs[None, :]
        c0 = tl.load(base_cos, mask=mask, other=1.0).to(tl.float32)
        c1 = tl.load(base_cos + HALF_D, mask=mask, other=1.0).to(tl.float32)
        s0 = tl.load(base_sin, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(base_sin + HALF_D, mask=mask, other=0.0).to(tl.float32)
        dy0 = do0 * c0 + do1 * s1
        dy1 = -do0 * s0 + do1 * c1
    else:
        dy0 = do0
        dy1 = do1

    dot = (tl.sum(dy0 * x0, axis=1) + tl.sum(dy1 * x1, axis=1)) / D
    coeff = (rstd * rstd * dot)[:, None]
    sr = (scale * rstd)[:, None]

    base_dx = dx_ptr + r[:, None] * D + offs[None, :]
    tl.store(base_dx, sr * (dy0 - x0 * coeff), mask=mask)
    tl.store(base_dx + HALF_D, sr * (dy1 - x1 * coeff), mask=mask)


def _rope_tables(cos: torch.Tensor | None, sin: torch.Tensor | None, head_dim: int, fallback: torch.Tensor):
    """``(cos, sin, cos_batch, cos row stride, sin row stride)``; a NoPE layer passes ``fallback`` as both tables."""
    if cos is None:
        return fallback, fallback, 1, 0, 0
    return cos, sin, cos.shape[0], cos.reshape(-1, head_dim).stride(0), sin.reshape(-1, head_dim).stride(0)


def _launch_forward(x: torch.Tensor, rope: tuple, seq_len: int, scale: float, eps: float, has_rope: bool):
    """Normalized, scaled and rotated ``[BT, H, D]`` rows of ``x`` as a contiguous tensor, and their fp32 rstd."""
    bt, heads, head_dim = x.shape
    out = torch.empty((bt, heads, head_dim), device=x.device, dtype=x.dtype)
    rstd = torch.empty((bt, heads), device=x.device, dtype=torch.float32)
    cos, sin, cos_batch, stride_cos, stride_sin = rope if has_rope else _rope_tables(None, None, head_dim, out)
    n_rows = bt * heads
    if n_rows:
        _qk_norm_rope_fwd_kernel[(triton.cdiv(n_rows, _ROWS_PER_PROGRAM),)](
            x, cos, sin, out, rstd, n_rows, seq_len, cos_batch, scale, eps, x.stride(0), x.stride(1), stride_cos,
            stride_sin, H=heads, D=head_dim, HALF_D=head_dim // 2, BLOCK_HALF=triton.next_power_of_2(head_dim // 2),
            HAS_ROPE=has_rope, ROWS=_ROWS_PER_PROGRAM,
        )  # fmt: skip
    return out, rstd


def _launch_backward(dout, x, rstd, rope: tuple, seq_len: int, scale: float, has_rope: bool) -> torch.Tensor:
    bt, heads, head_dim = x.shape
    dout = (dout if dout.stride(-1) == 1 else dout.contiguous()).reshape(bt, heads, head_dim)
    dx = torch.empty((bt, heads, head_dim), device=x.device, dtype=x.dtype)
    cos, sin, cos_batch, stride_cos, stride_sin = rope if has_rope else _rope_tables(None, None, head_dim, dx)
    n_rows = bt * heads
    if n_rows:
        _qk_norm_rope_bwd_kernel[(triton.cdiv(n_rows, _ROWS_PER_PROGRAM),)](
            dout, x, cos, sin, rstd, dx, n_rows, seq_len, cos_batch, scale, x.stride(0), x.stride(1),
            dout.stride(0), dout.stride(1), stride_cos, stride_sin, H=heads, D=head_dim, HALF_D=head_dim // 2,
            BLOCK_HALF=triton.next_power_of_2(head_dim // 2), HAS_ROPE=has_rope, ROWS=_ROWS_PER_PROGRAM,
        )  # fmt: skip
    return dx


class _FusedQKNormRopeFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        eps: float,
        qk_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, h_q, head_dim = q.shape
        h_kv = k.shape[2]
        has_rope = cos is not None
        q_c = q if q.stride(-1) == 1 else q.contiguous()
        k_c = k if k.stride(-1) == 1 else k.contiguous()
        q_2d = q_c.reshape(bsz * seq_len, h_q, head_dim)
        k_2d = k_c.reshape(bsz * seq_len, h_kv, head_dim)
        cos_c = cos.contiguous() if has_rope else None
        sin_c = sin.contiguous() if has_rope else None
        rope = _rope_tables(cos_c, sin_c, head_dim, q_2d) if has_rope else None

        q_out, rstd_q = _launch_forward(q_2d, rope, seq_len, qk_scale, eps, has_rope)
        k_out, rstd_k = _launch_forward(k_2d, rope, seq_len, 1.0, eps, has_rope)

        ctx.save_for_backward(q_2d, k_2d, cos_c, sin_c, rstd_q, rstd_k)
        ctx.meta = (bsz, seq_len, h_q, h_kv, head_dim, has_rope, qk_scale)
        return q_out.view(bsz, seq_len, h_q, head_dim), k_out.view(bsz, seq_len, h_kv, head_dim)

    @staticmethod
    def backward(ctx, dq_out: torch.Tensor | None, dk_out: torch.Tensor | None):
        q_2d, k_2d, cos_c, sin_c, rstd_q, rstd_k = ctx.saved_tensors
        bsz, seq_len, h_q, h_kv, head_dim, has_rope, qk_scale = ctx.meta
        needs_q, needs_k = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        rope = _rope_tables(cos_c, sin_c, head_dim, q_2d) if has_rope else None

        dq_in = dk_in = None
        if needs_q:
            dq_in = (
                q_2d.new_zeros(q_2d.shape)
                if dq_out is None
                else _launch_backward(dq_out, q_2d, rstd_q, rope, seq_len, qk_scale, has_rope)
            ).view(bsz, seq_len, h_q, head_dim)
        if needs_k:
            dk_in = (
                k_2d.new_zeros(k_2d.shape)
                if dk_out is None
                else _launch_backward(dk_out, k_2d, rstd_k, rope, seq_len, 1.0, has_rope)
            ).view(bsz, seq_len, h_kv, head_dim)
        return dq_in, dk_in, None, None, None, None


def _eager_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float,
    qk_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    shape = (q.shape[-1],)
    q_out = torch.nn.functional.rms_norm(q, shape, None, eps) * qk_scale
    k_out = torch.nn.functional.rms_norm(k, shape, None, eps)
    if cos is not None and sin is not None:
        c = cos.unsqueeze(2)
        s = sin.unsqueeze(2)
        half = q_out.shape[-1] // 2
        q_rot = torch.cat((-q_out[..., half:], q_out[..., :half]), dim=-1)
        k_rot = torch.cat((-k_out[..., half:], k_out[..., :half]), dim=-1)
        q_out = q_out * c + q_rot * s
        k_out = k_out * c + k_rot * s
    return q_out, k_out


def fused_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float,
    qk_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Weightless QK-RMSNorm, ``qk_scale`` on Q, and optional full-width RoPE over ``[B, T, H, D]`` tensors in one
    Triton kernel per tensor on CUDA (eager on CPU, fp64, odd ``head_dim``, or mismatched ``cos`` width)."""
    head_dim = q.shape[-1]
    rope_ok = cos is None or (
        sin is not None
        and cos.is_cuda
        and sin.is_cuda
        and cos.dim() == 3
        and sin.dim() == 3
        and cos.shape[0] in (1, q.shape[0])
        and cos.shape[1] == q.shape[1]
        and cos.shape[-1] == head_dim
        and sin.shape == cos.shape
    )
    can_fuse = (
        q.is_cuda
        and k.is_cuda
        and q.dtype == k.dtype
        and q.dtype != torch.float64
        and head_dim % 2 == 0
        and q.dim() == 4
        and k.dim() == 4
        and q.shape[:2] == k.shape[:2]
        and q.shape[-1] == k.shape[-1]
        and rope_ok
    )
    if can_fuse:
        return _FusedQKNormRopeFn.apply(q, k, cos, sin, float(eps), float(qk_scale))
    return _eager_qk_norm_rope(q, k, cos, sin, eps, qk_scale)


def warm_fused_qk_norm_rope(
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    *,
    eps: float = 1e-5,
    qk_scale: float = 1.0,
) -> None:
    """Compile both RoPE and NoPE forward/backward Triton binaries at load time."""
    if device.type != "cuda" or dtype == torch.float64 or head_dim % 2 != 0:
        return
    q = torch.zeros((1, 16, num_q_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
    k = torch.zeros((1, 16, num_kv_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
    cos = torch.ones((1, 16, head_dim), device=device, dtype=dtype)
    sin = torch.zeros((1, 16, head_dim), device=device, dtype=dtype)
    for c, s in ((cos, sin), (None, None)):
        qo, ko = fused_qk_norm_rope(q, k, c, s, eps, qk_scale)
        (qo.sum() + ko.sum()).backward()
        q.grad = None
        k.grad = None
