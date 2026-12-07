"""Fused weightless QK-RMSNorm, query scaling, and full-width ``rotate_half`` RoPE in a single Triton kernel operating
directly on ``[B, T, H, D]`` tensors so neither Q/K transpose copies nor intermediate QK-norm/scale/RoPE buffers are
materialized."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["B", "T", "cos_batch", "qk_scale", "eps"])
def _qk_norm_rope_fwd_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    rstd_q_ptr,
    rstd_k_ptr,
    B,
    T,
    cos_batch,
    H_q: tl.constexpr,
    H_kv: tl.constexpr,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    qk_scale,
    eps,
    stride_q_bt,
    stride_q_h,
    stride_k_bt,
    stride_k_h,
    stride_cos_bt,
    stride_sin_bt,
):
    pid_bt = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)
    is_q = pid_h < H_q

    offs = tl.arange(0, BLOCK_HALF)
    mask = offs < HALF_D

    if is_q:
        base_in = q_ptr + pid_bt * stride_q_bt + pid_h * stride_q_h
        base_out = q_out_ptr + pid_bt * (H_q * D) + pid_h * D
        scale = qk_scale
    else:
        kh = pid_h - H_q
        base_in = k_ptr + pid_bt * stride_k_bt + kh * stride_k_h
        base_out = k_out_ptr + pid_bt * (H_kv * D) + kh * D
        scale = 1.0

    x0 = tl.load(base_in + offs, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(base_in + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)

    mean_sq = (tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) / D
    rstd = tl.rsqrt(mean_sq + eps)

    if is_q:
        tl.store(rstd_q_ptr + pid_bt * H_q + pid_h, rstd)
    else:
        tl.store(rstd_k_ptr + pid_bt * H_kv + (pid_h - H_q), rstd)

    s = rstd * scale
    y0 = x0 * s
    y1 = x1 * s

    if HAS_ROPE:
        cos_bt = tl.where(cos_batch > 1, pid_bt, pid_bt % T)
        c0 = tl.load(cos_ptr + cos_bt * stride_cos_bt + offs, mask=mask, other=1.0).to(tl.float32)
        c1 = tl.load(cos_ptr + cos_bt * stride_cos_bt + HALF_D + offs, mask=mask, other=1.0).to(tl.float32)
        s0 = tl.load(sin_ptr + cos_bt * stride_sin_bt + offs, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + cos_bt * stride_sin_bt + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
        out0 = y0 * c0 - y1 * s0
        out1 = y1 * c1 + y0 * s1
    else:
        out0 = y0
        out1 = y1

    tl.store(base_out + offs, out0, mask=mask)
    tl.store(base_out + HALF_D + offs, out1, mask=mask)


@triton.jit(do_not_specialize=["B", "T", "cos_batch", "qk_scale"])
def _qk_norm_rope_bwd_kernel(
    dq_out_ptr,
    dk_out_ptr,
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    rstd_q_ptr,
    rstd_k_ptr,
    dq_in_ptr,
    dk_in_ptr,
    B,
    T,
    cos_batch,
    H_q: tl.constexpr,
    H_kv: tl.constexpr,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    qk_scale,
    stride_q_bt,
    stride_q_h,
    stride_k_bt,
    stride_k_h,
    stride_dqo_bt,
    stride_dqo_h,
    stride_dko_bt,
    stride_dko_h,
    stride_cos_bt,
    stride_sin_bt,
):
    pid_bt = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)
    is_q = pid_h < H_q

    offs = tl.arange(0, BLOCK_HALF)
    mask = offs < HALF_D

    if is_q:
        base_x = q_ptr + pid_bt * stride_q_bt + pid_h * stride_q_h
        base_do = dq_out_ptr + pid_bt * stride_dqo_bt + pid_h * stride_dqo_h
        base_dx = dq_in_ptr + pid_bt * (H_q * D) + pid_h * D
        rstd = tl.load(rstd_q_ptr + pid_bt * H_q + pid_h)
        scale = qk_scale
    else:
        kh = pid_h - H_q
        base_x = k_ptr + pid_bt * stride_k_bt + kh * stride_k_h
        base_do = dk_out_ptr + pid_bt * stride_dko_bt + kh * stride_dko_h
        base_dx = dk_in_ptr + pid_bt * (H_kv * D) + kh * D
        rstd = tl.load(rstd_k_ptr + pid_bt * H_kv + kh)
        scale = 1.0

    x0 = tl.load(base_x + offs, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(base_x + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
    do0 = tl.load(base_do + offs, mask=mask, other=0.0).to(tl.float32)
    do1 = tl.load(base_do + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)

    if HAS_ROPE:
        cos_bt = tl.where(cos_batch > 1, pid_bt, pid_bt % T)
        c0 = tl.load(cos_ptr + cos_bt * stride_cos_bt + offs, mask=mask, other=1.0).to(tl.float32)
        c1 = tl.load(cos_ptr + cos_bt * stride_cos_bt + HALF_D + offs, mask=mask, other=1.0).to(tl.float32)
        s0 = tl.load(sin_ptr + cos_bt * stride_sin_bt + offs, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + cos_bt * stride_sin_bt + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
        dy0 = do0 * c0 + do1 * s1
        dy1 = -do0 * s0 + do1 * c1
    else:
        dy0 = do0
        dy1 = do1

    dot = (tl.sum(dy0 * x0, axis=0) + tl.sum(dy1 * x1, axis=0)) / D
    coeff = rstd * rstd * dot
    sr = scale * rstd
    dx0 = sr * (dy0 - x0 * coeff)
    dx1 = sr * (dy1 - x1 * coeff)

    tl.store(base_dx + offs, dx0, mask=mask)
    tl.store(base_dx + HALF_D + offs, dx1, mask=mask)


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
        half_d = head_dim // 2
        block_half = triton.next_power_of_2(half_d)
        has_rope = cos is not None

        q_c = q if q.stride(-1) == 1 else q.contiguous()
        k_c = k if k.stride(-1) == 1 else k.contiguous()
        q_2d = q_c.reshape(bsz * seq_len, h_q, head_dim)
        k_2d = k_c.reshape(bsz * seq_len, h_kv, head_dim)

        q_out = torch.empty((bsz, seq_len, h_q, head_dim), device=q.device, dtype=q.dtype)
        k_out = torch.empty((bsz, seq_len, h_kv, head_dim), device=k.device, dtype=k.dtype)
        rstd_q = torch.empty((bsz * seq_len, h_q), device=q.device, dtype=torch.float32)
        rstd_k = torch.empty((bsz * seq_len, h_kv), device=k.device, dtype=torch.float32)

        if has_rope:
            cos_c = cos.contiguous()
            sin_c = sin.contiguous()
            cos_batch = cos_c.shape[0]
            cos_2d = cos_c.reshape(-1, head_dim)
            sin_2d = sin_c.reshape(-1, head_dim)
            stride_cos_bt, stride_sin_bt = cos_2d.stride(0), sin_2d.stride(0)
        else:
            cos_c = sin_c = q_out
            cos_batch = 1
            stride_cos_bt = stride_sin_bt = 0

        grid = (bsz * seq_len, h_q + h_kv)
        if bsz * seq_len > 0:
            _qk_norm_rope_fwd_kernel[grid](
                q_2d,
                k_2d,
                cos_c,
                sin_c,
                q_out,
                k_out,
                rstd_q,
                rstd_k,
                bsz,
                seq_len,
                cos_batch,
                H_q=h_q,
                H_kv=h_kv,
                D=head_dim,
                HALF_D=half_d,
                BLOCK_HALF=block_half,
                HAS_ROPE=has_rope,
                qk_scale=qk_scale,
                eps=eps,
                stride_q_bt=q_2d.stride(0),
                stride_q_h=q_2d.stride(1),
                stride_k_bt=k_2d.stride(0),
                stride_k_h=k_2d.stride(1),
                stride_cos_bt=stride_cos_bt,
                stride_sin_bt=stride_sin_bt,
                num_warps=2 if block_half <= 64 else 4,
            )

        ctx.save_for_backward(q_2d, k_2d, cos_c if has_rope else None, sin_c if has_rope else None, rstd_q, rstd_k)
        ctx.meta = (bsz, seq_len, cos_batch, h_q, h_kv, head_dim, half_d, block_half, has_rope, qk_scale)
        return q_out, k_out

    @staticmethod
    def backward(ctx, dq_out: torch.Tensor | None, dk_out: torch.Tensor | None):
        q_2d, k_2d, cos_c, sin_c, rstd_q, rstd_k = ctx.saved_tensors
        bsz, seq_len, cos_batch, h_q, h_kv, head_dim, half_d, block_half, has_rope, qk_scale = ctx.meta
        needs_q, needs_k = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not needs_q and not needs_k:
            return None, None, None, None, None, None

        if dq_out is None:
            dqo_c = torch.zeros((bsz, seq_len, h_q, head_dim), device=q_2d.device, dtype=q_2d.dtype)
        else:
            dqo_c = dq_out if dq_out.stride(-1) == 1 else dq_out.contiguous()
        if dk_out is None:
            dko_c = torch.zeros((bsz, seq_len, h_kv, head_dim), device=k_2d.device, dtype=k_2d.dtype)
        else:
            dko_c = dk_out if dk_out.stride(-1) == 1 else dk_out.contiguous()
        dqo_2d = dqo_c.reshape(bsz * seq_len, h_q, head_dim)
        dko_2d = dko_c.reshape(bsz * seq_len, h_kv, head_dim)

        dq_in = torch.empty((bsz, seq_len, h_q, head_dim), device=q_2d.device, dtype=q_2d.dtype)
        dk_in = torch.empty((bsz, seq_len, h_kv, head_dim), device=k_2d.device, dtype=k_2d.dtype)

        if has_rope:
            cos_2d = cos_c.reshape(-1, head_dim)
            sin_2d = sin_c.reshape(-1, head_dim)
            stride_cos_bt, stride_sin_bt = cos_2d.stride(0), sin_2d.stride(0)
        else:
            cos_c = sin_c = dq_in
            stride_cos_bt = stride_sin_bt = 0

        grid = (bsz * seq_len, h_q + h_kv)
        if bsz * seq_len > 0:
            _qk_norm_rope_bwd_kernel[grid](
                dqo_2d,
                dko_2d,
                q_2d,
                k_2d,
                cos_c,
                sin_c,
                rstd_q,
                rstd_k,
                dq_in,
                dk_in,
                bsz,
                seq_len,
                cos_batch,
                H_q=h_q,
                H_kv=h_kv,
                D=head_dim,
                HALF_D=half_d,
                BLOCK_HALF=block_half,
                HAS_ROPE=has_rope,
                qk_scale=qk_scale,
                stride_q_bt=q_2d.stride(0),
                stride_q_h=q_2d.stride(1),
                stride_k_bt=k_2d.stride(0),
                stride_k_h=k_2d.stride(1),
                stride_dqo_bt=dqo_2d.stride(0),
                stride_dqo_h=dqo_2d.stride(1),
                stride_dko_bt=dko_2d.stride(0),
                stride_dko_h=dko_2d.stride(1),
                stride_cos_bt=stride_cos_bt,
                stride_sin_bt=stride_sin_bt,
                num_warps=2 if block_half <= 64 else 4,
            )
        return dq_in if needs_q else None, dk_in if needs_k else None, None, None, None, None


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
    Triton kernel on CUDA (eager on CPU, fp64, odd ``head_dim``, or mismatched ``cos`` width)."""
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
