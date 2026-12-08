"""MXFP8 frozen-base linear layers with round-up e8m0 block scales and fused cuBLAS 128x4 scale swizzling.

Quantizes frozen BF16 base weights once at load/warmup (dropping the BF16 weight when forward is quantized) while
keeping LoRA adapters, norms, attention, and loss in BF16/FP32."""

from __future__ import annotations

import functools
import logging
from typing import Any

import torch
import torch.nn as nn
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

E4M3_MAX = 448.0
MXFP8_BLOCK_SIZE = 32
E8M0_BIAS = 127
_MIN_MXFP8_DIM = 1024
_AMAX_RATIO_FLOOR = 1.17549435e-38  # 2^-126, smallest normal fp32
_INV_SCALE_EXP127 = 5.877471754111438e-39  # 2^-127


@functools.cache
def _device_capability(device_index: int) -> tuple[int, int]:
    return torch.cuda.get_device_capability(device_index)


def supports_mxfp8_device(device: torch.device) -> bool:
    """True on Blackwell (SM >= 10.0) CUDA devices where ``torch._scaled_mm`` supports native MXFP8 block scales."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return _device_capability(idx) >= (10, 0)


def to_blocked_scales(scales: torch.Tensor) -> torch.Tensor:
    """Swizzle ``[rows, cols]`` uint8/e8m0 block scales into cuBLAS's 128x4 blocked 1D layout."""
    rows, cols = scales.shape
    rb = (rows + 127) // 128
    cb = (cols + 3) // 4
    if rows == rb * 128 and cols == cb * 4:
        padded = scales
    else:
        padded = scales.new_zeros((rb * 128, cb * 4))
        padded[:rows, :cols] = scales
    blocks = padded.view(rb, 128, cb, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten().contiguous()


def from_blocked_scales(blocked: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Exact inverse of :func:`to_blocked_scales` returning a ``[rows, cols]`` tensor."""
    rb = (rows + 127) // 128
    cb = (cols + 3) // 4
    unswizzled = (
        blocked.view(rb, cb, 32, 4, 4)
        .transpose(2, 3)
        .reshape(rb, cb, 128, 4)
        .permute(0, 2, 1, 3)
        .reshape(rb * 128, cb * 4)
    )
    return unswizzled[:rows, :cols].contiguous()


@triton.jit(do_not_specialize=["rows", "k", "stride_m", "k_blocks", "cb"])
def _quantize_mxfp8_blocked_kernel(
    x_ptr,
    q_ptr,
    scales_ptr,
    rows,
    k,
    stride_m,
    k_blocks,
    cb,
):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    r_tile = pid_m >> 2
    r_sub = pid_m & 3
    r_rem = tl.arange(0, 32)
    row_offs = pid_m * 32 + r_rem
    r_mask = row_offs < rows
    e_offs = tl.arange(0, 32)
    tile_base = (r_tile * cb + pid_c).to(tl.int64) * 512

    for c_in in tl.static_range(4):
        c_idx = pid_c * 4 + c_in
        scale_offs = tile_base + r_rem.to(tl.int64) * 16 + r_sub * 4 + c_in
        if c_idx < k_blocks:
            col_offs = c_idx * 32 + e_offs
            vals = tl.load(
                x_ptr + row_offs[:, None].to(tl.int64) * stride_m + col_offs[None, :],
                mask=r_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            amax = tl.max(tl.abs(vals), axis=1).to(tl.float32)
            # Round-up e8m0 scale via exact IEEE-754 bit math so no element saturates E4M3_MAX.
            ratio = tl.maximum(amax * (1.0 / 448.0), 1.17549435e-38).to(tl.float32)
            bits = ratio.to(tl.int32, bitcast=True)
            biased_exp = tl.minimum(((bits + 0x007FFFFF) >> 23) & 0xFF, 254).to(tl.int32)
            inv_bits = ((254 - biased_exp) << 23).to(tl.int32)
            inv_scale = tl.where(
                biased_exp < 254,
                inv_bits.to(tl.float32, bitcast=True),
                tl.full([32], 5.877471754111438e-39, dtype=tl.float32),
            )
            q = tl.clamp(vals * inv_scale[:, None], -448.0, 448.0).to(tl.float32).to(tl.float8e4nv)
            tl.store(
                q_ptr + row_offs[:, None].to(tl.int64) * k + col_offs[None, :],
                q,
                mask=r_mask[:, None],
            )
            e8m0_u8 = tl.where(r_mask, biased_exp.to(tl.uint8), tl.zeros([32], dtype=tl.uint8))
            tl.store(scales_ptr + scale_offs, e8m0_u8)
        else:
            zeros = tl.zeros([32], dtype=tl.uint8)
            tl.store(scales_ptr + scale_offs, zeros)


def _quantize_mxfp8_blocked_eager(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, k = x_2d.shape
    k_blocks = k // MXFP8_BLOCK_SIZE
    xb = x_2d.float().reshape(rows, k_blocks, MXFP8_BLOCK_SIZE)
    amax = xb.abs().amax(dim=-1)
    ratio = (amax * (1.0 / E4M3_MAX)).clamp_min(_AMAX_RATIO_FLOOR)
    bits = ratio.view(torch.int32)
    biased_exp = (((bits + 0x007FFFFF) >> 23) & 0xFF).clamp_max(254)
    inv_scale = torch.where(
        biased_exp < 254,
        ((254 - biased_exp) << 23).to(torch.int32).view(torch.float32),
        torch.full_like(ratio, _INV_SCALE_EXP127),
    )
    q = (xb * inv_scale.unsqueeze(-1)).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).reshape(rows, k)
    scales_u8 = to_blocked_scales(biased_exp.to(torch.uint8))
    return q, scales_u8.view(torch.float8_e8m0fnu)


def quantize_mxfp8_blocked(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D ``[M, K]`` (``K % 32 == 0``) to ``(float8_e4m3fn [M, K], blocked float8_e8m0fnu)`` using round-up
    e8m0 block scales."""
    if x.ndim != 2 or x.shape[1] % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"quantize_mxfp8_blocked requires 2D tensor with K % 32 == 0, got shape {tuple(x.shape)}")
    x_c = x.contiguous()
    if x_c.is_cuda and x_c.dtype in (torch.bfloat16, torch.float16, torch.float32) and supports_mxfp8_device(x_c.device):
        rows, k = x_c.shape
        k_blocks = k // MXFP8_BLOCK_SIZE
        rb = (rows + 127) // 128
        cb = (k_blocks + 3) // 4
        q = torch.empty((rows, k), device=x_c.device, dtype=torch.float8_e4m3fn)
        scales_u8 = torch.empty((rb * 128 * cb * 4,), device=x_c.device, dtype=torch.uint8)
        if rows > 0 and k > 0:
            _quantize_mxfp8_blocked_kernel[(rb * 4, cb)](
                x_c,
                q,
                scales_u8,
                rows,
                k,
                x_c.stride(0),
                k_blocks,
                cb,
            )
        else:
            scales_u8.zero_()
        return q, scales_u8.view(torch.float8_e8m0fnu)
    return _quantize_mxfp8_blocked_eager(x_c)


def dequantize_mxfp8_blocked(
    q: torch.Tensor, scales_blocked: torch.Tensor, *, out_dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Dequantize ``(q, scales_blocked)`` from :func:`quantize_mxfp8_blocked` back to ``out_dtype``."""
    rows, k = q.shape
    k_blocks = k // MXFP8_BLOCK_SIZE
    scales_u8 = from_blocked_scales(scales_blocked.view(torch.uint8), rows, k_blocks)
    exp = scales_u8.to(torch.float32) - float(E8M0_BIAS)
    scale = torch.exp2(exp).unsqueeze(-1)
    out = (q.float().reshape(rows, k_blocks, MXFP8_BLOCK_SIZE) * scale).reshape(rows, k)
    return out.to(out_dtype)


def mxfp8_scaled_mm(
    a_q: torch.Tensor,
    a_scale: torch.Tensor,
    b_q_t: torch.Tensor,
    b_scale: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """``a_q @ b_q_t`` with cuBLAS MXFP8 block scales on Blackwell CUDA, or exact dequantized fp32 matmul on CPU."""
    if a_q.is_cuda and supports_mxfp8_device(a_q.device):
        return torch._scaled_mm(a_q, b_q_t, scale_a=a_scale, scale_b=b_scale, out_dtype=out_dtype)
    a_f = dequantize_mxfp8_blocked(a_q, a_scale, out_dtype=torch.float32)
    b_f = dequantize_mxfp8_blocked(b_q_t.t().contiguous(), b_scale, out_dtype=torch.float32)
    return torch.mm(a_f, b_f.t()).to(out_dtype)


class _Mxfp8FrozenLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight_bf16: torch.Tensor | None,
        weight_q: torch.Tensor | None,
        weight_scale: torch.Tensor | None,
        weight_t_q: torch.Tensor,
        weight_t_scale: torch.Tensor,
        out_features: int,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if weight_q is not None and weight_scale is not None:
            x_q, x_scale = quantize_mxfp8_blocked(x_2d)
            out = mxfp8_scaled_mm(x_q, x_scale, weight_q.t(), weight_scale, out_dtype=x.dtype)
        else:
            out = torch.mm(x_2d, weight_bf16.t())
        ctx.save_for_backward(weight_t_q, weight_t_scale)
        ctx.orig_shape = orig_shape
        ctx.out_features = out_features
        return out.view(*orig_shape[:-1], out_features)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        weight_t_q, weight_t_scale = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None
        g_2d = grad_out.reshape(-1, ctx.out_features)
        g_q, g_scale = quantize_mxfp8_blocked(g_2d)
        d_x = mxfp8_scaled_mm(g_q, g_scale, weight_t_q.t(), weight_t_scale, out_dtype=grad_out.dtype)
        return d_x.view(ctx.orig_shape), None, None, None, None, None, None


class Mxfp8FrozenLinear(nn.Module):
    """Frozen bias-free linear holding MXFP8 block-scaled weights for dgrad and optionally forward.

    When ``quantize_forward=True``, the BF16 weight copy is dropped from HBM; ``state_dict`` and ``.weight`` dequantize
    on demand so checkpoints and adapter merge remain compatible with plain ``nn.Linear``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        orig_dtype: torch.dtype,
        quantize_forward: bool,
        weight_bf16: nn.Parameter | None,
        weight_q: torch.Tensor | None,
        weight_scale: torch.Tensor | None,
        weight_t_q: torch.Tensor,
        weight_t_scale: torch.Tensor,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.orig_dtype = orig_dtype
        self.quantize_forward = quantize_forward
        self.bias = None
        if weight_bf16 is not None:
            self.weight = weight_bf16
        self.register_buffer("weight_q", weight_q, persistent=False)
        self.register_buffer("weight_scale", weight_scale, persistent=False)
        self.register_buffer("weight_t_q", weight_t_q, persistent=False)
        self.register_buffer("weight_t_scale", weight_t_scale, persistent=False)

    @classmethod
    def from_linear(cls, linear: nn.Linear, *, quantize_forward: bool) -> Mxfp8FrozenLinear:
        """Convert a frozen, bias-free plain ``nn.Linear`` into :class:`Mxfp8FrozenLinear`."""
        if not isinstance(linear, nn.Linear) or linear.bias is not None:
            raise ValueError(f"Mxfp8FrozenLinear requires a bias-free nn.Linear, got {type(linear).__name__}")
        w = linear.weight
        if w.requires_grad:
            raise ValueError("Mxfp8FrozenLinear requires a frozen weight with requires_grad=False")
        if type(w.data) is not torch.Tensor:
            raise ValueError(f"Mxfp8FrozenLinear requires a plain local Tensor weight, got {type(w.data).__name__}")
        out_features, in_features = w.shape
        if in_features % MXFP8_BLOCK_SIZE != 0 or out_features % MXFP8_BLOCK_SIZE != 0:
            raise ValueError(
                f"Mxfp8FrozenLinear requires dims divisible by {MXFP8_BLOCK_SIZE}, got {(out_features, in_features)}"
            )
        with torch.no_grad():
            wt_q, wt_scale = quantize_mxfp8_blocked(w.data.t().contiguous())
            if quantize_forward:
                w_q, w_scale = quantize_mxfp8_blocked(w.data)
                weight_bf16 = None
            else:
                w_q, w_scale = None, None
                weight_bf16 = w
        return cls(
            in_features,
            out_features,
            orig_dtype=w.dtype,
            quantize_forward=quantize_forward,
            weight_bf16=weight_bf16,
            weight_q=w_q,
            weight_scale=w_scale,
            weight_t_q=wt_q,
            weight_t_scale=wt_scale,
        )

    def dequantize_weight(self) -> torch.Tensor:
        """Return a ``[out_features, in_features]`` tensor in ``orig_dtype``."""
        if not self.quantize_forward:
            return self._parameters["weight"].data
        return dequantize_mxfp8_blocked(self.weight_q, self.weight_scale, out_dtype=self.orig_dtype)

    def __getattr__(self, name: str) -> Any:
        if name == "weight" and self.quantize_forward:
            return self.dequantize_weight()
        return super().__getattr__(name)

    def _save_to_state_dict(self, destination, prefix, keep_vars) -> None:
        if self.quantize_forward:
            destination[prefix + "weight"] = self.dequantize_weight()
        else:
            w = self._parameters["weight"]
            destination[prefix + "weight"] = w if keep_vars else w.detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != self.orig_dtype or x.dtype == torch.float64:
            w = self.dequantize_weight().to(dtype=x.dtype)
            return torch.nn.functional.linear(x, w, None)
        return _Mxfp8FrozenLinearFn.apply(
            x,
            None if self.quantize_forward else self._parameters["weight"],
            self.weight_q,
            self.weight_scale,
            self.weight_t_q,
            self.weight_t_scale,
            self.out_features,
        )


def _is_eligible_frozen_linear(module: object, *, min_dim: int) -> bool:
    if not isinstance(module, nn.Linear) or type(module).forward is not nn.Linear.forward:
        return False
    if module.bias is not None or module._forward_pre_hooks or module._forward_hooks:
        return False
    w = module.weight
    if w.requires_grad or type(w.data) is not torch.Tensor or w.dtype != torch.bfloat16:
        return False
    out_features, in_features = w.shape
    return (
        min(out_features, in_features) >= min_dim
        and out_features % MXFP8_BLOCK_SIZE == 0
        and in_features % MXFP8_BLOCK_SIZE == 0
    )


def apply_mxfp8_frozen_linear(
    parent: nn.Module,
    attr: str,
    *,
    quantize_forward: bool,
    min_dim: int = _MIN_MXFP8_DIM,
) -> bool:
    """Replace a frozen BF16 base ``nn.Linear`` at ``getattr(parent, attr)`` (or its PEFT ``.base_layer``) with
    :class:`Mxfp8FrozenLinear`. Returns True when converted; idempotent."""
    target = getattr(parent, attr, None)
    if target is None or isinstance(target, Mxfp8FrozenLinear):
        return False
    base = getattr(target, "base_layer", None)
    if base is not None:
        if isinstance(base, Mxfp8FrozenLinear) or not _is_eligible_frozen_linear(base, min_dim=min_dim):
            return False
        target.base_layer = Mxfp8FrozenLinear.from_linear(base, quantize_forward=quantize_forward)
        return True
    if not _is_eligible_frozen_linear(target, min_dim=min_dim):
        return False
    setattr(parent, attr, Mxfp8FrozenLinear.from_linear(target, quantize_forward=quantize_forward))
    return True


def warm_mxfp8_frozen_linear(device: torch.device, dtype: torch.dtype = torch.bfloat16) -> None:
    """Compile the MXFP8 quantization Triton kernel and cuBLAS scaled-mm path at load time."""
    if not supports_mxfp8_device(device) or dtype != torch.bfloat16:
        return
    a = torch.zeros((128, 128), device=device, dtype=dtype)
    b = torch.zeros((128, 128), device=device, dtype=dtype)
    aq, as_ = quantize_mxfp8_blocked(a)
    bq, bs_ = quantize_mxfp8_blocked(b)
    mxfp8_scaled_mm(aq, as_, bq.t(), bs_, out_dtype=dtype)
