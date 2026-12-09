"""SwiGLU whose backward reads e4m3 copies of its inputs: the forward writes the BF16 product and, in the same pass,
MXFP8 copies of ``gate`` and ``up`` (32-element blocks, round-up e8m0 scales), which autograd saves in place of the
BF16 inputs. A layer that keeps its activations then holds ``2 * (1 + 1/32)`` bytes per GLU element instead of 4."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.mxfp8_frozen_linear import (
    E8M0_BIAS,
    E8M0_NAN,
    MXFP8_BLOCK_SIZE,
    from_blocked_scales,
    quantize_mxfp8_blocked_eager,
)

# Bytes autograd keeps per GLU input element: one e4m3 code and a 32nd of its block's e8m0 scale.
FP8_SAVED_BYTES_PER_ELEMENT = 1 + 1 / MXFP8_BLOCK_SIZE

_BLOCKS_PER_PROGRAM = 16
_ROWS_PER_PROGRAM = 4


def supports_fp8_saved_glu(width: int) -> bool:
    """Whether a GLU of this width splits into whole 32-element scale blocks."""
    return width > 0 and width % MXFP8_BLOCK_SIZE == 0


@triton.jit
def _quantize_blocks(vals, NB: tl.constexpr):
    """MXFP8 codes and e8m0 scales of a ``[NB, 32]`` fp32 tile, the arithmetic of ``quantize_mxfp8_blocked``: the
    round-up scale keeps every finite element within e4m3's 448, and a block holding Inf or NaN gets scale 255. Every
    step with a Python float is cast back to fp32, since the interpreter would otherwise carry it in fp64."""
    amax = tl.max(tl.abs(vals), axis=1).to(tl.float32)
    val_bits = vals.to(tl.int32, bitcast=True)
    is_nonfinite = tl.max(((val_bits & 0x7F800000) == 0x7F800000).to(tl.int32), axis=1) != 0
    ratio = tl.maximum(amax * (1.0 / 448.0), 1.17549435e-38).to(tl.float32)
    bits = ratio.to(tl.int32, bitcast=True)
    biased_exp = tl.minimum(((bits + 0x007FFFFF) >> 23) & 0xFF, 254).to(tl.int32)
    inv_bits = ((254 - biased_exp) << 23).to(tl.int32)
    inv_scale = tl.where(
        biased_exp < 254,
        inv_bits.to(tl.float32, bitcast=True),
        tl.full([NB], 5.877471754111438e-39, dtype=tl.float32),
    )
    codes = tl.clamp(vals * inv_scale[:, None], -448.0, 448.0).to(tl.float32).to(tl.float8e4nv)
    scales = tl.where(is_nonfinite, tl.full([NB], 255, dtype=tl.uint8), biased_exp.to(tl.uint8))
    return codes, scales


@triton.jit
def _dequantize_blocks(codes, scales, NB: tl.constexpr):
    """fp32 values of a ``[NB, 32]`` code tile under its ``[NB]`` e8m0 scales; scale 255 decodes to NaN."""
    scale = (scales.to(tl.int32) << 23).to(tl.float32, bitcast=True)
    scale = tl.where(scales == 255, tl.full([NB], float("nan"), dtype=tl.float32), scale)
    return codes.to(tl.float32) * scale[:, None]


# ``n_rows`` changes with every sequence length, and a strided caller's row stride need not match the warm-up's;
# specialized, each class of them (1, a multiple of 16, neither) would compile its own binary mid-run.
@triton.jit(do_not_specialize=["n_rows", "stride_gate", "stride_up"])
def _silu_mul_fp8_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    gate_q_ptr,
    gate_s_ptr,
    up_q_ptr,
    up_s_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    NB: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    blocks = tl.program_id(1) * NB + tl.arange(0, NB)
    n_blocks = width // 32
    cols = blocks[:, None] * 32 + tl.arange(0, 32)[None, :]
    for r in tl.static_range(ROWS):
        row = row0 + r
        block_mask = (blocks < n_blocks) & (row < n_rows)
        mask = block_mask[:, None]
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
        # fused_glu's SiLU forward, operation for operation, so the BF16 output matches it bit for bit.
        out = gate * tl.sigmoid(gate) * up
        tl.store(out_ptr + row * width + cols, out, mask=mask)
        gate_q, gate_s = _quantize_blocks(gate, NB)
        up_q, up_s = _quantize_blocks(up, NB)
        tl.store(gate_q_ptr + row * width + cols, gate_q, mask=mask)
        tl.store(up_q_ptr + row * width + cols, up_q, mask=mask)
        tl.store(gate_s_ptr + row * n_blocks + blocks, gate_s, mask=block_mask)
        tl.store(up_s_ptr + row * n_blocks + blocks, up_s, mask=block_mask)


@triton.jit(do_not_specialize=["n_rows"])
def _silu_mul_fp8_bwd_kernel(
    gate_q_ptr,
    gate_s_ptr,
    up_q_ptr,
    up_s_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    n_rows,
    width,
    NB: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    blocks = tl.program_id(1) * NB + tl.arange(0, NB)
    n_blocks = width // 32
    cols = blocks[:, None] * 32 + tl.arange(0, 32)[None, :]
    for r in tl.static_range(ROWS):
        row = row0 + r
        block_mask = (blocks < n_blocks) & (row < n_rows)
        mask = block_mask[:, None]
        gate_s = tl.load(gate_s_ptr + row * n_blocks + blocks, mask=block_mask, other=0)
        up_s = tl.load(up_s_ptr + row * n_blocks + blocks, mask=block_mask, other=0)
        gate = _dequantize_blocks(tl.load(gate_q_ptr + row * width + cols, mask=mask, other=0.0), gate_s, NB)
        up = _dequantize_blocks(tl.load(up_q_ptr + row * width + cols, mask=mask, other=0.0), up_s, NB)
        dout = tl.load(dout_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        # fused_glu's SiLU backward, on the dequantized inputs.
        sigmoid = tl.sigmoid(gate)
        activated = gate * sigmoid
        dgate = dout * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
        dup = dout * activated
        tl.store(dgate_ptr + row * width + cols, dgate, mask=mask)
        tl.store(dup_ptr + row * width + cols, dup, mask=mask)


def _grid(n_rows: int, width: int) -> tuple[int, int]:
    return triton.cdiv(n_rows, _ROWS_PER_PROGRAM), triton.cdiv(width // MXFP8_BLOCK_SIZE, _BLOCKS_PER_PROGRAM)


def _as_rows(t: torch.Tensor) -> torch.Tensor:
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t.reshape(-1, t.shape[-1])


def quantize_glu_input_eager(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(e4m3 codes [rows, width], e8m0 scales as uint8 [rows, width / 32])`` in row-major block order."""
    rows, width = x_2d.shape
    codes, blocked = quantize_mxfp8_blocked_eager(x_2d)
    return codes, from_blocked_scales(blocked.view(torch.uint8), rows, width // MXFP8_BLOCK_SIZE)


def dequantize_glu_input_eager(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """fp32 values of :func:`quantize_glu_input_eager`'s output; a block with scale 255 decodes to NaN."""
    rows, width = codes.shape
    scale = torch.exp2(scales.to(torch.float32) - float(E8M0_BIAS)).masked_fill(scales == E8M0_NAN, float("nan"))
    blocks = codes.float().reshape(rows, width // MXFP8_BLOCK_SIZE, MXFP8_BLOCK_SIZE) * scale.unsqueeze(-1)
    return blocks.reshape(rows, width)


def silu_mul_fp8_saved_eager(gate_2d: torch.Tensor, up_2d: torch.Tensor):
    """The kernels' forward in torch: ``silu(gate) * up`` in fp32, rounded to the input dtype, and both quantized
    inputs."""
    gate, up = gate_2d.float(), up_2d.float()
    out = (gate * torch.sigmoid(gate) * up).to(gate_2d.dtype)
    return (out, *quantize_glu_input_eager(gate_2d), *quantize_glu_input_eager(up_2d))


def silu_mul_fp8_backward_eager(gate_q, gate_s, up_q, up_s, grad_out_2d: torch.Tensor):
    """The kernels' backward in torch: the SiLU-GLU input gradients at the dequantized inputs, in fp32."""
    gate = dequantize_glu_input_eager(gate_q, gate_s)
    up = dequantize_glu_input_eager(up_q, up_s)
    dout = grad_out_2d.float()
    sigmoid = torch.sigmoid(gate)
    dgate = dout * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
    return dgate, dout * (gate * sigmoid)


def launch_silu_mul_fp8_forward(gate: torch.Tensor, up: torch.Tensor):
    """The forward kernel over row-major ``[rows, width]`` inputs: ``(out, gate codes, gate scales, up codes, up
    scales)`` in :func:`silu_mul_fp8_saved_eager`'s layout."""
    n_rows, width = gate.shape
    out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
    codes = [torch.empty((n_rows, width), device=gate.device, dtype=torch.float8_e4m3fn) for _ in range(2)]
    scales = [
        torch.empty((n_rows, width // MXFP8_BLOCK_SIZE), device=gate.device, dtype=torch.uint8) for _ in range(2)
    ]
    _silu_mul_fp8_fwd_kernel[_grid(n_rows, width)](
        gate, up, out, codes[0], scales[0], codes[1], scales[1], n_rows, width, gate.stride(0), up.stride(0),
        NB=_BLOCKS_PER_PROGRAM, ROWS=_ROWS_PER_PROGRAM,
    )  # fmt: skip
    return out, codes[0], scales[0], codes[1], scales[1]


def launch_silu_mul_fp8_backward(gate_q, gate_s, up_q, up_s, grad_out_2d: torch.Tensor, dtype: torch.dtype):
    """The backward kernel: ``(dgate, dup)`` in ``dtype`` from the forward's codes and scales."""
    n_rows, width = gate_q.shape
    dgate = torch.empty((n_rows, width), device=gate_q.device, dtype=dtype)
    dup = torch.empty_like(dgate)
    _silu_mul_fp8_bwd_kernel[_grid(n_rows, width)](
        gate_q, gate_s, up_q, up_s, grad_out_2d.contiguous(), dgate, dup, n_rows, width,
        NB=_BLOCKS_PER_PROGRAM, ROWS=_ROWS_PER_PROGRAM,
    )  # fmt: skip
    return dgate, dup


def _forward(gate: torch.Tensor, up: torch.Tensor):
    if gate.is_cuda:
        return launch_silu_mul_fp8_forward(gate, up)
    return silu_mul_fp8_saved_eager(gate, up)


def _backward(gate_q, gate_s, up_q, up_s, grad_out_2d: torch.Tensor, dtype: torch.dtype):
    if gate_q.is_cuda:
        return launch_silu_mul_fp8_backward(gate_q, gate_s, up_q, up_s, grad_out_2d, dtype)
    dgate, dup = silu_mul_fp8_backward_eager(gate_q, gate_s, up_q, up_s, grad_out_2d)
    return dgate.to(dtype), dup.to(dtype)


class _SiluMulFp8SavedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        shape = gate.shape
        out, gate_q, gate_s, up_q, up_s = _forward(_as_rows(gate), _as_rows(up))
        ctx.save_for_backward(gate_q, gate_s, up_q, up_s)
        ctx.shape, ctx.dtype = shape, gate.dtype
        return out.view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate_q, gate_s, up_q, up_s = ctx.saved_tensors
        dgate, dup = _backward(gate_q, gate_s, up_q, up_s, grad_out.reshape(gate_q.shape), ctx.dtype)
        return dgate.view(ctx.shape), dup.view(ctx.shape)


def silu_mul_fp8_saved(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """``silu(gate) * up`` computed in fp32 from the inputs as given, with a backward that reads their MXFP8 copies.
    Raises unless ``gate`` and ``up`` share one shape whose last dimension :func:`supports_fp8_saved_glu`."""
    if gate.shape != up.shape or not supports_fp8_saved_glu(gate.shape[-1]):
        raise ValueError(
            f"silu_mul_fp8_saved needs gate and up of one shape with a width divisible by {MXFP8_BLOCK_SIZE}, "
            f"got {tuple(gate.shape)} and {tuple(up.shape)}"
        )
    return _SiluMulFp8SavedFn.apply(gate, up)


def warm_silu_mul_fp8_saved(width: int, device: torch.device, dtype: torch.dtype) -> None:
    """Compile both kernels at load for this width and dtype, at a row count of the class every step runs."""
    if not supports_fp8_saved_glu(width):
        return
    gate = torch.zeros((2, width), device=device, dtype=dtype, requires_grad=True)
    up = torch.zeros((2, width), device=device, dtype=dtype, requires_grad=True)
    silu_mul_fp8_saved(gate, up).sum().backward()
