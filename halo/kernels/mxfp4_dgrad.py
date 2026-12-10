"""MXFP4 dgrad of a frozen linear on Blackwell: ``dY @ W`` with ``dY`` quantized to MXFP4 in one flat pass (32-element
blocks, round-up e8m0 scales, e2m1 codes from ``cvt.rn.satfinite``) and ``W`` held once as an MXFP4 operand of the
transposed weight, multiplied by quack's block-scaled GEMM."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

MXFP4_BLOCK_SIZE = 32
# 32-element blocks per quantizer program; 128 x 64 bytes of BF16 per load measured fastest on B200.
_QUANTIZE_BLOCKS_PER_PROGRAM = 128
# Row counts that reach each of quack's default tile configurations; warming both keeps every step's M off a compile.
_WARM_ROWS = (129, 4096)


@triton.jit
def _e2m1x2(hi, lo):
    """One byte per pair: ``hi`` in the upper nibble, ``lo`` in the lower, rounded to nearest even and saturated."""
    return tl.inline_asm_elementwise(
        asm="{ .reg .b8 t; .reg .b16 h; cvt.rn.satfinite.e2m1x2.f32 t, $1, $2; mov.b16 h, {t, t}; cvt.u32.u16 $0, h; }",
        constraints="=r,f,f",
        args=[hi, lo],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit(do_not_specialize=["n_blocks", "k_blocks", "cb"])
def _quantize_mxfp4_blocked_kernel(x_ptr, q_ptr, scales_ptr, n_blocks, k_blocks, cb, BLOCKS: tl.constexpr):
    b = tl.program_id(0).to(tl.int64) * BLOCKS + tl.arange(0, BLOCKS)
    block_mask = b < n_blocks
    vals = tl.load(x_ptr + b[:, None] * 32 + tl.arange(0, 32)[None, :], mask=block_mask[:, None], other=0.0)
    vals = vals.to(tl.float32)
    # Round-up power-of-two scale, so every finite block's largest element lands at or below e2m1's 6.
    ratio = tl.maximum(tl.max(tl.abs(vals), axis=1) * (1.0 / 6.0), 1.17549435e-38).to(tl.float32)
    biased_exp = tl.minimum(((ratio.to(tl.int32, bitcast=True) + 0x007FFFFF) >> 23) & 0xFF, 254)
    inv_scale = ((254 - biased_exp) << 23).to(tl.float32, bitcast=True)
    even, odd = tl.split(tl.reshape(vals * inv_scale[:, None], (BLOCKS, 16, 2)))
    codes = (_e2m1x2(odd, even) & 0xFF).to(tl.uint8)
    tl.store(q_ptr + b[:, None] * 16 + tl.arange(0, 16)[None, :], codes, mask=block_mask[:, None])
    row = b // k_blocks
    col = b % k_blocks
    scale_offs = ((row // 128) * cb + col // 4) * 512 + (row % 32) * 16 + ((row // 32) % 4) * 4 + col % 4
    tl.store(scales_ptr + scale_offs, biased_exp.to(tl.uint8), mask=block_mask)


@functools.cache
def _storage_dtypes(device_index: int) -> tuple[torch.dtype, torch.dtype]:
    """quack's (code, scale) storage dtypes for an MXFP4 operand."""
    from quack.blockscaled.operand import BlockScaledOperand  # noqa: PLC0415 — optional dependency

    probe = BlockScaledOperand.quantize(torch.zeros((128, 64), device=f"cuda:{device_index}"), "mxfp4")
    return probe.qdata.dtype, probe.scale.dtype


def quantize_mxfp4_blocked(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(codes [rows, k / 2], e8m0 scales [ceil(rows / 128), ceil(k / 128), 32, 4, 4])`` of a row-major CUDA tensor
    whose width is a multiple of 32, in quack's MXFP4 storage dtypes and cuBLAS's 128x4 scale layout."""
    x_c = x_2d.contiguous()
    rows, k = x_c.shape
    k_blocks = k // MXFP4_BLOCK_SIZE
    cb = (k_blocks + 3) // 4
    rb = (rows + 127) // 128
    codes = torch.empty((rows, k // 2), device=x_c.device, dtype=torch.uint8)
    # Rows or block columns short of a whole 128x4 atom leave padding the GEMM reads; it must hold zero scales.
    alloc = torch.zeros if rows % 128 or k_blocks % 4 else torch.empty
    scales = alloc((rb, cb, 32, 4, 4), device=x_c.device, dtype=torch.uint8)
    n_blocks = rows * k_blocks
    if n_blocks:
        _quantize_mxfp4_blocked_kernel[(triton.cdiv(n_blocks, _QUANTIZE_BLOCKS_PER_PROGRAM),)](
            x_c, codes, scales, n_blocks, k_blocks, cb, BLOCKS=_QUANTIZE_BLOCKS_PER_PROGRAM
        )
    code_dtype, scale_dtype = _storage_dtypes(x_c.device.index)
    return codes.view(code_dtype), scales.view(scale_dtype)


def is_mxfp4_codes(codes: torch.Tensor) -> bool:
    return codes.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2)


def mxfp4_dgrad(
    grad_2d: torch.Tensor, weight_t_codes: torch.Tensor, weight_t_scales: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    """``grad_2d @ W`` for the transposed weight ``W.T`` held as :func:`quantize_mxfp4_blocked` output."""
    from quack.blockscaled.operand import BlockScaledOperand  # noqa: PLC0415 — optional dependency
    from quack.gemm_interface import gemm  # noqa: PLC0415 — optional dependency

    g_codes, g_scales = quantize_mxfp4_blocked(grad_2d)
    a = BlockScaledOperand.from_parts(g_codes, g_scales, "mxfp4")
    b = BlockScaledOperand.from_parts(weight_t_codes, weight_t_scales, "mxfp4").mT
    # tuned=False: quack's autotuner would rerun on every new row count.
    return gemm(a, b, out_dtype=out_dtype, tuned=False)


def warm_mxfp4_dgrad(weight_t_codes: torch.Tensor, weight_t_scales: torch.Tensor, dtype: torch.dtype) -> None:
    """Compile the quantizer and every GEMM tile configuration a step can reach for this weight, at load."""
    contract = weight_t_codes.shape[1] * 2
    for rows in _WARM_ROWS:
        grad = torch.zeros((rows, contract), device=weight_t_codes.device, dtype=dtype)
        mxfp4_dgrad(grad, weight_t_codes, weight_t_scales, dtype)
