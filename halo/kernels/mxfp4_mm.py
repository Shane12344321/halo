"""MXFP4 GEMMs against a frozen linear's weight on Blackwell: the activation or gradient is quantized to MXFP4 in one
flat pass (32-element blocks, round-up e8m0 scales, e2m1 codes from ``cvt.rn.satfinite``) and multiplied by quack's
block-scaled GEMM against the weight, or its transpose, held once as MXFP4."""

from __future__ import annotations

import functools
import logging

import torch
import triton
import triton.language as tl

from halo.env import fp4_frozen_dgrad_setting

logger = logging.getLogger(__name__)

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
    # A block holding Inf or NaN gets e8m0's NaN scale (255), so the GEMM carries the non-finite value through.
    is_nonfinite = tl.max(((vals.to(tl.int32, bitcast=True) & 0x7F800000) == 0x7F800000).to(tl.int32), axis=1) != 0
    # Round-up power-of-two scale, so every finite block's largest element lands at or below e2m1's 6.
    ratio = tl.maximum(tl.max(tl.abs(vals), axis=1) * (1.0 / 6.0), 1.17549435e-38).to(tl.float32)
    biased_exp = tl.minimum(((ratio.to(tl.int32, bitcast=True) + 0x007FFFFF) >> 23) & 0xFF, 254)
    inv_scale = tl.where(
        biased_exp < 254,
        ((254 - biased_exp) << 23).to(tl.float32, bitcast=True),
        tl.full([BLOCKS], 5.877471754111438e-39, dtype=tl.float32),
    )
    even, odd = tl.split(tl.reshape(vals * inv_scale[:, None], (BLOCKS, 16, 2)))
    codes = (_e2m1x2(odd, even) & 0xFF).to(tl.uint8)
    tl.store(q_ptr + b[:, None] * 16 + tl.arange(0, 16)[None, :], codes, mask=block_mask[:, None])
    row = b // k_blocks
    col = b % k_blocks
    scale_offs = ((row // 128) * cb + col // 4) * 512 + (row % 32) * 16 + ((row // 32) % 4) * 4 + col % 4
    scales = tl.where(is_nonfinite, tl.full([BLOCKS], 255, dtype=tl.int32), biased_exp).to(tl.uint8)
    tl.store(scales_ptr + scale_offs, scales, mask=block_mask)


@functools.cache
def is_quack_blockscaled_available() -> bool:
    """Whether quack's block-scaled operand and GEMM import here."""
    try:
        from quack.blockscaled.operand import BlockScaledOperand  # noqa: F401, PLC0415 — optional dependency probe
        from quack.gemm_interface import gemm  # noqa: F401, PLC0415 — optional dependency probe
    except ImportError:
        return False
    return True


@functools.cache
def _warn_unavailable() -> None:
    logger.warning(
        "quack's block-scaled GEMM does not import, so the MLP's frozen dgrad stays MXFP8; install quack-kernels "
        "0.6.4 for the MXFP4 dgrad, or set HALO_FP4_FROZEN_DGRAD=0 to silence this."
    )


def resolve_mxfp4_dgrad() -> bool:
    """Whether the MLP's frozen dgrad runs in MXFP4: off under ``HALO_FP4_FROZEN_DGRAD=0``; under ``=1`` on, raising
    when quack cannot import; unset, on wherever quack imports and otherwise off with a warning."""
    setting = fp4_frozen_dgrad_setting()
    if setting is False:
        return False
    if is_quack_blockscaled_available():
        return True
    if setting:
        raise RuntimeError(
            "HALO_FP4_FROZEN_DGRAD=1 needs quack's block-scaled GEMM (quack-kernels 0.6.4), which does not import; "
            "install it or unset the variable."
        )
    _warn_unavailable()
    return False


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


def mxfp4_mm(
    a_2d: torch.Tensor, b_codes: torch.Tensor, b_scales: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    """``a_2d @ B.T`` for ``B`` held as :func:`quantize_mxfp4_blocked` output, rows quantized along the contraction."""
    from quack.blockscaled.operand import BlockScaledOperand  # noqa: PLC0415 — optional dependency
    from quack.gemm_interface import gemm  # noqa: PLC0415 — optional dependency

    a_codes, a_scales = quantize_mxfp4_blocked(a_2d)
    a = BlockScaledOperand.from_parts(a_codes, a_scales, "mxfp4")
    b = BlockScaledOperand.from_parts(b_codes, b_scales, "mxfp4").mT
    # tuned=False: quack's autotuner would rerun on every new row count.
    return gemm(a, b, out_dtype=out_dtype, tuned=False)


def warm_mxfp4_dgrad(out_features: int, in_features: int, device: torch.device, dtype: torch.dtype) -> None:
    """Compile the quantizer and every GEMM tile configuration a step can reach for the dgrad of an
    ``(out_features, in_features)`` frozen weight, at load, against a zero stand-in of its MXFP4 transposed copy."""
    with torch.no_grad():
        b_codes, b_scales = quantize_mxfp4_blocked(
            torch.zeros((in_features, out_features), device=device, dtype=dtype)
        )
        for rows in _WARM_ROWS:
            mxfp4_mm(torch.zeros((rows, out_features), device=device, dtype=dtype), b_codes, b_scales, dtype)
