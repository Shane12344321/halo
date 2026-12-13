"""SwiGLU and a frozen MXFP8 down projection with one BF16 LoRA adapter.

Forward quantizes the rounded activation for the frozen product. Backward applies the adapter's dropout
gradient inside the SwiGLU derivative and can reconstruct the exact dropped input for the adapter weight.
"""

import torch
import triton
import triton.language as tl

from halo.kernels.fused_glu_fp8 import _dequantize_blocks, _quantize_blocks
from halo.kernels.lora_linear import _lora_dropout, frozen_projection
from halo.kernels.lora_replay import pack_lora_mask
from halo.kernels.mxfp8_frozen_linear import frozen_dgrad

_BLOCKS = 64
_WARPS = 8


@triton.jit(do_not_specialize=["vectors", "width_blocks"])
def _prepare_kernel(gate, up, out, codes, scales, gq, gs, uq, us, vectors, width_blocks, NB: tl.constexpr):
    block = tl.program_id(0) * NB + tl.arange(0, NB)
    valid = block < vectors * 4
    pos = block[:, None] * 32 + tl.arange(0, 32)[None, :]
    g = tl.load(gate + pos, valid[:, None], 0.0).to(tl.float32)
    u = tl.load(up + pos, valid[:, None], 0.0).to(tl.float32)
    y = (g * tl.sigmoid(g) * u).to(tl.bfloat16)
    tl.store(out + pos, y, valid[:, None])
    # Both the frozen product and native dropout consume the same BF16 rounding.
    q, s = _quantize_blocks(y.to(tl.float32), NB)
    tl.store(codes + pos, q, valid[:, None])
    # The frozen product uses 128x4 swizzled scales. Saved SwiGLU scales stay row-major.
    atom = block // 4
    row = atom // width_blocks
    col = atom % width_blocks
    offset = ((row // 128) * width_blocks + col) * 512 + (row % 32) * 16 + ((row // 32) % 4) * 4 + block % 4
    tl.store(scales + offset, s, valid)
    if gq is not None:
        qg, sg = _quantize_blocks(g, NB)
        qu, su = _quantize_blocks(u, NB)
        tl.store(gq + pos, qg, valid[:, None])
        tl.store(uq + pos, qu, valid[:, None])
        tl.store(gs + block, sg, valid)
        tl.store(us + block, su, valid)


@triton.jit(do_not_specialize=["vectors", "scale"])
def _derivative_kernel(
    gate, gs, up, us, base, delta, mask, dg, du, dropped, vectors, scale, PACKED: tl.constexpr, NB: tl.constexpr
):
    block = tl.program_id(0) * NB + tl.arange(0, NB)
    valid = block < vectors * 4
    pos = block[:, None] * 32 + tl.arange(0, 32)[None, :]
    if PACKED:
        byte = tl.program_id(0) * (NB * 4) + tl.arange(0, NB * 4)
        bits = tl.load(mask + byte, byte < vectors * 16, 0)
        keep = tl.reshape((bits[:, None] >> tl.arange(0, 8)[None, :]) & 1, (NB, 32)) != 0
    else:
        keep = tl.load(mask + pos, valid[:, None], 0) != 0
    frozen = tl.load(base + pos, valid[:, None], 0.0).to(tl.float32)
    adapter = tl.load(delta + pos, valid[:, None], 0.0).to(tl.float32)
    masked = tl.where(keep, adapter * scale, 0.0).to(tl.bfloat16)
    dout = (frozen + masked.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    g = tl.load(gate + pos, valid[:, None], 0.0)
    u = tl.load(up + pos, valid[:, None], 0.0)
    if gs is not None:
        g = _dequantize_blocks(g, tl.load(gs + block, valid, 0), NB)
        u = _dequantize_blocks(u, tl.load(us + block, valid, 0), NB)
    else:
        g = g.to(tl.float32)
        u = u.to(tl.float32)
    sigmoid = tl.sigmoid(g)
    activated = g * sigmoid
    tl.store(dg + pos, dout * u * (sigmoid * (1.0 + g * (1.0 - sigmoid))), valid[:, None])
    tl.store(du + pos, dout * activated, valid[:, None])
    if dropped is not None:
        # Only exact BF16 pairs can reproduce the original input to the adapter.
        y = (activated * u).to(tl.bfloat16).to(tl.float32)
        tl.store(dropped + pos, y * keep.to(tl.float32) * scale, valid[:, None])


def _prepare(gate, up, fp8):
    rows, width = gate.shape
    y = torch.empty_like(gate)
    codes = torch.empty_like(gate, dtype=torch.float8_e4m3fn)
    alloc = torch.zeros if rows % 128 else torch.empty
    scales = alloc((triton.cdiv(rows, 128) * (width // 128) * 512,), device=gate.device, dtype=torch.uint8)
    gq = gs = uq = us = None
    if fp8:
        gq, uq = torch.empty_like(codes), torch.empty_like(codes)
        gs = torch.empty((rows, width // 32), device=gate.device, dtype=torch.uint8)
        us = torch.empty_like(gs)
    vectors = gate.numel() // 128
    _prepare_kernel[(triton.cdiv(vectors * 4, _BLOCKS),)](
        gate, up, y, codes, scales, gq, gs, uq, us, vectors, width // 128, _BLOCKS, num_warps=_WARPS
    )
    saved = (gq, gs, uq, us) if fp8 else (gate, None, up, None)
    return y, (codes, scales.view(torch.float8_e8m0fnu)), saved


def _derivatives(saved, base, delta, mask, scale):
    dg, du = torch.empty_like(base), torch.empty_like(base)
    packed = mask.dtype == torch.uint8
    dropped = torch.empty_like(base) if packed and saved[1] is None else None
    vectors = base.numel() // 128
    _derivative_kernel[(triton.cdiv(vectors * 4, _BLOCKS),)](
        *saved, base, delta, mask.view(torch.uint8), dg, du, dropped, vectors, scale, packed, _BLOCKS, num_warps=_WARPS
    )
    return dg, du, dropped


class _SiluDown(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up, base, a, b, p, scale, fp8, replay):
        flat = gate.view(-1, gate.shape[-1])
        y, quantized, saved = _prepare(flat, up.view_as(flat), fp8)
        xd, mask, ctx.drop_scale = _lora_dropout(y, p)
        rank = torch.mm(xd, a.t())
        if replay:
            mask = pack_lora_mask(mask)
            if not fp8:
                xd = None
        ctx.save_for_backward(*saved, base.weight_t_q, base.weight_t_scale, a, b, rank, mask, xd)
        ctx.scale, ctx.shape = scale, gate.shape
        out = frozen_projection(base, y, quantized, rank, b, scale)
        return out.view(*gate.shape[:-1], -1)

    @staticmethod
    def backward(ctx, grad):
        *saved, w, scales, a, b, rank, mask, xd = ctx.saved_tensors
        g = grad.reshape(-1, grad.shape[-1])
        ds = torch.mm(g, b) * ctx.scale
        db = torch.mm(g.t(), rank * ctx.scale)
        base = frozen_dgrad(g, w, scales, g.dtype)
        dg, du, rebuilt = _derivatives(saved, base, torch.mm(ds, a), mask, ctx.drop_scale)
        da = torch.mm(ds.t(), xd if xd is not None else rebuilt)
        return dg.view(ctx.shape), du.view(ctx.shape), None, da, db, None, None, None, None


def silu_down(gate, up, part, *, fp8, replay):
    """Run an eligible frozen projection from ``resolve_lora_group`` on contiguous BF16 gate/up outputs."""
    if (
        gate.shape != up.shape
        or gate.device != up.device
        or not gate.is_cuda
        or gate.dtype != torch.bfloat16
        or up.dtype != gate.dtype
        or not gate.is_contiguous()
        or not up.is_contiguous()
        or gate.shape[-1] % 128
        or not 0 < gate.numel() < 2**31
    ):
        raise ValueError("SwiGLU down projection requires matching contiguous BF16 CUDA rows of 128-element vectors.")
    return _SiluDown.apply(gate, up, *part, fp8, replay)


def warm_silu_down(device):
    """Compile both saved precisions and both mask layouts without drawing dropout."""
    x = torch.zeros((16, 128), device=device, dtype=torch.bfloat16)
    mask = torch.ones_like(x, dtype=torch.bool)
    packed = pack_lora_mask(mask)
    for fp8 in (False, True):
        _, _, saved = _prepare(x, x, fp8)
        for keep in (mask, packed):
            _derivatives(saved, x, x, keep, 1 / 0.95)
