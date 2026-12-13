"""SM100 frozen and rank-64 input gradients with one output store."""

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from halo.kernels.mxfp4_mm import quantize_mxfp4_blocked


@triton.jit
def _scales(desc, tile, step, ROWS: tl.constexpr, BK: tl.constexpr):
    # The quantizer stores 128 rows by four scales in each 512-byte atom.
    raw = desc.load([tile * (ROWS // 128), step * (BK // 128), 0, 0])
    atoms = tl.reshape(raw, (ROWS // 128, BK // 128, 32, 4, 4))
    return tl.reshape(tl.permute(atoms, (0, 3, 2, 1, 4)), (ROWS, BK // 32))


@triton.jit
def _masked_add(base, ds, a, mask, scale, rows, cols, width, PACKED: tl.constexpr):
    rank = tl.arange(0, 64)
    left = tl.load(ds + rows[:, None] * 64 + rank[None, :])
    right = tl.load(a + rank[:, None] * width + cols[None, :])
    # The base, adapter and masked adapter each round separately before the final addition.
    delta = tl.dot(left, right).to(tl.bfloat16)
    if PACKED:
        bits = tl.load(mask + rows[:, None] * (width // 8) + cols[None, :] // 8)
        keep = (bits >> (cols[None, :] % 8)) & 1
    else:
        keep = tl.load(mask + rows[:, None] * width + cols[None, :])
    dropped = tl.where(keep != 0, delta.to(tl.float32) * scale, 0.0).to(tl.bfloat16)
    return (base.to(tl.bfloat16).to(tl.float32) + dropped.to(tl.float32)).to(tl.bfloat16)


@triton.jit(do_not_specialize=["scale"])
def _mixed_dgrad(
    g,
    w,
    gs,
    ws,
    ds,
    a,
    mask,
    out,
    scale,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BK: tl.constexpr,
    PACKED: tl.constexpr,
):
    m, n = tl.program_id(0), tl.program_id(1)
    acc = tl.full((128, N), 0.0, tl.float32)
    for step in range(K // BK):
        x = g.load([m * 128, step * (BK // 2)])
        y = w.load([n * N, step * (BK // 2)])
        xs = _scales(gs, m, step, 128, BK)
        ys = _scales(ws, n, step, N, BK)
        acc = tl.dot_scaled(x, xs, "e2m1", tl.trans(y), ys, "e2m1", acc)
    rows = m * 128 + tl.arange(0, 128)
    cols = n * N + tl.arange(0, N)
    dx = _masked_add(acc, ds, a, mask, scale, rows, cols, WIDTH, PACKED)
    tl.store(out + rows[:, None] * WIDTH + cols[None, :], dx)


@triton.jit(do_not_specialize=["scale"])
def _kv_dgrad(g, w, ds, a, mask, previous, out, scale, WIDTH: tl.constexpr, N: tl.constexpr, PACKED: tl.constexpr):
    rows = tl.program_id(0) * 128 + tl.arange(0, 128)
    cols = tl.program_id(1) * N + tl.arange(0, N)
    acc = tl.full((128, N), 0.0, tl.float32)
    for step in range(4):
        inner = step * 64 + tl.arange(0, 64)
        x = tl.load(g + rows[:, None] * 256 + inner[None, :])
        weight = tl.load(w + inner[:, None] * WIDTH + cols[None, :])
        acc = tl.dot(x, weight, acc)
    dx = _masked_add(acc, ds, a, mask, scale, rows, cols, WIDTH, PACKED)
    offsets = rows[:, None] * WIDTH + cols[None, :]
    prior = tl.load(previous + offsets)
    tl.store(out + offsets, prior.to(tl.float32) + dx.to(tl.float32))


def kv_dgrad(g, w, ds, a, mask, previous, scale, *, tile=(64, 4)):
    """Accumulate one frozen 256-wide K or V projection and its adapter into the running gradient."""
    rows, width = previous.shape
    n, warps = tile
    packed = mask.dtype == torch.uint8
    if (
        rows % 128
        or width % n
        or w.shape != (256, width)
        or g.shape != (rows, 256)
        or ds.shape != (rows, 64)
        or a.shape != (64, width)
        or mask.shape != (rows, width // 8 if packed else width)
        or mask.dtype not in (torch.bool, torch.uint8)
        or any(t.dtype != torch.bfloat16 for t in (g, w, previous, ds, a))
        or any(t.device != g.device or not t.is_contiguous() for t in (g, w, previous, ds, a, mask))
        or not 0 < rows * width < 2**31
    ):
        raise ValueError("Expected contiguous BF16 K/V tiles, prior gradient and rank-64 adapter with a dropout mask.")
    out = torch.empty_like(previous)
    _kv_dgrad[(rows // 128, width // n)](
        g,
        w,
        ds,
        a,
        mask.view(torch.uint8),
        previous,
        out,
        scale,
        width,
        n,
        packed,
        num_warps=warps,
        num_stages=2,
    )
    return out


def _descriptors(codes, scales, block, bk):
    rows, half_k = codes.shape
    q = TensorDescriptor.from_tensor(codes.view(torch.uint8), [block, bk // 2])
    s = TensorDescriptor.from_tensor(
        scales.view(torch.uint8).view(rows // 128, half_k // 64, 4, 128), [block // 128, bk // 128, 4, 128]
    )
    return q, s


def mixed_dgrad(g, w, scales, ds, a, mask, scale, *, tile=(128, 256, 3, 4)):
    """Use the frozen transpose as stored. Accept either native or packed dropout masks."""
    rows, k = g.shape
    width = w.shape[0]
    n, bk, stages, warps = tile
    packed = mask.dtype == torch.uint8
    if (
        rows % 128
        or width % n
        or k % bk
        or w.shape != (width, k // 2)
        or scales.numel() != width * k // 32
        or ds.shape != (rows, 64)
        or a.shape != (64, width)
        or mask.shape != (rows, width // 8 if packed else width)
        or mask.dtype not in (torch.bool, torch.uint8)
        or any(t.dtype != torch.bfloat16 for t in (g, ds, a))
        or any(t.device != g.device or not t.is_contiguous() for t in (w, scales, ds, a, mask))
        or not 0 < rows * width < 2**31
    ):
        raise ValueError("Expected full MXFP4 tiles, a BF16 rank-64 branch and its contiguous dropout mask.")
    q, s = quantize_mxfp4_blocked(g)
    gd, gs = _descriptors(q, s, 128, bk)
    wd, ws = _descriptors(w, scales, n, bk)
    out = torch.empty((rows, width), device=g.device, dtype=g.dtype)
    _mixed_dgrad[(rows // 128, width // n)](
        gd,
        wd,
        gs,
        ws,
        ds,
        a,
        mask.view(torch.uint8),
        out,
        scale,
        width,
        k,
        n,
        bk,
        packed,
        num_warps=warps,
        num_stages=stages,
    )
    return out
