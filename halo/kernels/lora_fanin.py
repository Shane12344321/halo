"""Input gradients of parallel rank-64 LoRA projections. A tile owns all contributions to its input
columns, including the two narrow frozen KV products. Each branch rounds before the next addition."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

RANK = 64
KV_WIDTH = 256
# The 64x128 four-warp tile spills the live K/V and adapter accumulators on SM100.
_ROWS = 64
_COLS = 64
_WARPS = 8


@triton.jit
def _product(left, right, rows, cols, valid, width, K: tl.constexpr, M: tl.constexpr, N: tl.constexpr):
    acc = tl.full((M, N), 0.0, tl.float32)
    for i in range(K // 64):
        k = i * 64 + tl.arange(0, 64)
        x = tl.load(left + rows[:, None] * K + k[None, :], valid[:, None], 0.0)
        w = tl.load(right + k[:, None] * width + cols[None, :])
        acc = tl.dot(x, w, acc)
    return acc.to(tl.bfloat16)


@triton.jit
def _branch(base, ds, a, mask, scale, rows, cols, valid, width, M: tl.constexpr, N: tl.constexpr):
    offs = rows[:, None] * width + cols[None, :]
    keep = tl.load(mask + offs, valid[:, None], 0) != 0
    dx = _product(ds, a, rows, cols, valid, width, 64, M, N)
    drop = tl.where(keep, dx.to(tl.float32) * scale, 0.0).to(tl.bfloat16)
    return (base.to(tl.float32) + drop.to(tl.float32)).to(tl.bfloat16)


@triton.jit(do_not_specialize=["n_rows", "width_blocks", "scale"])
def _fanin_kernel(
    out,
    base0,
    base1,
    ds0,
    a0,
    mask0,
    ds1,
    a1,
    mask1,
    ds2,
    a2,
    mask2,
    dk,
    wk,
    dv,
    wv,
    n_rows,
    width_blocks,
    scale,
    ATTN: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    # Express the stride in aligned blocks so dynamic widths still give vector loads and stores.
    width = width_blocks * 128
    rows = tl.program_id(0) * M + tl.arange(0, M)
    cols = tl.program_id(1) * N + tl.arange(0, N)
    valid = rows < n_rows
    offs = rows[:, None] * width + cols[None, :]
    x = tl.load(base0 + offs, valid[:, None], 0.0)
    if ATTN:
        # Attention projects V, Q, K, then the bare gate. Accumulate in reverse creation order.
        k = _product(dk, wk, rows, cols, valid, width, 256, M, N)
        k = _branch(k, ds2, a2, mask2, scale, rows, cols, valid, width, M, N)
        x = (x.to(tl.float32) + k.to(tl.float32)).to(tl.bfloat16)
    else:
        x = _branch(x, ds1, a1, mask1, scale, rows, cols, valid, width, M, N)
    y = tl.load(base1 + offs, valid[:, None], 0.0)
    if ATTN:
        y = _branch(y, ds1, a1, mask1, scale, rows, cols, valid, width, M, N)
        x = (x.to(tl.float32) + y.to(tl.float32)).to(tl.bfloat16)
        y = _product(dv, wv, rows, cols, valid, width, 256, M, N)
    y = _branch(y, ds0, a0, mask0, scale, rows, cols, valid, width, M, N)
    tl.store(out + offs, x.to(tl.float32) + y.to(tl.float32), valid[:, None])


def lora_fanin(base0, base1, branches, scale: float, kv=None) -> torch.Tensor:
    """Combine contiguous BF16 matrices. Bases are (gate, Q) or (up, gate); adapters are in forward order."""
    rows, width = base0.shape
    if width % 128 or rows * width >= 2**31 or not rows:
        raise ValueError("LoRA fan-in needs nonempty, 32-bit addressable rows and a multiple of 128 columns.")
    args = [v for ds, a, mask in branches for v in (ds, a, mask.view(torch.uint8))]
    args.extend(kv if kv is not None else [None] * 7)
    out = torch.empty_like(base0)
    _fanin_kernel[(triton.cdiv(rows, _ROWS), width // _COLS)](
        out, base0, base1, *args, rows, width // 128, scale, kv is not None, _ROWS, _COLS, num_warps=_WARPS
    )
    return out


def warm_lora_fanin(device: torch.device) -> None:
    """Compile both fan-in geometries without consuming the CUDA generator."""

    def zeros(m, n):
        return torch.zeros((m, n), device=device, dtype=torch.bfloat16)

    x = zeros(_ROWS, 128)
    branch = (zeros(_ROWS, RANK), zeros(RANK, 128), torch.ones_like(x, dtype=torch.bool))
    kv = (zeros(_ROWS, KV_WIDTH), zeros(KV_WIDTH, 128))
    lora_fanin(x, x, [branch] * 2, 1.05)
    lora_fanin(x, x, [branch] * 3, 1.05, kv * 2)
