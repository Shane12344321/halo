"""Lossless storage of native dropout masks and reconstruction of the dropped input for LoRA's dA."""

import torch
import triton
import triton.language as tl

_BYTES = 512


@triton.jit(do_not_specialize=["size"])
def _pack_kernel(mask, packed, size, BLOCK: tl.constexpr):
    byte = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    bit = tl.arange(0, 8)
    pos = byte[:, None] * 8 + bit[None, :]
    values = tl.load(mask + pos, byte[:, None] < size, 0).to(tl.int32)
    tl.store(packed + byte, tl.sum(values << bit[None, :], axis=1), byte < size)


@triton.jit(do_not_specialize=["size", "scale"])
def _restore_kernel(packed, x, mask, dropped, size, scale, BLOCK: tl.constexpr):
    byte = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    bit = tl.arange(0, 8)
    pos = byte[:, None] * 8 + bit[None, :]
    codes = tl.load(packed + byte, byte < size, 0).to(tl.int32)
    keep = (codes[:, None] >> bit[None, :]) & 1
    if mask is not None:
        tl.store(mask + pos, keep, byte[:, None] < size)
    if x is not None:
        values = tl.load(x + pos, byte[:, None] < size, 0.0).to(tl.float32)
        # Native CUDA dropout multiplies by the mask before the fp32 scale, including signed zeros.
        tl.store(dropped + pos, values * keep.to(tl.float32) * scale, byte[:, None] < size)


def pack_lora_mask(mask: torch.Tensor) -> torch.Tensor:
    if (
        mask.dtype != torch.bool
        or not mask.is_contiguous()
        or mask.ndim != 2
        or mask.shape[1] % 8
        or not 0 < mask.numel() < 2**31
    ):
        raise ValueError("Expected contiguous boolean rows with a whole number of mask bytes.")
    rows, width = mask.shape
    if not mask.is_cuda:
        return (mask.view(rows, -1, 8).int() << torch.arange(8)).sum(-1).byte()
    packed = torch.empty((rows, width // 8), device=mask.device, dtype=torch.uint8)
    size = packed.numel()
    _pack_kernel[(triton.cdiv(size, _BYTES),)](mask.view(torch.uint8), packed, size, _BYTES)
    return packed


def restore_lora_mask(packed: torch.Tensor, x: torch.Tensor | None, scale: float, *, expand=True):
    """Rebuild the dropped input for dA. Leave the mask packed if dX reads the bits directly."""
    rows, width = packed.shape
    if packed.dtype != torch.uint8 or not packed.is_contiguous() or not 0 < packed.numel() < 2**28:
        raise ValueError("Expected dense rows of packed dropout bytes.")
    if x is not None and (not x.is_contiguous() or x.shape != (rows, width * 8) or x.device != packed.device):
        raise ValueError("The dropped input must match the packed mask.")
    if not expand and x is None:
        return packed, None
    if not packed.is_cuda:
        mask = ((packed.unsqueeze(-1).int() >> torch.arange(8)) & 1).view(rows, width * 8).bool()
        # CPU native_dropout rounds the multiplier to the input dtype before the product.
        return mask if expand else packed, None if x is None else x * (mask.to(x.dtype) * scale)
    mask = torch.empty((rows, width * 8), dtype=torch.bool, device=packed.device) if expand else None
    dropped = torch.empty_like(x) if x is not None else None
    size = packed.numel()
    mask_bytes = mask.view(torch.uint8) if expand else None
    _restore_kernel[(triton.cdiv(size, _BYTES),)](packed, x, mask_bytes, dropped, size, scale, _BYTES)
    return mask if expand else packed, dropped


def warm_lora_replay(device: torch.device, *, fold=False) -> None:
    x = torch.zeros((32, 128), dtype=torch.bfloat16, device=device)
    packed = pack_lora_mask(torch.ones_like(x, dtype=torch.bool))
    for source in (x, None):
        restore_lora_mask(packed, source, 1.05)
    if fold:
        restore_lora_mask(packed, x, 1.05, expand=False)
