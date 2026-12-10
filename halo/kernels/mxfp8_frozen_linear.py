"""MXFP8 frozen-base linear layers with round-up e8m0 block scales and fused cuBLAS 128x4 scale swizzling.

Quantizes frozen BF16 base weights once with lossless safetensors or CPU backing for exact checkpoints, reload,
adapter merge, and eval while keeping LoRA adapters, norms, attention, and loss in BF16/FP32."""

from __future__ import annotations

import functools
import inspect
import json
import logging
import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors import safe_open

from halo.env import mxfp8_frozen_base_enabled
from halo.kernels.mxfp4_mm import is_mxfp4_codes, mxfp4_mm, quantize_mxfp4_blocked, warm_mxfp4_mm

logger = logging.getLogger(__name__)

E4M3_MAX = 448.0
MXFP8_BLOCK_SIZE = 32
E8M0_BIAS = 127
E8M0_NAN = 255
MXFP8_MLP_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
MXFP8_ATTN_PROJECTIONS = ("q_proj", "gate_proj", "o_proj")
_MIN_MXFP8_DIM = 1024
_MAX_CPU_BACKUP_BYTES = 64 * (1 << 20)
# 32-element blocks per quantizer program: 8 KiB of contiguous BF16 per load keeps B200 HBM near 5 TB/s.
_QUANTIZE_BLOCKS_PER_PROGRAM = 128
_AMAX_RATIO_FLOOR = 1.17549435e-38  # 2^-126, smallest normal fp32
_INV_SCALE_EXP127 = 5.877471754111438e-39  # 2^-127
_FLOAT8_BUFFER_NAMES = frozenset({"weight_q", "weight_scale", "weight_t_q", "weight_t_scale"})


@dataclass(frozen=True)
class SafetensorsWeightRef:
    """On-disk safetensors shard and tensor key for lossless BF16 weight restoration."""

    path: str
    key: str


@functools.cache
def _device_capability(device_index: int) -> tuple[int, int]:
    return torch.cuda.get_device_capability(device_index)


def is_mxfp8_frozen_base_enabled() -> bool:
    """True unless opted out via ``HALO_MXFP8_FROZEN_BASE=0``."""
    return mxfp8_frozen_base_enabled()


def supports_mxfp8_device(device: torch.device) -> bool:
    """True on Blackwell (SM >= 10.0) CUDA devices where ``torch._scaled_mm`` supports native MXFP8 block scales."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return _device_capability(idx) >= (10, 0)


def build_safetensors_weight_map(weights_dir: str | None) -> dict[str, SafetensorsWeightRef]:
    """Map checkpoint tensor keys to their safetensors shard path under ``weights_dir``."""
    if not weights_dir or not os.path.isdir(weights_dir):
        return {}
    index_path = os.path.join(weights_dir, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path, encoding="utf-8") as fh:
            weight_map = json.load(fh).get("weight_map", {})
        return {
            key: SafetensorsWeightRef(path=os.path.join(weights_dir, shard), key=key)
            for key, shard in weight_map.items()
        }
    single_path = os.path.join(weights_dir, "model.safetensors")
    if os.path.isfile(single_path):
        with safe_open(single_path, framework="pt", device="cpu") as fh:
            keys = fh.keys()
            return {key: SafetensorsWeightRef(path=single_path, key=key) for key in keys}
    return {}


def find_safetensors_weight_ref(
    weight_map: dict[str, SafetensorsWeightRef], module_path: str
) -> SafetensorsWeightRef | None:
    """Resolve a module's dotted path (with or without PEFT prefixes) to its checkpoint ``.weight`` ref."""
    if not weight_map:
        return None
    clean = module_path.removeprefix("base_model.model.").replace(".base_layer", "")
    candidates = (
        f"{clean}.weight",
        f"model.{clean}.weight",
        f"model.language_model.{clean}.weight",
        f"language_model.{clean}.weight",
    )
    for key in candidates:
        ref = weight_map.get(key)
        if ref is not None:
            return ref
    return None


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


@triton.jit(do_not_specialize=["n_blocks", "k_blocks", "cb"])
def _quantize_mxfp8_blocked_kernel(x_ptr, q_ptr, scales_ptr, n_blocks, k_blocks, cb, BLOCKS: tl.constexpr):
    """Quantize ``BLOCKS`` consecutive 32-element blocks of a contiguous ``[rows, k]`` tensor read as one flat run, and
    scatter each block's e8m0 scale into the 128x4 swizzle; the caller zero-fills the padding of a partial tile."""
    blk = tl.program_id(0).to(tl.int64) * BLOCKS + tl.arange(0, BLOCKS)
    b_mask = blk < n_blocks
    offs = blk[:, None] * 32 + tl.arange(0, 32)[None, :]
    vals = tl.load(x_ptr + offs, mask=b_mask[:, None], other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(vals), axis=1).to(tl.float32)
    # Check nonfinite per element directly since tl.max ignores NaN by default.
    val_bits = vals.to(tl.int32, bitcast=True)
    is_nonfinite = tl.max(((val_bits & 0x7F800000) == 0x7F800000).to(tl.int32), axis=1) != 0
    # Round-up e8m0 scale via exact IEEE-754 bit math so no finite element saturates E4M3_MAX.
    ratio = tl.maximum(amax * (1.0 / 448.0), 1.17549435e-38).to(tl.float32)
    bits = ratio.to(tl.int32, bitcast=True)
    biased_exp = tl.minimum(((bits + 0x007FFFFF) >> 23) & 0xFF, 254).to(tl.int32)
    inv_bits = ((254 - biased_exp) << 23).to(tl.int32)
    inv_scale = tl.where(
        biased_exp < 254,
        inv_bits.to(tl.float32, bitcast=True),
        tl.full([BLOCKS], 5.877471754111438e-39, dtype=tl.float32),
    )
    q = tl.clamp(vals * inv_scale[:, None], -448.0, 448.0).to(tl.float32).to(tl.float8e4nv)
    tl.store(q_ptr + offs, q, mask=b_mask[:, None])
    e8m0_u8 = tl.where(is_nonfinite, 255, biased_exp).to(tl.uint8)
    row = blk // k_blocks
    col = blk - row * k_blocks
    scale_offs = ((row // 128) * cb + col // 4) * 512 + (row % 32) * 16 + ((row // 32) % 4) * 4 + col % 4
    tl.store(scales_ptr + scale_offs, e8m0_u8, mask=b_mask)


def quantize_mxfp8_blocked_eager(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, k = x_2d.shape
    k_blocks = k // MXFP8_BLOCK_SIZE
    xb = x_2d.float().reshape(rows, k_blocks, MXFP8_BLOCK_SIZE)
    amax = xb.abs().amax(dim=-1)
    is_nonfinite = ~torch.isfinite(amax)
    ratio = (amax * (1.0 / E4M3_MAX)).clamp_min(_AMAX_RATIO_FLOOR)
    bits = ratio.view(torch.int32)
    biased_exp = (((bits + 0x007FFFFF) >> 23) & 0xFF).clamp_max(254)
    inv_scale = torch.where(
        biased_exp < 254,
        ((254 - biased_exp) << 23).to(torch.int32).view(torch.float32),
        torch.full_like(ratio, _INV_SCALE_EXP127),
    )
    q = (xb * inv_scale.unsqueeze(-1)).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).reshape(rows, k)
    e8m0_u8 = biased_exp.to(torch.uint8).masked_fill(is_nonfinite, E8M0_NAN)
    scales_u8 = to_blocked_scales(e8m0_u8)
    return q, scales_u8.view(torch.float8_e8m0fnu)


def launch_quantize_mxfp8_blocked(x_c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the Triton quantizer on a contiguous 2D ``[M, K]`` (``K % 32 == 0``) tensor wherever Triton runs it,
    returning what :func:`quantize_mxfp8_blocked` returns."""
    rows, k = x_c.shape
    k_blocks = k // MXFP8_BLOCK_SIZE
    rb = (rows + 127) // 128
    cb = (k_blocks + 3) // 4
    q = torch.empty((rows, k), device=x_c.device, dtype=torch.float8_e4m3fn)
    n_blocks = rows * k_blocks
    partial_tile = rows % 128 != 0 or k_blocks % 4 != 0 or n_blocks == 0
    alloc = torch.zeros if partial_tile else torch.empty
    scales_u8 = alloc((rb * 128 * cb * 4,), device=x_c.device, dtype=torch.uint8)
    if n_blocks > 0:
        blocks = _QUANTIZE_BLOCKS_PER_PROGRAM
        _quantize_mxfp8_blocked_kernel[(triton.cdiv(n_blocks, blocks),)](
            x_c, q, scales_u8, n_blocks, k_blocks, cb, BLOCKS=blocks
        )
    return q, scales_u8.view(torch.float8_e8m0fnu)


def quantize_mxfp8_blocked(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D ``[M, K]`` (``K % 32 == 0``) to ``(float8_e4m3fn [M, K], blocked float8_e8m0fnu)`` using round-up
    e8m0 block scales (setting ``0xFF`` on any Inf/NaN block)."""
    if x.ndim != 2 or x.shape[1] % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"quantize_mxfp8_blocked requires 2D tensor with K % 32 == 0, got shape {tuple(x.shape)}")
    x_c = x.contiguous()
    if (
        x_c.is_cuda
        and x_c.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and supports_mxfp8_device(x_c.device)
    ):
        return launch_quantize_mxfp8_blocked(x_c)
    return quantize_mxfp8_blocked_eager(x_c)


def dequantize_mxfp8_blocked(
    q: torch.Tensor, scales_blocked: torch.Tensor, *, out_dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Dequantize ``(q, scales_blocked)`` from :func:`quantize_mxfp8_blocked` back to ``out_dtype``."""
    rows, k = q.shape
    k_blocks = k // MXFP8_BLOCK_SIZE
    scales_u8 = from_blocked_scales(scales_blocked.view(torch.uint8), rows, k_blocks)
    is_nan = scales_u8 == E8M0_NAN
    exp = scales_u8.to(torch.float32) - float(E8M0_BIAS)
    scale = torch.exp2(exp).masked_fill(is_nan, float("nan")).unsqueeze(-1)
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


def frozen_fprop(
    x_2d: torch.Tensor,
    x_q: torch.Tensor | None,
    x_scale: torch.Tensor | None,
    weight_q: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """``x_2d @ W.T`` from a frozen linear's quantized weight: MXFP8 through cuBLAS (reusing ``x_q``/``x_scale`` when
    given), or MXFP4 through quack when the weight was stored as MXFP4."""
    if is_mxfp4_codes(weight_q):
        return mxfp4_mm(x_2d, weight_q, weight_scale, out_dtype)
    if x_q is None or x_scale is None:
        x_q, x_scale = quantize_mxfp8_blocked(x_2d)
    return mxfp8_scaled_mm(x_q, x_scale, weight_q.t(), weight_scale, out_dtype=out_dtype)


def frozen_dgrad(
    grad_2d: torch.Tensor, weight_t_q: torch.Tensor, weight_t_scale: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    """``grad_2d @ W`` from a frozen linear's transposed copy: MXFP8 through cuBLAS, or MXFP4 through quack when the
    copy was stored as MXFP4."""
    if is_mxfp4_codes(weight_t_q):
        return mxfp4_mm(grad_2d, weight_t_q, weight_t_scale, out_dtype)
    g_q, g_scale = quantize_mxfp8_blocked(grad_2d)
    return mxfp8_scaled_mm(g_q, g_scale, weight_t_q.t(), weight_t_scale, out_dtype=out_dtype)


def _quantize_rows(w: torch.Tensor, fp4: bool) -> tuple[torch.Tensor, torch.Tensor]:
    return quantize_mxfp4_blocked(w) if fp4 else quantize_mxfp8_blocked(w)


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
            out = frozen_fprop(x_2d, None, None, weight_q, weight_scale, x.dtype)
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
        d_x = frozen_dgrad(g_2d, weight_t_q, weight_t_scale, grad_out.dtype)
        return d_x.view(ctx.orig_shape), None, None, None, None, None, None


def _verify_safetensors_weight_ref(ref: SafetensorsWeightRef, w: torch.Tensor) -> bool:
    """Confirm ``ref`` exists on disk and matches the in-memory weight in shape, dtype, and exact values."""
    if not os.path.isfile(ref.path):
        return False
    try:
        # Read onto the weight's own device so the comparison never copies the live weight to the host.
        with safe_open(ref.path, framework="pt", device=str(w.device)) as fh:
            disk_w = fh.get_tensor(ref.key)
            if disk_w.shape != w.shape or disk_w.dtype != w.dtype:
                return False
            if not torch.equal(disk_w, w.detach()):
                return False
    except (OSError, KeyError, RuntimeError, ValueError):
        return False
    return True


def _resolve_lossless_backing(
    w: torch.Tensor, verified_ref: SafetensorsWeightRef | None
) -> tuple[SafetensorsWeightRef | None, torch.Tensor | None] | None:
    """``(ref, cpu copy)`` that keeps a forward-quantized weight lossless, or ``None`` when neither is available."""
    if verified_ref is not None:
        return verified_ref, None
    if w.numel() * w.element_size() <= _MAX_CPU_BACKUP_BYTES:
        return None, w.detach().to("cpu", copy=True)
    return None


def _in_peft_adapter_save() -> bool:
    """True when ``state_dict()`` was entered from PEFT's adapter-only save (``get_peft_model_state_dict``)."""
    # Walk to the stack root: state_dict recursion depth grows with module nesting, so any fixed cap can miss PEFT.
    frame = inspect.currentframe()
    try:
        while frame is not None:
            if frame.f_code.co_name == "get_peft_model_state_dict":
                return True
            frame = frame.f_back
        return False
    finally:
        del frame


def has_active_peft_lora(model: nn.Module) -> bool:
    """True when ``model`` carries at least one active, unmerged PEFT LoRA adapter with trainable parameters."""
    for module in model.modules():
        if getattr(module, "base_layer", None) is None:
            continue
        if getattr(module, "disable_adapters", False) or getattr(module, "merged", False):
            continue
        active = getattr(module, "active_adapters", None)
        lora_a = getattr(module, "lora_A", None)
        if not active or lora_a is None:
            continue
        for adapter in active:
            if adapter in lora_a and any(p.requires_grad for p in lora_a[adapter].parameters()):
                return True
    return False


class Mxfp8FrozenLinear(nn.Module):
    """Frozen bias-free linear holding MXFP8 block-scaled weights for dgrad and optionally forward.

    Both train and eval run on the in-HBM MXFP8 weights (zero disk I/O). Retains a lossless BF16 backing
    (verified safetensors ref, CPU backup, or live parameter) for reload, PEFT ``merge_adapter``, and explicit
    lossless restore via :func:`restore_mxfp8_frozen_linears`.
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
        weight_ref: SafetensorsWeightRef | None = None,
        cpu_weight: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.orig_dtype = orig_dtype
        self.quantize_forward = quantize_forward
        self.bias = None
        self._weight_ref = weight_ref
        self._cpu_weight = cpu_weight
        self._materialized = False
        self._logged_dtype_fallback = False
        if weight_bf16 is not None:
            self.weight = weight_bf16
        self.register_buffer("weight_q", weight_q, persistent=False)
        self.register_buffer("weight_scale", weight_scale, persistent=False)
        self.register_buffer("weight_t_q", weight_t_q, persistent=False)
        self.register_buffer("weight_t_scale", weight_t_scale, persistent=False)

    @property
    def is_materialized(self) -> bool:
        """True once ``.weight`` was materialized into a live Parameter (e.g. for PEFT ``merge_adapter``)."""
        return self._materialized

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        quantize_forward: bool,
        weight_ref: SafetensorsWeightRef | None = None,
    ) -> Mxfp8FrozenLinear:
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
        backing: tuple[SafetensorsWeightRef | None, torch.Tensor | None] = (None, None)
        if quantize_forward:
            if weight_ref is not None and not _verify_safetensors_weight_ref(weight_ref, w.data):
                raise ValueError(
                    f"SafetensorsWeightRef {weight_ref.key!r} in {weight_ref.path!r} does not match the in-memory "
                    f"weight (shape {tuple(w.shape)}, dtype {w.dtype}); refusing to drop BF16 weight."
                )
            resolved = _resolve_lossless_backing(w.data, weight_ref)
            if resolved is None:
                raise ValueError(
                    "Mxfp8FrozenLinear(quantize_forward=True) requires a verified safetensors weight_ref for tensors "
                    f"larger than {_MAX_CPU_BACKUP_BYTES} bytes to keep checkpoints and merge lossless."
                )
            backing = resolved
        return cls._quantized(linear, quantize_forward=quantize_forward, backing=backing)

    @classmethod
    def _quantized(
        cls,
        linear: nn.Linear,
        *,
        quantize_forward: bool,
        backing: tuple[SafetensorsWeightRef | None, torch.Tensor | None],
        fp4_dgrad: bool = False,
        fp4_fprop: bool = False,
    ) -> Mxfp8FrozenLinear:
        w = linear.weight
        out_features, in_features = w.shape
        resolved_ref, cpu_weight = backing
        devices = [w.device] if w.is_cuda else []
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            wt_q, wt_scale = _quantize_rows(w.data.t().contiguous(), fp4_dgrad)
            if quantize_forward:
                w_q, w_scale = _quantize_rows(w.data, fp4_fprop)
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
            weight_ref=resolved_ref,
            cpu_weight=cpu_weight,
        )

    def load_lossless_weight(
        self, *, device: torch.device | str | None = None, dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        """Load the exact original (or merged) weight tensor without MXFP8 quantization loss."""
        target_dtype = self.orig_dtype if dtype is None else dtype
        if "weight" in self._parameters and self._parameters["weight"] is not None:
            w = self._parameters["weight"].data
            target_dev = w.device if device is None else torch.device(device)
            if w.device == target_dev and w.dtype == target_dtype:
                return w
            return w.to(device=target_dev, dtype=target_dtype)
        if self._cpu_weight is not None:
            target_dev = self.weight_t_q.device if device is None else torch.device(device)
            if self._cpu_weight.device == target_dev and self._cpu_weight.dtype == target_dtype:
                return self._cpu_weight
            return self._cpu_weight.to(device=target_dev, dtype=target_dtype)
        if self._weight_ref is not None:
            target_dev = self.weight_t_q.device if device is None else torch.device(device)
            with safe_open(self._weight_ref.path, framework="pt", device=str(target_dev)) as fh:
                tensor = fh.get_tensor(self._weight_ref.key)
            return tensor if tensor.dtype == target_dtype else tensor.to(dtype=target_dtype)
        raise RuntimeError("Mxfp8FrozenLinear has no lossless weight backing available.")

    def to_linear(self) -> nn.Linear:
        """Reverse conversion back into a plain frozen ``nn.Linear`` holding the exact lossless weight."""
        w = self.load_lossless_weight(device=self.weight_t_q.device, dtype=self.orig_dtype)
        linear = nn.Linear(self.in_features, self.out_features, bias=False, device=w.device, dtype=self.orig_dtype)
        with torch.no_grad():
            linear.weight.copy_(w)
        linear.weight.requires_grad_(False)
        return linear

    def __getattr__(self, name: str) -> Any:
        if name == "weight" and self.quantize_forward:
            # Materialize a real Parameter on demand so PEFT merge_adapter / in-place writes persist losslessly.
            w = self.load_lossless_weight(device=self.weight_t_q.device, dtype=self.orig_dtype)
            param = nn.Parameter(w, requires_grad=False)
            self._parameters["weight"] = param
            self._buffers["weight_q"] = None
            self._buffers["weight_scale"] = None
            self._cpu_weight = None
            self._weight_ref = None
            self._materialized = True
            logger.info(
                "Materialized lossless BF16 weight on Mxfp8FrozenLinear (%d, %d); layer switched back to BF16.",
                self.out_features,
                self.in_features,
            )
            return param
        return super().__getattr__(name)

    def _apply(self, fn, recurse: bool = True):
        sample = torch.empty(0, device=self.weight_t_q.device, dtype=self.orig_dtype)
        transformed = fn(sample)
        target_device = transformed.device
        target_dtype = transformed.dtype
        self.orig_dtype = target_dtype
        for key, param in self._parameters.items():
            if param is not None:
                with torch.no_grad():
                    self._parameters[key] = nn.Parameter(fn(param.data), requires_grad=param.requires_grad)
        for key, buf in self._buffers.items():
            if buf is None:
                continue
            if key in _FLOAT8_BUFFER_NAMES:
                # Preserve float8_e4m3fn / float8_e8m0fnu dtypes across .to(dtype) calls.
                self._buffers[key] = buf.to(device=target_device)
            else:
                self._buffers[key] = fn(buf)
        return self

    def _save_to_state_dict(self, destination, prefix, keep_vars) -> None:
        if "weight" in self._parameters and self._parameters["weight"] is not None:
            w = self._parameters["weight"]
            destination[prefix + "weight"] = w if keep_vars else w.detach()
            return
        if (".base_layer." in prefix or prefix.startswith("base_model.")) and self._weight_ref is not None:
            if _in_peft_adapter_save():
                # PEFT adapter-only save discards frozen base weights; skip disk reads to avoid host-RAM spikes.
                return
            raise RuntimeError(
                f"Mxfp8FrozenLinear at {prefix}weight holds disk-backed weights under a PEFT model; call "
                "restore_mxfp8_frozen_linears(model) before exporting a full state_dict()."
            )
        destination[prefix + "weight"] = self.load_lossless_weight(device="cpu", dtype=self.orig_dtype)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ) -> None:
        key = prefix + "weight"
        if key not in state_dict:
            if strict:
                missing_keys.append(key)
            return
        tensor = state_dict.pop(key)
        expected = (self.out_features, self.in_features)
        if tuple(tensor.shape) != expected:
            error_msgs.append(f"size mismatch for {key}: expected {expected}, got {tuple(tensor.shape)}")
            return
        dev = self.weight_t_q.device
        with torch.no_grad():
            w_new = tensor.to(device=dev, dtype=self.orig_dtype)
            wt_q, wt_scale = _quantize_rows(w_new.t().contiguous(), is_mxfp4_codes(self.weight_t_q))
            self._buffers["weight_t_q"] = wt_q
            self._buffers["weight_t_scale"] = wt_scale
            if "weight" in self._parameters and self._parameters["weight"] is not None:
                self._parameters["weight"].data.copy_(w_new)
            elif self.quantize_forward:
                self._weight_ref = None
                if w_new.numel() * w_new.element_size() <= _MAX_CPU_BACKUP_BYTES:
                    fp4 = self.weight_q is not None and is_mxfp4_codes(self.weight_q)
                    w_q, w_scale = _quantize_rows(w_new, fp4)
                    self._buffers["weight_q"] = w_q
                    self._buffers["weight_scale"] = w_scale
                    self._cpu_weight = w_new.detach().to("cpu", copy=True)
                else:
                    self._parameters["weight"] = nn.Parameter(w_new, requires_grad=False)
                    self._buffers["weight_q"] = None
                    self._buffers["weight_scale"] = None
                    self._cpu_weight = None
                    self._materialized = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._materialized or x.dtype != self.orig_dtype or x.dtype == torch.float64:
            if not self._materialized and not self._logged_dtype_fallback:
                self._logged_dtype_fallback = True
                logger.info(
                    "Mxfp8FrozenLinear (%d, %d) falling back to lossless linear for input dtype %s (orig %s).",
                    self.out_features,
                    self.in_features,
                    x.dtype,
                    self.orig_dtype,
                )
            w = self.load_lossless_weight(device=x.device, dtype=x.dtype)
            return F.linear(x, w, None)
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
    weight_ref: SafetensorsWeightRef | None = None,
    fp4_dgrad: bool = False,
    fp4_fprop: bool = False,
) -> bool:
    """Replace a frozen BF16 base ``nn.Linear`` at ``getattr(parent, attr)`` (or its PEFT ``.base_layer``) with
    :class:`Mxfp8FrozenLinear`, whose dgrad copy is MXFP4 under ``fp4_dgrad`` and forward copy under ``fp4_fprop``.
    Returns True when converted; idempotent."""
    target = getattr(parent, attr, None)
    if target is None or isinstance(target, Mxfp8FrozenLinear):
        return False
    base = getattr(target, "base_layer", None)
    linear = target if base is None else base
    if isinstance(linear, Mxfp8FrozenLinear) or not _is_eligible_frozen_linear(linear, min_dim=min_dim):
        return False
    w = linear.weight.data
    backing = None
    if quantize_forward:
        verified_ref = weight_ref if weight_ref is not None and _verify_safetensors_weight_ref(weight_ref, w) else None
        backing = _resolve_lossless_backing(w, verified_ref)
    converted = Mxfp8FrozenLinear._quantized(
        linear,
        quantize_forward=backing is not None,
        backing=backing or (None, None),
        fp4_dgrad=fp4_dgrad,
        fp4_fprop=fp4_fprop,
    )
    if base is None:
        setattr(parent, attr, converted)
    else:
        target.base_layer = converted
    return True


def apply_mxfp8_projection_set(
    parent: nn.Module,
    attrs: tuple[str, ...],
    *,
    mod_name: str = "",
    weight_map: dict[str, SafetensorsWeightRef] | None = None,
    quantize_forward: bool = True,
    min_dim: int = _MIN_MXFP8_DIM,
    fp4_dgrad: bool = False,
    fp4_fprop: bool = False,
) -> tuple[int, int]:
    """Convert the named projection attributes on ``parent`` and return ``(converted_fwd, converted_dgrad)``."""
    converted_fwd = 0
    converted_dgrad = 0
    wmap = weight_map or {}
    for attr in attrs:
        full_name = f"{mod_name}.{attr}" if mod_name else attr
        ref = find_safetensors_weight_ref(wmap, full_name)
        if apply_mxfp8_frozen_linear(
            parent,
            attr,
            quantize_forward=quantize_forward,
            min_dim=min_dim,
            weight_ref=ref,
            fp4_dgrad=fp4_dgrad,
            fp4_fprop=fp4_fprop,
        ):
            child = getattr(parent, attr)
            base = getattr(child, "base_layer", child)
            if isinstance(base, Mxfp8FrozenLinear) and base.quantize_forward:
                converted_fwd += 1
            else:
                converted_dgrad += 1
    return converted_fwd, converted_dgrad


def restore_mxfp8_frozen_linears(model: nn.Module) -> int:
    """Restore every :class:`Mxfp8FrozenLinear` under ``model`` back to a plain frozen ``nn.Linear``."""
    restored = 0
    for module in model.modules():
        base = getattr(module, "base_layer", None)
        if isinstance(base, Mxfp8FrozenLinear):
            module.base_layer = base.to_linear()
            restored += 1
            continue
        for child_name, child in list(module.named_children()):
            if isinstance(child, Mxfp8FrozenLinear):
                setattr(module, child_name, child.to_linear())
                restored += 1
    return restored


def warm_mxfp8_frozen_linear(device: torch.device, dtype: torch.dtype = torch.bfloat16) -> None:
    """Compile the MXFP8 quantization Triton kernel and cuBLAS scaled-mm path at load time."""
    if not is_mxfp8_frozen_base_enabled() or not supports_mxfp8_device(device) or dtype != torch.bfloat16:
        return
    with torch.random.fork_rng(devices=[device]), torch.no_grad():
        a = torch.zeros((128, 128), device=device, dtype=dtype)
        b = torch.zeros((128, 128), device=device, dtype=dtype)
        aq, as_ = quantize_mxfp8_blocked(a)
        bq, bs_ = quantize_mxfp8_blocked(b)
        mxfp8_scaled_mm(aq, as_, bq.t(), bs_, out_dtype=dtype)


def warm_mxfp4_copies(model: nn.Module) -> int:
    """Compile the MXFP4 GEMM path once per distinct MXFP4 weight copy under ``model``; returns how many shapes it
    warmed."""
    seen: set[tuple[tuple[int, ...], torch.device]] = set()
    for module in model.modules():
        if not isinstance(module, Mxfp8FrozenLinear):
            continue
        for codes, scales in ((module.weight_q, module.weight_scale), (module.weight_t_q, module.weight_t_scale)):
            if codes is None or not is_mxfp4_codes(codes):
                continue
            key = (tuple(codes.shape), codes.device)
            if key not in seen:
                seen.add(key)
                warm_mxfp4_mm(codes, scales, module.orig_dtype)
    return len(seen)
