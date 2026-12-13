#!/usr/bin/env python
"""Compile the Muse training specializations for SM100 without a device. Row counts must not move the launch key."""

import pytest
import torch
import triton
from triton.backends.compiler import BaseBackend, GPUTarget
from triton.compiler import ASTSource
from triton.runtime.jit import create_function_from_signature

from halo.kernels import centered_rms_norm, lora_fanin, lora_linear, lora_replay, lora_silu_down


def _compile(kernel, constants, *, pointers, scalars, warps=4):
    signature = {
        name: "constexpr" if name in constants else scalars.get(name, pointers.get(name, "*bf16"))
        for name in kernel.arg_names
    }
    attrs = {(i,): [["tt.divisibility", 16]] for i, kind in enumerate(signature.values()) if kind.startswith("*")}
    source = ASTSource(fn=kernel, signature=signature, constexprs=constants, attrs=attrs)
    asm = triton.compile(source, target=GPUTarget("cuda", 100, 32), options={"num_warps": warps}).asm
    assert 'ttg.target = "cuda:100"' in asm["ttgir"]
    bind = create_function_from_signature(kernel.signature, kernel.params, BaseBackend)
    buffers = {
        "*bf16": torch.empty(16, dtype=torch.bfloat16),
        "*u8": torch.empty(16, dtype=torch.uint8),
        "*fp32": torch.empty(16, dtype=torch.float32),
        "*fp8e4nv": torch.empty(16, dtype=torch.float8_e4m3fn),
    }

    def key(rows, width):
        fields = {
            "n_rows": rows,
            "width_blocks": width // 128,
            "size": rows * width // 8,
            "n_vectors": rows * width // 128,
            "vectors": rows * width // 128,
            "scale": 1 / 0.95,
        }
        fields.update(constants)
        args = [fields[name] if name in fields else buffers[kind] for name, kind in signature.items()]
        return bind(*args, num_warps=warps)[1]

    warm = key(64, 128)
    for rows in (1, 17, 1024, 16384, 32768):
        for width in (4096, 6656, 19968):
            assert key(rows, width) == warm, (kernel.__name__, rows, width)
    return asm["ptx"]


@pytest.mark.parametrize("attention", [True, False])
def test_fanin_compiles_once_per_geometry(attention):
    constants = {"ATTN": attention, "M": lora_fanin._ROWS, "N": lora_fanin._COLS}
    if not attention:
        constants.update(dict.fromkeys(("ds2", "a2", "mask2", "dk", "wk", "dv", "wv")))
    ptx = _compile(
        lora_fanin._fanin_kernel,
        constants,
        pointers={"mask0": "*u8", "mask1": "*u8", "mask2": "*u8"},
        scalars={"n_rows": "i32", "width_blocks": "i32", "scale": "fp32"},
        warps=lora_fanin._WARPS,
    )
    assert "st.global.v4.b32" in ptx and "ld.global.b16" not in ptx


def test_replay_compiles_once_per_output_set():
    block = {"BLOCK": lora_replay._BYTES}
    masks = {"mask": "*u8", "packed": "*u8"}
    _compile(lora_replay._pack_kernel, block, pointers=masks, scalars={"size": "i32"})
    _compile(
        lora_replay._restore_kernel,
        {**block, "mask": None},
        pointers=masks,
        scalars={"size": "i32", "scale": "fp32"},
    )
    for optional in (False, True):
        _compile(
            lora_replay._restore_kernel,
            block if optional else {**block, "x": None, "dropped": None},
            pointers=masks,
            scalars={"size": "i32", "scale": "fp32"},
        )
        _compile(
            centered_rms_norm._replay_norm_kernel,
            {"BLOCK": 1024} if optional else {"BLOCK": 1024, "residual": None},
            pointers={"inv": "*fp32"},
            scalars={"width_blocks": "i32"},
        )


@pytest.mark.parametrize("packed,prior", [(False, True), (True, False), (True, True)])
def test_fold_compiles_once_per_output_set(packed, prior):
    constants = {"BLOCK": lora_linear._ELEMENTWISE_BLOCK, "VEC": 128, "PACKED": packed}
    if not prior:
        constants["previous"] = None
    ptx = _compile(
        lora_linear._dropout_grad_add_kernel,
        constants,
        pointers={"keep_ptr": "*u8"},
        scalars={"scale": "fp32", "n_vectors": "i32"},
        warps=lora_linear._ELEMENTWISE_WARPS,
    )
    assert "st.global.v4.b32" in ptx


@pytest.mark.parametrize("fp8", [False, True])
def test_silu_down_compiles_without_length_specialization(fp8):
    block = {"NB": lora_silu_down._BLOCKS}
    pointers = {"codes": "*fp8e4nv", "scales": "*u8", "gs": "*u8", "us": "*u8", "mask": "*u8"}
    if fp8:
        pointers.update(gq="*fp8e4nv", uq="*fp8e4nv", gate="*fp8e4nv", up="*fp8e4nv")
    else:
        block.update(gs=None, us=None)
    ptx = _compile(
        lora_silu_down._prepare_kernel,
        block if fp8 else {**block, "gq": None, "uq": None},
        pointers={**pointers, "gate": "*bf16", "up": "*bf16"},
        scalars={"vectors": "i32", "width_blocks": "i32"},
        warps=lora_silu_down._WARPS,
    )
    assert "st.global.v4.b32" in ptx
    for packed in (False, True):
        constants = {**block, "PACKED": packed}
        if fp8 or not packed:
            constants["dropped"] = None
        ptx = _compile(
            lora_silu_down._derivative_kernel,
            constants,
            pointers=pointers,
            scalars={"vectors": "i32", "scale": "fp32"},
            warps=lora_silu_down._WARPS,
        )
        assert "st.global.v4.b32" in ptx


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
