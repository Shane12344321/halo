#!/usr/bin/env python
"""Check the real launch signature and SM100 instructions without a CUDA device."""

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler.compiler import make_backend
from triton.runtime.jit import create_function_from_signature

from halo.kernels import lora_mma
from tests.cpu.kernels.test_lora_replay_launch import _compile


def _launch(monkeypatch, rows, width, k, packed, tile):
    # Use real contiguous views without touching any of the backing pages.
    def codes(m):
        return torch.empty(m, k // 2, dtype=torch.uint8), torch.empty(m, k // 32, dtype=torch.uint8)

    def bf16(*shape):
        return torch.empty(*shape, dtype=torch.bfloat16)

    calls = []
    monkeypatch.setattr(lora_mma, "quantize_mxfp4_blocked", lambda g: codes(g.shape[0]))
    kernel = lora_mma._kv_dgrad if k == 256 else lora_mma._mixed_dgrad
    monkeypatch.setattr(kernel, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    mask = torch.empty(rows, width // 8, dtype=torch.uint8) if packed else torch.empty(rows, width, dtype=torch.bool)
    if k == 256:
        lora_mma.kv_dgrad(
            bf16(rows, k),
            bf16(k, width),
            bf16(rows, 64),
            bf16(64, width),
            mask,
            bf16(rows, width),
            1 / 0.95,
            tile=tile,
        )
    else:
        lora_mma.mixed_dgrad(bf16(rows, k), *codes(width), bf16(rows, 64), bf16(64, width), mask, 1 / 0.95, tile=tile)
    (call,) = calls
    return call


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize(
    "tile",
    [(128, 256, 3, 4), (128, 256, 3, 8), (128, 128, 6, 4), (256, 256, 4, 8), (64, 128, 128, 4), (64, 64, 64, 2)],
)
def test_mixed_dgrad_sm100(monkeypatch, tile, packed):
    kv = tile[2] >= 32
    kernel = lora_mma._kv_dgrad if kv else lora_mma._mixed_dgrad
    width, k = (6656, 256) if kv else (19968, 6656)
    target = GPUTarget("cuda", 100, 32)
    backend = make_backend(target)
    bind = create_function_from_signature(kernel.signature, kernel.params, backend)
    for rows in (128, 4096, 32768):
        args, kwargs = _launch(monkeypatch, rows, width, k, packed, tile)
        assert kwargs["grid"] == ((width // tile[0], rows // tile[1]) if kv else (rows // 128, width // tile[0]))
        params, spec, _ = bind(*args)
        if rows == 128:
            warm = spec
        assert spec == warm
    options = {"num_stages": kwargs["num_stages"], "num_warps": kwargs["num_warps"]}
    _, signature, constants, attrs = kernel._pack_args(backend, options, params, spec, {})
    source = ASTSource(kernel, signature, constants, attrs)
    binary = triton.compile(source, target=target, options=options)
    ptx = binary.asm["ptx"]
    assert "kind::f16" in ptx or "mma.sync" in ptx
    if not kv:
        assert "kind::mxf4" in ptx and "cp.async.bulk.tensor" in ptx
    assert binary.metadata.shared <= 227 * 1024


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("prior", [False, True])
def test_fold_sm100(packed, prior):
    constants = {"BLOCK": 2048, "PACKED": packed}
    if not prior:
        constants["previous"] = None
    ptx = _compile(
        lora_mma._fold_kernel, constants, pointers={"mask": "*u8"}, scalars={"scale": "fp32", "blocks": "i32"}, warps=8
    )
    assert "st.global.v4" in ptx


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
