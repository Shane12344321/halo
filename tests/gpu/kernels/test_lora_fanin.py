#!/usr/bin/env python
"""Exact BF16 comparison with the individual cuBLAS products, native dropout and ordered branch adds."""

import torch

from halo.kernels import centered_rms_norm, lora_fanin, lora_linear, lora_replay, lora_silu_down
from halo.kernels.fused_glu import GluCombine
from halo.kernels.fused_glu_fp8 import silu_mul_fp8_saved
from halo.kernels.mxfp8_frozen_linear import quantize_mxfp8_blocked
from halo.models.families.muse_replay import ReplayPlan
from tests.common.harness import gpu_test_main, record_check, skip_unless_blackwell
from tests.cpu.models.test_muse_replay import compare_replay


def _compare(rows, width):
    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    def branch(ds, a, mask, base):
        return base + torch.ops.aten.native_dropout_backward(ds @ a, mask, 1 / 0.95)

    x, y = rand(rows, width), rand(rows, width)
    parts = [(rand(rows, 64), rand(64, width), torch.rand_like(x) > 0.05) for _ in range(3)]
    k, wk, v, wv = rand(rows, 256), rand(256, width), rand(rows, 256), rand(256, width)
    mlp = branch(*parts[1], x) + branch(*parts[0], y)
    attn = x + branch(*parts[2], k @ wk) + branch(*parts[1], y) + branch(*parts[0], v @ wv)
    actual = lora_fanin.lora_fanin(x, y, parts[:2], 1 / 0.95)
    assert torch.equal(actual, mlp), f"MLP {rows=} {width=}"
    actual = lora_fanin.lora_fanin(x, y, parts, 1 / 0.95, (k, wk, v, wv))
    assert torch.equal(actual, attn), f"attention {rows=} {width=}"


def test_fanin():
    torch.manual_seed(23)
    lora_fanin.warm_lora_fanin(torch.device("cuda"))
    binaries = lora_fanin._fanin_kernel.device_caches[torch.cuda.current_device()][0]
    count = len(binaries)
    for rows, width in ((17, 128), (257, 384), (1024, 6656), (4096, 6656), (16384, 6656), (32768, 6656)):
        _compare(rows, width)
    assert len(binaries) == count


def test_reconstruction():
    torch.manual_seed(17)
    device = torch.device("cuda")
    lora_replay.warm_lora_replay(device)
    w = torch.randn(6656, dtype=torch.bfloat16, device=device)
    probe = w.view(1, -1)
    for res in (probe, None):
        centered_rms_norm.replay_centered_norm(probe, w, torch.ones(1, device=device), res)
    kernels = (lora_replay._pack_kernel, lora_replay._restore_kernel, centered_rms_norm._replay_norm_kernel)
    caches = [k.device_caches[torch.cuda.current_device()][0] for k in kernels]
    counts = list(map(len, caches))
    for rows in (1, 17, 1024, 16384):
        x = torch.randn(rows, w.numel(), device=device, dtype=w.dtype)
        residual = torch.randn_like(x)
        stats = []
        mid, h = centered_rms_norm.centered_rms_norm_residual_norm(x, residual, w, 1e-8, w, 1e-5, stats=stats)
        assert torch.equal(centered_rms_norm.replay_centered_norm(x, w, stats[0], residual), mid)
        assert torch.equal(centered_rms_norm.replay_centered_norm(mid, w, stats[1]), h)
        dropped, keep = torch.ops.aten.native_dropout(h, 0.05, True)
        packed = lora_replay.pack_lora_mask(keep)
        mask, rebuilt = lora_replay.restore_lora_mask(packed, h, 1 / 0.95)
        assert torch.equal(mask, keep)
        assert torch.equal(rebuilt.view(torch.int16), dropped.view(torch.int16))
        assert torch.equal(lora_replay.restore_lora_mask(packed, None, 1 / 0.95)[0], keep)
    assert list(map(len, caches)) == counts


def test_fold():
    torch.manual_seed(37)
    device = torch.device("cuda")
    lora_linear.warm_lora_linear_kernels(device, torch.bfloat16)
    lora_linear.warm_lora_fold(device)
    lora_replay.warm_lora_replay(device, fold=True)
    kernels = (lora_linear._dropout_grad_add_kernel, lora_replay._restore_kernel)
    caches = [kernel.device_caches[torch.cuda.current_device()][0] for kernel in kernels]
    counts = list(map(len, caches))
    scale = 1 / 0.95
    for rows, width in ((1, 128), (17, 4096), (4096, 6656), (16384, 19968)):
        x = torch.randn(rows, width, device=device, dtype=torch.bfloat16)
        prior, delta = torch.randn_like(x), torch.randn_like(x)
        dropped, mask = torch.native_dropout(x, 0.05, True)
        packed = lora_replay.pack_lora_mask(mask)
        active, restored = lora_replay.restore_lora_mask(packed, x, scale, expand=False)
        assert active is packed and torch.equal(restored.view(torch.int16), dropped.view(torch.int16))
        branch = x + torch.ops.aten.native_dropout_backward(delta, mask, scale)
        for keep, previous in ((mask, prior), (packed, None), (packed, prior)):
            out = x.clone()
            lora_linear._add_dropout_grad_(out, delta, keep, scale, previous=previous)
            expected = branch if previous is None else prior + branch
            assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
    assert list(map(len, caches)) == counts


def test_silu_down():
    torch.manual_seed(31)
    state = torch.cuda.get_rng_state()
    lora_silu_down.warm_silu_down(torch.device("cuda"))
    assert torch.equal(state, torch.cuda.get_rng_state())
    kernels = (lora_silu_down._prepare_kernel, lora_silu_down._derivative_kernel)
    caches = [k.device_caches[torch.cuda.current_device()][0] for k in kernels]
    counts = list(map(len, caches))
    for rows, width in ((1, 128), (17, 384), (129, 19968), (4096, 19968)):
        gate = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        up = torch.randn_like(gate, requires_grad=True)
        base, delta = torch.randn_like(gate), torch.randn_like(gate)
        for fp8 in (False, True):
            glu = silu_mul_fp8_saved if fp8 else GluCombine.silu()
            y = glu(gate, up)
            value, quantized, saved = lora_silu_down._prepare(gate.detach(), up.detach(), fp8)
            assert torch.equal(value.view(torch.int16), y.view(torch.int16))
            for actual, expected in zip(quantized, quantize_mxfp8_blocked(y.detach()), strict=True):
                assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
            xd, mask = torch.native_dropout(y.detach(), 0.05, True)
            scale = 1 / 0.95
            dout = base.clone()
            lora_linear._add_dropout_grad_(dout, delta, mask, scale)
            dg, du = torch.autograd.grad(y, (gate, up), dout)
            for packed in (False, True):
                keep = lora_replay.pack_lora_mask(mask) if packed else mask
                g, u, rebuilt = lora_silu_down._derivatives(saved, base, delta, keep, scale)
                assert torch.equal(g.view(torch.int16), dg.view(torch.int16))
                assert torch.equal(u.view(torch.int16), du.view(torch.int16))
                if packed and not fp8:
                    assert torch.equal(rebuilt.view(torch.int16), xd.view(torch.int16))
                else:
                    assert rebuilt is None
    assert list(map(len, caches)) == counts


@gpu_test_main(exact_world_size=1, prefix="lora_fanin", partial_state=False)
def run(ctx) -> dict:
    skip_unless_blackwell("Muse frozen MXFP8 projections")
    checks = {}
    record_check(checks, "ordered_fanin", test_fanin)
    record_check(checks, "dropout_and_norm_reconstruction", test_reconstruction)
    record_check(checks, "folded_gradients", test_fold)
    record_check(checks, "silu_down_values_gradients_and_warmup", test_silu_down)
    plan = ReplayPlan(2, 3, frozenset({0, 4}), 0)
    for fuse, fold in ((False, False), (True, False), (False, True)):
        for batch in (1, 2):
            record_check(
                checks,
                f"decoder_replay_fanin_{fuse}_fold_{fold}_batch_{batch}",
                lambda fuse=fuse, fold=fold, batch=batch: compare_replay(
                    "cuda", batch, 256, 5, plan, fuse=fuse, fold=fold, flash=True
                ),
            )
    record_check(
        checks,
        "cached_query_gate",
        lambda: compare_replay("cuda", 1, 256, 5, ReplayPlan(2, 3, frozenset({0, 4}), 0, 3), fold=True, flash=True),
    )
    for batch in (1, 2):
        record_check(
            checks,
            f"silu_down_decoder_batch_{batch}",
            lambda batch=batch: compare_replay("cuda", batch, 256, 5, plan, fold=True, flash=True, fuse_down=True),
        )
    return {"checks": checks}


if __name__ == "__main__":
    run()
