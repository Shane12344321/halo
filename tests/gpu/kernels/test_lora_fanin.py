#!/usr/bin/env python
"""Exact BF16 comparison with the individual cuBLAS products, native dropout and ordered branch adds."""

import torch

from halo.kernels import centered_rms_norm, lora_fanin, lora_replay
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


@gpu_test_main(exact_world_size=1, prefix="lora_fanin", partial_state=False)
def run(ctx) -> dict:
    skip_unless_blackwell("Muse frozen MXFP8 projections")
    checks = {}
    record_check(checks, "ordered_fanin", test_fanin)
    record_check(checks, "dropout_and_norm_reconstruction", test_reconstruction)
    plan = ReplayPlan(2, 3, frozenset({0, 4}), 0)
    for fuse in (False, True):
        for batch in (1, 2):
            record_check(
                checks,
                f"decoder_replay_fanin_{fuse}_batch_{batch}",
                lambda fuse=fuse, batch=batch: compare_replay("cuda", batch, 256, 5, plan, fuse=fuse, flash=True),
            )
    return {"checks": checks}


if __name__ == "__main__":
    run()
