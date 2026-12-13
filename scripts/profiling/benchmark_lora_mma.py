#!/usr/bin/env python
"""Compare SM100 combined input gradients with the separate products on identical BF16 inputs."""

import argparse
import statistics
from functools import partial

import torch

from halo.kernels.lora_linear import _add_dropout_grad_
from halo.kernels.lora_mma import fold_dgrad, kv_dgrad, mixed_dgrad
from halo.kernels.lora_replay import pack_lora_mask, restore_lora_mask
from halo.kernels.mxfp4_mm import mxfp4_mm, quantize_mxfp4_blocked

_SCALE = 1 / 0.95
_DOWN = ((128, 256, 3, 4), (128, 256, 3, 8), (128, 128, 6, 4), (256, 256, 4, 8))
_KV = (
    (64, 128, 64, 4),
    (64, 128, 128, 4),
    (64, 128, 256, 4),
    (64, 64, 64, 2),
    (64, 64, 128, 2),
    (32, 128, 64, 4),
    (128, 128, 128, 8),
)


def _compare(reference, candidates, repeats, label):
    state = torch.cuda.get_rng_state()
    expected = reference()
    graphs = []
    for name, fn in (("reference", reference), *candidates):
        result = fn()
        if not torch.equal(result.view(torch.int16), expected.view(torch.int16)):
            count = (result.view(torch.int16) != expected.view(torch.int16)).sum().item()
            raise AssertionError(f"{label} path {name}: {count}/{expected.numel()} incorrect BF16 results")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = fn()
        graph.replay()
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16)), label
        graphs.append((graph, out))
    assert torch.equal(state, torch.cuda.get_rng_state())

    # Evict stale projection inputs before each timed launch, outside the event pair.
    flush = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    events = [[] for _ in graphs]
    for index in range(repeats):
        for i in range(len(graphs)):
            j = i if index % 2 == 0 else len(graphs) - 1 - i
            flush.zero_()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graphs[j][0].replay()
            end.record()
            events[j].append((start, end))
    torch.cuda.synchronize()
    times = [[a.elapsed_time(b) for a, b in pairs] for pairs in events]
    base = statistics.median(times[0])
    print(f"{label}: exact outputs, graph and RNG, base {base:.4f} ms", flush=True)
    for (name, _), values in zip(candidates, times[1:], strict=True):
        value = statistics.median(values)
        print(
            f"  {name} {value:.4f} ms [{min(values):.4f}, {max(values):.4f}] "
            f"{base / value:.3f}x, {base - value:+.4f} ms saved",
            flush=True,
        )


def _case(rows, *, kv, packed, repeats):
    def rand(m, n):
        return torch.randn((m, n), dtype=torch.bfloat16, device="cuda")

    k, width = (256, 6656) if kv else (6656, 19968)
    g = rand(rows, k)
    ds, a = rand(rows, 64), rand(64, width) * 0.02
    _, keep = torch.native_dropout(rand(rows, width), 0.05, True)
    mask = pack_lora_mask(keep) if packed else keep
    if kv:
        weight = rand(k, width) * 0.01
        previous = rand(rows, width)
        candidates = [(t, partial(kv_dgrad, g, weight, ds, a, mask, previous, _SCALE, tile=t)) for t in _KV]
    else:
        weight, scales = quantize_mxfp4_blocked(rand(width, k) * 0.01)
        candidates = [(t, partial(mixed_dgrad, g, weight, scales, ds, a, mask, _SCALE, tile=t)) for t in _DOWN]

    def fold():
        dx = torch.mm(g, weight) if kv else mxfp4_mm(g, weight, scales, g.dtype)
        return fold_dgrad(dx, torch.mm(ds, a), mask, previous if kv else None, _SCALE)

    def reference():
        active = restore_lora_mask(mask, None, _SCALE)[0] if packed else mask
        dx = torch.mm(g, weight) if kv else mxfp4_mm(g, weight, scales, g.dtype)
        _add_dropout_grad_(dx, torch.mm(ds, a), active, _SCALE)
        return previous + dx if kv else dx

    if kv or packed:
        candidates.append(("native+fold", fold))
    _compare(reference, candidates, repeats, f"{rows}x{k}->{width} {packed=}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[4096, 16384, 32768])
    parser.add_argument("--repeats", type=int, default=21)
    args = parser.parse_args()
    if torch.cuda.get_device_capability() != (10, 0):
        raise RuntimeError("This probe requires SM100.")
    torch.manual_seed(23)
    print(torch.cuda.get_device_name(), torch.__version__, f"{args.repeats} samples per path", flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for kv, packed in ((True, False), (False, False), (False, True)):
            for rows in args.rows:
                _case(rows, kv=kv, packed=packed, repeats=args.repeats)


if __name__ == "__main__":
    main()
