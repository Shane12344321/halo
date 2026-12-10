#!/usr/bin/env python
"""``lora_linear``'s Triton kernels on CUDA: the LoRA dropout-gradient add against ``native_dropout_backward`` plus an
add, bit for bit; the LoRA dropout draw against ``F.dropout``; ``fused_sigmoid_mul`` against eager; one compile per
kernel across lengths after the load-time warm-up; and CUDA-graph capture and replay."""

import torch
import torch.nn.functional as F

from halo.kernels import lora_linear
from halo.kernels.lora_linear import fused_sigmoid_mul, warm_lora_linear_kernels
from tests.common.harness import gpu_test_main, record_check

P = 0.05
SCALE = 1.0 / (1.0 - P)
# A length a 16-element vector divides, one it does not, and one past a whole block.
LENGTHS = (4096 * 64, 333 * 7, 1)
KERNELS = (
    lora_linear._sigmoid_mul_fwd_kernel,
    lora_linear._sigmoid_mul_bwd_kernel,
    lora_linear._dropout_grad_add_kernel,
)


def _dropout_grad_inputs(n: int, dtype: torch.dtype):
    generator = torch.Generator(device="cuda").manual_seed(n)
    d_x = torch.randn(n, generator=generator, device="cuda", dtype=dtype)
    d_x_drop = torch.randn(n, generator=generator, device="cuda", dtype=dtype)
    _, keep = torch.ops.aten.native_dropout(torch.ones(n, device="cuda", dtype=dtype), P, True)
    return d_x, d_x_drop, keep


def test_dropout_grad_add_is_native_dropout_backward_plus_add(dtype: torch.dtype):
    for n in LENGTHS:
        d_x, d_x_drop, keep = _dropout_grad_inputs(n, dtype)
        expected = d_x + torch.ops.aten.native_dropout_backward(d_x_drop, keep, SCALE)
        lora_linear._add_dropout_grad_(d_x, d_x_drop, keep, SCALE)
        assert torch.equal(d_x, expected), f"n={n} dtype={dtype}"


def test_lora_dropout_draws_what_f_dropout_draws():
    # No zero inputs, so a dropped element is exactly a zero output.
    x = torch.rand(64, 6656, device="cuda", dtype=torch.bfloat16) + 0.5
    state = torch.cuda.get_rng_state()
    expected = F.dropout(x, p=P, training=True)
    torch.cuda.set_rng_state(state)
    x_drop, keep, scale = lora_linear._lora_dropout(x, P)
    assert torch.equal(x_drop, expected)
    assert torch.equal(keep, expected != 0)
    assert scale == SCALE


def test_fused_sigmoid_mul_matches_eager(dtype: torch.dtype):
    for n in LENGTHS:
        generator = torch.Generator(device="cuda").manual_seed(n)
        x = torch.randn(n, generator=generator, device="cuda", dtype=dtype)
        gate = torch.randn(n, generator=generator, device="cuda", dtype=dtype)
        upstream = torch.randn(n, generator=generator, device="cuda", dtype=dtype)
        x_ours, gate_ours = x.clone().requires_grad_(True), gate.clone().requires_grad_(True)
        x_ref, gate_ref = x.double().requires_grad_(True), gate.double().requires_grad_(True)
        out = fused_sigmoid_mul(x_ours, gate_ours)
        out.backward(upstream)
        ref = x_ref * torch.sigmoid(gate_ref)
        ref.backward(upstream.double())
        # The kernel computes in fp32 and rounds once, so it sits within one rounding of the fp64 reference.
        tol = 1e-5 if dtype == torch.float32 else 8e-3
        for got, want in ((out, ref), (x_ours.grad, x_ref.grad), (gate_ours.grad, gate_ref.grad)):
            torch.testing.assert_close(got.double(), want, atol=tol, rtol=tol)


def _compiled_binaries(kernel) -> int:
    return len(kernel.device_caches[torch.cuda.current_device()][0])


def test_warm_up_leaves_no_compile_for_any_length():
    for kernel in KERNELS:
        kernel.device_caches.clear()
    warm_lora_linear_kernels(torch.device("cuda"), torch.bfloat16)
    warm = [_compiled_binaries(kernel) for kernel in KERNELS]
    for n in (*LENGTHS, 17, 48, 6656 * 3):
        x = torch.randn(n, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        gate = torch.randn(n, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        fused_sigmoid_mul(x, gate).sum().backward()
        lora_linear._add_dropout_grad_(*_dropout_grad_inputs(n, torch.bfloat16), SCALE)
    assert [_compiled_binaries(kernel) for kernel in KERNELS] == warm, "a length compiled a new binary"


def test_dropout_grad_add_replays_in_a_cuda_graph():
    d_x, d_x_drop, keep = _dropout_grad_inputs(4096 * 64, torch.bfloat16)
    expected = d_x + torch.ops.aten.native_dropout_backward(d_x_drop, keep, SCALE)
    buffer = d_x.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        lora_linear._add_dropout_grad_(d_x.clone(), d_x_drop, keep, SCALE)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        lora_linear._add_dropout_grad_(buffer, d_x_drop, keep, SCALE)
    buffer.copy_(d_x)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(buffer, expected)


@gpu_test_main(exact_world_size=1, prefix="lora_linear_kernels", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype in (torch.float32, torch.bfloat16):
        record_check(
            checks,
            f"dropout_grad_add_is_native_dropout_backward_plus_add[{dtype}]",
            lambda: test_dropout_grad_add_is_native_dropout_backward_plus_add(dtype),
        )
        record_check(
            checks, f"fused_sigmoid_mul_matches_eager[{dtype}]", lambda: test_fused_sigmoid_mul_matches_eager(dtype)
        )
    record_check(checks, "lora_dropout_draws_what_f_dropout_draws", test_lora_dropout_draws_what_f_dropout_draws)
    record_check(checks, "warm_up_leaves_no_compile_for_any_length", test_warm_up_leaves_no_compile_for_any_length)
    record_check(checks, "dropout_grad_add_replays_in_a_cuda_graph", test_dropout_grad_add_replays_in_a_cuda_graph)
    return {"checks": checks}


if __name__ == "__main__":
    run()
