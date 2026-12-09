#!/usr/bin/env python
"""The SwiGLU that saves MXFP8 copies of its inputs: what autograd keeps, the forward it must not change, and the
gradient it returns, on the torch form of its kernels; the kernels themselves under Triton's interpreter."""

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.fused_glu_fp8 import (
    FP8_SAVED_BYTES_PER_ELEMENT,
    dequantize_glu_input_eager,
    launch_silu_mul_fp8_forward,
    quantize_glu_input_eager,
    silu_mul_fp8_saved,
    silu_mul_fp8_saved_eager,
    supports_fp8_saved_glu,
)
from tests.common.repo import probe_findings

ROWS, WIDTH = 24, 96  # three 32-element blocks per row


def _inputs(seed: int = 0, rows: int = ROWS, width: int = WIDTH) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    gate = (torch.randn(rows, width, generator=generator) * 3).to(torch.bfloat16)
    up = torch.randn(rows, width, generator=generator).to(torch.bfloat16)
    return gate, up


def test_autograd_keeps_only_the_codes_and_scales_of_both_inputs():
    """The memory claim the SAC budget relies on: 1 + 1/32 bytes per input element, and no BF16 copy kept."""
    gate, up = _inputs()
    gate.requires_grad_(True)
    up.requires_grad_(True)
    saved: list[torch.Tensor] = []

    def pack(tensor):
        saved.append(tensor)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        silu_mul_fp8_saved(gate, up)
    assert sorted(str(t.dtype) for t in saved) == sorted(["torch.float8_e4m3fn"] * 2 + ["torch.uint8"] * 2)
    saved_bytes = sum(t.numel() * t.element_size() for t in saved)
    assert saved_bytes == 2 * ROWS * WIDTH * FP8_SAVED_BYTES_PER_ELEMENT
    assert saved_bytes < gate.numel() * gate.element_size() + up.numel() * up.element_size()


def test_the_forward_is_the_fp32_product_of_the_bf16_inputs_rounded_once():
    gate, up = _inputs(1)
    expected = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
    out = silu_mul_fp8_saved(gate, up)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, expected)


def test_the_quantized_inputs_lie_within_half_an_e4m3_step_of_the_originals():
    gate, _ = _inputs(2)
    codes, scales = quantize_glu_input_eager(gate)
    assert codes.dtype == torch.float8_e4m3fn and scales.shape == (ROWS, WIDTH // 32)
    decoded = dequantize_glu_input_eager(codes, scales)
    error = (decoded - gate.float()).abs()
    scale = torch.exp2(scales.float() - 127).repeat_interleave(32, dim=1)
    # Half a step of e4m3's 3-bit mantissa, or half its smallest subnormal step 2^-9, in the block's scale.
    assert (error <= gate.float().abs() / 16 + scale * 2.0**-10).all()
    assert (error > 0).any(), "the round trip lost nothing: the inputs were not quantized"


def test_the_gradient_is_the_silu_glu_gradient_at_the_dequantized_inputs():
    """The backward reads the copies, not the BF16 inputs: exact against autograd at the decoded values, and
    measurably off the gradient at the originals."""
    gate, up = _inputs(3)
    grad_out = torch.randn(ROWS, WIDTH, generator=torch.Generator().manual_seed(4)).to(torch.bfloat16)
    gate_in, up_in = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
    silu_mul_fp8_saved(gate_in, up_in).backward(grad_out)

    decoded = [dequantize_glu_input_eager(*quantize_glu_input_eager(t)).requires_grad_(True) for t in (gate, up)]
    (F.silu(decoded[0]) * decoded[1]).backward(grad_out.float())
    for got, reference in zip((gate_in.grad, up_in.grad), decoded, strict=True):
        assert got.dtype == torch.bfloat16
        torch.testing.assert_close(got.float(), reference.grad.to(torch.bfloat16).float(), rtol=0, atol=0)

    original = [t.float().requires_grad_(True) for t in (gate, up)]
    (F.silu(original[0]) * original[1]).backward(grad_out.float())
    assert not torch.equal(gate_in.grad, original[0].grad.to(torch.bfloat16))
    torch.testing.assert_close(gate_in.grad.float(), original[0].grad, rtol=0.15, atol=0.15)


def test_a_non_finite_block_poisons_only_its_own_gradient():
    gate, up = _inputs(5)
    gate[3, 40] = float("inf")
    gate_in, up_in = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
    silu_mul_fp8_saved(gate_in, up_in).backward(torch.ones(ROWS, WIDTH, dtype=torch.bfloat16))
    poisoned = torch.zeros(ROWS, WIDTH, dtype=torch.bool)
    poisoned[3, 32:64] = True
    assert gate_in.grad[poisoned].isnan().all() and up_in.grad[poisoned].isnan().all()
    assert gate_in.grad[~poisoned].isfinite().all() and up_in.grad[~poisoned].isfinite().all()


def test_a_width_off_the_32_element_blocks_is_refused():
    assert supports_fp8_saved_glu(19968) and not supports_fp8_saved_glu(100) and not supports_fp8_saved_glu(0)
    gate, up = _inputs(6, width=100)
    with pytest.raises(ValueError, match="divisible by 32"):
        silu_mul_fp8_saved(gate, up)


_INTERPRETED_MARKER = "FP8_GLU_MISMATCHES:"
_INTERPRETED_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.kernels.fp8_glu_kernel_reference import interpreted_fp8_glu_findings
print({_INTERPRETED_MARKER!r} + "|".join(interpreted_fp8_glu_findings()))
"""


def test_the_kernels_match_fused_glu_and_the_torch_form_under_the_interpreter():
    """In a fresh process: the forward kernel's output bit for bit with fused_glu's SiLU kernel, its scales bit for
    bit with the torch quantizer and its codes with the interpreter's own e4m3 conversion, its backward bit for bit with fused_glu's backward
    at the decoded inputs, ragged row counts and a partial last program, and one launch key for every row count."""
    assert probe_findings(_INTERPRETED_PROBE, _INTERPRETED_MARKER) == []


def test_the_compiled_kernels_quantize_as_the_torch_form_on_cuda():
    """The compiled conversion rounds to nearest even, so on a GPU the codes match torch's bit for bit."""
    if not torch.cuda.is_available():
        pytest.skip("compiled kernel parity needs CUDA")
    gate, up = (t.cuda() for t in _inputs(7, rows=130, width=544))
    out, *saved = launch_silu_mul_fp8_forward(gate, up)
    reference = silu_mul_fp8_saved_eager(gate.cpu(), up.cpu())
    assert torch.equal(out.cpu(), reference[0])
    for got, expected in zip(saved, reference[1:], strict=True):
        assert torch.equal(got.cpu().view(torch.uint8), expected.view(torch.uint8))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
