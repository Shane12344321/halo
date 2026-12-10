#!/usr/bin/env python
"""MXFP4 quantizer and frozen-weight dgrad on Blackwell: round-up power-of-two block scales, codes within half an e2m1
step, and ``Mxfp8FrozenLinear``'s MXFP4 dgrad against a float32 reference."""

import pytest
import torch
import torch.nn as nn

from halo.kernels import mxfp4_mm as mxfp4_module
from halo.kernels.mxfp4_mm import is_mxfp4_codes, mxfp4_mm, quantize_mxfp4_blocked, resolve_mxfp4_dgrad
from halo.kernels.mxfp8_frozen_linear import Mxfp8FrozenLinear, apply_mxfp8_frozen_linear, supports_mxfp8_device


def _require_blackwell_quack() -> None:
    if not torch.cuda.is_available() or not supports_mxfp8_device(torch.device("cuda")):
        pytest.skip("needs a Blackwell GPU")
    pytest.importorskip("quack")


@pytest.mark.parametrize("rows,k", [(300, 160), (128, 6656), (1, 64)])
def test_the_quantizer_rounds_scales_up_and_codes_within_half_a_step(rows, k):
    """Every 32-element block's scale is the smallest power of two putting its largest magnitude at or below 6, and
    every dequantized element sits within half an e2m1 step (at most one scale unit) of its input."""
    _require_blackwell_quack()
    from quack.blockscaled.operand import BlockScaledOperand  # noqa: PLC0415 — optional dependency

    torch.manual_seed(rows + k)
    x = (torch.randn(rows, k, device="cuda") * 10.0).to(torch.bfloat16)
    x[0, :32] = 0.0
    if rows > 1:
        x[1, :32] *= 1e-20
    codes, scales = quantize_mxfp4_blocked(x)
    deq = BlockScaledOperand.from_parts(codes, scales, "mxfp4").dequantize(torch.float32)

    blocks = x.float().reshape(rows, k // 32, 32)
    amax = blocks.abs().amax(-1)
    expected_scale = torch.exp2(torch.ceil(torch.log2((amax / 6.0).clamp(min=2.0**-126))))
    err = (deq.reshape(rows, k // 32, 32) - blocks).abs().amax(-1)
    assert torch.all(err <= expected_scale)
    # The scale is the smallest that fits: half of it would push the block's largest element past 6.
    nonzero = amax > 0
    assert torch.all((amax[nonzero] / (expected_scale[nonzero] / 2)) > 6.0)


def test_the_frozen_dgrad_runs_in_mxfp4_and_tracks_float32():
    """A frozen linear converted with ``fp4_dgrad`` keeps an MXFP4 transposed copy, and its input gradient over 300
    rows stays within MXFP4's error of the float32 one while differing from the MXFP8 path's."""
    _require_blackwell_quack()
    torch.manual_seed(3)
    weight = (torch.randn(2048, 1024, device="cuda") * 0.02).to(torch.bfloat16)
    x = torch.randn(300, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(300, 2048, device="cuda", dtype=torch.bfloat16)
    reference = dy.float() @ weight.float()
    grads = {}
    for fp4 in (False, True):
        parent = nn.Module()
        parent.proj = nn.Linear(1024, 2048, bias=False, device="cuda", dtype=torch.bfloat16)
        parent.proj.weight.data.copy_(weight)
        parent.proj.weight.requires_grad_(False)
        assert apply_mxfp8_frozen_linear(parent, "proj", quantize_forward=False, fp4_dgrad=fp4)
        assert isinstance(parent.proj, Mxfp8FrozenLinear)
        assert is_mxfp4_codes(parent.proj.weight_t_q) == fp4
        (grads[fp4],) = torch.autograd.grad(parent.proj(x), x, dy)
    error = ((grads[True].float() - reference).norm() / reference.norm()).item()
    assert 0.05 < error < 0.25
    assert not torch.equal(grads[True], grads[False])


def test_a_non_finite_block_reaches_the_gradient():
    """A gradient row holding Inf quantizes its block to e8m0's NaN scale, so that row's input gradient is non-finite
    and the step guard sees it, while finite rows stay finite."""
    _require_blackwell_quack()
    from quack.blockscaled.operand import BlockScaledOperand  # noqa: PLC0415 — optional dependency

    torch.manual_seed(4)
    weight = (torch.randn(2048, 1024, device="cuda") * 0.02).to(torch.bfloat16)
    grad = torch.randn(300, 2048, device="cuda", dtype=torch.bfloat16)
    grad[7, 40] = float("inf")
    grad[9, 100] = float("nan")
    codes, scales = quantize_mxfp4_blocked(grad)
    deq = BlockScaledOperand.from_parts(codes, scales, "mxfp4").dequantize(torch.float32)
    assert deq[7, 32:64].isnan().all() and deq[9, 96:128].isnan().all()
    assert deq[7, :32].isfinite().all()

    w_codes, w_scales = quantize_mxfp4_blocked(weight.t().contiguous())
    d_x = mxfp4_mm(grad, w_codes, w_scales, torch.bfloat16)
    assert not d_x[7].isfinite().any() and not d_x[9].isfinite().any()
    finite_rows = torch.ones(300, dtype=torch.bool, device="cuda")
    finite_rows[[7, 9]] = False
    assert d_x[finite_rows].isfinite().all()


def test_the_setting_resolves_against_quack_availability(monkeypatch):
    """0 is off; 1 is on and raises without quack; unset is on with quack and off without it."""
    for available in (True, False):
        monkeypatch.setattr(mxfp4_module, "is_quack_blockscaled_available", lambda available=available: available)
        monkeypatch.setenv("HALO_FP4_FROZEN_DGRAD", "0")
        assert resolve_mxfp4_dgrad() is False
        monkeypatch.delenv("HALO_FP4_FROZEN_DGRAD")
        assert resolve_mxfp4_dgrad() is available
        monkeypatch.setenv("HALO_FP4_FROZEN_DGRAD", "1")
        if available:
            assert resolve_mxfp4_dgrad() is True
        else:
            with pytest.raises(RuntimeError, match="HALO_FP4_FROZEN_DGRAD=1"):
                resolve_mxfp4_dgrad()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
