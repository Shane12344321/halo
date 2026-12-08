"""CPU unit tests for MXFP8 frozen-base linear quantization, blocked scale layout, LoRA integration, and state_dict."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from halo.kernels.lora_linear import fused_lora_linear
from halo.kernels.mxfp8_frozen_linear import (
    E4M3_MAX,
    Mxfp8FrozenLinear,
    apply_mxfp8_frozen_linear,
    dequantize_mxfp8_blocked,
    from_blocked_scales,
    quantize_mxfp8_blocked,
    to_blocked_scales,
)


class _StubLoraLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int = 8, dropout_p: float = 0.05) -> None:
        super().__init__()
        self.base_layer = nn.Linear(in_features, out_features, bias=False, dtype=torch.bfloat16)
        self.base_layer.weight.requires_grad_(False)
        self.active_adapters = ["default"]
        self.disable_adapters = False
        self.merged = False
        self.fan_in_fan_out = False
        self.lora_A = nn.ModuleDict({"default": nn.Linear(in_features, rank, bias=False, dtype=torch.bfloat16)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(rank, out_features, bias=False, dtype=torch.bfloat16)})
        nn.init.normal_(self.lora_B["default"].weight, std=0.02)
        self.lora_dropout = nn.ModuleDict({"default": nn.Dropout(p=dropout_p) if dropout_p > 0 else nn.Identity()})
        self.scaling = {"default": 2.0}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        if not self.disable_adapters:
            out = out + self.scaling["default"] * self.lora_B["default"](
                self.lora_A["default"](self.lora_dropout["default"](x))
            )
        return out


def test_blocked_scales_roundtrip_all_shapes() -> None:
    for rows, cols in ((32, 4), (128, 4), (130, 6), (257, 13)):
        scales = torch.randint(1, 250, (rows, cols), dtype=torch.uint8)
        blocked = to_blocked_scales(scales)
        restored = from_blocked_scales(blocked, rows, cols)
        assert torch.equal(restored, scales)


def test_quantize_mxfp8_round_up_never_saturates() -> None:
    torch.manual_seed(0)
    x = (torch.randn(130, 128, dtype=torch.bfloat16) * 5.0).contiguous()
    x[0, 0] = 450.0  # forces round-up scale so max element stays strictly <= E4M3_MAX
    q, scales = quantize_mxfp8_blocked(x)
    assert q.dtype == torch.float8_e4m3fn
    assert scales.dtype == torch.float8_e8m0fnu
    assert float(q.float().abs().max()) <= E4M3_MAX
    dq = dequantize_mxfp8_blocked(q, scales, out_dtype=torch.bfloat16)
    rel_err = float((dq.float() - x.float()).norm() / x.float().norm())
    assert 0.005 < rel_err < 0.05


def test_mxfp8_frozen_linear_fwd_dgrad_and_state_dict() -> None:
    torch.manual_seed(1)
    lin = nn.Linear(128, 96, bias=False, dtype=torch.bfloat16)
    lin.weight.requires_grad_(False)
    ref_w = lin.weight.detach().clone()

    for quantize_forward in (True, False):
        m = Mxfp8FrozenLinear.from_linear(lin, quantize_forward=quantize_forward)
        if quantize_forward:
            assert "weight" not in m._parameters
        else:
            assert "weight" in m._parameters

        sd = m.state_dict()
        assert list(sd.keys()) == ["weight"]
        assert sd["weight"].shape == ref_w.shape
        assert sd["weight"].dtype == torch.bfloat16

        x = torch.randn(2, 16, 128, dtype=torch.bfloat16, requires_grad=True)
        y = m(x)
        y.sum().backward()
        ref_y = x.detach() @ ref_w.t()
        rel_y = float((y.detach().float() - ref_y.float()).norm() / ref_y.float().norm())
        if quantize_forward:
            assert rel_y < 0.06
        else:
            assert rel_y == 0.0
        assert x.grad is not None and x.grad.shape == x.shape


def test_fused_lora_linear_over_mxfp8_with_and_without_dropout() -> None:
    torch.manual_seed(2)
    for dropout_p in (0.0, 0.05):
        for quantize_forward in (True, False):
            parent = nn.Module()
            parent.proj = _StubLoraLinear(128, 96, rank=8, dropout_p=dropout_p)
            converted = apply_mxfp8_frozen_linear(parent, "proj", quantize_forward=quantize_forward, min_dim=64)
            assert converted is True
            assert isinstance(parent.proj.base_layer, Mxfp8FrozenLinear)
            # Idempotent on second call.
            assert apply_mxfp8_frozen_linear(parent, "proj", quantize_forward=quantize_forward, min_dim=64) is False

            x = torch.randn(2, 16, 128, dtype=torch.bfloat16, requires_grad=True)
            x_mxfp8 = quantize_mxfp8_blocked(x.reshape(-1, 128)) if quantize_forward else None
            y = fused_lora_linear(parent.proj, x, x_mxfp8=x_mxfp8)
            y.pow(2).mean().backward()

            assert x.grad is not None and torch.isfinite(x.grad).all()
            assert parent.proj.lora_A["default"].weight.grad is not None
            assert parent.proj.lora_B["default"].weight.grad is not None
            assert torch.isfinite(parent.proj.lora_A["default"].weight.grad).all()
            assert torch.isfinite(parent.proj.lora_B["default"].weight.grad).all()

            # Eval / disabled-adapter fallback still works cleanly.
            parent.proj.disable_adapters = True
            with torch.no_grad():
                y_eval = fused_lora_linear(parent.proj, x.detach())
            assert y_eval.shape == y.shape and torch.isfinite(y_eval).all()


def test_apply_mxfp8_respects_min_dim_and_trainable_guard() -> None:
    parent = nn.Module()
    parent.small = _StubLoraLinear(128, 64, rank=8)
    assert apply_mxfp8_frozen_linear(parent, "small", quantize_forward=True, min_dim=128) is False
    assert isinstance(parent.small.base_layer, nn.Linear)

    parent.trainable = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
    parent.trainable.weight.requires_grad_(True)
    assert apply_mxfp8_frozen_linear(parent, "trainable", quantize_forward=True, min_dim=64) is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
