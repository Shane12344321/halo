"""Parity and fallback tests for the fused PEFT LoRA linear fast path."""

import copy

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear as LoraLinear

from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.lora_linear import UPSTREAM_LORA_LINEAR_FORWARD, apply_lora_linear_patches


def _restore_upstream_lora():
    patch_layer_forward(LoraLinear, UPSTREAM_LORA_LINEAR_FORWARD)


def _build_lora_linear(
    *,
    in_features: int = 32,
    out_features: int = 48,
    bias: bool = False,
    dropout: float = 0.0,
    dtype: torch.dtype = torch.float32,
) -> LoraLinear:
    torch.manual_seed(0)
    base = nn.Linear(in_features, out_features, bias=bias, dtype=dtype)
    base.weight.requires_grad_(False)
    if base.bias is not None:
        base.bias.requires_grad_(False)
    cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=dropout)
    layer = LoraLinear(base, "default", cfg, r=8, lora_alpha=16, lora_dropout=dropout).to(dtype)
    nn.init.normal_(layer.lora_B["default"].weight, std=0.1)
    return layer


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("zeroed_dropout", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_lora_linear_matches_upstream(bias: bool, zeroed_dropout: bool, dtype: torch.dtype):
    layer_ref = _build_lora_linear(bias=bias, dropout=0.05 if zeroed_dropout else 0.0, dtype=dtype)
    if zeroed_dropout:
        layer_ref.lora_dropout["default"].p = 0.0
    layer_opt = copy.deepcopy(layer_ref)

    torch.manual_seed(1)
    x_ref = torch.randn(2, 5, 32, dtype=dtype, requires_grad=True)
    x_opt = x_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn(2, 5, 48, dtype=dtype)

    try:
        _restore_upstream_lora()
        out_ref = layer_ref(x_ref)
        out_ref.backward(grad_out)

        apply_lora_linear_patches()
        apply_lora_linear_patches()
        out_opt = layer_opt(x_opt)
        out_opt.backward(grad_out)

        atol = 1e-5 if dtype == torch.float32 else 2e-2
        torch.testing.assert_close(out_opt, out_ref, atol=atol, rtol=atol)
        torch.testing.assert_close(x_opt.grad, x_ref.grad, atol=atol, rtol=atol)
        torch.testing.assert_close(
            layer_opt.lora_A["default"].weight.grad, layer_ref.lora_A["default"].weight.grad, atol=atol, rtol=atol
        )
        torch.testing.assert_close(
            layer_opt.lora_B["default"].weight.grad, layer_ref.lora_B["default"].weight.grad, atol=atol, rtol=atol
        )
    finally:
        _restore_upstream_lora()


def test_nonzero_dropout_falls_back_to_upstream():
    layer = _build_lora_linear(dropout=0.5, dtype=torch.float32)
    layer.train()
    x = torch.randn(4, 16, 32)
    try:
        apply_lora_linear_patches()
        torch.manual_seed(42)
        out1 = layer(x)
        torch.manual_seed(43)
        out2 = layer(x)
        assert not torch.equal(out1, out2)
    finally:
        _restore_upstream_lora()


def test_peft_state_dict_keys_unchanged():
    class _Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(16, 16, bias=False)

        def forward(self, x):
            return self.proj(x)

    try:
        apply_lora_linear_patches()
        model = get_peft_model(_Toy(), LoraConfig(r=4, lora_alpha=8, target_modules=["proj"]))
        keys = set(model.state_dict().keys())
        assert "base_model.model.proj.lora_A.default.weight" in keys
        assert "base_model.model.proj.lora_B.default.weight" in keys
    finally:
        _restore_upstream_lora()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
