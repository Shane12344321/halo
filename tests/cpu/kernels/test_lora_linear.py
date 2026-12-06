#!/usr/bin/env python
"""Forward and backward mathematical parity of ``fused_lora_linear``, ``fused_sigmoid_mul``, and the patched
``MuseGlimmerTextMLP`` / ``MuseGlimmerTextAttention`` forwards with PEFT LoRA adapters."""

import copy

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model

from halo.kernels.lora_linear import fused_lora_linear, fused_sigmoid_mul
from halo.model_loading.model_preparation import apply_family_patches
from halo.models.families.muse_glimmer import (
    UPSTREAM_TEXT_ATTENTION_FORWARD,
    UPSTREAM_TEXT_MLP_FORWARD,
    apply_muse_glimmer_patches,
)
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model


def _make_peft_linear(in_features: int, out_features: int, *, r: int, alpha: int, dropout: float, dtype: torch.dtype):
    torch.manual_seed(13)
    wrapper = nn.Sequential(nn.Linear(in_features, out_features, bias=False, dtype=dtype))
    config = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=["0"])
    peft_mod = get_peft_model(wrapper, config)
    lora_layer = peft_mod.base_model.model[0]
    # Initialize lora_B non-zero so both forward output and lora_A gradient are non-trivial.
    with torch.no_grad():
        lora_layer.lora_B["default"].weight.copy_(
            torch.randn_like(lora_layer.lora_B["default"].weight) * 0.1
        )
    return lora_layer


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("dropout", [0.0, 0.05], ids=["nodrop", "drop05"])
@pytest.mark.parametrize("training", [True, False], ids=["train", "eval"])
def test_fused_lora_linear_matches_peft_forward_and_backward(dtype, dropout, training):
    ref_layer = _make_peft_linear(32, 48, r=8, alpha=16, dropout=dropout, dtype=dtype)
    ref_layer.train(training)
    our_layer = copy.deepcopy(ref_layer)

    torch.manual_seed(29)
    x_ref = torch.randn(2, 7, 32, dtype=dtype, requires_grad=True)
    x_ours = x_ref.detach().clone().requires_grad_(True)
    upstream = torch.randn(2, 7, 48, dtype=dtype)

    # Identical RNG state ensures dropout masks match bit-for-bit.
    rng = torch.get_rng_state()
    y_ref = ref_layer(x_ref)
    torch.set_rng_state(rng)
    y_ours = fused_lora_linear(our_layer, x_ours)

    atol = 1e-5 if dtype == torch.float32 else 2e-2
    rtol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(y_ours, y_ref, atol=atol, rtol=rtol)

    y_ref.backward(upstream)
    y_ours.backward(upstream)
    torch.testing.assert_close(x_ours.grad, x_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(
        our_layer.lora_A["default"].weight.grad, ref_layer.lora_A["default"].weight.grad, atol=atol, rtol=rtol
    )
    torch.testing.assert_close(
        our_layer.lora_B["default"].weight.grad, ref_layer.lora_B["default"].weight.grad, atol=atol, rtol=rtol
    )
    assert our_layer.base_layer.weight.grad is None


def test_fused_lora_linear_falls_back_cleanly_for_disabled_and_merged_adapters():
    layer = _make_peft_linear(16, 24, r=4, alpha=8, dropout=0.0, dtype=torch.float32)
    x = torch.randn(2, 5, 16)
    layer.disable_adapters = True
    torch.testing.assert_close(fused_lora_linear(layer, x), layer(x))
    layer.disable_adapters = False
    layer.merge()
    torch.testing.assert_close(fused_lora_linear(layer, x), layer(x))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_fused_sigmoid_mul_matches_eager(dtype):
    torch.manual_seed(5)
    x_ref = torch.randn(2, 9, 32, dtype=dtype, requires_grad=True)
    g_ref = torch.randn(2, 9, 32, dtype=dtype, requires_grad=True)
    x_ours = x_ref.detach().clone().requires_grad_(True)
    g_ours = g_ref.detach().clone().requires_grad_(True)
    upstream = torch.randn(2, 9, 32, dtype=dtype)

    y_ref = x_ref * torch.sigmoid(g_ref)
    y_ours = fused_sigmoid_mul(x_ours, g_ours)
    torch.testing.assert_close(y_ours, y_ref)

    y_ref.backward(upstream)
    y_ours.backward(upstream)
    torch.testing.assert_close(x_ours.grad, x_ref.grad)
    torch.testing.assert_close(g_ours.grad, g_ref.grad)


def test_patched_muse_glimmer_lora_matches_upstream_and_preserves_adapter_keys():
    """End-to-end MuseGlimmer LoRA forward/backward matches upstream MLP/Attention and keeps exact PEFT keys."""
    torch.manual_seed(0)
    base = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).float().train()
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
    )
    peft_ref = get_peft_model(copy.deepcopy(base), lora_cfg)
    with torch.no_grad():
        for name, param in peft_ref.named_parameters():
            if ".lora_B." in name:
                param.copy_(torch.randn_like(param) * 0.05)
    peft_ours = copy.deepcopy(peft_ref)

    vocab = base.config.text_config.vocab_size
    input_ids = torch.randint(0, vocab, (2, 10), generator=torch.Generator().manual_seed(17))
    labels = input_ids.clone()
    labels[:, :3] = -100

    # Reference with upstream MLP/Attention forwards explicitly bound on instances.
    for module in peft_ref.modules():
        if type(module).__name__ == "MuseGlimmerTextMLP":
            module.forward = UPSTREAM_TEXT_MLP_FORWARD.__get__(module, type(module))
        elif type(module).__name__ == "MuseGlimmerTextAttention":
            module.forward = UPSTREAM_TEXT_ATTENTION_FORWARD.__get__(module, type(module))

    assert apply_family_patches(peft_ours.config, "sdpa") == "sdpa"
    apply_muse_glimmer_patches()

    assert [n for n, _ in peft_ours.named_parameters()] == [n for n, _ in peft_ref.named_parameters()]

    out_ref = peft_ref(input_ids=input_ids, labels=labels, use_cache=False)
    out_ours = peft_ours(input_ids=input_ids, labels=labels, use_cache=False)
    torch.testing.assert_close(out_ours.loss, out_ref.loss, atol=1e-5, rtol=1e-5)

    out_ref.loss.backward()
    out_ours.loss.backward()
    expected = dict(peft_ref.named_parameters())
    for name, param in peft_ours.named_parameters():
        if expected[name].grad is None:
            assert param.grad is None, name
        else:
            assert param.grad is not None, name
            torch.testing.assert_close(param.grad, expected[name].grad, atol=1e-5, rtol=1e-4, msg=name)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
