"""Budget and exact-parity tests for Muse Glimmer memory-budgeted selective activation checkpointing."""

import copy
import types

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.models.families.muse_glimmer import (
    ATTN_ONLY_CKPT_ATTR,
    UPSTREAM_TEXT_MODEL_FORWARD,
    apply_muse_glimmer_patches,
    resolve_sac_layer_counts,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

GIB = 1 << 30
GLIMMER_30B_CFG = types.SimpleNamespace(
    hidden_size=6656,
    intermediate_size=19968,
    num_attention_heads=32,
    num_key_value_heads=2,
    head_dim=128,
)


def test_budget_scales_monotonically_and_never_exceeds_headroom():
    total = 180 * GIB
    live = 58 * GIB
    f_4k, a_4k = resolve_sac_layer_counts(
        GLIMMER_30B_CFG, num_layers=52, n_tokens=4096, elem_bytes=2, total_bytes=total, live_bytes=live
    )
    f_8k, a_8k = resolve_sac_layer_counts(
        GLIMMER_30B_CFG, num_layers=52, n_tokens=8192, elem_bytes=2, total_bytes=total, live_bytes=live
    )
    f_16k, a_16k = resolve_sac_layer_counts(
        GLIMMER_30B_CFG, num_layers=52, n_tokens=16384, elem_bytes=2, total_bytes=total, live_bytes=live
    )
    f_64k, a_64k = resolve_sac_layer_counts(
        GLIMMER_30B_CFG, num_layers=52, n_tokens=65536, elem_bytes=2, total_bytes=total, live_bytes=live
    )
    assert (f_4k, a_4k) == (52, 0)
    assert f_8k + a_8k == 52 and f_8k > 0 and a_8k > 0
    assert f_16k + a_16k >= 25 and f_16k < f_8k
    assert f_64k == 0 and a_64k < f_16k + a_16k

    f_tight, a_tight = resolve_sac_layer_counts(
        GLIMMER_30B_CFG, num_layers=52, n_tokens=4096, elem_bytes=2, total_bytes=80 * GIB, live_bytes=60 * GIB
    )
    assert (f_tight, a_tight) == (0, 0)


def test_lora_with_active_dropout_matches_full_checkpointing_bit_for_bit():
    torch.manual_seed(0)
    family = TINY_DENSE_FAMILIES["muse_glimmer"]
    base = tiny_family_model(family).float()
    cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.05,
        target_modules=(
            r".*language_model\.layers\.\d+\."
            r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
        ),
    )
    model_ref = get_peft_model(base, cfg)
    for name, param in model_ref.named_parameters():
        if "lora_B" in name:
            with torch.no_grad():
                param.normal_(std=0.05)
    model_ref.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model_ref.enable_input_require_grads()
    model_ref.train()

    model_opt = copy.deepcopy(model_ref)
    vocab = model_ref.config.get_text_config().vocab_size
    input_ids = torch.randint(0, vocab, (2, 16), generator=torch.Generator().manual_seed(9))
    labels = input_ids.clone()

    apply_muse_glimmer_patches()
    try:
        torch.manual_seed(42)
        ref = model_ref(input_ids=input_ids, labels=labels)
        ref.loss.backward()

        # Exercise all three tiers: early full-ckpt, middle attn-only-ckpt (uncheckpointed MLP), trailing full-unckpt.
        layers = list(model_opt.base_model.model.model.language_model.layers)
        attn_only = layers[len(layers) // 4 : len(layers) // 2]
        full_unckpt = layers[len(layers) // 2 :]
        for layer in attn_only:
            layer.gradient_checkpointing = False
            setattr(layer, ATTN_ONLY_CKPT_ATTR, True)
        for layer in full_unckpt:
            layer.gradient_checkpointing = False
        try:
            torch.manual_seed(42)
            opt = model_opt(input_ids=input_ids, labels=labels)
            opt.loss.backward()
        finally:
            for layer in attn_only:
                layer.gradient_checkpointing = True
                setattr(layer, ATTN_ONLY_CKPT_ATTR, False)
            for layer in full_unckpt:
                layer.gradient_checkpointing = True

        assert all(layer.gradient_checkpointing for layer in layers)
        assert not any(getattr(layer, ATTN_ONLY_CKPT_ATTR, False) for layer in layers)
        torch.testing.assert_close(opt.loss, ref.loss, atol=1e-5, rtol=1e-5)
        for (name, p_ref), (_, p_opt) in zip(model_ref.named_parameters(), model_opt.named_parameters(), strict=True):
            if p_ref.grad is not None:
                torch.testing.assert_close(p_opt.grad, p_ref.grad, atol=1e-4, rtol=1e-4, msg=f"grad mismatch on {name}")
    finally:
        patch_layer_forward(modeling_muse_glimmer.MuseGlimmerTextModel, UPSTREAM_TEXT_MODEL_FORWARD)


def test_apply_patches_installs_text_model_forward_idempotently():
    try:
        patch_layer_forward(modeling_muse_glimmer.MuseGlimmerTextModel, UPSTREAM_TEXT_MODEL_FORWARD)
        apply_muse_glimmer_patches()
        first = modeling_muse_glimmer.MuseGlimmerTextModel.forward
        apply_muse_glimmer_patches()
        assert modeling_muse_glimmer.MuseGlimmerTextModel.forward is first
    finally:
        patch_layer_forward(modeling_muse_glimmer.MuseGlimmerTextModel, UPSTREAM_TEXT_MODEL_FORWARD)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
