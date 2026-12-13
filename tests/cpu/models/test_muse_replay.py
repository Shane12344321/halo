#!/usr/bin/env python
"""Muse residual replay against separate frozen projections, including partial spans and both GLU precisions."""

import functools
from collections import Counter
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import MuseGlimmerTextConfig
from transformers.models.muse_glimmer import modeling_muse_glimmer as muse

from halo.kernels import lora_linear
from halo.kernels.lora_replay import pack_lora_mask, restore_lora_mask
from halo.kernels.mxfp4_mm import resolve_mxfp4_dgrad
from halo.kernels.mxfp8_frozen_linear import (
    MXFP8_ATTN_PROJECTIONS,
    MXFP8_MLP_PROJECTIONS,
    apply_mxfp8_projection_set,
)
from halo.models.families import muse_glimmer, muse_replay
from halo.models.families.muse_replay import ReplayPlan, build_muse_replay, resolve_replay_plan
from halo.models.segment_markers import single_row_varlen_kwargs
from tests.common.fake_cuda import CudaLike


def test_budget_preserves_precision_and_prices_the_tape():
    config = MuseGlimmerTextConfig()
    total = int(178.36 * 2**30)
    live = 66 * 10**9
    resolve = functools.partial(resolve_replay_plan, config, total_bytes=total, live_bytes=live)
    medium = resolve(n_tokens=16384, fp8_layers=35)
    long = resolve(n_tokens=32768, fp8_layers=15)
    assert (medium.fp8_layers, medium.retained_pairs) == (35, 52)
    assert len(medium.retained_attention) == 52
    assert long.fp8_layers == 15 and long.retained_pairs >= 15
    assert set(range(3, 52, 4)) <= long.retained_attention
    assert long.payload_bytes + live + (12 << 30) <= total
    tight = resolve(n_tokens=32768, fp8_layers=15, live_bytes=70 * 10**9)
    assert 0 < len(tight.retained_attention) < 13
    assert tight.retained_attention < set(range(3, 52, 4))
    assert resolve(n_tokens=32768, fp8_layers=15, live_bytes=live + (8 << 30)) is None
    assert resolve(n_tokens=4096, fp8_layers=52) is None


def test_spare_capacity_keeps_query_and_gate_in_pairs():
    cfg = MuseGlimmerTextConfig()
    total = int(178.36 * 2**30)
    resolve = functools.partial(resolve_replay_plan, cfg, total_bytes=total, live_bytes=int(49.89 * 2**30))
    medium = resolve(n_tokens=16384, fp8_layers=40)
    cached = resolve(n_tokens=16384, fp8_layers=40, cache_qg=True)
    assert medium.retained_qg == 0 and cached.retained_qg == 52
    assert cached.payload_bytes == medium.payload_bytes + (13 << 30)
    assert cached.retained_pairs == medium.retained_pairs and cached.retained_attention == medium.retained_attention
    limit = total - (12 << 30) - medium.payload_bytes - (3 << 28)
    for budget, expected in ((limit, 3), (limit + 1, 2)):
        plan = resolve(n_tokens=16384, fp8_layers=40, cache_qg=True, live_bytes=budget)
        assert plan.retained_qg == expected
        assert plan.payload_bytes + budget + (12 << 30) <= total
    assert resolve(n_tokens=32768, fp8_layers=18, cache_qg=True) == resolve(n_tokens=32768, fp8_layers=18)


def test_masks_preserve_the_native_forward():
    bits = torch.arange(-32768, 32768, dtype=torch.int16).view(256, 256)
    x = bits.view(torch.bfloat16)
    dropped, keep = torch.ops.aten.native_dropout(x, 0.05, True)
    packed = pack_lora_mask(keep)
    assert packed.numel() * 8 == x.numel()
    mask, out = restore_lora_mask(packed, x, 1 / 0.95)
    assert torch.equal(mask, keep)
    assert torch.equal(out[torch.isfinite(x)].view(torch.int16), dropped[torch.isfinite(x)].view(torch.int16))
    assert torch.equal(out.isnan(), dropped.isnan())
    assert torch.equal(restore_lora_mask(packed, None, 1 / 0.95)[0], keep)


def _layers(count, device):
    config = MuseGlimmerTextConfig(
        hidden_size=128,
        intermediate_size=384,
        num_hidden_layers=count,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        sliding_window=8,
    )
    config._attn_implementation = "eager"
    layers = nn.ModuleList(muse.MuseGlimmerTextDecoderLayer(config, i) for i in range(count))
    targets = r".*\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
    adapters = LoraConfig(r=64, lora_alpha=128, lora_dropout=0.05, target_modules=targets)
    get_peft_model(layers, adapters).to(device=device, dtype=torch.bfloat16)
    fp4 = torch.device(device).type == "cuda" and resolve_mxfp4_dgrad()
    for layer in layers:
        for name, param in layer.named_parameters():
            if "lora_B" in name or "layernorm" in name:
                nn.init.normal_(param, std=0.02)
        attn, mlp = layer.self_attn, layer.mlp
        converted_attn = apply_mxfp8_projection_set(attn, MXFP8_ATTN_PROJECTIONS, min_dim=128)
        converted_mlp = apply_mxfp8_projection_set(mlp, MXFP8_MLP_PROJECTIONS, min_dim=128, fp4_dgrad=fp4)
        assert converted_attn == converted_mlp == (3, 0)
        attn.forward = muse_glimmer._attention_forward.__get__(attn)
        mlp.forward = muse_glimmer._mlp_forward.__get__(mlp)
        layer.input_layernorm.forward = muse_glimmer._centered_rms_norm_forward.__get__(layer.input_layernorm)
    return layers


def test_replay_accepts_one_document_markers_but_not_packing():
    layers = _layers(5, "cpu")
    model = SimpleNamespace(config=layers[0].config)
    model.config._attn_implementation = "flash_attention_4"
    for layer in layers:
        layer._gradient_checkpointing_func = functools.partial(checkpoint, use_reentrant=False)
    ids = torch.arange(16).unsqueeze(0)
    markers = single_row_varlen_kwargs({"input_ids": ids})
    budget = {"n_tokens": ids.numel(), "total_bytes": 32 << 30, "live_bytes": 0}

    def resolve(**changes):
        kwargs = {"use_cache": False, **markers, **changes}
        return muse_glimmer._resolve_decoder_replay(model, layers, (), kwargs, ids, budget, 2)

    assert markers and resolve() is not None
    offsets = torch.tensor([0, 8, 16], dtype=torch.int32)
    assert resolve(cu_seq_lens_q=offsets, cu_seq_lens_k=offsets, max_length_q=8, max_length_k=8) is None
    assert resolve(cu_seq_lens_k=torch.tensor([0, 15], dtype=torch.int32)) is None
    assert resolve(cu_seq_lens_q=None) is None
    assert resolve(max_length_k=15) is None
    assert resolve(position_ids=ids % 8) is None


def test_replay_dispatch_rejects_padding_and_restores_checkpointing_on_failure(monkeypatch):
    layers = _layers(5, "cpu")
    config = layers[0].config
    config._attn_implementation = "flash_attention_4"
    model = SimpleNamespace(
        training=True,
        config=config,
        layers=layers,
        _halo_mxfp8_prepared=True,
        embed_tokens=nn.Embedding(8, 128, dtype=torch.bfloat16),
    )
    for layer in layers:
        layer.gradient_checkpointing = True
        layer._gradient_checkpointing_func = functools.partial(checkpoint, use_reentrant=False)
    ids = torch.zeros(2, 16, dtype=torch.long).as_subclass(CudaLike)
    mask = torch.ones(2, 16, dtype=torch.long)
    observed = []

    def upstream(self, *args, **kwargs):
        observed.append([getattr(layer, "_halo_muse_replay", None) for layer in self.layers])
        raise RuntimeError("injected failure")

    monkeypatch.delenv("HALO_MUSE_REPLAY", raising=False)
    monkeypatch.setattr(muse_glimmer, "UPSTREAM_TEXT_MODEL_FORWARD", upstream)
    monkeypatch.setattr(muse_glimmer, "get_backbone_graph_runner", lambda _: None)
    monkeypatch.setattr(muse_glimmer, "clear_backbone_graph_runner", lambda _: None)
    monkeypatch.setattr(muse_glimmer, "resolve_sac_layer_counts", lambda *a, **k: (0, 2))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=32 << 30))
    for padded in (False, True):
        mask[1, -1] = int(not padded)
        with pytest.raises(RuntimeError, match="injected failure"):
            muse_glimmer._text_model_forward(model, ids, attention_mask=mask, use_cache=False)
        assert all(layer.gradient_checkpointing and not hasattr(layer, "_halo_muse_replay") for layer in layers)
    assert observed[0][0] is not None and len(set(observed[0])) == 1
    assert observed[1] == [None] * len(layers)
    monkeypatch.setenv("HALO_MUSE_REPLAY", "0")
    mask[1, -1] = 1
    with pytest.raises(RuntimeError, match="injected failure"):
        muse_glimmer._text_model_forward(model, ids, attention_mask=mask, use_cache=False)
    assert observed[2] == [None] * len(layers)


def test_silu_down_default_falls_back_cleanly_while_explicit_raises():
    layer = _layers(1, "cpu")[0]
    mlp = layer.mlp
    mlp._halo_silu_down = True
    mlp._halo_silu_down_strict = False
    mlp.act_fn = nn.GELU()
    mlp._halo_glu_combine = None
    x = torch.randn(1, 4, 128, dtype=torch.bfloat16)
    out = muse_glimmer._mlp_forward(mlp, x)
    assert out.shape == x.shape
    mlp._halo_silu_down_strict = True
    with pytest.raises(RuntimeError, match="HALO_MUSE_SILU_DOWN"):
        muse_glimmer._mlp_forward(mlp, x)


def compare_replay(device, batch, seq, count, plan, *, fold=False, flash=False, full=0, fuse_down=False):
    torch.manual_seed(23)
    layers = _layers(count, device)
    x = torch.randn(batch, seq, 128, dtype=torch.bfloat16, device=device, requires_grad=True)
    dy = torch.randn_like(x)
    angles = torch.randn(1, seq, 128, device=device)
    positions = (angles.cos().bfloat16(), angles.sin().bfloat16())
    params = [x, *(p for p in layers.parameters() if p.requires_grad)]
    assert len(params) == 1 + 14 * count
    rng = torch.cuda if x.is_cuda else torch
    markers = {}
    if flash:
        layers[0].config._attn_implementation = "flash_attention_4"
        markers = single_row_varlen_kwargs({"input_ids": torch.zeros(batch, seq, dtype=torch.long)})
        markers = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in markers.items()}

    def run(replay):
        cur = x
        for i, layer in enumerate(layers):
            kept_mlp = i >= count - plan.fp8_layers
            layer._gradient_checkpointing_func = functools.partial(checkpoint, use_reentrant=False)
            setattr(layer.mlp, muse_glimmer.FP8_SAVED_GLU_ATTR, kept_mlp)
            setattr(layer, muse_glimmer.ATTN_ONLY_CKPT_ATTR, replay is None and kept_mlp and i < count - full)
            pe = positions if layer.config.layer_rope_theta[i] else None
            forward = functools.partial(muse_glimmer._decoder_layer_forward, layer, position_embeddings=pe)
            if flash:
                forward = functools.partial(forward, deterministic=True, **markers)
            if replay is not None:
                layer._halo_muse_replay = replay
                cur = forward(cur)
                del layer._halo_muse_replay
            elif kept_mlp:
                cur = forward(cur)
            else:
                cur = layer._gradient_checkpointing_func(forward, cur)
        return cur, torch.autograd.grad(cur, params, dy), rng.get_rng_state()

    initial = rng.get_rng_state()
    ref, expected, final = run(None)
    rng.set_rng_state(initial)
    for layer in layers:
        layer.mlp._halo_silu_down = fuse_down
    replay = build_muse_replay(layers, plan, batch * seq, fold=fold)
    assert replay is not None
    got, actual, after = run(replay)
    assert replay.index == count and replay.anchor is None
    assert torch.equal(got, ref)
    assert torch.equal(after, final)
    for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
        assert torch.isfinite(a).all()
        assert torch.equal(a, b), f"gradient {i}, unequal elements: {(a != b).sum().item()}"


def test_fold_keeps_every_mask_packed_and_combines_sibling_gradients(monkeypatch):
    add = lora_linear._add_dropout_grad_
    counts = Counter()

    def trace(dx, delta, mask, scale, *, previous=None):
        if mask.dtype == torch.uint8:
            counts[previous is not None] += 1
        return add(dx, delta, mask, scale, previous=previous)

    monkeypatch.setattr(lora_linear, "_add_dropout_grad_", trace)
    compare_replay("cpu", 2, 5, 52, ReplayPlan(18, 18, frozenset(range(38)), 0), fold=True)
    assert counts == {False: 52 * 3, True: 52 * 4}


@pytest.mark.parametrize(
    "batch,seq,count,tokens,cache",
    [
        (1, 13, 5, 0, False),
        (2, 9, 6, 0, True),
        (1, 7, 52, 16384, False),
        (2, 5, 52, 32768, False),
        (1, 7, 52, 16384, True),
    ],
)
def test_replay_matches_every_gradient_and_removes_projection_calls(monkeypatch, batch, seq, count, tokens, cache):
    if tokens:
        cfg = MuseGlimmerTextConfig()
        budget = {"n_tokens": tokens, "total_bytes": int(178.36 * 2**30), "live_bytes": 66 * 10**9}
        if cache:
            budget["live_bytes"] = int(49.89 * 2**30)
        full, attention_only = muse_glimmer.resolve_sac_layer_counts(
            cfg, num_layers=count, elem_bytes=2, fp8_saved_glu=True, **budget
        )
        plan = resolve_replay_plan(cfg, fp8_layers=full + attention_only, cache_qg=cache, **budget)
        if cache:
            assert plan.retained_qg == count
    else:
        full = 0
        plan = ReplayPlan(2, 3, frozenset(range(count - 1, -1, -4)), 0, retained_qg=2 if cache else 0)
    calls = Counter()
    baseline = Counter()
    linear = muse_glimmer.fused_lora_linear
    original = lora_linear.frozen_projection
    attend = muse_replay._attend

    def separate(module, *args, **kwargs):
        base = getattr(module, "base_layer", module)
        baseline[base.in_features, base.out_features] += 1
        return linear(module, *args, **kwargs)

    def projection(base, *args):
        calls[base.in_features, base.out_features] += 1
        return original(base, *args)

    def attention(*args):
        calls["attention"] += 1
        return attend(*args)

    monkeypatch.setattr(muse_replay, "frozen_projection", projection)
    monkeypatch.setattr(lora_linear, "frozen_projection", projection)
    monkeypatch.setattr(muse_replay, "_attend", attention)
    monkeypatch.setattr(muse_glimmer, "fused_lora_linear", separate)
    compare_replay("cpu", batch, seq, count, plan, full=full, fold=cache)
    assert baseline[384, 128] == 2 * count - plan.fp8_layers
    assert baseline[512, 128] == 2 * count - full
    assert baseline[128, 256] == 2 * (2 * count - full)
    assert baseline[128, 384] == 2 * (2 * count - plan.fp8_layers)
    assert calls[384, 128] == count
    assert calls[512, 128] == count
    assert calls[128, 256] == 2 * count
    assert calls[128, 384] == 2 * (2 * count - plan.retained_pairs)
    assert calls[128, 512] == 4 * count - 2 * plan.retained_qg
    assert calls["attention"] == 2 * count - len(plan.retained_attention)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
