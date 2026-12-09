#!/usr/bin/env python
"""Unit tests for ``StaticBackboneGraphRunner`` and ``_DecoderStack``: forward/backward parity against
``MuseGlimmerTextModel`` (NoPE + VLM ``inputs_embeds``), 2-microbatch grad accumulation aliasing protection,
PEFT adapter-state invalidation, heterogeneous RoPE guard, and graph pool release on fallback."""

import copy

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model

from halo.models.cuda_graph_backbone import (
    StaticBackboneGraphRunner,
    _DecoderStack,
    _is_standard_sequential_positions,
    _is_standard_unpadded_mask,
    _resolve_graph_state,
    clear_backbone_graph_runner,
    get_backbone_graph_runner,
)
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model


def test_mask_and_position_guards_reject_padding_and_packing():
    assert _is_standard_unpadded_mask(None, 2, 8)
    assert _is_standard_unpadded_mask(torch.ones(2, 8, dtype=torch.long), 2, 8)
    padded = torch.ones(2, 8, dtype=torch.long)
    padded[1, -1] = 0
    assert not _is_standard_unpadded_mask(padded, 2, 8)
    assert not _is_standard_unpadded_mask({"full_attention": torch.ones(1)}, 2, 8)

    dev = torch.device("cpu")
    assert _is_standard_sequential_positions(None, 2, 8, dev)
    assert _is_standard_sequential_positions(torch.arange(8).unsqueeze(0), 2, 8, dev)
    assert _is_standard_sequential_positions(torch.arange(8).unsqueeze(0).expand(2, -1), 2, 8, dev)
    packed = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]])
    assert not _is_standard_sequential_positions(packed, 1, 8, dev)
    shifted = torch.arange(1, 9).unsqueeze(0)
    assert not _is_standard_sequential_positions(shifted, 1, 8, dev)


@pytest.mark.parametrize("use_inputs_embeds", [False, True], ids=["input_ids", "vlm_inputs_embeds"])
def test_decoder_stack_matches_muse_glimmer_text_model_fwd_and_bwd(use_inputs_embeds):
    """``_DecoderStack`` matches ``MuseGlimmerTextModel`` forward and backward across RoPE + NoPE layers."""
    torch.manual_seed(0)
    # On CPU (sdpa), sliding_window >= seq_len makes attention_mask=None match FA2/FA4's native causal windowing.
    ref_cg = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"], overrides={"sliding_window": 16}).float().train()
    ref_tm = ref_cg.model.language_model
    our_tm = copy.deepcopy(ref_tm)

    vocab = ref_tm.config.vocab_size
    ids = torch.randint(0, vocab, (2, 10), generator=torch.Generator().manual_seed(5))
    upstream = torch.randn(2, 10, ref_tm.config.hidden_size, generator=torch.Generator().manual_seed(6))

    if use_inputs_embeds:
        emb_ref = ref_tm.embed_tokens(ids).detach().requires_grad_(True)
        emb_our = emb_ref.detach().clone().requires_grad_(True)
        out_ref = ref_tm(inputs_embeds=emb_ref, use_cache=False).last_hidden_state
        pos = torch.arange(10).unsqueeze(0)
        cos, sin = our_tm.rotary_emb(emb_our, pos)
        has_rope = tuple(bool(t) for t in our_tm.config.layer_rope_theta[: our_tm.config.num_hidden_layers])
        stack = _DecoderStack(our_tm.layers[: our_tm.config.num_hidden_layers], our_tm.norm, has_rope)
        out_our = stack(emb_our, cos, sin)
    else:
        out_ref = ref_tm(input_ids=ids, use_cache=False).last_hidden_state
        emb_our = our_tm.embed_tokens(ids)
        pos = torch.arange(10).unsqueeze(0)
        cos, sin = our_tm.rotary_emb(emb_our, pos)
        has_rope = tuple(bool(t) for t in our_tm.config.layer_rope_theta[: our_tm.config.num_hidden_layers])
        stack = _DecoderStack(our_tm.layers[: our_tm.config.num_hidden_layers], our_tm.norm, has_rope)
        out_our = stack(emb_our, cos, sin)

    torch.testing.assert_close(out_our, out_ref, atol=1e-5, rtol=1e-5)
    (out_ref * upstream).sum().backward()
    (out_our * upstream).sum().backward()
    expected = dict(ref_tm.named_parameters())
    for name, param in our_tm.named_parameters():
        if expected[name].grad is None:
            assert param.grad is None, name
        else:
            assert param.grad is not None, name
            torch.testing.assert_close(param.grad, expected[name].grad, atol=1e-5, rtol=1e-4, msg=name)
    if use_inputs_embeds:
        torch.testing.assert_close(emb_our.grad, emb_ref.grad, atol=1e-5, rtol=1e-4)


def test_detach_aliased_grads_preserves_exact_two_microbatch_grad_accumulation():
    """Simulates ``make_graphed_callables`` static grad aliasing: detaching before microbatch 2 yields ``g1 + g2``
    instead of corrupted ``2 * g2``."""
    p = nn.Parameter(torch.zeros(4, 4))
    static_grad = torch.empty_like(p)
    g1 = torch.full_like(p, 1.5)
    g2 = torch.full_like(p, 2.25)

    runner = StaticBackboneGraphRunner()
    runner._graphed_params = (p,)

    # Microbatch 1: p.grad aliases static_grad.
    static_grad.copy_(g1)
    p.grad = static_grad
    runner._grad_may_alias = True

    # Before microbatch 2 replay, runner detaches aliased grads.
    runner.detach_aliased_grads()
    assert not runner._grad_may_alias

    # Microbatch 2: replay overwrites static_grad in-place with g2, then AccumulateGrad adds static_grad into p.grad.
    static_grad.copy_(g2)
    p.grad.add_(static_grad)
    torch.testing.assert_close(p.grad, g1 + g2)


def test_adapter_state_detects_disable_merge_and_active_switch():
    base = nn.Sequential(nn.Linear(8, 8, bias=False))
    peft_mod = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, target_modules=["0"]))
    layer = peft_mod.base_model.model[0]

    s_default, trainable = _resolve_graph_state([layer])
    assert len(s_default) == 1 and len(trainable) == 2

    layer.enable_adapters(False)
    assert _resolve_graph_state([layer]) is None
    layer.enable_adapters(True)

    layer.merge()
    assert _resolve_graph_state([layer]) is None
    layer.unmerge()
    assert _resolve_graph_state([layer])[0] == s_default


def test_graph_state_matches_modules_and_parameters_walk():
    class Stub(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = nn.Linear(4, 4, bias=False)
            self.inner.weight.requires_grad_(False)
            self.active_adapters = ["x"]

    shared = nn.Linear(4, 4, bias=False)
    seq = nn.Sequential(nn.Linear(4, 4, bias=False), shared, shared, Stub())
    seq.register_module("merged", nn.Identity())
    model = get_peft_model(
        nn.Sequential(nn.Linear(8, 8, bias=False), nn.ReLU(), nn.Linear(8, 8, bias=False)),
        LoraConfig(r=2, lora_alpha=4, target_modules=["0", "2"]),
    )
    roots = (*model.base_model.model, seq[3])

    def reference(modules):
        state = []
        for root in modules:
            for mod in root.modules():
                if getattr(mod, "disable_adapters", False) or getattr(mod, "merged", False):
                    return None
                active = getattr(mod, "active_adapters", None)
                if active is not None:
                    state.append((id(mod), tuple(active)))
        params = tuple(p for mod in modules for p in mod.parameters() if p.requires_grad)
        return tuple(state), params

    assert _resolve_graph_state(roots) == reference(roots)
    assert reference([seq]) is None and _resolve_graph_state([seq]) is None
    seq._modules.pop("merged")
    state, params = _resolve_graph_state([seq])
    assert (state, params) == reference([seq])
    assert len(params) == 2  # the twice-registered shared linear counts once; the stub's frozen weight never


def test_runner_clears_graph_on_fallback_and_heterogeneous_rope_theta():
    m = nn.Module()
    m.config = type(
        "Cfg",
        (),
        {"_attn_implementation": "flash_attention_4", "layer_rope_theta": [500000.0, 10000.0]},
    )()
    m.norm = nn.Identity()

    r = get_backbone_graph_runner(m)
    assert r is get_backbone_graph_runner(m)
    r._graphed_key = ("dummy",)
    r._graphed_fn = lambda *a: None

    # Heterogeneous non-zero layer_rope_theta triggers fallback and clears the graph.
    out = r.try_forward(
        m,
        [nn.Identity(), nn.Identity()],
        input_ids=torch.zeros(1, 8, dtype=torch.long),
        inputs_embeds=None,
        attention_mask=None,
        position_ids=None,
        est_activation_bytes=1024,
        extra_kwargs={},
    )
    assert out is None
    assert r._graphed_fn is None and r._graphed_key is None

    r._graphed_fn = lambda *a: None
    clear_backbone_graph_runner(m)
    assert r._graphed_fn is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
