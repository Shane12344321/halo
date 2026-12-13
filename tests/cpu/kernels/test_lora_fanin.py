"""Branch order, gradients and dropout stream of grouped frozen projections against separate linears."""

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch import nn

from halo.kernels import lora_linear
from halo.kernels.mxfp8_frozen_linear import Mxfp8FrozenLinear


def _projections(attention):
    widths = (256, 384, 256) if attention else (384, 384)
    model = nn.Sequential(*(nn.Linear(128, n, bias=False) for n in widths))
    config = LoraConfig(r=64, lora_alpha=128, lora_dropout=0.05, target_modules=[str(i) for i in range(len(model))])
    get_peft_model(model, config).bfloat16()
    for i, layer in enumerate(model):
        nn.init.normal_(layer.lora_B.default.weight, std=0.1)
        if not attention or i == 1:
            layer.base_layer = Mxfp8FrozenLinear.from_linear(layer.base_layer, quantize_forward=True)
    gate = None
    if attention:
        base = nn.Linear(128, 384, bias=False, dtype=torch.bfloat16).requires_grad_(False)
        gate = Mxfp8FrozenLinear.from_linear(base, quantize_forward=True)
    return model, gate


def _reference_fanin(base0, base1, branches, scale, kv=None):
    def branch(i, base):
        ds, a, keep = branches[i]
        return base + torch.ops.aten.native_dropout_backward(ds @ a, keep, scale)

    if kv is None:
        return branch(1, base0) + branch(0, base1)
    dk, wk, dv, wv = kv
    return base0 + branch(2, dk @ wk) + branch(1, base1) + branch(0, dv @ wv)


@pytest.mark.parametrize("attention", [True, False])
@pytest.mark.parametrize(
    "mode,partial", [("tile", False), ("separate", False), ("tile", True), ("fold", False), ("fold", True)]
)
def test_projection_group_matches_autograd(monkeypatch, attention, mode, partial):
    fuse = mode == "tile"
    torch.manual_seed(43)
    layers, gate = _projections(attention)
    x = torch.randn((2, 17, 128), dtype=torch.bfloat16, requires_grad=True)
    params = [x, *(p for p in layers.parameters() if p.requires_grad)]
    parts = lora_linear.resolve_lora_group(layers, x, attention=attention)
    state = torch.get_rng_state()
    ref = [lora_linear.fused_lora_linear(layer, x) for layer in layers]
    if attention:
        ref.append(gate(x))
    after = torch.get_rng_state()
    upstream = [torch.randn_like(y) for y in ref]
    start = int(partial)
    want = torch.autograd.grad(ref[start:], params, upstream[start:], allow_unused=True)
    calls = []

    def combine(*args):
        calls.append(True)
        return _reference_fanin(*args)

    monkeypatch.setattr(lora_linear, "lora_fanin", combine)
    torch.set_rng_state(state)
    out = lora_linear.project_lora_group(x, parts, gate=gate, fuse=fuse, fold=mode == "fold")
    got = torch.autograd.grad(out[start:], params, upstream[start:], allow_unused=True)
    assert len(calls) == int(fuse and not partial)
    assert torch.equal(after, torch.get_rng_state())
    for actual, expected in zip((*out, *got), (*ref, *want), strict=True):
        assert actual is expected if expected is None else torch.equal(actual, expected)


def test_group_refuses_hooked_or_nonuniform_dropout():
    layers, gate = _projections(True)
    x = torch.ones(2, 128, dtype=torch.bfloat16)
    assert lora_linear.resolve_lora_group(layers, x, attention=True)
    hook = layers[1].lora_A.default.register_forward_hook(lambda *_: None)
    assert lora_linear.resolve_lora_group(layers, x, attention=True) is None
    hook.remove()
    layers[0].lora_dropout.default.p = 0.1
    assert lora_linear.resolve_lora_group(layers, x, attention=True) is None
    gate.register_forward_pre_hook(lambda *_: None)
    assert not lora_linear.supports_lora_gate(gate)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
