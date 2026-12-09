#!/usr/bin/env python
"""Where Muse Glimmer's text model turns on the SwiGLU that saves MXFP8 copies of its inputs: only on a step whose
BF16 activations would leave layers checkpointed, only on the layers that keep their activations, and with the SAC
budget sized for the smaller GLU."""

import functools
import types

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from transformers import MuseGlimmerTextConfig
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.fused_glu_fp8 import FP8_SAVED_BYTES_PER_ELEMENT
from halo.models.families import muse_glimmer
from halo.models.families.muse_glimmer import (
    ATTN_ONLY_CKPT_ATTR,
    FP8_SAVED_GLU_ATTR,
    resolve_sac_layer_counts,
)
from tests.common.fake_cuda import CudaLike
from tests.common.models import TINY_MUSE_GLIMMER_TEXT_CONFIG

GIB = 1 << 30
GLIMMER_30B_CFG = types.SimpleNamespace(
    hidden_size=6656, intermediate_size=19968, num_attention_heads=32, num_key_value_heads=2, head_dim=128
)
B200_BYTES = int(178.36 * GIB)
TOKENS = 16


def _counts(config, *, fp8: bool, total: int, live: int = 0, tokens: int = TOKENS) -> tuple[int, int]:
    return resolve_sac_layer_counts(
        config,
        num_layers=config.num_hidden_layers if hasattr(config, "num_hidden_layers") else 52,
        n_tokens=tokens,
        elem_bytes=2,
        total_bytes=total,
        live_bytes=live,
        fp8_saved_glu=fp8,
    )


def test_the_budget_charges_the_glu_its_mxfp8_bytes():
    """Each MLP token-layer sheds the GLU's two BF16 inputs (4 bytes per element) for 1 + 1/32 bytes each."""
    mlp, attn = muse_glimmer._estimate_layer_activation_bytes_per_token(GLIMMER_30B_CFG, 2)
    mlp_fp8, attn_fp8 = muse_glimmer._estimate_layer_activation_bytes_per_token(GLIMMER_30B_CFG, 2, fp8_saved_glu=True)
    glu_elems = 2 * GLIMMER_30B_CFG.intermediate_size
    assert attn_fp8 == attn
    assert mlp - mlp_fp8 == glu_elems * 2 - glu_elems * FP8_SAVED_BYTES_PER_ELEMENT == 38_688


@pytest.mark.parametrize(
    ("tokens", "trunk", "fp8"),
    [(4096, (52, 0), (52, 0)), (16384, (0, 28), (0, 35)), (32768, (0, 12), (1, 14))],
)
def test_the_30b_row_keeps_more_layers_at_16k_and_32k_and_the_same_at_4k(tokens, trunk, fp8):
    """One B200 with 66 GB live, as in the Q099 sizing: (uncheckpointed, attention-only) layers of 52."""
    assert _counts(GLIMMER_30B_CFG, fp8=False, total=B200_BYTES, live=66 * 10**9, tokens=tokens) == trunk
    assert _counts(GLIMMER_30B_CFG, fp8=True, total=B200_BYTES, live=66 * 10**9, tokens=tokens) == fp8


def _tiny_text_model() -> modeling_muse_glimmer.MuseGlimmerTextModel:
    torch.manual_seed(0)
    model = modeling_muse_glimmer.MuseGlimmerTextModel(MuseGlimmerTextConfig(**TINY_MUSE_GLIMMER_TEXT_CONFIG))
    model = model.to(torch.bfloat16).train()
    model._halo_mxfp8_prepared = True
    for layer in model.layers:
        layer.gradient_checkpointing = True
        layer._gradient_checkpointing_func = functools.partial(checkpoint, use_reentrant=False)
    return model


def _total_for(config, *, kept_mlp: float) -> int:
    """A device size whose budget, past the 6 GiB reserve, holds ``kept_mlp`` BF16 MLP token-layers."""
    mlp, _ = muse_glimmer._estimate_layer_activation_bytes_per_token(config, 2)
    return int((6 * GIB + kept_mlp * TOKENS * mlp) / 0.88) + 1


def _run(model, monkeypatch, total: int) -> list[tuple[bool, bool, bool]]:
    """One training forward with CUDA's reads stubbed; per layer, as the upstream forward sees it:
    (checkpointed, attention-only, FP8-saved GLU)."""
    seen = []

    def upstream(self, *args, **kwargs):
        seen.extend(
            (
                layer.gradient_checkpointing,
                getattr(layer, ATTN_ONLY_CKPT_ATTR, False),
                getattr(layer.mlp, FP8_SAVED_GLU_ATTR, False),
            )
            for layer in self.layers
        )
        return "upstream"

    runner = types.SimpleNamespace(has_graph=False, try_forward=lambda *a, **k: None)
    monkeypatch.setattr(muse_glimmer, "UPSTREAM_TEXT_MODEL_FORWARD", upstream)
    monkeypatch.setattr(muse_glimmer, "get_backbone_graph_runner", lambda model: runner)
    monkeypatch.setattr(muse_glimmer, "clear_backbone_graph_runner", lambda model: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device=None: types.SimpleNamespace(total_memory=total)
    )
    input_ids = torch.zeros((1, TOKENS), dtype=torch.long).as_subclass(CudaLike)
    with torch.enable_grad():
        assert muse_glimmer._text_model_forward(model, input_ids) == "upstream"
    assert not any(getattr(layer.mlp, FP8_SAVED_GLU_ATTR, False) for layer in model.layers), "flags left set"
    return seen


def test_a_step_whose_bf16_activations_fit_stays_bf16(monkeypatch):
    model = _tiny_text_model()
    layers = len(model.layers)
    total = _total_for(model.config, kept_mlp=4 * layers)
    assert _counts(model.config, fp8=False, total=total)[0] == layers
    assert [fp8 for *_, fp8 in _run(model, monkeypatch, total)] == [False] * layers


def test_a_tight_step_quantizes_exactly_the_layers_that_keep_their_activations(monkeypatch):
    model = _tiny_text_model()
    layers = len(model.layers)
    total = _total_for(model.config, kept_mlp=layers / 2 + 0.7)
    trunk, fp8 = _counts(model.config, fp8=False, total=total), _counts(model.config, fp8=True, total=total)
    assert trunk[0] < layers and sum(fp8) > sum(trunk), "the budget does not exercise the FP8 sizing"
    seen = _run(model, monkeypatch, total)
    kept = sum(fp8)
    assert [fp8 for *_, fp8 in seen] == [False] * (layers - kept) + [True] * kept
    assert [ckpt for ckpt, *_ in seen] == [True] * (layers - kept) + [False] * kept
    assert sum(attn_only for _, attn_only, _ in seen) == fp8[1]


def test_an_activation_the_kernel_does_not_compute_stays_bf16(monkeypatch):
    model = _tiny_text_model()
    for layer in model.layers:
        layer.mlp.act_fn = nn.GELU()
    total = _total_for(model.config, kept_mlp=len(model.layers) / 2)
    assert not any(fp8 for *_, fp8 in _run(model, monkeypatch, total))


def test_the_mlp_runs_the_fp8_saved_glu_only_while_flagged(monkeypatch):
    model = _tiny_text_model()
    mlp = model.layers[0].mlp
    calls = []
    monkeypatch.setattr(muse_glimmer, "silu_mul_fp8_saved", lambda gate, up: calls.append(gate.shape) or gate * up)
    x = torch.randn(1, TOKENS, model.config.hidden_size, dtype=torch.bfloat16)
    muse_glimmer._mlp_forward(mlp, x)
    assert calls == []
    setattr(mlp, FP8_SAVED_GLU_ATTR, True)
    muse_glimmer._mlp_forward(mlp, x)
    assert calls == [torch.Size([1, TOKENS, model.config.intermediate_size])]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
