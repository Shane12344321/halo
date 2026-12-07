#!/usr/bin/env python
"""Unit tests for ``StaticBackboneGraphRunner`` guards: padded masks, packed positions, hooks, and non-flash
backends all fall back cleanly to eager."""

import pytest
import torch
import torch.nn as nn

from halo.models.cuda_graph_backbone import (
    StaticBackboneGraphRunner,
    _is_standard_sequential_positions,
    _is_standard_unpadded_mask,
    get_backbone_graph_runner,
)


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


def test_runner_returns_none_on_cpu_and_caches_per_model():
    m = nn.Module()
    r1 = get_backbone_graph_runner(m)
    r2 = get_backbone_graph_runner(m)
    assert isinstance(r1, StaticBackboneGraphRunner) and r1 is r2

    m.config = type("Cfg", (), {"_attn_implementation": "flash_attention_4"})()
    m.norm = nn.Identity()
    out = r1.try_forward(
        m,
        [nn.Identity()],
        input_ids=torch.zeros(1, 8, dtype=torch.long),
        inputs_embeds=None,
        attention_mask=None,
        position_ids=None,
        est_activation_bytes=1024,
        extra_kwargs={},
    )
    assert out is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
