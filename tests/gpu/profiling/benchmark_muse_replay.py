#!/usr/bin/env python
"""Time one full-width synthetic Muse layer, including backward. Not an SFT step or a throughput score."""

import argparse
import statistics
from functools import partial

import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import MuseGlimmerTextConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextDecoderLayer

from halo.kernels.mxfp4_mm import resolve_mxfp4_dgrad
from halo.kernels.mxfp8_frozen_linear import MXFP8_ATTN_PROJECTIONS, MXFP8_MLP_PROJECTIONS, Mxfp8FrozenLinear
from halo.models.families import muse_glimmer
from halo.models.families.muse_replay import ReplayPlan, build_muse_replay
from halo.models.segment_markers import single_row_varlen_kwargs


def _layer():
    cfg = MuseGlimmerTextConfig()
    cfg._attn_implementation = "flash_attention_4"
    with torch.device("cuda"):
        layer = MuseGlimmerTextDecoderLayer(cfg, 0).bfloat16()
    targets = r"self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj)"
    adapters = LoraConfig(r=64, lora_alpha=128, lora_dropout=0.05, target_modules=targets)
    get_peft_model(layer, adapters).to(device="cuda", dtype=torch.bfloat16)
    for name, p in layer.named_parameters():
        if "lora_B" in name or "layernorm" in name:
            nn.init.normal_(p, std=0.02)
    fp4 = resolve_mxfp4_dgrad()
    for parent, names in ((layer.self_attn, MXFP8_ATTN_PROJECTIONS), (layer.mlp, MXFP8_MLP_PROJECTIONS)):
        for name in names:
            module = getattr(parent, name)
            host, attr = (module, "base_layer") if hasattr(module, "base_layer") else (parent, name)
            linear = getattr(host, attr)
            # Random weights have no checkpoint. Keep their lossless CPU backing for the lifetime of the probe.
            frozen = Mxfp8FrozenLinear._quantized(
                linear,
                quantize_forward=True,
                backing=(None, linear.weight.detach().cpu()),
                fp4_dgrad=fp4 and parent is layer.mlp,
            )
            setattr(host, attr, frozen)
    layer.self_attn.forward = muse_glimmer._attention_forward.__get__(layer.self_attn)
    layer.mlp.forward = muse_glimmer._mlp_forward.__get__(layer.mlp)
    layer.input_layernorm.forward = muse_glimmer._centered_rms_norm_forward.__get__(layer.input_layernorm)
    print(f"{cfg.hidden_size=} {cfg.intermediate_size=} {cfg.sliding_window=} {fp4=}", flush=True)
    return layer


def _case(layer, rows, *, replay, fp8, retain, repeats):
    cfg = layer.config
    x = torch.randn(1, rows, cfg.hidden_size, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    dy = torch.randn_like(x)
    angles = torch.randn(1, rows, cfg.head_dim, device="cuda")
    positions = (angles.cos().bfloat16(), angles.sin().bfloat16())
    markers = single_row_varlen_kwargs({"input_ids": torch.zeros(1, rows, dtype=torch.long)})
    forward = partial(
        muse_glimmer._decoder_layer_forward,
        layer,
        x,
        position_embeddings=positions,
        deterministic=True,
        **{k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in markers.items()},
    )
    params = [x, *(p for p in layer.parameters() if p.requires_grad)]
    assert len(params) == 15
    setattr(layer.mlp, muse_glimmer.FP8_SAVED_GLU_ATTR, fp8)

    def step(mode):
        fold = mode != "base"
        layer.mlp._halo_fold = layer.self_attn._halo_fold = fold
        if replay:
            plan = ReplayPlan(int(fp8), int(retain), frozenset({0}), 0, int(mode == "cache"))
            tape = build_muse_replay([layer], plan, rows, fuse=False, fold=fold)
            assert tape is not None
            layer._halo_muse_replay = tape
        try:
            y = forward()
        finally:
            if replay:
                del layer._halo_muse_replay
        return (y.detach(), *torch.autograd.grad(y, params, dy))

    modes = ["base", "fold"]
    if replay and retain:
        modes.append("cache")
    print(f"{rows=} {replay=} {fp8=} {retain=}", flush=True)
    start = torch.cuda.get_rng_state()
    expected = step("base")
    end = torch.cuda.get_rng_state()
    for mode in modes[1:]:
        torch.cuda.set_rng_state(start)
        result = step(mode)
        assert torch.equal(torch.cuda.get_rng_state(), end), mode
        for index, (ref, got) in enumerate(zip(expected, result, strict=True)):
            assert torch.isfinite(got).all() and torch.equal(got, ref), (mode, index, (ref != got).sum().item())
        del result
    del expected
    print("  exact output, input gradient, 14 adapter gradients and RNG", flush=True)
    for _ in range(3):
        for mode in modes:
            step(mode)
    torch.cuda.synchronize()
    times = {mode: [] for mode in modes}
    for i in range(repeats):
        for mode in modes if i % 2 == 0 else reversed(modes):
            torch.cuda.set_rng_state(start)
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            step(mode)
            b.record()
            b.synchronize()
            times[mode].append(a.elapsed_time(b))
    for mode, values in times.items():
        median = statistics.median(values)
        print(
            f"  {mode}: {median:.3f} ms [{min(values):.3f}, {max(values):.3f}] "
            f"{statistics.median(times['base']) / median:.3f}x",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    torch.manual_seed(23)
    print(torch.cuda.get_device_name(), f"{args.repeats} samples per mode", flush=True)
    layer = _layer()
    _case(layer, 4096, replay=False, fp8=False, retain=True, repeats=args.repeats)
    _case(layer, 16384, replay=True, fp8=True, retain=True, repeats=args.repeats)
    _case(layer, 16384, replay=True, fp8=False, retain=True, repeats=args.repeats)
    _case(layer, 32768, replay=True, fp8=False, retain=False, repeats=args.repeats)


if __name__ == "__main__":
    main()
