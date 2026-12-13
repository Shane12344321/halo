"""Four-layer residual checkpoints for Muse's frozen decoder. Autograd still runs the native attention,
normalization and GLU backwards. Their saved views refer to a common reconstruction within each layer."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import torch

from halo.kernels.centered_rms_norm import (
    centered_rms_norm,
    centered_rms_norm_residual_add,
    centered_rms_norm_residual_norm,
    replay_centered_norm,
)
from halo.kernels.fused_glu import GluCombine
from halo.kernels.fused_glu_fp8 import silu_mul_fp8_saved
from halo.kernels.lora_fanin import RANK
from halo.kernels.lora_linear import (
    frozen_projection,
    fused_sigmoid_mul,
    project_lora_group,
    resolve_lora_group,
    supports_lora_gate,
)
from halo.kernels.lora_silu_down import silu_down
from halo.kernels.mxfp8_frozen_linear import quantize_mxfp8_blocked
from halo.kernels.qk_norm_rope import fused_qk_norm_rope

_SPAN = 4
_MIN_WORKSPACE = 12 << 30


@dataclass(frozen=True)
class ReplayPlan:
    fp8_layers: int
    retained_pairs: int
    retained_attention: frozenset[int]
    payload_bytes: int
    retained_qg: int = 0


def resolve_replay_plan(config, *, n_tokens: int, total_bytes: int, live_bytes: int, fp8_layers: int, cache_qg=False):
    """Price saved tensors separately from transient work. Never move the original FP8 backward boundary."""
    layers = config.num_hidden_layers
    if n_tokens <= 0 or not 0 < fp8_layers < layers:
        return None
    h, intermediate = config.hidden_size, config.intermediate_size
    q = config.num_attention_heads * config.head_dim
    kv = config.num_key_value_heads * config.head_dim
    if max(h, intermediate, q) * n_tokens >= 2**31 or h > 65536 or any(d % 128 for d in (h, q, intermediate)):
        return None
    # Both branch results, raw K/V, seven rank projections and masks, four RMS, QK and FA statistics.
    masks = (5 * h + q + intermediate) // 8
    stats = 4 * (4 + 2 * config.num_attention_heads + config.num_key_value_heads)
    per_token = layers * (4 * h + 4 * kv + 14 * RANK + masks + stats)
    per_token += 2 * h * ((layers + _SPAN - 1) // _SPAN)
    # The FP8 suffix saves both codes/scales and the actual dropped BF16 down input.
    per_token += fp8_layers * (4 * intermediate + intermediate // 16)
    workspace = max(_MIN_WORKSPACE, n_tokens * (14 * intermediate + 16 * h))
    capacity = (total_bytes - live_bytes - workspace) // n_tokens
    if per_token > capacity:
        return None
    # Full causal rows cost most to replay. Spend any space left on windows before wide BF16 pairs.
    priority = sorted(range(layers), key=lambda i: config.layer_types[i] != "full_attention")
    keep = frozenset(priority[: (capacity - per_token) // (2 * q)])
    per_token += len(keep) * 2 * q
    extra = min(layers - fp8_layers, (capacity - per_token) // (4 * intermediate))
    per_token += extra * 4 * intermediate
    # Q and the attention gate share the quantized input. Retain both or recompute both.
    qg = min(layers, (capacity - per_token) // (4 * q)) if cache_qg else 0
    per_token += qg * 4 * q
    return ReplayPlan(fp8_layers, fp8_layers + extra, keep, per_token * n_tokens, qg)


class _Value:
    """Rebuild once for all saved views. Drop the recipe as soon as the result exists."""

    __slots__ = ("args", "fn", "value")

    def __init__(self, fn, *args):
        self.fn = fn
        self.args = args

    def get(self):
        if self.fn is not None:
            self.value = self.fn(*(a.get() if isinstance(a, _Value) else a for a in self.args))
            self.fn, self.args = None, ()
        return self.value


class _Slot:
    __slots__ = ("shape", "source", "stride", "version")

    def __init__(self, tensor):
        self.source = tensor.detach()
        self.version = tensor._version

    @torch.no_grad()
    def unpack(self):
        if isinstance(self.source, _Value):
            return self.source.get().as_strided(self.shape, self.stride)
        if self.source._version != self.version:
            raise RuntimeError("A tensor saved for Muse replay was modified in place before backward.")
        return self.source


class _Saves:
    """Replace aliases only inside one layer. No graph or device-address index survives the forward."""

    def __init__(self):
        self.slots = defaultdict(list)

    def pack(self, tensor):
        slot = _Slot(tensor)
        if tensor.dtype == torch.bfloat16:
            self.slots[tensor.data_ptr()].append(slot)
        return slot

    def replace(self, tensor, recipe):
        matches = self.slots.pop(tensor.data_ptr(), ())
        if not matches and tensor.is_cuda:
            raise RuntimeError(
                "Muse replay expected a saved BF16 activation. Disable HALO_MUSE_REPLAY for this backend."
            )
        for slot in matches:
            if slot.source.numel() != tensor.numel() or not tensor.is_contiguous():
                raise RuntimeError("Unexpected sliced activation in Muse replay.")
            slot.shape, slot.stride = slot.source.shape, slot.source.stride()
            slot.source = recipe


def _project_pair(x, first, second, s0, s1):
    flat = x.flatten(0, 1)
    quantized = quantize_mxfp8_blocked(flat)
    outputs = []
    for part, s in ((first, s0), (second, s1)):
        base, _, b, _, scale = part
        out = frozen_projection(base, flat, quantized, s, b, scale)
        outputs.append(out.view(*x.shape[:2], -1))
    return tuple(outputs)


def _at(pair, index):
    return pair[index]


def _normalize_qk(q, k, attn, positions):
    shape = (*q.shape[:2], -1, attn.head_dim)
    cos, sin = positions if positions is not None else (None, None)
    return fused_qk_norm_rope(q.view(shape), k.view(shape), cos, sin, attn.qk_norm.eps, attn.qk_scale_factor)


def _attend(interface, qk, v):
    q, k = qk
    v = v.view_as(k)
    out, _ = interface(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return out.reshape(*q.shape[:2], -1).contiguous()


def _repeat_window(interface, qk, v):
    # Keep FA's training dispatch and LSE arithmetic, then discard the temporary graph.
    with torch.enable_grad():
        return _attend(interface, tuple(z.detach().requires_grad_() for z in qk), v.detach().requires_grad_()).detach()


def _attention(saves, layer, parts, x, anchor, positions, interface, retain, retain_qg, fuse, fold):
    attn = layer.self_attn
    pre = layer.input_layernorm
    stats = []
    h = centered_rms_norm(x, pre.weight, pre.eps, stats=stats)
    ranks = []
    v, q, k, gate = project_lora_group(h, parts[0], gate=attn.gate_proj, fuse=fuse, fold=fold, record=ranks)
    qk = _normalize_qk(q, k, attn, positions)
    out = _attend(interface, qk, v)
    gated = fused_sigmoid_mul(out, gate)
    (projected,) = project_lora_group(gated, parts[1], fold=fold, record=[])

    normalized = _Value(replay_centered_norm, anchor, pre.weight, stats[0])
    if retain_qg:
        raw, gate_value = q.detach(), gate.detach()
    else:
        bare = (attn.gate_proj, None, None, None, 1.0)
        pair = _Value(_project_pair, normalized, parts[0][1], bare, ranks[1], None)
        raw, gate_value = _Value(_at, pair, 0), _Value(_at, pair, 1)
        saves.replace(q, raw)
        saves.replace(gate, gate_value)
    rotated = _Value(_normalize_qk, raw, k.detach(), attn, positions)
    context = out.detach() if retain else _Value(_repeat_window, interface, rotated, v.detach())
    saves.replace(h, normalized)
    saves.replace(qk[0], _Value(_at, rotated, 0))
    saves.replace(qk[1], _Value(_at, rotated, 1))
    if not retain:
        saves.replace(out, context)
    saves.replace(gated, _Value(fused_sigmoid_mul, context, gate_value))
    return projected


def _mlp(saves, parts, h, normalized, fp8, retain, fuse, fold, fuse_down):
    ranks = []
    gate, up = project_lora_group(h, parts[2], fuse=fuse, fold=fold, record=ranks)
    if fuse_down:
        down = silu_down(gate, up, parts[3][0], fp8=fp8, replay=True)
    else:
        glu = GluCombine.silu()
        activated = silu_mul_fp8_saved(gate, up) if fp8 else glu(gate, up)
        (down,) = project_lora_group(activated, parts[3], fold=fold, record=[], keep_dropped=fp8)
    saves.replace(h, normalized)
    if not fp8:
        if retain:
            g, u = gate.detach(), up.detach()
        else:
            pair = _Value(_project_pair, normalized, *parts[2], *ranks)
            g, u = _Value(_at, pair, 0), _Value(_at, pair, 1)
            saves.replace(gate, g)
            saves.replace(up, u)
        if not fuse_down:
            saves.replace(activated, _Value(glu, g, u))
    return down


class MuseReplay:
    """A single decoder invocation. Only a bounded chain of detached residual updates crosses layers."""

    def __init__(self, plan, groups, fuse, fold):
        self.plan = plan
        self.groups = groups
        self.fuse = fuse
        self.fold = fold
        self.index = 0
        self.anchor = None

    def forward(self, layer, x, positions, interface):
        i = self.index
        if i >= len(self.groups) or self.groups[i][0] is not layer:
            raise RuntimeError("Muse replay requires the original decoder layer order.")
        parts = self.groups[i][1]
        anchor = x.detach() if i % _SPAN == 0 else self.anchor
        remaining = len(self.groups) - i
        saves = _Saves()
        with torch.autograd.graph.saved_tensors_hooks(saves.pack, _Slot.unpack):
            o = _attention(
                saves,
                layer,
                parts,
                x,
                anchor,
                positions,
                interface,
                i in self.plan.retained_attention,
                remaining <= self.plan.retained_qg,
                self.fuse,
                self.fold,
            )
            post, pre = layer.post_attention_layernorm, layer.pre_feedforward_layernorm
            stats = []
            mid, h = centered_rms_norm_residual_norm(o, x, post.weight, post.eps, pre.weight, pre.eps, stats=stats)
            middle = _Value(replay_centered_norm, o.detach(), post.weight, stats[0], anchor)
            normalized = _Value(replay_centered_norm, middle, pre.weight, stats[1])
            down = _mlp(
                saves,
                parts,
                h,
                normalized,
                remaining <= self.plan.fp8_layers,
                remaining <= self.plan.retained_pairs,
                self.fuse,
                self.fold,
                getattr(layer.mlp, "_halo_silu_down", False),
            )
            last = layer.post_feedforward_layernorm
            result = centered_rms_norm_residual_add(down, mid, last.weight, last.eps, stats=stats)
            if i % _SPAN:
                saves.replace(x, anchor)
            saves.replace(mid, middle)
        saves.slots.clear()
        self.index += 1
        self.anchor = None
        if self.index % _SPAN and remaining > 1:
            self.anchor = _Value(replay_centered_norm, down.detach(), last.weight, stats[2], middle)
        return result


def build_muse_replay(layers, plan, n_tokens, *, fuse, fold=False):
    """Check every adapter before disabling any checkpoint. Shape probes have no backing storage."""
    groups = []
    config = layers[0].config
    h, q, intermediate = (
        torch.empty((n_tokens, d), device="meta", dtype=torch.bfloat16)
        for d in (config.hidden_size, config.num_attention_heads * config.head_dim, config.intermediate_size)
    )
    for layer in layers:
        attn, mlp = layer.self_attn, layer.mlp
        if not layer.training or not supports_lora_gate(attn.gate_proj) or attn.attention_dropout:
            return None
        parts = (
            resolve_lora_group((attn.v_proj, attn.q_proj, attn.k_proj), h, attention=True),
            resolve_lora_group((attn.o_proj,), q),
            resolve_lora_group((mlp.gate_proj, mlp.up_proj), h),
            resolve_lora_group((mlp.down_proj,), intermediate),
        )
        if any(group is None for group in parts):
            return None
        groups.append((layer, parts))
    return MuseReplay(plan, groups, fuse, fold)
