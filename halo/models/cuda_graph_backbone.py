"""Static-shape CUDA Graph capture and replay for uncheckpointed causal-LM decoder backbones during single-GPU
training, keeping step 1 eager, detaching aliased static grads before replay, and releasing the graph pool on fallback."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import torch
import torch.nn as nn
from transformers.modeling_outputs import BaseModelOutputWithPast

from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_GRAPH_MEMORY_FRACTION = 0.82
_FLASH_ATTENTION_IMPLS = frozenset({"flash_attention_2", "flash_attention_4"})
_RUNNER_ATTR = "_halo_cuda_graph_runner"


class _DecoderStack(nn.Module):
    """Thin view over a model's decoder layers and final norm for ``torch.cuda.make_graphed_callables``."""

    def __init__(self, layers: Sequence[nn.Module], norm: nn.Module, has_rope: tuple[bool, ...]):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm
        self._has_rope = has_rope

    def forward(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        cur = hidden_states
        for layer, uses_rope in zip(self.layers, self._has_rope, strict=True):
            pe = (cos, sin) if uses_rope else None
            # position_ids=None avoids FA4's per-layer _is_packed_sequence host sync; caller verified non-packed 0..T-1.
            cur = layer(cur, position_embeddings=pe, attention_mask=None, position_ids=None, cache=None)
        return self.norm(cur)


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_pre_hooks
        or module._forward_hooks
        or module._backward_pre_hooks
        or module._backward_hooks
    )


def _is_standard_unpadded_mask(attention_mask: object, bsz: int, seq_len: int) -> bool:
    if attention_mask is None:
        return True
    if not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim != 2:
        return False
    if attention_mask.shape != (bsz, seq_len):
        return False
    return bool((attention_mask == 1).all().item())


def _is_standard_sequential_positions(position_ids: object, bsz: int, seq_len: int, device: torch.device) -> bool:
    if position_ids is None:
        return True
    if not isinstance(position_ids, torch.Tensor) or position_ids.ndim != 2:
        return False
    if position_ids.shape[-1] != seq_len or position_ids.shape[0] not in (1, bsz):
        return False
    expected = torch.arange(seq_len, device=device, dtype=position_ids.dtype).unsqueeze(0).expand_as(position_ids)
    return bool(torch.equal(position_ids, expected))


def _resolve_adapter_state(modules: Sequence[nn.Module]) -> tuple[tuple[int, tuple[str, ...]], ...] | None:
    """Return active-adapter fingerprint across submodules, or ``None`` if any adapter is disabled or merged."""
    state: list[tuple[int, tuple[str, ...]]] = []
    for root in modules:
        for mod in root.modules():
            if getattr(mod, "disable_adapters", False) or getattr(mod, "merged", False):
                return None
            active = getattr(mod, "active_adapters", None)
            if active is not None:
                state.append((id(mod), tuple(active)))
    return tuple(state)


class StaticBackboneGraphRunner:
    """Captures and replays a single static-shape uncheckpointed decoder stack via ``make_graphed_callables``.
    Step 1 always runs eager to warm all kernels and preserve exact first-step behavior; step 2 captures once the
    same shape repeats and VRAM headroom holds."""

    def __init__(self) -> None:
        self._seen_key: tuple | None = None
        self._graphed_key: tuple | None = None
        self._graphed_fn = None
        self._graphed_params: tuple[nn.Parameter, ...] = ()
        self._grad_may_alias: bool = False
        self._failed_keys: set[tuple] = set()

    @property
    def has_graph(self) -> bool:
        return self._graphed_fn is not None

    @property
    def seen_key(self) -> tuple | None:
        return self._seen_key

    def detach_aliased_grads(self) -> None:
        """Clone any non-None ``p.grad`` that may alias ``make_graphed_callables``'s static grad buffer so
        ``gradient_accumulation_steps > 1`` never overwrites microbatch 1's gradient before ``AccumulateGrad``."""
        if not self._grad_may_alias:
            return
        for p in self._graphed_params:
            if p.grad is not None:
                p.grad = p.grad.clone()
        self._grad_may_alias = False

    def clear(self) -> None:
        """Release any captured CUDAGraph and its private memory pool, detaching aliased grads first."""
        self.detach_aliased_grads()
        had_graph = self._graphed_fn is not None
        self._graphed_key = None
        self._graphed_fn = None
        self._graphed_params = ()
        if had_graph and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def try_forward(
        self,
        text_model: nn.Module,
        layers: Sequence[nn.Module],
        *,
        input_ids: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
        attention_mask: object,
        position_ids: object,
        est_activation_bytes: int,
        extra_kwargs: dict,
        allow_capture: bool = True,
    ) -> BaseModelOutputWithPast | None:
        """Run the graphed decoder stack and return ``BaseModelOutputWithPast``, or ``None`` to fall back to eager."""
        # Always detach aliased static grads before any replay or fallback.
        self.detach_aliased_grads()

        if (input_ids is None) ^ (inputs_embeds is not None):
            self.clear()
            return None
        if extra_kwargs.get("output_attentions") or extra_kwargs.get("output_hidden_states"):
            self.clear()
            return None
        if extra_kwargs.get("return_dict") is False:
            self.clear()
            return None
        if getattr(text_model.config, "_attn_implementation", None) not in _FLASH_ATTENTION_IMPLS:
            self.clear()
            return None
        if _has_hooks(text_model.norm) or any(_has_hooks(layer) for layer in layers):
            self.clear()
            return None

        thetas = text_model.config.layer_rope_theta[: len(layers)]
        if len({theta for theta in thetas if theta}) > 1:
            self.clear()
            return None

        ref = inputs_embeds if inputs_embeds is not None else input_ids
        if ref is None or not ref.is_cuda or ref.ndim < 2:
            self.clear()
            return None
        bsz, seq_len = ref.shape[0], ref.shape[1]
        device = ref.device

        if not _is_standard_unpadded_mask(attention_mask, bsz, seq_len):
            self.clear()
            return None
        if not _is_standard_sequential_positions(position_ids, bsz, seq_len, device):
            self.clear()
            return None

        adapter_state = _resolve_adapter_state((*layers, text_model.norm))
        if adapter_state is None:
            self.clear()
            return None

        hidden_states = text_model.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if not hidden_states.is_cuda or hidden_states.dtype == torch.float64:
            self.clear()
            return None

        pos = torch.arange(seq_len, device=device).unsqueeze(0)
        cos, sin = text_model.rotary_emb(hidden_states, pos)
        cos = cos.contiguous()
        sin = sin.contiguous()

        trainable_params = tuple(
            p for mod in (*layers, text_model.norm) for p in mod.parameters() if p.requires_grad
        )
        trainable_ids = tuple(id(p) for p in trainable_params)
        key = (
            bsz,
            seq_len,
            hidden_states.dtype,
            device.index,
            hidden_states.requires_grad,
            trainable_ids,
            adapter_state,
        )
        if key in self._failed_keys:
            self.clear()
            return None

        # Step 1 for any new shape/state runs eager so step1_loss and kernel warmup stay untouched.
        if self._seen_key != key:
            self.clear()
            self._seen_key = key
            return None

        if self._graphed_key != key or self._graphed_fn is None:
            if not allow_capture:
                return None
            # Release any previous shape's private pool BEFORE measuring live_bytes.
            self.clear()
            total_bytes = torch.cuda.get_device_properties(device).total_memory
            live_bytes = torch.cuda.memory_allocated(device)
            if live_bytes + est_activation_bytes > int(total_bytes * _GRAPH_MEMORY_FRACTION):
                self._failed_keys.add(key)
                return None

            has_rope = tuple(bool(theta) for theta in thetas)
            stack = _DecoderStack(layers, text_model.norm, has_rope)
            stack_trainable = tuple(p for p in stack.parameters() if p.requires_grad)
            saved_grads = [p.grad.clone() if p.grad is not None else None for p in stack_trainable]
            for p in stack_trainable:
                p.grad = None

            h_sample = hidden_states.detach().clone().requires_grad_(hidden_states.requires_grad)
            cos_sample = cos.detach().clone()
            sin_sample = sin.detach().clone()

            try:
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
                graphed = torch.cuda.make_graphed_callables(
                    stack,
                    (h_sample, cos_sample, sin_sample),
                    num_warmup_iters=2,
                    allow_unused_input=True,
                )
            except (RuntimeError, torch.AcceleratorError) as exc:
                self._failed_keys.add(key)
                if is_global_main_process():
                    logger.warning("CUDAGraph capture skipped for shape (%d, %d): %s", bsz, seq_len, exc)
                return None
            finally:
                for p, g in zip(stack_trainable, saved_grads, strict=True):
                    p.grad = g

            self._graphed_key = key
            self._graphed_fn = graphed
            self._graphed_params = stack_trainable

        out = self._graphed_fn(hidden_states, cos, sin)
        self._grad_may_alias = True
        return BaseModelOutputWithPast(last_hidden_state=out, cache=None)


def get_backbone_graph_runner(text_model: nn.Module) -> StaticBackboneGraphRunner:
    """Return the per-model :class:`StaticBackboneGraphRunner`, creating it on first access."""
    runner = getattr(text_model, _RUNNER_ATTR, None)
    if runner is None:
        runner = StaticBackboneGraphRunner()
        setattr(text_model, _RUNNER_ATTR, runner)
    return runner


def clear_backbone_graph_runner(text_model: nn.Module) -> None:
    """Release any captured CUDAGraph attached to ``text_model`` (no-op if none exists)."""
    runner = getattr(text_model, _RUNNER_ATTR, None)
    if runner is not None:
        runner.clear()
