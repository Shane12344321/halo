"""Static-shape CUDA Graph capture and replay for uncheckpointed causal-LM decoder backbones during single-GPU
training, keeping step 1 eager, detaching aliased static grads before replay, and releasing the graph pool on fallback."""

from __future__ import annotations

import functools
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
_ADAPTER_ATTRS = ("disable_adapters", "merged", "active_adapters")
_ADAPTER_ATTR_SET = frozenset(_ADAPTER_ATTRS)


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


@functools.cache
def _has_class_adapter_attrs(cls: type) -> bool:
    return any(hasattr(cls, name) for name in _ADAPTER_ATTRS)


def _get_adapter_attrs(mod: nn.Module) -> tuple[object, object, object]:
    """``getattr(mod, name, None)`` for each of :data:`_ADAPTER_ATTRS`, skipping ``nn.Module.__getattr__`` (which
    formats and raises an error on every miss) on a module that holds none of them."""
    if (
        _has_class_adapter_attrs(type(mod))
        or not mod.__dict__.keys().isdisjoint(_ADAPTER_ATTR_SET)
        or not mod._modules.keys().isdisjoint(_ADAPTER_ATTR_SET)
        or not mod._parameters.keys().isdisjoint(_ADAPTER_ATTR_SET)
        or not mod._buffers.keys().isdisjoint(_ADAPTER_ATTR_SET)
    ):
        return tuple(getattr(mod, name, None) for name in _ADAPTER_ATTRS)
    return None, None, None


def _resolve_graph_state(
    roots: Sequence[nn.Module],
) -> tuple[tuple[tuple[int, tuple[str, ...]], ...], tuple[nn.Parameter, ...]] | None:
    """Return ``(active-adapter fingerprint, trainable parameters)`` over each root's submodules in ``modules()``
    and ``parameters()`` order, or ``None`` if any adapter is disabled or merged."""
    # One walk per step before every replay, so it stays off named_modules' per-module prefix strings.
    state: list[tuple[int, tuple[str, ...]]] = []
    trainable: list[nn.Parameter] = []
    for root in roots:
        seen_modules: set[int] = set()
        seen_params: set[int] = set()
        pending = [root]
        while pending:
            mod = pending.pop()
            if id(mod) in seen_modules:
                continue
            seen_modules.add(id(mod))
            disabled, merged, active = _get_adapter_attrs(mod)
            if disabled or merged:
                return None
            if active is not None:
                state.append((id(mod), tuple(active)))
            for p in mod._parameters.values():
                if p is not None and id(p) not in seen_params:
                    seen_params.add(id(p))
                    if p.requires_grad:
                        trainable.append(p)
            pending.extend(child for child in reversed(mod._modules.values()) if child is not None)
    return tuple(state), tuple(trainable)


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

    @property
    def graphed_key(self) -> tuple | None:
        return self._graphed_key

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

    def _resolve_graph_inputs(
        self,
        text_model: nn.Module,
        layers: Sequence[nn.Module],
        *,
        input_ids: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
        attention_mask: object,
        position_ids: object,
        extra_kwargs: dict,
        clear_on_reject: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple, tuple[float, ...], int, int, torch.device] | None:
        def _reject():
            if clear_on_reject:
                self.clear()
            return None

        if (input_ids is None) ^ (inputs_embeds is not None):
            return _reject()
        if extra_kwargs.get("output_attentions") or extra_kwargs.get("output_hidden_states"):
            return _reject()
        if extra_kwargs.get("return_dict") is False:
            return _reject()
        if getattr(text_model.config, "_attn_implementation", None) not in _FLASH_ATTENTION_IMPLS:
            return _reject()
        if _has_hooks(text_model.norm) or any(_has_hooks(layer) for layer in layers):
            return _reject()

        thetas = tuple(text_model.config.layer_rope_theta[: len(layers)])
        if len({theta for theta in thetas if theta}) > 1:
            return _reject()

        ref = inputs_embeds if inputs_embeds is not None else input_ids
        if ref is None or not ref.is_cuda or ref.ndim < 2:
            return _reject()
        bsz, seq_len = ref.shape[0], ref.shape[1]
        device = ref.device

        if not _is_standard_unpadded_mask(attention_mask, bsz, seq_len):
            return _reject()
        if not _is_standard_sequential_positions(position_ids, bsz, seq_len, device):
            return _reject()

        graph_state = _resolve_graph_state((*layers, text_model.norm))
        if graph_state is None:
            return _reject()
        adapter_state, trainable_params = graph_state

        hidden_states = text_model.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if not hidden_states.is_cuda or hidden_states.dtype == torch.float64:
            return _reject()

        pos = torch.arange(seq_len, device=device).unsqueeze(0)
        cos, sin = text_model.rotary_emb(hidden_states, pos)
        cos = cos.contiguous()
        sin = sin.contiguous()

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
        return hidden_states, cos, sin, key, thetas, bsz, seq_len, device

    def _capture_graph(
        self,
        text_model: nn.Module,
        layers: Sequence[nn.Module],
        *,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        key: tuple,
        thetas: tuple[float, ...],
        bsz: int,
        seq_len: int,
        device: torch.device,
        est_activation_bytes: int,
    ) -> bool:
        # Release any previous shape's private pool BEFORE measuring live_bytes.
        self.clear()
        total_bytes = torch.cuda.get_device_properties(device).total_memory
        live_bytes = torch.cuda.memory_allocated(device)
        if live_bytes + est_activation_bytes > int(total_bytes * _GRAPH_MEMORY_FRACTION):
            self._failed_keys.add(key)
            return False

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
            return False
        finally:
            for p, g in zip(stack_trainable, saved_grads, strict=True):
                p.grad = g

        self._graphed_key = key
        self._graphed_fn = graphed
        self._graphed_params = stack_trainable
        return True

    def try_capture(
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
    ) -> bool:
        """Capture a previously seen shape outside any outer ``autograd.Function`` (so no ``AccumulateGrad`` node
        is bound to the default stream during ``make_graphed_callables``). Returns True when a matching graph is ready."""
        self.detach_aliased_grads()
        resolved = self._resolve_graph_inputs(
            text_model,
            layers,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            extra_kwargs=extra_kwargs,
            clear_on_reject=False,
        )
        if resolved is None:
            return False
        hidden_states, cos, sin, key, thetas, bsz, seq_len, device = resolved
        if key in self._failed_keys or self._seen_key != key:
            return False
        if self._graphed_key == key and self._graphed_fn is not None:
            return True
        return self._capture_graph(
            text_model,
            layers,
            hidden_states=hidden_states,
            cos=cos,
            sin=sin,
            key=key,
            thetas=thetas,
            bsz=bsz,
            seq_len=seq_len,
            device=device,
            est_activation_bytes=est_activation_bytes,
        )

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

        resolved = self._resolve_graph_inputs(
            text_model,
            layers,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            extra_kwargs=extra_kwargs,
            clear_on_reject=True,
        )
        if resolved is None:
            return None
        hidden_states, cos, sin, key, thetas, bsz, seq_len, device = resolved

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
            if not self._capture_graph(
                text_model,
                layers,
                hidden_states=hidden_states,
                cos=cos,
                sin=sin,
                key=key,
                thetas=thetas,
                bsz=bsz,
                seq_len=seq_len,
                device=device,
                est_activation_bytes=est_activation_bytes,
            ):
                return None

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
