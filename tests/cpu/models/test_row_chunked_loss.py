#!/usr/bin/env python
"""Exact-parity, dtype, grad-accum, CUDAGraph remainder, and guard tests for ``RowChunkedLoss``."""

import copy
import types
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.cuda_graph_backbone import get_backbone_graph_runner
from halo.models.families import muse_glimmer as muse_glimmer_mod
from halo.models.families.muse_glimmer import (
    UPSTREAM_CENTERED_RMS_NORM_FORWARD,
    UPSTREAM_DECODER_LAYER_FORWARD,
    UPSTREAM_FOR_CONDITIONAL_GENERATION_FORWARD,
    UPSTREAM_RMS_NORM_FORWARD,
    UPSTREAM_TEXT_ATTENTION_FORWARD,
    UPSTREAM_TEXT_MLP_FORWARD,
    UPSTREAM_TEXT_MODEL_FORWARD,
    apply_muse_glimmer_patches,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.row_chunked_loss import (
    RowChunkedLoss,
    count_valid_targets,
    reject_unsupported_row_chunking,
    resolve_row_chunk_size,
    row_chunked_loss,
    supports_row_chunking,
)
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

GIB = 1 << 30
GLIMMER_30B_BYTES_PER_TOKEN = 52 * int(4.5 * 6656 + 3.5 * 19968 + 6.0 * 6656 + 5.5 * 4096 + 2.5 * 256) * 2


def _restore_all_muse_glimmer_forwards() -> None:
    patch_layer_forward(
        modeling_muse_glimmer.MuseGlimmerForConditionalGeneration, UPSTREAM_FOR_CONDITIONAL_GENERATION_FORWARD
    )
    patch_layer_forward(modeling_muse_glimmer.MuseGlimmerTextMLP, UPSTREAM_TEXT_MLP_FORWARD)
    patch_layer_forward(modeling_muse_glimmer.MuseGlimmerTextAttention, UPSTREAM_TEXT_ATTENTION_FORWARD)
    patch_layer_forward(modeling_muse_glimmer.MuseGlimmerRMSNorm, UPSTREAM_RMS_NORM_FORWARD)
    patch_layer_forward(modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm, UPSTREAM_CENTERED_RMS_NORM_FORWARD)
    patch_layer_forward(modeling_muse_glimmer.MuseGlimmerTextDecoderLayer, UPSTREAM_DECODER_LAYER_FORWARD)
    patch_layer_forward(modeling_muse_glimmer.MuseGlimmerTextModel, UPSTREAM_TEXT_MODEL_FORWARD)


def _build_tiny_muse_glimmer(*, dtype: torch.dtype = torch.float64) -> nn.Module:
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).to(dtype).train()
    return model


class _TinyCausalLM(nn.Module):
    """Minimal dense causal LM with an unused parameter to test family-agnostic ``RowChunkedLoss`` behavior."""

    def __init__(self, vocab: int = 32, hidden: int = 16, *, dtype: torch.dtype = torch.float64):
        super().__init__()
        self.config = types.SimpleNamespace(model_type="tiny_causal_lm")
        self.embed = nn.Embedding(vocab, hidden, dtype=dtype)
        self.proj = nn.Linear(hidden, hidden, bias=False, dtype=dtype)
        self.head = nn.Linear(hidden, vocab, bias=False, dtype=dtype)
        self.unused_param = nn.Parameter(torch.ones(hidden, dtype=dtype))

    def get_input_embeddings(self) -> nn.Module:
        return self.embed

    def loss_for(self, input_ids: torch.Tensor, labels: torch.Tensor, denom: torch.Tensor | int) -> torch.Tensor:
        h = torch.tanh(self.proj(self.embed(input_ids)))
        logits = self.head(h)
        shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1])
        shift_labels = labels[:, 1:].reshape(-1)
        valid = shift_labels != LABEL_IGNORE_INDEX
        if not valid.any():
            return shift_logits.sum() * 0.0
        return F.cross_entropy(shift_logits, shift_labels, ignore_index=LABEL_IGNORE_INDEX, reduction="sum") / denom


def _assert_grads_close(ref: nn.Module, cand: nn.Module, *, atol: float = 1e-12, rtol: float = 1e-12) -> None:
    for (name, p_ref), (_, p_cand) in zip(ref.named_parameters(), cand.named_parameters(), strict=True):
        if p_ref.grad is None:
            assert p_cand.grad is None, f"expected None grad for {name}, got tensor"
        else:
            assert p_cand.grad is not None, f"missing grad for {name}"
            assert p_cand.grad.dtype == p_ref.dtype, f"dtype mismatch on {name}: {p_cand.grad.dtype} != {p_ref.dtype}"
            torch.testing.assert_close(p_cand.grad, p_ref.grad, atol=atol, rtol=rtol, msg=f"grad mismatch on {name}")


def test_fp64_exact_loss_and_gradient_equivalence_on_muse_glimmer():
    """End-to-end patched ``MuseGlimmerForConditionalGeneration`` matches whole-batch fp64 loss and grads <= 1e-12."""
    ref = _build_tiny_muse_glimmer(dtype=torch.float64)
    cand = copy.deepcopy(ref)
    vocab = ref.config.text_config.vocab_size
    gen = torch.Generator().manual_seed(17)
    input_ids = torch.randint(0, vocab, (6, 12), generator=gen)
    labels = input_ids.clone()

    apply_muse_glimmer_patches()
    try:
        out_ref = ref(input_ids=input_ids, labels=labels, skip_logits=True)
        out_ref.loss.backward()

        with patch.object(muse_glimmer_mod, "_resolve_muse_glimmer_chunk_rows", return_value=2):
            out_cand = cand(input_ids=input_ids, labels=labels, skip_logits=True)
        out_cand.loss.backward()

        assert abs((out_cand.loss - out_ref.loss).item()) <= 1e-12
        torch.testing.assert_close(out_cand.token_accuracy, out_ref.token_accuracy, atol=1e-6, rtol=1e-6)
        _assert_grads_close(ref, cand, atol=1e-12, rtol=1e-12)
    finally:
        _restore_all_muse_glimmer_forwards()


def test_completions_only_varying_active_tokens_including_all_ignored_chunk_and_empty_batch():
    """Varying active-token counts per row (including an all-``-100`` chunk) preserve exact global denominator
    scaling, and an all-``-100`` batch returns finite zero loss without NaN or div-by-zero."""
    ref = _build_tiny_muse_glimmer(dtype=torch.float64)
    cand = copy.deepcopy(ref)
    vocab = ref.config.text_config.vocab_size
    gen = torch.Generator().manual_seed(23)
    input_ids = torch.randint(0, vocab, (6, 12), generator=gen)

    # Rows 0-1: partial completions; rows 2-3 (entire chunk 1): ALL -100; rows 4-5: different active counts.
    labels = input_ids.clone()
    labels[0, :6] = LABEL_IGNORE_INDEX
    labels[1, :9] = LABEL_IGNORE_INDEX
    labels[2, :] = LABEL_IGNORE_INDEX
    labels[3, :] = LABEL_IGNORE_INDEX
    labels[4, :3] = LABEL_IGNORE_INDEX
    labels[5, :10] = LABEL_IGNORE_INDEX

    apply_muse_glimmer_patches()
    try:
        out_ref = ref(input_ids=input_ids, labels=labels, skip_logits=True)
        out_ref.loss.backward()

        with patch.object(muse_glimmer_mod, "_resolve_muse_glimmer_chunk_rows", return_value=2):
            out_cand = cand(input_ids=input_ids, labels=labels, skip_logits=True)
        out_cand.loss.backward()

        assert abs((out_cand.loss - out_ref.loss).item()) <= 1e-12
        torch.testing.assert_close(out_cand.token_accuracy, out_ref.token_accuracy, atol=1e-6, rtol=1e-6)
        _assert_grads_close(ref, cand, atol=1e-12, rtol=1e-12)

        # Explicit num_items_in_batch larger than this microbatch (as under gradient accumulation).
        ref2 = copy.deepcopy(_build_tiny_muse_glimmer(dtype=torch.float64))
        cand2 = copy.deepcopy(ref2)
        global_items = count_valid_targets(labels) + 17
        out_ref2 = ref2(input_ids=input_ids, labels=labels, skip_logits=True, num_items_in_batch=global_items)
        out_ref2.loss.backward()
        with patch.object(muse_glimmer_mod, "_resolve_muse_glimmer_chunk_rows", return_value=2):
            out_cand2 = cand2(input_ids=input_ids, labels=labels, skip_logits=True, num_items_in_batch=global_items)
        out_cand2.loss.backward()
        assert abs((out_cand2.loss - out_ref2.loss).item()) <= 1e-12
        _assert_grads_close(ref2, cand2, atol=1e-12, rtol=1e-12)

        # All -100 batch: zero loss, finite grads, zero token_accuracy, no NaN/div-by-zero.
        all_ignored = torch.full_like(labels, LABEL_IGNORE_INDEX)
        cand3 = _build_tiny_muse_glimmer(dtype=torch.float64)
        with patch.object(muse_glimmer_mod, "_resolve_muse_glimmer_chunk_rows", return_value=2):
            out_empty = cand3(input_ids=input_ids, labels=all_ignored, skip_logits=True)
        assert torch.isfinite(out_empty.loss) and out_empty.loss.item() == 0.0
        assert torch.isfinite(out_empty.token_accuracy) and out_empty.token_accuracy.item() == 0.0
        out_empty.loss.backward()
        for p in cand3.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all() and (p.grad == 0).all()
    finally:
        _restore_all_muse_glimmer_forwards()


def test_remainder_chunks_exact_parity_and_graph_runner_does_not_thrash():
    """``bsz=5, chunk_rows=2`` executes chunks ``(2, 2, 1)`` with exact fp64 parity and marks the remainder chunk
    ``skip`` so ``StaticBackboneGraphRunner`` keeps its captured main-chunk graph intact."""
    ref = _build_tiny_muse_glimmer(dtype=torch.float64)
    cand = copy.deepcopy(ref)
    vocab = ref.config.text_config.vocab_size
    gen = torch.Generator().manual_seed(31)
    input_ids = torch.randint(0, vocab, (5, 10), generator=gen)
    labels = input_ids.clone()
    labels[4, :4] = LABEL_IGNORE_INDEX

    text_model = cand.model.language_model
    seen_modes: list[tuple[int, str | None]] = []
    orig_model_fwd = cand.model.forward

    def _spy_model_fwd(*args, **kwargs):
        ids = kwargs.get("input_ids")
        seen_modes.append((ids.shape[0], getattr(text_model, muse_glimmer_mod._ROW_CHUNK_GRAPH_MODE_ATTR, None)))
        return orig_model_fwd(*args, **kwargs)

    apply_muse_glimmer_patches()
    try:
        out_ref = ref(input_ids=input_ids, labels=labels, skip_logits=True)
        out_ref.loss.backward()

        with (
            patch.object(muse_glimmer_mod, "_resolve_muse_glimmer_chunk_rows", return_value=2),
            patch.object(cand.model, "forward", side_effect=_spy_model_fwd),
        ):
            out_cand = cand(input_ids=input_ids, labels=labels, skip_logits=True)
        out_cand.loss.backward()

        assert seen_modes == [(2, "defer_capture"), (2, "defer_capture"), (1, "skip")]
        assert getattr(text_model, muse_glimmer_mod._ROW_CHUNK_GRAPH_MODE_ATTR, None) is None
        assert abs((out_cand.loss - out_ref.loss).item()) <= 1e-12
        _assert_grads_close(ref, cand, atol=1e-12, rtol=1e-12)

        # Verify CUDA-side graph_mode="skip" preserves a captured CUDAGraph and accounts for memory_reserved.
        runner = get_backbone_graph_runner(text_model)
        sentinel_fn = lambda *a: None  # noqa: E731
        runner._graphed_key = ("main_chunk_shape",)
        runner._graphed_fn = sentinel_fn
        for layer in text_model.layers:
            layer.gradient_checkpointing = True

        class _FakeCudaTensor(torch.Tensor):
            @property
            def is_cuda(self) -> bool:
                return True

        fake_ids = torch.zeros((1, 10), dtype=torch.long).as_subclass(_FakeCudaTensor)
        observed_live: list[int] = []
        orig_sac = muse_glimmer_mod.resolve_sac_layer_counts

        def _spy_sac(*a, **kw):
            observed_live.append(kw["live_bytes"])
            return orig_sac(*a, **kw)

        setattr(text_model, muse_glimmer_mod._ROW_CHUNK_GRAPH_MODE_ATTR, "skip")
        try:
            with (
                patch.object(torch.cuda, "memory_allocated", return_value=60 * GIB),
                patch.object(torch.cuda, "memory_reserved", return_value=130 * GIB),
                patch.object(
                    torch.cuda,
                    "get_device_properties",
                    return_value=types.SimpleNamespace(total_memory=180 * GIB),
                ),
                patch.object(muse_glimmer_mod, "resolve_sac_layer_counts", side_effect=_spy_sac),
                patch.object(muse_glimmer_mod, "UPSTREAM_TEXT_MODEL_FORWARD", return_value="eager_ok"),
            ):
                res = muse_glimmer_mod._text_model_forward(text_model, fake_ids)
        finally:
            setattr(text_model, muse_glimmer_mod._ROW_CHUNK_GRAPH_MODE_ATTR, None)
        assert res == "eager_ok"
        assert runner._graphed_fn is sentinel_fn and runner._graphed_key == ("main_chunk_shape",)
        assert observed_live == [130 * GIB]
    finally:
        _restore_all_muse_glimmer_forwards()


def test_gradient_accumulation_two_steps_matches_whole_batch_exact():
    """``gradient_accumulation_steps=2`` matches whole-batch accumulation both with shared ``num_items_in_batch``
    and with per-microbatch ``loss / 2`` scaling."""
    gen = torch.Generator().manual_seed(41)
    base = _build_tiny_muse_glimmer(dtype=torch.float64)
    vocab = base.config.text_config.vocab_size
    mb1_ids = torch.randint(0, vocab, (4, 10), generator=gen)
    mb2_ids = torch.randint(0, vocab, (4, 10), generator=gen)
    mb1_labels = mb1_ids.clone()
    mb2_labels = mb2_ids.clone()
    mb1_labels[0, :5] = LABEL_IGNORE_INDEX
    mb2_labels[2, :3] = LABEL_IGNORE_INDEX

    apply_muse_glimmer_patches()
    try:
        # Mode A: explicit global num_items_in_batch across both microbatches (HF Trainer convention).
        ref_a, cand_a = copy.deepcopy(base), copy.deepcopy(base)
        global_items = count_valid_targets(mb1_labels) + count_valid_targets(mb2_labels)
        for ids, labs in ((mb1_ids, mb1_labels), (mb2_ids, mb2_labels)):
            ref_a(input_ids=ids, labels=labs, skip_logits=True, num_items_in_batch=global_items).loss.backward()
            with patch.object(muse_glimmer_mod, "_resolve_muse_glimmer_chunk_rows", return_value=2):
                cand_a(input_ids=ids, labels=labs, skip_logits=True, num_items_in_batch=global_items).loss.backward()
        _assert_grads_close(ref_a, cand_a, atol=1e-12, rtol=1e-12)

        # Mode B: num_items_in_batch=None with loss / 2 (tests non-unit grad_out in RowChunkedLoss.backward).
        ref_b, cand_b = copy.deepcopy(base), copy.deepcopy(base)
        for ids, labs in ((mb1_ids, mb1_labels), (mb2_ids, mb2_labels)):
            (ref_b(input_ids=ids, labels=labs, skip_logits=True).loss / 2.0).backward()
            with patch.object(muse_glimmer_mod, "_resolve_muse_glimmer_chunk_rows", return_value=2):
                (cand_b(input_ids=ids, labels=labs, skip_logits=True).loss / 2.0).backward()
        _assert_grads_close(ref_b, cand_b, atol=1e-12, rtol=1e-12)
    finally:
        _restore_all_muse_glimmer_forwards()


def test_bf16_param_dtype_preservation_unused_params_and_cudagraph_aliasing_safety():
    """bf16 params receive bf16 grads, unused trainable params stay ``None``, and aliased static grad buffers
    overwritten between chunks (simulating ``make_graphed_callables``) do not corrupt accumulated gradients."""
    torch.manual_seed(7)
    model = _TinyCausalLM(dtype=torch.bfloat16)
    ids = torch.randint(0, 32, (6, 8))
    labels = ids.clone()
    denom = count_valid_targets(labels)

    loss = row_chunked_loss(
        model,
        bsz=6,
        chunk_rows=2,
        run_chunk=lambda s, e: model.loss_for(ids[s:e], labels[s:e], denom),
    )
    loss.backward()

    assert model.unused_param.grad is None
    for name, p in model.named_parameters():
        if name != "unused_param":
            assert p.grad is not None and p.grad.dtype == torch.bfloat16, name

    # Simulate make_graphed_callables reusing ONE static grad buffer across chunks inside backward.
    static_buf = torch.empty((4, 4), dtype=torch.bfloat16)
    chunk_grads = [
        torch.full((4, 4), 1.0, dtype=torch.bfloat16),
        torch.full((4, 4), 2.5, dtype=torch.bfloat16),
        torch.full((4, 4), 4.0, dtype=torch.bfloat16),
    ]

    class _AliasedGraphedOp(torch.autograd.Function):
        @staticmethod
        def forward(ctx, w, chunk_idx):
            ctx.chunk_idx = chunk_idx
            return (w * 0.0).sum() + float(chunk_idx + 1)

        @staticmethod
        def backward(ctx, grad_out):
            static_buf.copy_(chunk_grads[ctx.chunk_idx])
            return static_buf, None

    weight = nn.Parameter(torch.ones((4, 4), dtype=torch.bfloat16))
    call_idx = {"n": 0}

    def _run_aliased(start: int, end: int) -> torch.Tensor:
        idx = call_idx["n"]
        call_idx["n"] += 1
        return _AliasedGraphedOp.apply(weight, idx)

    total = RowChunkedLoss.apply(2, 6, _run_aliased, weight)
    total.backward()
    assert weight.grad is not None and weight.grad.dtype == torch.bfloat16
    torch.testing.assert_close(weight.grad, torch.full((4, 4), 7.5, dtype=torch.bfloat16))


def test_refusal_and_fallback_guards_cover_every_unsafe_case():
    """Verify every fallback predicate and loud ``ValueError`` refusal on MoE and pipeline-parallel models."""
    model = _TinyCausalLM(dtype=torch.float32).train()
    ids = torch.randint(0, 32, (4, 8))
    labels = ids.clone()

    # Baseline eligible call.
    assert supports_row_chunking(model, input_ids=ids, inputs_embeds=None, labels=labels)

    # Real transformers enable_input_require_grads() hook on MuseGlimmerForConditionalGeneration is allowed.
    mg_model = _build_tiny_muse_glimmer(dtype=torch.float32)
    mg_model.enable_input_require_grads()
    mg_ids = torch.randint(0, mg_model.config.text_config.vocab_size, (4, 8))
    assert supports_row_chunking(mg_model, input_ids=mg_ids, inputs_embeds=None, labels=mg_ids.clone())

    # Any other forward or backward hook disables row chunking.
    h_fwd = model.proj.register_forward_hook(lambda m, i, o: o)
    try:
        assert not supports_row_chunking(model, input_ids=ids, inputs_embeds=None, labels=labels)
    finally:
        h_fwd.remove()

    h_bwd = model.proj.register_full_backward_hook(lambda m, gi, go: None)
    try:
        assert not supports_row_chunking(model, input_ids=ids, inputs_embeds=None, labels=labels)
    finally:
        h_bwd.remove()

    # eval mode.
    model.eval()
    assert not supports_row_chunking(model, input_ids=ids, inputs_embeds=None, labels=labels)
    model.train()

    # labels is None, bsz <= 1, inputs_embeds.requires_grad, use_cache, past_key_values, pixel_values, outputs.
    assert not supports_row_chunking(model, input_ids=ids, inputs_embeds=None, labels=None)
    assert not supports_row_chunking(model, input_ids=ids[:1], inputs_embeds=None, labels=labels[:1])
    emb_req = torch.randn(4, 8, 16, requires_grad=True)
    assert not supports_row_chunking(model, input_ids=None, inputs_embeds=emb_req, labels=labels)
    emb_no_req = torch.randn(4, 8, 16, requires_grad=False)
    assert supports_row_chunking(model, input_ids=None, inputs_embeds=emb_no_req, labels=labels)
    assert not supports_row_chunking(model, input_ids=ids, inputs_embeds=None, labels=labels, use_cache=True)
    assert not supports_row_chunking(
        model, input_ids=ids, inputs_embeds=None, labels=labels, extra_kwargs={"past_key_values": object()}
    )
    assert not supports_row_chunking(model, input_ids=ids, inputs_embeds=None, labels=labels, pixel_values=torch.ones(1))
    assert not supports_row_chunking(
        model, input_ids=ids, inputs_embeds=None, labels=labels, extra_kwargs={"output_attentions": True}
    )
    assert not supports_row_chunking(
        model, input_ids=ids, inputs_embeds=None, labels=labels, extra_kwargs={"output_hidden_states": True}
    )

    # chunk_rows >= bsz runs single call directly without invoking RowChunkedLoss.
    calls: list[tuple[int, int]] = []
    denom = count_valid_targets(labels)
    row_chunked_loss(
        model,
        bsz=4,
        chunk_rows=4,
        run_chunk=lambda s, e: (calls.append((s, e)), model.loss_for(ids[s:e], labels[s:e], denom))[1],
    )
    assert calls == [(0, 4)]

    # Loud MoE refusals (routed experts, active router_aux_loss_coef, or output_router_logits=True).
    moe_model = _TinyCausalLM(dtype=torch.float32)
    moe_model.config = types.SimpleNamespace(model_type="qwen3_moe", num_experts=8)
    assert not supports_row_chunking(moe_model, input_ids=ids, inputs_embeds=None, labels=labels)
    with pytest.raises(ValueError, match="RowChunkedLoss refuses MoE model"):
        reject_unsupported_row_chunking(moe_model)
    with pytest.raises(ValueError, match="RowChunkedLoss refuses MoE model"):
        row_chunked_loss(moe_model, bsz=4, chunk_rows=2, run_chunk=lambda s, e: torch.zeros(()))

    aux_model = _TinyCausalLM(dtype=torch.float32)
    aux_model.config = types.SimpleNamespace(model_type="custom", output_router_logits=True, router_aux_loss_coef=0.01)
    with pytest.raises(ValueError, match="RowChunkedLoss refuses MoE model"):
        reject_unsupported_row_chunking(aux_model)

    with pytest.raises(ValueError, match="RowChunkedLoss refuses MoE model"):
        reject_unsupported_row_chunking(model, output_router_logits=True)

    # Loud Pipeline Parallelism refusals (stage marker or explicit flag).
    pp_model = _TinyCausalLM(dtype=torch.float32)
    pp_model._pp_stage_partition = [(0, 4), (4, 8)]
    assert not supports_row_chunking(pp_model, input_ids=ids, inputs_embeds=None, labels=labels)
    with pytest.raises(ValueError, match="RowChunkedLoss refuses pipeline-parallel model"):
        reject_unsupported_row_chunking(pp_model)
    with pytest.raises(ValueError, match="RowChunkedLoss refuses pipeline-parallel model"):
        row_chunked_loss(model, bsz=4, chunk_rows=2, run_chunk=lambda s, e: torch.zeros(()), is_pipeline_parallel=True)


def test_resolve_row_chunk_size_adapts_dynamically_to_vram_budget():
    """On a 178 GiB B200 with ~59 GiB live weights, Muse Glimmer 30B resolves clean even divisors at <= 4096 tok
    for 1k-4k shapes, 1-row chunks for 8k-16k shapes, and does not chunk batches that already fit whole."""
    total = int(178.4 * GIB)
    live = 59 * GIB

    assert resolve_row_chunk_size(
        bsz=32, seq_len=1024, bytes_per_token=GLIMMER_30B_BYTES_PER_TOKEN, total_bytes=total, live_bytes=live
    ) == 4
    assert resolve_row_chunk_size(
        bsz=16, seq_len=2048, bytes_per_token=GLIMMER_30B_BYTES_PER_TOKEN, total_bytes=total, live_bytes=live
    ) == 2
    assert resolve_row_chunk_size(
        bsz=8, seq_len=4096, bytes_per_token=GLIMMER_30B_BYTES_PER_TOKEN, total_bytes=total, live_bytes=live
    ) == 1
    assert resolve_row_chunk_size(
        bsz=4, seq_len=8192, bytes_per_token=GLIMMER_30B_BYTES_PER_TOKEN, total_bytes=total, live_bytes=live
    ) == 1
    assert resolve_row_chunk_size(
        bsz=2, seq_len=16384, bytes_per_token=GLIMMER_30B_BYTES_PER_TOKEN, total_bytes=total, live_bytes=live
    ) == 1
    # Remainder batch (bsz=5, seq=2048) uses chunk_rows=2 (chunks 2, 2, 1) rather than 1.
    assert resolve_row_chunk_size(
        bsz=5, seq_len=2048, bytes_per_token=GLIMMER_30B_BYTES_PER_TOKEN, total_bytes=total, live_bytes=live
    ) == 2
    # Small batch that already fits uncheckpointed stays whole (no unnecessary chunking).
    assert resolve_row_chunk_size(
        bsz=2, seq_len=1024, bytes_per_token=GLIMMER_30B_BYTES_PER_TOKEN, total_bytes=total, live_bytes=live
    ) == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
