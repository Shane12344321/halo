#!/usr/bin/env python
"""Forward and backward mathematical parity of ``fused_head_cross_entropy`` and ``apply_muse_glimmer_patches``
against eager ``MuseHeadTransform`` + ``ForCausalLMLoss``."""

import copy

import pytest
import torch
import torch.nn as nn
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.kernels.chunked_head_loss import _resolve_chunk_mem_const, fused_head_cross_entropy
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.model_preparation import apply_family_patches
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches
from halo.models.head_transform import HeadTransform
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

_OUTPUT_MULTIPLIER = 0.19611613513818404
_SOFTCAP = 20.0


def _eager_muse_loss_and_accuracy(
    hidden: torch.Tensor,
    head: nn.Linear,
    labels: torch.Tensor | None,
    *,
    shift_labels: torch.Tensor | None = None,
    num_items_in_batch=None,
    ignore_index: int = LABEL_IGNORE_INDEX,
) -> tuple[torch.Tensor, torch.Tensor]:
    transform = HeadTransform(logit_scale=_OUTPUT_MULTIPLIER, softcap=_SOFTCAP)
    logits = transform.project(head, hidden)
    loss = ForCausalLMLoss(
        logits=logits,
        labels=labels,
        vocab_size=head.out_features,
        num_items_in_batch=num_items_in_batch,
        ignore_index=ignore_index,
        shift_labels=shift_labels,
    )
    with torch.no_grad():
        if shift_labels is None:
            targets = torch.nn.functional.pad(labels, (0, 1), value=ignore_index)[..., 1:]
        else:
            targets = shift_labels
        mask = targets != ignore_index
        n_valid = mask.sum()
        acc = (
            ((logits.argmax(dim=-1) == targets) & mask).sum().float() / n_valid.float()
            if n_valid > 0
            else hidden.new_zeros((), dtype=torch.float32)
        )
    return loss, acc


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("trainable_head", [False, True], ids=["frozen_head", "trainable_head"])
@pytest.mark.parametrize("num_items_mode", ["none", "int", "tensor"])
@pytest.mark.parametrize("use_shift_labels", [False, True], ids=["labels", "shift_labels"])
def test_fused_head_ce_matches_eager_muse_forward_and_backward(
    dtype, trainable_head, num_items_mode, use_shift_labels, monkeypatch
):
    """Exact forward loss, token accuracy, d_hidden and d_weight parity across dtypes, masking and reductions."""
    # Force multi-chunk execution on tiny test tensors.
    monkeypatch.setattr("halo.kernels.chunked_head_loss.logit_chunk_rows", lambda _v: 5)

    torch.manual_seed(7)
    batch, seq, hidden_size, vocab = 2, 11, 32, 67
    hidden_ref = (torch.randn(batch, seq, hidden_size, dtype=dtype) * 2.0).requires_grad_(True)
    hidden_ours = hidden_ref.detach().clone().requires_grad_(True)

    head_ref = nn.Linear(hidden_size, vocab, bias=False, dtype=dtype)
    head_ref.weight.requires_grad_(trainable_head)
    weight_ours = head_ref.weight.detach().clone().requires_grad_(trainable_head)

    labels = torch.randint(0, vocab, (batch, seq))
    # Completion-only style masking: mask prefix and scattered positions.
    labels[0, :5] = LABEL_IGNORE_INDEX
    labels[1, :3] = LABEL_IGNORE_INDEX
    labels[1, 7:9] = LABEL_IGNORE_INDEX

    if use_shift_labels:
        shift_labels = torch.nn.functional.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[..., 1:].contiguous()
        call_labels = None
    else:
        shift_labels = None
        call_labels = labels

    valid_count = int((torch.nn.functional.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[..., 1:] != -100).sum())
    if num_items_mode == "none":
        num_items = None
    elif num_items_mode == "int":
        num_items = valid_count + 7
    else:
        num_items = torch.tensor(valid_count + 7, dtype=torch.long)

    loss_ref, acc_ref = _eager_muse_loss_and_accuracy(
        hidden_ref, head_ref, call_labels, shift_labels=shift_labels, num_items_in_batch=num_items
    )
    loss_ours, acc_ours = fused_head_cross_entropy(
        hidden_ours,
        weight_ours,
        call_labels,
        shift_labels=shift_labels,
        num_items_in_batch=num_items,
        logit_scale=_OUTPUT_MULTIPLIER,
        softcap=_SOFTCAP,
        return_token_accuracy=True,
    )

    atol = 1e-5 if dtype == torch.float32 else 2e-2
    rtol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(loss_ours, loss_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(acc_ours, acc_ref, atol=1e-5, rtol=1e-5)

    loss_ref.backward()
    loss_ours.backward()
    torch.testing.assert_close(hidden_ours.grad, hidden_ref.grad, atol=atol, rtol=rtol)
    if trainable_head:
        assert weight_ours.grad is not None
        torch.testing.assert_close(weight_ours.grad, head_ref.weight.grad, atol=atol, rtol=rtol)
    else:
        assert weight_ours.grad is None


@pytest.mark.parametrize("trainable_head", [False, True], ids=["frozen_head", "trainable_head"])
@pytest.mark.parametrize("num_items", [None, torch.tensor(16)], ids=["mean", "num_items"])
def test_all_masked_batch_returns_finite_zero_loss_and_zero_grads(trainable_head, num_items):
    torch.manual_seed(11)
    hidden = torch.randn(2, 6, 16, requires_grad=True)
    weight = torch.randn(31, 16, requires_grad=trainable_head)
    labels = torch.full((2, 6), LABEL_IGNORE_INDEX, dtype=torch.long)

    loss, acc = fused_head_cross_entropy(
        hidden,
        weight,
        labels,
        num_items_in_batch=num_items,
        logit_scale=_OUTPUT_MULTIPLIER,
        softcap=_SOFTCAP,
        return_token_accuracy=True,
    )
    assert torch.isfinite(loss) and loss.item() == 0.0
    assert acc is not None and acc.item() == 0.0
    loss.backward()
    assert hidden.grad is not None and torch.equal(hidden.grad, torch.zeros_like(hidden))
    if trainable_head:
        assert weight.grad is not None and torch.equal(weight.grad, torch.zeros_like(weight))
    else:
        assert weight.grad is None


def test_chunk_mem_const_bounds_transient_logits_for_202k_vocab():
    vocab, hidden = 202048, 6656
    for n_tokens in (2, 1024, 3200, 12500, 25000, 50000):
        mem_const = _resolve_chunk_mem_const(n_tokens, hidden, vocab)
        inc_factor = (vocab + mem_const * hidden - 1) // (mem_const * hidden)
        raw_chunk = (n_tokens + inc_factor - 1) // inc_factor
        pow2_chunk = 1 << (raw_chunk - 1).bit_length()
        chunk_size = min(pow2_chunk, n_tokens)
        assert 1 <= chunk_size <= 2048, (n_tokens, mem_const, chunk_size)
        if n_tokens >= 2048:
            assert chunk_size >= 1024, (n_tokens, mem_const, chunk_size)


def test_muse_glimmer_patched_forward_parity_and_stock_fallbacks():
    """Patched MuseGlimmer matches stock forward loss/grads under ``skip_logits=True`` and keeps full logits
    whenever eval, ``labels=None``, ``use_cache=True``, or ``skip_logits=False``."""
    torch.manual_seed(0)
    reference = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).float().train()
    patched = copy.deepcopy(reference)
    assert apply_family_patches(patched.config, "sdpa") == "sdpa"
    apply_muse_glimmer_patches()

    vocab = reference.config.text_config.vocab_size
    input_ids = torch.randint(0, vocab, (2, 12), generator=torch.Generator().manual_seed(5))
    labels = input_ids.clone()
    labels[:, :4] = LABEL_IGNORE_INDEX

    # Explicit fused path: logits=None, exact loss, token_accuracy and gradients.
    ours = patched(input_ids=input_ids, labels=labels, use_cache=False, skip_logits=True)
    theirs = reference(input_ids=input_ids, labels=labels, use_cache=False, skip_logits=False)
    assert ours.logits is None
    assert ours.token_accuracy is not None
    torch.testing.assert_close(ours.loss, theirs.loss, atol=1e-5, rtol=1e-5)

    ours.loss.backward()
    theirs.loss.backward()
    expected = dict(reference.named_parameters())
    for name, param in patched.named_parameters():
        if expected[name].grad is None:
            assert param.grad is None, name
        else:
            assert param.grad is not None, name
            torch.testing.assert_close(param.grad, expected[name].grad, atol=1e-5, rtol=1e-4, msg=name)

    # Stock fallbacks: no labels, eval mode, explicit skip_logits=False, return_dict=False.
    with torch.no_grad():
        no_labels = patched(input_ids=input_ids, use_cache=False)
        assert no_labels.logits is not None and no_labels.logits.shape == (2, 12, vocab)

        patched.eval()
        eval_out = patched(input_ids=input_ids, labels=labels, use_cache=False)
        assert eval_out.logits is not None
        torch.testing.assert_close(eval_out.logits, theirs.logits, atol=1e-5, rtol=1e-5)

        patched.train()
        forced_logits = patched(input_ids=input_ids, labels=labels, use_cache=False, skip_logits=False)
        assert forced_logits.logits is not None

        tuple_out = patched(input_ids=input_ids, labels=labels, use_cache=False, return_dict=False)
        assert isinstance(tuple_out, tuple) and tuple_out[1].shape == (2, 12, vocab)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
