"""Parity and contract tests for Muse Glimmer fused RMSNorm patches."""

import copy

import pytest
import torch
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.centered_rms_norm import (
    centered_rms_norm,
    centered_rms_norm_residual_add,
    centered_rms_norm_residual_norm,
)
from halo.models.families.muse_glimmer import (
    UPSTREAM_CENTERED_RMS_NORM_FORWARD,
    UPSTREAM_DECODER_LAYER_FORWARD,
    UPSTREAM_RMS_NORM_FORWARD,
    apply_muse_glimmer_patches,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model


def _restore_upstream_norms():
    patch_layer_forward(modeling_muse_glimmer.MuseGlimmerRMSNorm, UPSTREAM_RMS_NORM_FORWARD)
    patch_layer_forward(modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm, UPSTREAM_CENTERED_RMS_NORM_FORWARD)
    patch_layer_forward(modeling_muse_glimmer.MuseGlimmerTextDecoderLayer, UPSTREAM_DECODER_LAYER_FORWARD)


@pytest.mark.parametrize("with_scale", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_muse_glimmer_rms_norm_matches_upstream(with_scale: bool, dtype: torch.dtype):
    torch.manual_seed(0)
    norm = modeling_muse_glimmer.MuseGlimmerRMSNorm(dim=64, eps=1e-6, with_scale=with_scale).to(dtype)
    if with_scale:
        with torch.no_grad():
            norm.weight.copy_(torch.randn_like(norm.weight))
    x_ref = torch.randn(2, 5, 64, dtype=dtype, requires_grad=True)
    x_opt = x_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn_like(x_ref)

    try:
        _restore_upstream_norms()
        ref_out = norm(x_ref)
        ref_out.backward(grad_out)
        ref_dx = x_ref.grad.clone()
        ref_dw = norm.weight.grad.clone() if with_scale else None

        if with_scale:
            norm.weight.grad = None
        apply_muse_glimmer_patches()
        opt_out = norm(x_opt)
        opt_out.backward(grad_out)

        atol = 1e-5 if dtype == torch.float32 else 2e-2
        torch.testing.assert_close(opt_out, ref_out, atol=atol, rtol=atol)
        torch.testing.assert_close(x_opt.grad, ref_dx, atol=atol, rtol=atol)
        if with_scale:
            torch.testing.assert_close(norm.weight.grad, ref_dw, atol=atol, rtol=atol)
    finally:
        _restore_upstream_norms()


@pytest.mark.parametrize("grad_weight", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_centered_rms_norm_matches_upstream(grad_weight: bool, dtype: torch.dtype):
    torch.manual_seed(1)
    norm = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm(dim=128, eps=1e-6).to(dtype)
    with torch.no_grad():
        norm.weight.copy_(torch.randn_like(norm.weight))
    norm.weight.requires_grad_(grad_weight)
    x_ref = torch.randn(2, 7, 128, dtype=dtype, requires_grad=True)
    x_opt = x_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn_like(x_ref)

    try:
        _restore_upstream_norms()
        ref_out = norm(x_ref)
        ref_out.backward(grad_out)
        ref_dx = x_ref.grad.clone()
        ref_dw = norm.weight.grad.clone() if grad_weight else None

        norm.weight.grad = None
        apply_muse_glimmer_patches()
        opt_out = norm(x_opt)
        opt_out.backward(grad_out)

        atol = 1e-5 if dtype == torch.float32 else 2e-2
        torch.testing.assert_close(opt_out, ref_out, atol=atol, rtol=atol)
        torch.testing.assert_close(x_opt.grad, ref_dx, atol=atol, rtol=atol)
        if grad_weight:
            torch.testing.assert_close(norm.weight.grad, ref_dw, atol=atol, rtol=atol)
    finally:
        _restore_upstream_norms()


def test_centered_rms_norm_zero_row_preserves_autograd():
    x = torch.empty((0, 128), dtype=torch.bfloat16, requires_grad=True)
    res = torch.empty((0, 128), dtype=torch.bfloat16, requires_grad=True)
    w = torch.zeros(128, dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.zeros(128, dtype=torch.bfloat16, requires_grad=True)
    out = centered_rms_norm(x, w, 1e-6)
    assert out.shape == (0, 128) and out.requires_grad
    res_mid, mlp_in = centered_rms_norm_residual_norm(x, res, w, 1e-6, w2, 1e-6)
    assert res_mid.shape == (0, 128) and mlp_in.shape == (0, 128)
    final = centered_rms_norm_residual_add(mlp_in, res_mid, w, 1e-6)
    assert final.shape == (0, 128) and final.requires_grad
    (out.sum() + final.sum()).backward()
    assert x.grad is not None and x.grad.shape == (0, 128)
    assert res.grad is not None and res.grad.shape == (0, 128)
    assert w.grad is not None and torch.equal(w.grad, torch.zeros_like(w))
    assert w2.grad is not None and torch.equal(w2.grad, torch.zeros_like(w2))


def test_tiny_muse_glimmer_model_parity_and_idempotency():
    torch.manual_seed(2)
    family = TINY_DENSE_FAMILIES["muse_glimmer"]
    model_ref = tiny_family_model(family).float()
    for module in model_ref.modules():
        if isinstance(module, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm):
            with torch.no_grad():
                module.weight.copy_(torch.randn_like(module.weight) * 0.1)
    model_opt = copy.deepcopy(model_ref)
    vocab = model_ref.config.get_text_config().vocab_size
    input_ids = torch.randint(0, vocab, (2, 16), generator=torch.Generator().manual_seed(3))
    labels = input_ids.clone()

    try:
        _restore_upstream_norms()
        ref = model_ref(input_ids=input_ids, labels=labels)
        ref.loss.backward()

        apply_muse_glimmer_patches()
        apply_muse_glimmer_patches()
        opt = model_opt(input_ids=input_ids, labels=labels)
        opt.loss.backward()

        torch.testing.assert_close(opt.loss, ref.loss, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(opt.logits, ref.logits, atol=1e-4, rtol=1e-4)
        for (name, p_ref), (_, p_opt) in zip(model_ref.named_parameters(), model_opt.named_parameters(), strict=True):
            if p_ref.grad is not None:
                torch.testing.assert_close(p_opt.grad, p_ref.grad, atol=1e-4, rtol=1e-4, msg=f"grad mismatch on {name}")
    finally:
        _restore_upstream_norms()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
