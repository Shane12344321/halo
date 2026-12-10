#!/usr/bin/env python
"""Forward and backward parity of ``fused_qk_norm_rope`` for both RoPE and NoPE layers across FP32 and BF16."""

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.qk_norm_rope import fused_qk_norm_rope
from tests.common.repo import probe_findings


def _reference_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float,
    qk_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Matches MuseGlimmerTextAttention: (B, T, H, D) -> transpose(1,2) -> qk_norm -> *scale -> RoPE -> transpose(1,2).
    qt = F.rms_norm(q.transpose(1, 2), (q.shape[-1],), None, eps) * qk_scale
    kt = F.rms_norm(k.transpose(1, 2), (k.shape[-1],), None, eps)
    if cos is not None and sin is not None:
        c = cos.unsqueeze(1)
        s = sin.unsqueeze(1)
        half = qt.shape[-1] // 2
        qt = qt * c + torch.cat((-qt[..., half:], qt[..., :half]), dim=-1) * s
        kt = kt * c + torch.cat((-kt[..., half:], kt[..., :half]), dim=-1) * s
    return qt.transpose(1, 2), kt.transpose(1, 2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("use_rope", [True, False], ids=["rope", "nope"])
@pytest.mark.parametrize("cos_batch", [1, 2], ids=["bcast_cos", "batched_cos"])
def test_fused_qk_norm_rope_matches_reference_forward_and_backward(dtype, use_rope, cos_batch):
    torch.manual_seed(19)
    bsz, seq_len, h_q, h_kv, head_dim = 2, 13, 8, 2, 128
    eps, qk_scale = 1e-5, 3.87

    q_ref = torch.randn(bsz, seq_len, h_q, head_dim, dtype=dtype, requires_grad=True)
    k_ref = torch.randn(bsz, seq_len, h_kv, head_dim, dtype=dtype, requires_grad=True)
    q_ours = q_ref.detach().clone().requires_grad_(True)
    k_ours = k_ref.detach().clone().requires_grad_(True)

    if use_rope:
        angles = torch.randn(cos_batch, seq_len, head_dim, dtype=dtype)
        cos, sin = torch.cos(angles), torch.sin(angles)
    else:
        cos = sin = None

    dq_up = torch.randn(bsz, seq_len, h_q, head_dim, dtype=dtype)
    dk_up = torch.randn(bsz, seq_len, h_kv, head_dim, dtype=dtype)

    qo_ref, ko_ref = _reference_qk_norm_rope(q_ref, k_ref, cos, sin, eps, qk_scale)
    qo_ours, ko_ours = fused_qk_norm_rope(q_ours, k_ours, cos, sin, eps, qk_scale)

    atol = 1e-5 if dtype == torch.float32 else 2e-2
    rtol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(qo_ours, qo_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(ko_ours, ko_ref, atol=atol, rtol=rtol)

    ((qo_ref * dq_up).sum() + (ko_ref * dk_up).sum()).backward()
    ((qo_ours * dq_up).sum() + (ko_ours * dk_up).sum()).backward()

    torch.testing.assert_close(q_ours.grad, q_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(k_ours.grad, k_ref.grad, atol=atol, rtol=rtol)


@pytest.mark.parametrize("only_output", ["q", "k"])
def test_fused_qk_norm_rope_single_output_backward(only_output):
    """Backward through only Q or only K (where the other grad_output is None) produces exact gradients."""
    torch.manual_seed(29)
    q_ref = torch.randn(2, 7, 4, 32, requires_grad=True)
    k_ref = torch.randn(2, 7, 2, 32, requires_grad=True)
    q_ours = q_ref.detach().clone().requires_grad_(True)
    k_ours = k_ref.detach().clone().requires_grad_(True)
    angles = torch.randn(1, 7, 32)
    cos, sin = torch.cos(angles), torch.sin(angles)

    qo_ref, ko_ref = _reference_qk_norm_rope(q_ref, k_ref, cos, sin, 1e-5, 3.87)
    qo_ours, ko_ours = fused_qk_norm_rope(q_ours, k_ours, cos, sin, 1e-5, 3.87)

    if only_output == "q":
        qo_ref.sum().backward()
        qo_ours.sum().backward()
        torch.testing.assert_close(q_ours.grad, q_ref.grad, atol=1e-5, rtol=1e-5)
        assert k_ours.grad is None or torch.equal(k_ours.grad, torch.zeros_like(k_ours))
    else:
        ko_ref.sum().backward()
        ko_ours.sum().backward()
        torch.testing.assert_close(k_ours.grad, k_ref.grad, atol=1e-5, rtol=1e-5)
        assert q_ours.grad is None or torch.equal(q_ours.grad, torch.zeros_like(q_ours))


_INTERPRETED_MARKER = "QK_NORM_ROPE_MISMATCHES:"
_INTERPRETED_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.kernels.qk_norm_rope_kernel_reference import interpreted_qk_norm_rope_findings
print({_INTERPRETED_MARKER!r} + "|".join(interpreted_qk_norm_rope_findings()))
"""


def test_the_kernels_match_a_float64_reference_under_the_interpreter() -> None:
    """In a fresh process: the forward and backward kernels' outputs and gradients within fp32 and bf16 rounding of a
    float64 reference, over partial programs, masked columns, batched cos tables and NoPE; and no row count or RoPE
    table selects a new binary."""
    assert probe_findings(_INTERPRETED_PROBE, _INTERPRETED_MARKER) == []


def test_the_cuda_kernels_match_a_float64_reference_at_muse_glimmer_heads() -> None:
    """32 query and 2 KV heads of 128 over 1,000 bf16 tokens: outputs and gradients within bf16 rounding of float64."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    torch.manual_seed(5)
    q = torch.randn(1, 1000, 32, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 1000, 2, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    angles = torch.randn(1, 1000, 128, device="cuda")
    cos, sin = angles.cos().to(torch.bfloat16), angles.sin().to(torch.bfloat16)
    dq, dk = torch.randn_like(q), torch.randn_like(k)
    for c, s in ((cos, sin), (None, None)):
        outs = fused_qk_norm_rope(q, k, c, s, 1e-6, 3.87)
        grads = torch.autograd.grad(outs, (q, k), (dq, dk))
        q64, k64 = (t.detach().double().requires_grad_() for t in (q, k))
        refs = _reference_qk_norm_rope(
            q64, k64, *((c.double(), s.double()) if c is not None else (None, None)), 1e-6, 3.87
        )
        ref_grads = torch.autograd.grad(refs, (q64, k64), (dq.double(), dk.double()))
        for got, ref in zip((*outs, *grads), (*refs, *ref_grads), strict=True):
            assert ((got.double() - ref).norm() / ref.norm()).item() < 1e-2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
