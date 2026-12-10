"""The QK-norm/RoPE kernels (``_FusedQKNormRopeFn``) as Triton's interpreter runs them on CPU, against a float64
reference. Imported only by a process that set ``TRITON_INTERPRET=1`` before Triton loaded."""

import torch
import torch.nn.functional as F

from halo.kernels import qk_norm_rope
from tests.common.triton_launch_keys import moved_arguments, recorded_launch_keys

# (batch, seq, q heads, kv heads, head_dim, rope, cos batch): row counts that end mid-program, a multiple of 16 and 1,
# a head_dim whose half is no power of two (masked columns), batched cos tables and NoPE.
_CASES = (
    (1, 13, 8, 2, 128, True, 1),
    (2, 9, 4, 2, 128, True, 2),
    (1, 7, 6, 1, 96, True, 1),
    (2, 5, 4, 2, 64, False, 1),
    (1, 33, 8, 2, 128, True, 1),
    (1, 16, 4, 1, 128, True, 1),
    (1, 1, 1, 1, 64, True, 1),
)


# Arguments that change with a step's row count and RoPE table; none may select a new binary mid-run.
_PER_STEP_ARGUMENTS = {"n_rows", "T", "cos_batch", "scale", "eps"}


def reference_qk_norm_rope(q, k, cos, sin, eps: float, qk_scale: float):
    """MuseGlimmerTextAttention's QK norm, query scale and rotate_half RoPE over ``[B, T, H, D]`` tensors."""
    q_out = F.rms_norm(q, (q.shape[-1],), None, eps) * qk_scale
    k_out = F.rms_norm(k, (k.shape[-1],), None, eps)
    if cos is not None:
        c, s = cos.unsqueeze(2), sin.unsqueeze(2)
        half = q.shape[-1] // 2
        q_out = q_out * c + torch.cat((-q_out[..., half:], q_out[..., :half]), dim=-1) * s
        k_out = k_out * c + torch.cat((-k_out[..., half:], k_out[..., :half]), dim=-1) * s
    return q_out, k_out


def _relative_error(got: torch.Tensor, ref: torch.Tensor) -> float:
    return ((got.double() - ref).norm() / ref.norm()).item()


def interpreted_qk_norm_rope_findings() -> list[str]:
    """Empty when, for fp32 and bf16 inputs, every case's outputs and input gradients sit within the input dtype's
    rounding of the float64 reference, and every case launches each kernel under one key per head count."""
    findings = []
    kernels = (qk_norm_rope._qk_norm_rope_fwd_kernel, qk_norm_rope._qk_norm_rope_bwd_kernel)
    with recorded_launch_keys(kernels) as launches:
        for seed, (bsz, seq, h_q, h_kv, head_dim, rope, cos_batch) in enumerate(_CASES):
            generator = torch.Generator().manual_seed(seed)
            q64 = torch.randn(bsz, seq, h_q, head_dim, generator=generator, dtype=torch.float64)
            k64 = torch.randn(bsz, seq, h_kv, head_dim, generator=generator, dtype=torch.float64)
            angles = torch.randn(cos_batch, seq, head_dim, generator=generator, dtype=torch.float64)
            dq = torch.randn(bsz, seq, h_q, head_dim, generator=generator, dtype=torch.float64)
            dk = torch.randn(bsz, seq, h_kv, head_dim, generator=generator, dtype=torch.float64)
            for dtype, tolerance in ((torch.float32, 1e-5), (torch.bfloat16, 1e-2)):
                q = q64.to(dtype).requires_grad_()
                k = k64.to(dtype).requires_grad_()
                cos, sin = (angles.cos().to(dtype), angles.sin().to(dtype)) if rope else (None, None)
                q_out, k_out = qk_norm_rope._FusedQKNormRopeFn.apply(q, k, cos, sin, 1e-6, 3.87)
                grads = torch.autograd.grad((q_out, k_out), (q, k), (dq.to(dtype), dk.to(dtype)))

                q_ref = q.detach().double().requires_grad_()
                k_ref = k.detach().double().requires_grad_()
                cos64, sin64 = (cos.double(), sin.double()) if rope else (None, None)
                ref_out = reference_qk_norm_rope(q_ref, k_ref, cos64, sin64, 1e-6, 3.87)
                ref_grads = torch.autograd.grad(
                    ref_out, (q_ref, k_ref), (dq.to(dtype).double(), dk.to(dtype).double())
                )
                for name, got, ref in zip(
                    ("q out", "k out", "dq", "dk"), (q_out, k_out, *grads), (*ref_out, *ref_grads), strict=True
                ):
                    error = _relative_error(got, ref)
                    if not error <= tolerance:
                        case = f"{bsz}x{seq}x{h_q}/{h_kv}x{head_dim} rope={rope} {dtype}"
                        findings.append(f"{case}: {name} relative error {error:.2e} over {tolerance:.0e}")
    first: dict[str, tuple] = {}
    for name, names, key in launches:
        moved = set(moved_arguments(names, key, first.setdefault(name, key))) & _PER_STEP_ARGUMENTS
        if moved:
            findings.append(f"{name}: the launch key moved with the step's shape, in {sorted(moved)}")
    if len(launches) != 4 * 2 * len(_CASES):
        findings.append(f"control: {len(launches)} launches recorded for {4 * 2 * len(_CASES)} expected")
    return findings
