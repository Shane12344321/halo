"""The FP8-saved SwiGLU kernels (``halo.kernels.fused_glu_fp8``) as Triton's interpreter runs them on CPU, against
fused_glu's SiLU kernels and the torch quantizer. Imported only by a process that set ``TRITON_INTERPRET=1`` before
Triton loaded."""

import torch

from halo.kernels import fused_glu, fused_glu_fp8
from halo.kernels.fused_glu import GluCombine
from tests.common.triton_launch_keys import moved_arguments, recorded_launch_keys

# A partial last row program (5 rows of 4 per program) and a partial last column program (17 blocks of 16).
_CASES = ((5, 96), (64, 544), (1, 96))


def _inputs(rows: int, width: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    gate = (torch.randn(rows, width, generator=generator) * 3).to(torch.bfloat16)
    up = torch.randn(rows, width, generator=generator).to(torch.bfloat16)
    grad_out = torch.randn(rows, width, generator=generator).to(torch.bfloat16)
    return gate, up, grad_out


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(torch.uint8) if tensor.element_size() == 1 else tensor.view(torch.int16)


def _codes_more_than_one_step_apart(codes: torch.Tensor, reference: torch.Tensor) -> int:
    """Codes off torch's by more than one e4m3 step, or in sign. The interpreter's fp32-to-e4m3 conversion need not
    round to nearest even as the compiled kernel and torch do, so an adjacent code is its rounding; a wrong scale,
    block or column moves codes further."""
    bits, ref_bits = _bits(codes).to(torch.int16), _bits(reference).to(torch.int16)
    same_sign = (bits & 0x80) == (ref_bits & 0x80)
    return int((~same_sign | ((bits & 0x7F) - (ref_bits & 0x7F)).abs().gt(1)).sum())


def interpreted_fp8_glu_findings() -> list[str]:
    """Empty when every case matches bit for bit and every forward launch keys alike whatever its row count."""
    findings = []
    silu = GluCombine.silu()
    kernels = (fused_glu_fp8._silu_mul_fp8_fwd_kernel, fused_glu_fp8._silu_mul_fp8_bwd_kernel)
    with recorded_launch_keys(kernels) as launches:
        for seed, (rows, width) in enumerate(_CASES):
            gate, up, grad_out = _inputs(rows, width, seed)
            out, gate_q, gate_s, up_q, up_s = fused_glu_fp8.launch_silu_mul_fp8_forward(gate, up)
            if not torch.equal(_bits(out), _bits(fused_glu._glu_forward(gate, up, silu))):
                findings.append(f"{rows}x{width}: forward output differs from fused_glu's")
            for name, (codes, scales), source in (("gate", (gate_q, gate_s), gate), ("up", (up_q, up_s), up)):
                ref_codes, ref_scales = fused_glu_fp8.quantize_glu_input_eager(source)
                if not torch.equal(scales, ref_scales):
                    findings.append(f"{rows}x{width}: {name} scales differ from the torch quantizer")
                far = _codes_more_than_one_step_apart(codes, ref_codes)
                if far:
                    findings.append(f"{rows}x{width}: {name} has {far} codes more than one e4m3 step from torch's")
            dgate, dup = fused_glu_fp8.launch_silu_mul_fp8_backward(
                gate_q, gate_s, up_q, up_s, grad_out, torch.bfloat16
            )
            decoded = [
                fused_glu_fp8.dequantize_glu_input_eager(codes, scales).to(torch.bfloat16)
                for codes, scales in ((gate_q, gate_s), (up_q, up_s))
            ]
            ref_dgate, ref_dup = torch.empty_like(gate), torch.empty_like(up)
            fused_glu._glu_backward(decoded[0], decoded[1], grad_out, ref_dgate, ref_dup, silu)
            if not torch.equal(_bits(dgate), _bits(ref_dgate)) or not torch.equal(_bits(dup), _bits(ref_dup)):
                findings.append(f"{rows}x{width}: backward differs from fused_glu's at the decoded inputs")
    forward_keys = {}
    for name, names, key in launches:
        if name == kernels[0].__name__:
            forward_keys.setdefault(key[names.index("width")], []).append((names, key))
    for width, keyed in forward_keys.items():
        for names, key in keyed[1:]:
            moved = moved_arguments(names, key, keyed[0][1])
            if moved:
                findings.append(f"width {width}: a row count moved the forward's launch key in {moved}")
    if not any(len(keyed) > 1 for keyed in forward_keys.values()):
        findings.append("control: no width launched twice, so the launch-key check compared nothing")
    return findings
