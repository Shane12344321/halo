"""The MXFP8 quantizer kernel (``launch_quantize_mxfp8_blocked``) as Triton's interpreter runs it on CPU, against the
eager quantizer. Imported only by a process that set ``TRITON_INTERPRET=1`` before Triton loaded."""

import torch

from halo.kernels import mxfp8_frozen_linear
from halo.kernels.mxfp8_frozen_linear import from_blocked_scales, quantize_mxfp8_blocked_eager
from tests.common.triton_launch_keys import moved_arguments, recorded_launch_keys
from tests.cpu.kernels.fp8_glu_kernel_reference import interpreted_e4m3_codes

# Partial row tiles, a partial last scale atom (5 and 3 blocks), full tiles and one row; every case but 128 x 256 ends
# mid-program.
_CASES = ((130, 160), (128, 256), (1, 32), (257, 96), (300, 4096))


def _inputs(rows: int, k: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    x = (torch.randn(rows, k, generator=generator) * 10.0).to(torch.bfloat16)
    if rows > 3:
        x[0, :32] = 0.0
        x[1, :32] *= 1e-30
        x[2, -32:] *= 1e4
        x[3, 0] = float("inf")
    return x


def interpreted_mxfp8_quantize_findings() -> list[str]:
    """Empty when every case's scales match the eager quantizer bit for bit (padding included), every finite row's
    codes match the interpreter's own e4m3 conversion, and every shape launches under the first one's key."""
    findings = []
    rounding_seen = False
    kernel = mxfp8_frozen_linear._quantize_mxfp8_blocked_kernel
    with recorded_launch_keys((kernel,)) as launches:
        for seed, (rows, k) in enumerate(_CASES):
            x = _inputs(rows, k, seed)
            codes, scales = mxfp8_frozen_linear.launch_quantize_mxfp8_blocked(x)
            ref_codes, ref_scales = quantize_mxfp8_blocked_eager(x)
            if not torch.equal(scales.view(torch.uint8), ref_scales.view(torch.uint8)):
                findings.append(f"{rows}x{k}: blocked scales differ from the eager quantizer")
            finite = x.float().isfinite().all(dim=1)
            row_scales = from_blocked_scales(ref_scales.view(torch.uint8), rows, k // 32)
            interpreted = interpreted_e4m3_codes(x[finite], row_scales[finite])
            rounding_seen |= not torch.equal(interpreted.view(torch.uint8), ref_codes[finite].view(torch.uint8))
            differing = int((codes[finite].view(torch.uint8) != interpreted.view(torch.uint8)).sum())
            if differing:
                findings.append(f"{rows}x{k}: {differing} codes off the interpreter's conversion")
    if not rounding_seen:
        findings.append("control: the interpreter's conversion matched torch's everywhere, so it went untested")
    if len(launches) != len(_CASES):
        findings.append(f"control: {len(launches)} launches recorded for {len(_CASES)} cases")
    for (rows, k), (_, names, key) in zip(_CASES[1:], launches[1:], strict=False):
        moved = moved_arguments(names, key, launches[0][2])
        if moved:
            findings.append(f"{rows}x{k}: the launch key moved from the first case's in {moved}")
    return findings
