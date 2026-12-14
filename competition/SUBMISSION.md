# Submission

## Track
- **Track:** `opt-meta` · **Model:** `meta-models/Muse-Glimmer-30B` · **Category:** `sft-step-time` · **Row:** `muse-glimmer-30b-sft-lora-1gpu`
- **Best-use tracks:** `modal`, `lovable` · **Team lead:** `@Shane12344321` · **Public branch:** `opt-meta`

## What changed and why
Single-GPU LoRA SFT on Muse Glimmer 30B is limited by dispatch overhead at short sequences, activation capacity at large batches, and frozen-backbone matmuls plus recomputation at long sequences. Adding 69 lines across 5 existing Halo files (zero deletions; no trainer, distributed, MoE, or benchmark edits) plus modular Triton kernels and runtime planners addresses all three regimes: static 52-layer CUDA Graphs, cuDNN short-row SDPA (`<=2048`), `FA_CLC=1`, fused norms/RoPE/chunked 202k head, `RowChunkedLoss`, two-tier SAC, MXFP8 frozen GEMMs, FP8-saved SwiGLU, MXFP4 MLP `dgrad`, residual-tape replay with packed dropout masks, ordered dropout-backward folding, and SwiGLU-down packing.

## Result
**`3,791.4 → 13,173.7 tokens/s/GPU` (`3.4746×` / `+247.46%` geo mean)** on 1× B200 (`HuggingFaceH4/ultrachat_200k` `train_sft`, Halo 1.3.0 base `12fac07e14228bdd873c2dd06283f4f0325bb36f`, 25 steps, seed 42, 1 warm-up + 3 repeats/side; 7/7 checks & 728/728 params ok):

| Point | Base → Head (tok/s/GPU) | GiB (B/H) | Point | Base → Head (tok/s/GPU) | GiB (B/H) |
| --- | ---: | ---: | --- | ---: | ---: |
| 1k × 1 | 1,845.9 → 10,199.2 | 61.0/67.3 | 8k × 1 | 4,149.5 → 13,858.8 | 84.7/159.9 |
| 1k × 32 (max) | 4,078.1 → 14,698.9 | 165.9/118.6 | 8k × 4 (max) | 4,220.1 → 13,328.1 | 165.9/159.9 |
| 2k × 1 | 3,771.9 → 13,047.3 | 64.4/84.4 | 16k × 1 | 4,172.8 → 13,598.4 | 111.8/167.1 |
| 2k × 16 (max) | 4,096.4 → 14,382.9 | 165.9/118.6 | 16k × 2 (max) | 4,188.9 → 13,213.1 | 165.9/168.5 |
| 4k × 1 | 3,971.4 → 13,953.5 | 71.2/118.6 | 32k × 1 | 4,032.4 → 11,360.1 | 165.9/171.7 |
| 4k × 8 (max) | 4,081.9 → 14,012.9 | 165.9/118.6 | 32k × 1 (max) | 4,032.4 → 11,360.1 | 165.9/171.7 |

## How to reproduce
`python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1` — 1× B200 on public Halo 1.3.0 Blackwell image (~4 minutes from empty caches).

## What it builds on
[Halo 1.3.0](https://github.com/whitecircle/halo), [Liger Kernel](https://github.com/linkedin/Liger-Kernel), [PyTorch](https://github.com/pytorch/pytorch) (`torch._scaled_mm`, cuDNN SDPA), [Triton](https://github.com/triton-lang/triton), [quack-kernels 0.6.4](https://github.com/Dao-AILab/quack), [FlashAttention-4](https://github.com/Dao-AILab/flash-attention) (`FA_CLC`), and [HuggingFace](https://github.com/huggingface) PEFT, Transformers 5.24.1, and Datasets (`8049631c405ae6576f93f445c6b8166f76f5505a`).

## Limits
All 7 checks pass over 25 steps, but the trajectory is not bitwise-identical to BF16 and long-horizon convergence is untested: frozen projections use MXFP8 forward/attention `dgrad` and MXFP4 MLP `dgrad`; selected SwiGLU layers save FP8 inputs; row chunking, cuDNN SDPA (`<=2048` batch 1), scale-folded head CE, fused kernels, and CUDA Graph capture alter rounding, reduction, and dropout order (`4096x8` step-1 grad norm `0.949 → 1.414`). Single-row shapes trade extra VRAM for speed (`8k × 1`: 159.9 vs 84.7 GiB). Primary stack targets single-GPU Blackwell (`SM >= 10.0`) Muse Glimmer LoRA (rank 64, text-only, non-FSDP); FSDP2 falls back to upstream `MuseGlimmerTextModel.forward`. Training and eval use resident MXFP8 weights (BF16 backing retained for merge/restore; adapter-only save skips frozen reads; full PEFT `state_dict` export raises until restored). Hopper, B300, and non-Muse speedups were not measured.

## Acknowledgment
- Rules read and accepted by: @Shane12344321, 2026-12-06
