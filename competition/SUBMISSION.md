# Submission

## Track

- Track: opt-mistral | Model: mistralai/Mistral-Small-4-119B-2603 | Category: data-processing
- Reference row: mistral-small-4-data-processing-cpu16 | Best-use tracks: modal
- Team lead: @Shane12344321 | Public fork branch: opt-mistral

## What changed and why

Stock Halo's offline raw-text preparation spends most of its time in Python `json.load` of large tokenizer files, multi-pass `datasets.map` serialization, Python-loop BFD sequence packing, and copying Arrow caches to disk. Inside `halo/data/` (`+1,619/-69` lines across 8 model-agnostic files; zero model-specific, trainer, or benchmark edits), we added five bit-exact optimizations: direct local Rust fast-tokenizer loading, a 4-stage streaming local Parquet pipeline overlapping I/O with tokenizer load and packing, zero-copy Arrow-to-Awkward bulk Rust tokenization via `gigatoken` guarded by HF equivalence probes, C-speed bitmask BFD/wrapped packing on Arrow list tables, and zero-copy Arrow hardlinking on finalization. Superseded prototypes were pruned before final measurement.

## Result

Measured on `mistral-small-4-data-processing-cpu16` (`HuggingFaceFW/fineweb-edu` `sample-10BT`, 100,000 rows, `mistralai/Mistral-Small-4-119B-2603` tokenizer, CPU-only, 16 workers on pinned CPUs 0–15 inside a 1× B200 container, `seed: null`, 1 warm-up + 3 interleaved cold repeats/side vs `12fac07e1422`):

| Point | Base (rows/s) | Head (rows/s) | Bake Gain | Whole-launch (base / head) | Checks |
| --- | ---: | ---: | ---: | --- | --- |
| whole sample | 5,590.7 | 67,704.8 | **12.110×** (+1111.04%) | 31.3 s / 15.1 s (−16.2 s) | inputs, batch_digests, cold_launches, whole_launch ok |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

Config `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`; 1× B200 machine convention (CPU-only, 16 pinned CPUs) in Halo 1.3.0; ~2 min cold start (`82 s` head / `104 s` base in R615, matching `batch_digests_sha256` `d3ff5e013d17733f17fa7857e9d5b786303d4af0665f0ace9ef23801cd9d92ae`).

## What it builds on

[Halo 1.3.0](https://github.com/whitecircle/halo) (`12fac07e1422`), [gigatoken 0.9.0](https://pypi.org/project/gigatoken/), [Awkward Array 2.12.0](https://awkward-array.org/), [PyArrow 24.0.0](https://arrow.apache.org/docs/python/), [HF Tokenizers / Transformers / Datasets / TRL](https://huggingface.co/docs), [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (`87f09149ef47`), [Mistral-Small-4-119B-2603](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603) (`a11f36bebf70`).

## Limits

Accelerates offline CPU raw-text preparation only—not GPU training step time (whole-launch wall time drops `31.3 s → 15.1 s` as Python startup dominates at `1.48 s` bake time). The 4-stage streaming path requires local Parquet, `mode=text`, `append_eos=true`, `tokenizer_backend=hf`, single-rank execution, stock `PreTrainedTokenizerFast`, and passing `gigatoken` equivalence probes; other workloads fall back cleanly. Official throughput is measured on `mistral-small-4-data-processing-cpu16` only.

## Acknowledgment

- Rules read and accepted by: @Shane12344321, 2026-12-05
