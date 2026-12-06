#!/usr/bin/env python
"""Equivalence and edge-case tests for fast sequence packing, fork-pool packing and hardlink artifact writing."""

from __future__ import annotations

import errno
import os
import shutil

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset, load_from_disk
from trl.data_utils import _pack_bfd, _pack_wrapped, pack_dataset

from halo.data.pipeline.coordinated_map import (
    _PACK_BATCH_ROWS,
    _PACK_ENCODE_SUBCHUNKS,
    _PACK_ENCODE_TAIL_SUBCHUNKS,
    _build_pack_tasks,
    coordinated_pack,
    scratch_dataset_maps,
)
from halo.data.pipeline.sequence_packing import (
    _FLAT_BITMASK_MAX_SEQ_LENGTH,
    _assign_bfd_bins_block,
    _assign_bfd_bins_flat,
    pack_bfd,
    pack_wrapped,
)
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import _try_link_split_to_disk, preprocess_dataset
from tests.common.tiny_models import word_level_tokenizer


def _random_table(
    seed: int,
    num_rows: int,
    seq_length: int,
    *,
    large_list: bool = False,
    value_type: pa.DataType | None = None,
    extra_columns: bool = True,
) -> pa.Table:
    if value_type is None:
        value_type = pa.int32()
    rng = np.random.default_rng(seed)
    kinds = rng.integers(0, 6, size=num_rows)
    lengths = np.empty(num_rows, dtype=np.int64)
    for i, kind in enumerate(kinds):
        if kind == 0:
            lengths[i] = 0
        elif kind == 1:
            lengths[i] = 1
        elif kind == 2:
            lengths[i] = seq_length
        elif kind == 3:
            lengths[i] = int(rng.integers(seq_length + 1, 3 * seq_length + 5))
        elif kind == 4:
            # Exact multiple of seq_length to stress bfd_split remainder handling.
            lengths[i] = 2 * seq_length
        else:
            lengths[i] = int(rng.integers(1, max(2, seq_length)))
    list_type = pa.large_list(value_type) if large_list else pa.list_(value_type)
    ids = [rng.integers(1, 50_000, size=int(n)).tolist() for n in lengths]
    cols = {"input_ids": pa.array(ids, type=list_type)}
    if extra_columns:
        labels = [rng.integers(-100, 50_000, size=int(n)).tolist() for n in lengths]
        cols["labels"] = pa.array(labels, type=list_type)
    return pa.table(cols)


@pytest.mark.parametrize("overflow", ["truncate", "split"])
@pytest.mark.parametrize("seq_length", [1, 7, 32, 64, 128])
@pytest.mark.parametrize("large_list", [False, True])
def test_pack_bfd_matches_trl_on_fuzz_tables(overflow, seq_length, large_list):
    for seed in range(5):
        table = _random_table(seed, 120, seq_length, large_list=large_list)
        expected = _pack_bfd(table, seq_length, on_seq_length_overflow=overflow)
        actual = pack_bfd(table, seq_length, on_seq_length_overflow=overflow)
        assert actual.equals(expected), f"seed={seed} overflow={overflow} seq_length={seq_length} large={large_list}"
        assert actual.schema == expected.schema


@pytest.mark.parametrize("overflow", ["truncate", "split"])
def test_pack_bfd_matches_trl_on_sliced_and_chunked_tables(overflow):
    part_a = _random_table(11, 80, 32, value_type=pa.int64())
    part_b = _random_table(12, 80, 32, value_type=pa.int64())
    chunked = pa.concat_tables([part_a, part_b])
    sliced = chunked.combine_chunks().slice(19, 95)

    for table in (chunked, sliced):
        expected = _pack_bfd(table, 32, on_seq_length_overflow=overflow)
        actual = pack_bfd(table, 32, on_seq_length_overflow=overflow)
        assert actual.equals(expected)
        assert actual.schema == expected.schema


@pytest.mark.parametrize("overflow", ["truncate", "split"])
def test_pack_bfd_handles_empty_and_all_empty_tables(overflow):
    expected_schema = pa.schema(
        [pa.field("input_ids", pa.list_(pa.int32())), pa.field("seq_lengths", pa.list_(pa.int32()))]
    )
    for rows in ([], [[], [], []]):
        table = pa.table({"input_ids": pa.array(rows, type=pa.list_(pa.int32()))})
        actual = pack_bfd(table, 16, on_seq_length_overflow=overflow)
        assert actual.num_rows == 0
        assert actual.schema == expected_schema


@pytest.mark.parametrize("overflow", ["truncate", "split"])
def test_pack_bfd_fallback_handles_non_primitive_and_nullable_columns(overflow):
    table = pa.table(
        {
            "input_ids": pa.array([[1, 2, 3, 4, 5], [], [6, 7], [8, None, 9]], type=pa.list_(pa.int32())),
            "tags": pa.array([["a", "b", "c", "d", "e"], [], ["f", "g"], ["h", "i", "j"]], type=pa.list_(pa.string())),
            "flags": pa.array(
                [[True, False, True, False, True], [], [False, True], [True, True, False]], type=pa.list_(pa.bool_())
            ),
        }
    )
    expected = _pack_bfd(table, 4, on_seq_length_overflow=overflow)
    actual = pack_bfd(table, 4, on_seq_length_overflow=overflow)
    assert actual.equals(expected)
    assert actual.schema == expected.schema


def test_block_bitset_matches_flat_bitmask_and_trl_for_long_context():
    rng = np.random.default_rng(42)
    seq_length = _FLAT_BITMASK_MAX_SEQ_LENGTH + 4_464  # 70_000
    lens = rng.integers(1, seq_length + 1, size=200).tolist()
    order = np.argsort(-np.asarray(lens), kind="stable").tolist()
    sorted_lens = [lens[i] for i in order]

    assert _assign_bfd_bins_block(sorted_lens, order, seq_length) == _assign_bfd_bins_flat(
        sorted_lens, order, seq_length
    )

    # Also verify full pack_bfd through the block-bitset threshold against TRL on compact sequences.
    ids = [[i % 97] * n for i, n in enumerate(lens[:25])]
    table = pa.table({"input_ids": pa.array(ids, type=pa.list_(pa.int32()))})
    expected = _pack_bfd(table, seq_length, on_seq_length_overflow="truncate")
    actual = pack_bfd(table, seq_length, on_seq_length_overflow="truncate")
    assert actual.equals(expected)


@pytest.mark.parametrize("seq_length", [1, 8, 32])
def test_pack_wrapped_matches_trl_values_and_document_lengths(seq_length):
    table = _random_table(7, 60, seq_length, extra_columns=True).combine_chunks().slice(5, 50)
    expected = _pack_wrapped(table, seq_length)
    actual = pack_wrapped(table, seq_length)
    assert actual.drop_columns("seq_lengths").equals(expected)
    assert [sum(pieces) for pieces in actual["seq_lengths"].to_pylist()] == [
        len(row) for row in actual["input_ids"].to_pylist()
    ]
    assert all(piece > 0 for pieces in actual["seq_lengths"].to_pylist() for piece in pieces)


def test_pack_validation_errors():
    bad_col = pa.table({"input_ids": pa.array([1, 2, 3])})
    with pytest.raises(ValueError, match="list or large_list"):
        pack_bfd(bad_col, 8)
    mismatch = pa.table({"input_ids": [[1, 2], [3]], "labels": [[1], [2, 3]]})
    with pytest.raises(ValueError, match="align per row"):
        pack_bfd(mismatch, 8)
    with pytest.raises(ValueError, match="Invalid `on_seq_length_overflow`"):
        pack_bfd(pa.table({"input_ids": [[1]]}), 8, on_seq_length_overflow="drop")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive"):
        pack_bfd(pa.table({"input_ids": [[1]]}), 0)


def test_build_pack_tasks_partitions_rows_with_tapered_tail():
    num_rows = 10 * _PACK_BATCH_ROWS + 37
    tasks, counts = _build_pack_tasks(num_rows, num_workers=8, subchunk_encode=True)
    assert len(counts) == 11
    # Early batches stay whole for in-worker packing, then taper through the middle and tail windows; tiny tail stays 1.
    assert counts[:3] == [1] * 3
    assert counts[3:7] == [_PACK_ENCODE_SUBCHUNKS] * 4
    assert counts[7:10] == [_PACK_ENCODE_TAIL_SUBCHUNKS] * 3
    assert counts[10] == 1
    covered = []
    for batch_idx, _sub_idx, start, end in tasks:
        assert batch_idx * _PACK_BATCH_ROWS <= start < end <= min((batch_idx + 1) * _PACK_BATCH_ROWS, num_rows)
        covered.extend(range(start, end))
    assert covered == list(range(num_rows))

    no_sub_tasks, no_sub_counts = _build_pack_tasks(num_rows, num_workers=8, subchunk_encode=False)
    assert no_sub_counts == [1] * 11
    assert len(no_sub_tasks) == 11


def test_subchunk_encode_pack_matches_single_process_across_batch_boundaries(tmp_path, monkeypatch):
    rng = np.random.default_rng(123)
    num_rows = 2 * _PACK_BATCH_ROWS + 507
    texts = [" ".join(str(x) for x in rng.integers(1, 50, size=int(n))) for n in rng.integers(1, 35, size=num_rows)]
    ds = Dataset.from_dict({"text": texts})

    def _encode(batch: pa.Table) -> pa.Table:
        rows = [[int(tok) for tok in text.split()] + [99] for text in batch["text"].to_pylist()]
        return pa.Table.from_arrays([pa.array(rows, type=pa.list_(pa.int64()))], names=["input_ids"])

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache_1"))
    single = coordinated_pack(ds, seq_length=64, strategy="bfd", num_proc=1, encode_batch=_encode)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache_4"))
    multi = coordinated_pack(ds, seq_length=64, strategy="bfd", num_proc=4, encode_batch=_encode)
    assert multi.with_format(None)[:] == single.with_format(None)[:]
    assert not list((tmp_path / "cache_4").glob("*.parts-*"))
    assert not list((tmp_path / "cache_4").glob("*.tmp-*"))


def test_fork_pool_propagates_worker_exception_and_cleans_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    ds = Dataset.from_dict({"text": ["hello"] * 2_005})

    def _failing_encode(_batch: pa.Table) -> pa.Table:
        raise ValueError("synthetic encode failure")

    with pytest.raises(RuntimeError, match="synthetic encode failure"):
        coordinated_pack(ds, seq_length=16, strategy="bfd", num_proc=2, encode_batch=_failing_encode)
    assert not list((tmp_path / "cache").glob("*.tmp-*"))
    assert not list((tmp_path / "cache").glob("*.parts-*"))


def test_scratch_dataset_maps_pack_matches_trl_without_leaking_files(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    rng = np.random.default_rng(99)
    ids = [rng.integers(1, 500, size=int(n)).tolist() for n in rng.integers(1, 90, size=2_200)]
    ds = Dataset.from_dict({"input_ids": ids})
    reference = pack_dataset(ds, 64, "bfd", map_kwargs={"keep_in_memory": True})

    staging = str(tmp_path / "staging")
    with scratch_dataset_maps(staging):
        packed = coordinated_pack(ds, 64, "bfd", num_proc=4)
        got = packed.with_format(None)[:]
    assert got == reference.with_format(None)[:]
    assert not os.path.exists(staging)


def test_write_artifact_hardlinks_unmodified_arrow_and_survives_scratch_cleanup(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    words = ["alpha", "beta", "gamma", "delta"]
    tokenizer = word_level_tokenizer(words)
    texts = [" ".join([words[i % 4]] * (i % 9 + 1)) for i in range(1_200)]
    raw_dir = tmp_path / "raw"
    Dataset.from_dict({"text": texts}).save_to_disk(str(raw_dir))
    raw = load_from_disk(str(raw_dir))

    config = PreprocessingConfig(
        model_name_or_path="word-level",
        mode="text",
        pack_sequences=True,
        packing_strategy="bfd",
        max_length=16,
        num_proc=2,
    )
    out_dir = tmp_path / "out"
    scratch = str(tmp_path / "scratch")
    with scratch_dataset_maps(scratch):
        result = preprocess_dataset(raw, tokenizer, config, output_dir=str(out_dir))
        train_files = result["train"].cache_files
        assert len(train_files) == 1
        src_inode = os.stat(train_files[0]["filename"]).st_ino
        dst_arrow = out_dir / "train" / "data-00000-of-00001.arrow"
        assert dst_arrow.is_file()
        assert os.stat(dst_arrow).st_ino == src_inode, "unmodified on-disk Arrow cache should be hardlinked"

    assert not os.path.exists(scratch), "scratch cleanup removes the source link"
    reloaded = load_from_disk(str(out_dir))["train"]
    assert len(reloaded) == result["metadata"].total_train_examples
    assert set(reloaded.column_names) == {"input_ids", "seq_lengths"}


def test_try_link_split_falls_back_on_exdev_and_reraises_enospc(tmp_path, monkeypatch):
    src_dir = tmp_path / "src"
    Dataset.from_dict({"input_ids": [[1, 2], [3, 4]]}).save_to_disk(str(src_dir))
    loaded = load_from_disk(str(src_dir))

    # Sliced and column-dropped views must refuse hardlinking (they carry _indices or non-metadata replays).
    assert _try_link_split_to_disk(loaded.select([0]), str(tmp_path / "sliced")) is False
    two_col_dir = tmp_path / "two_col"
    Dataset.from_dict({"input_ids": [[1, 2]], "extra": [[9]]}).save_to_disk(str(two_col_dir))
    dropped = load_from_disk(str(two_col_dir)).remove_columns(["extra"])
    assert _try_link_split_to_disk(dropped, str(tmp_path / "dropped")) is False

    # Cross-device link falls back cleanly and leaves no stray files.
    monkeypatch.setattr(os, "link", lambda _s, _d: (_ for _ in ()).throw(OSError(errno.EXDEV, "cross-device")))
    exdev_dir = tmp_path / "exdev"
    assert _try_link_split_to_disk(loaded, str(exdev_dir)) is False
    assert not list(exdev_dir.glob("*.arrow"))

    # Unexpected I/O error fails loud instead of falling back silently.
    monkeypatch.setattr(os, "link", lambda _s, _d: (_ for _ in ()).throw(OSError(errno.ENOSPC, "no space")))
    with pytest.raises(OSError) as excinfo:
        _try_link_split_to_disk(loaded, str(tmp_path / "enospc"))
    assert excinfo.value.errno == errno.ENOSPC
    shutil.rmtree(tmp_path / "enospc", ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
