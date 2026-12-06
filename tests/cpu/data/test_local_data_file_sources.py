"""A local path classified as a data file loads, the form the rejection-sampling scripts emit; a
``load_from_disk``-only route reads just ``save_to_disk`` directories."""

import json
import multiprocessing
import os
import time
import traceback

import pytest
from datasets import ClassLabel, Dataset, Features, List, Value, load_dataset
from datasets.exceptions import DatasetGenerationError
from datasets.table import InMemoryTable, MemoryMappedTable

from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.packed_text import supports_text_pack
from halo.data.sources import loading
from halo.data.sources.loading import (
    load_dataset_from_source,
    load_datasets,
    local_parquet_copy_in_child,
    local_parquet_table_in_thread,
)
from halo.data.sources.paths import parse_dataset_source
from tests.common.tiny_models import word_level_tokenizer

ROWS = [{"prompt": "a", "label": 0}, {"prompt": "b", "label": 1}, {"prompt": "c", "label": 2}]
CAST_ERROR = "Couldn't cast array of type struct<role: string, content: string, thinking: string>"


def test_jsonl_file_loads_the_rows_it_contains(tmp_path):
    path = tmp_path / "samples.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in ROWS))

    assert parse_dataset_source(str(path))[0] == "local"
    loaded = load_dataset_from_source(str(path))

    train = loaded["train"] if not isinstance(loaded, Dataset) else loaded
    assert len(train) == len(ROWS), f"expected {len(ROWS)} rows, got {len(train)}"
    assert train["prompt"] == ["a", "b", "c"]


@pytest.mark.parametrize("suffix", [".json", ".parquet", ".csv"])
def test_every_advertised_file_extension_loads(tmp_path, suffix):
    """Each extension `parse_dataset_source` accepts needs a builder, or the claim is false."""
    path = tmp_path / f"samples{suffix}"
    dataset = Dataset.from_list(ROWS)
    if suffix == ".json":
        path.write_text(json.dumps(ROWS))
    elif suffix == ".parquet":
        dataset.to_parquet(str(path))
    else:
        dataset.to_csv(str(path))

    loaded = load_dataset_from_source(str(path))
    train = loaded["train"] if not isinstance(loaded, Dataset) else loaded
    assert len(train) == len(ROWS)


def test_saved_directory_still_loads_through_load_from_disk(tmp_path):
    """The file branch must not capture the directory form it shares a source type with."""
    directory = tmp_path / "saved"
    Dataset.from_list(ROWS).save_to_disk(str(directory))

    loaded = load_dataset_from_source(str(directory))
    assert len(loaded) == len(ROWS)


def test_a_missing_data_file_raises_a_named_error(tmp_path):
    """Fail loud and say which forms are legal: a silent empty dataset trains on nothing."""
    with pytest.raises(FileNotFoundError, match="save_to_disk"):
        load_dataset_from_source(str(tmp_path / "absent.jsonl"))


def test_a_failed_data_file_load_shows_the_error_datasets_chained(tmp_path, monkeypatch):
    """``datasets`` raises ``DatasetGenerationError`` over the error that names the problem, here a message key first
    seen after the loader's first chunk; without it the traceback only says the generation failed."""

    def late_key_load(*args, **kwargs):
        try:
            raise TypeError(CAST_ERROR)
        except TypeError as cast:
            raise DatasetGenerationError("An error occurred while generating the dataset") from cast

    monkeypatch.setattr(loading, "load_dataset", late_key_load)
    path = tmp_path / "late-key.jsonl"
    path.write_text(json.dumps(ROWS[0]))

    with pytest.raises(DatasetGenerationError) as raised:
        load_datasets(str(path), None, None, conversation_field="prompt", template_columns={})
    assert CAST_ERROR in "".join(traceback.format_exception(raised.value))


def _write_typed_parquet(path, rows: int, offset: int = 0) -> None:
    features = Features(
        {"text": Value("string"), "tags": List(Value("string")), "label": ClassLabel(names=["no", "yes"])}
    )
    texts = [None if i % 7 == 0 else f"row {i + offset}" for i in range(rows)]
    Dataset.from_dict(
        {"text": texts, "tags": [[str(i)] * (i % 3) for i in range(rows)], "label": [i % 2 for i in range(rows)]},
        features=features,
    ).to_parquet(str(path))


def test_a_parquet_file_loads_the_rows_and_features_the_builder_reads(tmp_path, monkeypatch):
    """Past one Arrow record batch, with nulls, a list and a ClassLabel the schema metadata alone carries."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    path = tmp_path / "samples.parquet"
    _write_typed_parquet(path, 2500)

    train = load_dataset_from_source(str(path))["train"]
    reference = load_dataset("parquet", data_files=str(path), cache_dir=str(tmp_path / "reference"))["train"]

    assert train.features == reference.features
    assert train.data.table.equals(reference.data.table)
    assert isinstance(train.data, MemoryMappedTable)
    assert train.cache_files[0]["filename"].startswith(str(tmp_path / "cache"))


def test_a_threaded_parquet_read_loads_the_same_rows_without_an_arrow_copy(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    path = tmp_path / "samples.parquet"
    _write_typed_parquet(path, 2500)

    with local_parquet_table_in_thread(str(path), "text") as read:
        pass
    assert read.error is None and read.table is not None
    train = load_dataset_from_source(str(path), local_parquet_table=read.table)["train"]
    reference = load_dataset("parquet", data_files=str(path), cache_dir=str(tmp_path / "reference"))["train"]

    assert train.features == reference.features
    assert train.data.table.equals(reference.data.table)
    assert isinstance(train.data, InMemoryTable)
    assert train.cache_files == []
    assert train._fingerprint == loading._local_parquet_copy(str(path))[0]
    cache = tmp_path / "cache"
    copies = list(cache.glob("parquet-*.arrow")) if cache.exists() else []
    assert copies == []


def test_a_threaded_read_of_a_nonstring_text_column_keeps_the_copy_path(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    path = tmp_path / "samples.parquet"
    Dataset.from_dict({"text": [1, 2, 3]}).to_parquet(str(path))

    with local_parquet_table_in_thread(str(path), "text") as read:
        pass

    assert read.table is None
    assert list((tmp_path / "cache").glob("parquet-*.arrow"))


@pytest.mark.parametrize(("memory_multiplier", "in_memory"), [(2, False), (4, True)])
def test_a_threaded_read_respects_the_host_memory_budget(tmp_path, monkeypatch, memory_multiplier, in_memory):
    """At exactly a quarter of available RAM the input is small enough; below that budget it keeps the mmap path."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    path = tmp_path / "samples.parquet"
    _write_typed_parquet(path, 100)
    with loading.pq.ParquetFile(str(path)) as parquet:
        uncompressed = sum(
            parquet.metadata.row_group(group).total_byte_size for group in range(parquet.metadata.num_row_groups)
        )
    monkeypatch.setattr(loading, "_available_host_ram_bytes", lambda: uncompressed * memory_multiplier)

    with local_parquet_table_in_thread(str(path), "text") as read:
        pass

    assert read.error is None
    assert (read.table is not None) == in_memory
    assert bool(list((tmp_path / "cache").glob("parquet-*.arrow"))) != in_memory


def test_a_failed_threaded_parquet_read_raises_on_exit(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    path = tmp_path / "samples.parquet"
    _write_typed_parquet(path, 10)

    def failing_read(*args, **kwargs):
        raise ValueError("decode failed")

    monkeypatch.setattr(loading.pq, "read_table", failing_read)
    with pytest.raises(ValueError, match="decode failed"), local_parquet_table_in_thread(str(path), "text"):
        pass


def test_a_loaded_parquet_split_takes_the_fused_text_pack_at_several_workers(tmp_path, monkeypatch):
    """A memory-mapped local Parquet input remains eligible for multiprocess fused packing."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    path = tmp_path / "samples.parquet"
    _write_typed_parquet(path, 50)
    config = PreprocessingConfig(model_name_or_path="word-level", mode="text", pack_sequences=True, num_proc=2)

    train = load_dataset_from_source(str(path))["train"]
    assert supports_text_pack(train, word_level_tokenizer(["row"]), config)


def test_a_parquet_reload_reuses_its_arrow_copy_until_the_source_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    path = tmp_path / "samples.parquet"
    _write_typed_parquet(path, 40)

    first = load_dataset_from_source(str(path))["train"]
    copy = first.cache_files[0]["filename"]
    written = os.stat(copy).st_mtime_ns
    again = load_dataset_from_source(str(path))["train"]
    assert again.cache_files[0]["filename"] == copy and os.stat(copy).st_mtime_ns == written
    assert again._fingerprint == first._fingerprint

    _write_typed_parquet(path, 40, offset=1000)
    changed = load_dataset_from_source(str(path))["train"]
    assert changed._fingerprint != first._fingerprint
    assert changed["text"][1] == "row 1001"
    assert not [name for name in os.listdir(tmp_path / "cache") if ".tmp-" in name]


def _partials(tmp_path) -> list[str]:
    cache = tmp_path / "cache"
    return [name for name in os.listdir(cache) if ".tmp-" in name] if cache.exists() else []


def test_a_parquet_copy_written_in_a_child_is_mapped_without_a_second_write(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    path, writer_pid = tmp_path / "samples.parquet", tmp_path / "writer.pid"
    _write_typed_parquet(path, 1500)
    write = loading._write_local_parquet_copy

    def recorded_write(*args):
        writer_pid.write_text(str(os.getpid()))
        write(*args)

    monkeypatch.setattr(loading, "_write_local_parquet_copy", recorded_write)
    with local_parquet_copy_in_child(str(path)):
        pass
    monkeypatch.setattr(loading, "_write_local_parquet_copy", lambda *args: pytest.fail("the copy was written twice"))
    train = load_dataset_from_source(str(path))["train"]

    assert int(writer_pid.read_text()) != os.getpid()
    reference = load_dataset("parquet", data_files=str(path), cache_dir=str(tmp_path / "reference"))["train"]
    assert train.features == reference.features and train.data.table.equals(reference.data.table)
    assert not multiprocessing.active_children()


def test_a_failed_child_copy_raises_and_leaves_no_partial_file(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    path = tmp_path / "samples.parquet"
    _write_typed_parquet(path, 10)

    def failing_write(path, target, partial):
        os.makedirs(os.path.dirname(partial), exist_ok=True)
        open(partial, "w").close()
        raise ValueError("unreadable row group")

    monkeypatch.setattr(loading, "_write_local_parquet_copy", failing_write)
    with pytest.raises(RuntimeError, match="failed in its child process"), local_parquet_copy_in_child(str(path)):
        pass
    assert not _partials(tmp_path) and not multiprocessing.active_children()


def test_a_raising_block_kills_the_child_and_removes_its_partial_file(tmp_path, monkeypatch):
    """A failed tokenizer load must not wait out the copy of a large input, nor leave its half."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    path, started = tmp_path / "samples.parquet", tmp_path / "started"
    _write_typed_parquet(path, 10)

    def stalled_write(path, target, partial):
        os.makedirs(os.path.dirname(partial), exist_ok=True)
        open(partial, "w").close()
        started.touch()
        time.sleep(60)

    monkeypatch.setattr(loading, "_write_local_parquet_copy", stalled_write)
    began = time.monotonic()
    with pytest.raises(OSError, match="no tokenizer"), local_parquet_copy_in_child(str(path)):
        while not started.exists():
            time.sleep(0.01)
        raise OSError("no tokenizer")
    assert time.monotonic() - began < 30
    assert not _partials(tmp_path) and not multiprocessing.active_children()


def test_any_other_source_runs_the_block_without_a_child(tmp_path):
    path = tmp_path / "samples.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in ROWS))
    with local_parquet_copy_in_child(str(path)):
        assert not multiprocessing.active_children()


def test_parquet_glob_loads_all_matching_files(tmp_path, monkeypatch):
    """Multi-file Parquet globs fall back to datasets' Parquet builder rather than failing os.stat."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    Dataset.from_dict({"text": ["a", "b"]}).to_parquet(str(tmp_path / "part-0.parquet"))
    Dataset.from_dict({"text": ["c", "d"]}).to_parquet(str(tmp_path / "part-1.parquet"))
    loaded = load_dataset_from_source(str(tmp_path / "part-*.parquet"))["train"]
    assert sorted(loaded["text"]) == ["a", "b", "c", "d"]


def test_available_host_ram_respects_cgroup_cap(monkeypatch):
    monkeypatch.setattr(loading, "_cgroup_available_ram_bytes", lambda: 1024)
    assert loading._available_host_ram_bytes() == 1024


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
