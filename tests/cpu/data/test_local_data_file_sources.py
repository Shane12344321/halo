"""A local path classified as a data file loads, the form the rejection-sampling scripts emit; a
``load_from_disk``-only route reads just ``save_to_disk`` directories."""

import json
import os
import traceback

import pytest
from datasets import ClassLabel, Dataset, Features, List, Value, load_dataset
from datasets.exceptions import DatasetGenerationError
from datasets.table import MemoryMappedTable

from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.packed_text import supports_text_pack
from halo.data.sources import loading
from halo.data.sources.loading import load_dataset_from_source, load_datasets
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


def test_a_loaded_parquet_split_takes_the_fused_text_pack_at_several_workers(tmp_path, monkeypatch):
    """The fused pack reopens its source by path in each worker; an in-memory table would send it the unfused path."""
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
