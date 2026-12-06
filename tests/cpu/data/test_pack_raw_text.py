"""An EOS-terminated text bake groups accepted documents in logical order, independent of the worker split."""

from itertools import groupby

import pyarrow as pa
import pytest
from datasets import Dataset, load_from_disk
from transformers import PreTrainedTokenizerFast
from trl.data_utils import pack_dataset

from halo.data.pipeline.bulk_encoder import is_stock_fast_tokenizer
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from tests.common.tiny_models import word_level_tokenizer


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
def test_packed_text_matches_accepted_documents_across_worker_boundaries(tmp_path, monkeypatch, strategy):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    words = ["one", "two", "three", "four"]
    tokenizer = word_level_tokenizer(words)
    texts = [" ".join([words[i % 4]] * (i % 13 + 1)) for i in range(2019)]
    texts[:3] = [None, "", "   "]
    texts[999:1002] = ["", None, "   "]
    source = tmp_path / "raw"
    Dataset.from_dict({"body": texts, "labels": list(range(len(texts)))}).save_to_disk(str(source))
    order = [*reversed(range(len(texts))), 2, 3]
    dataset = load_from_disk(str(source), keep_in_memory=False).select(order)
    config = PreprocessingConfig(
        model_name_or_path="word-level",
        mode="text",
        text_field="body",
        pack_sequences=True,
        packing_strategy=strategy,
        max_length=8,
        num_proc=2,
    )
    packed = preprocess_dataset(dataset, tokenizer, config)["train"]

    # The word-level vocabulary assigns 2..5 to the four words and 1 to EOS; whitespace encodes to EOS alone.
    documents = [[words.index(word) + 2 for word in texts[i].split()] + [1] for i in order if texts[i]]
    columns = {"input_ids": documents}
    if strategy == "wrapped":
        columns["document"] = [[i] * len(row) for i, row in enumerate(documents)]
    reference = pack_dataset(Dataset.from_dict(columns), 8, strategy, map_kwargs={"keep_in_memory": True})
    assert set(packed.column_names) == {"input_ids", "seq_lengths"}
    assert list(packed["input_ids"]) == list(reference["input_ids"])
    if strategy == "wrapped":
        lengths = [[len(list(piece)) for _, piece in groupby(row)] for row in reference["document"]]
    else:
        lengths = list(reference["seq_lengths"])
    assert list(packed["seq_lengths"]) == lengths


def test_all_empty_strings_refuse_the_split(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    config = PreprocessingConfig(model_name_or_path="word-level", mode="text", pack_sequences=True, num_proc=1)
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        preprocess_dataset(Dataset.from_dict({"text": ["", None]}), word_level_tokenizer(), config)


def test_empty_zero_row_arrow_split_raises_value_error_not_segfault(tmp_path, monkeypatch):
    """A 0-row Arrow/Parquet dataset has a 0-chunk ChunkedArray; packing must raise ValueError cleanly."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    empty = Dataset(pa.table({"text": pa.chunked_array([], type=pa.string())}))
    assert empty.data.column("text").num_chunks == 0
    config = PreprocessingConfig(model_name_or_path="word-level", mode="text", pack_sequences=True, num_proc=1)
    with pytest.raises(ValueError, match="Cannot pack"):
        preprocess_dataset(empty, word_level_tokenizer(["one"]), config)


def test_fast_tokenizer_subclass_eligibility_and_existing_output_dir_overwrite(tmp_path, monkeypatch):
    """Stock PreTrainedTokenizerFast subclasses qualify for batch encoding; overrides stay scalar; re-baking over an
    existing output_dir falls back cleanly instead of raising FileExistsError."""
    base = word_level_tokenizer(["one", "two"])

    class InheritedFast(PreTrainedTokenizerFast):
        pass

    class OverriddenEncodePlus(PreTrainedTokenizerFast):
        def _encode_plus(self, *args, **kwargs):
            return super()._encode_plus(*args, **kwargs)

    inherited = InheritedFast(tokenizer_object=base.backend_tokenizer, eos_token="<eos>", unk_token="<unk>")
    overridden = OverriddenEncodePlus(tokenizer_object=base.backend_tokenizer, eos_token="<eos>", unk_token="<unk>")
    assert is_stock_fast_tokenizer(inherited) is True
    assert is_stock_fast_tokenizer(overridden) is False

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    out = tmp_path / "out"
    ds = Dataset.from_dict({"text": ["one two", "two one"] * 10})
    config = PreprocessingConfig(
        model_name_or_path="word-level", mode="text", pack_sequences=True, max_length=8, num_proc=1
    )
    preprocess_dataset(ds, inherited, config, output_dir=str(out))
    preprocess_dataset(ds, inherited, config, output_dir=str(out))
    reloaded = load_from_disk(str(out / "train"))
    assert len(reloaded) > 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
