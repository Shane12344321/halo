"""An EOS-terminated text bake groups accepted documents in logical order, independent of the worker split."""

import sys
from itertools import groupby

import pyarrow as pa
import pytest
from datasets import Dataset, Features, Value, load_from_disk
from transformers import PreTrainedTokenizerFast
from trl.data_utils import pack_dataset

from halo.data.pipeline import coordinated_map
from halo.data.pipeline.map_cache_key import rank_stable_dataset_id
from halo.data.pipeline.text_rows import encode_text_document
from halo.data.preprocessed import packed_text as packed_text_module
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.packed_text import _encode_documents, pack_text_dataset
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


@pytest.mark.skipif(sys.platform != "linux", reason="the copy-on-write pack pool is Linux-only")
def test_an_in_memory_text_pack_uses_the_fork_pool(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    used = []
    real_pack_in_fork_pool = coordinated_map._pack_in_fork_pool

    def recording_pack_in_fork_pool(*args, **kwargs):
        used.append(True)
        return real_pack_in_fork_pool(*args, **kwargs)

    monkeypatch.setattr(coordinated_map, "_pack_in_fork_pool", recording_pack_in_fork_pool)
    tokenizer = word_level_tokenizer(["one", "two"])
    texts = ["one two one", "two one"] * 600
    config = PreprocessingConfig(
        model_name_or_path="word-level", mode="text", pack_sequences=True, max_length=8, num_proc=2
    )

    packed = preprocess_dataset(Dataset.from_dict({"text": texts}), tokenizer, config)["train"]

    ids = {"one": 2, "two": 3}
    documents = [[ids[word] for word in text.split()] + [tokenizer.eos_token_id] for text in texts]
    reference = pack_dataset(Dataset.from_dict({"input_ids": documents}), 8, "bfd", map_kwargs={"keep_in_memory": True})
    assert used == [True]
    assert list(packed["input_ids"]) == list(reference["input_ids"])
    assert list(packed["seq_lengths"]) == list(reference["seq_lengths"])


def test_a_reordered_mapped_pack_cache_identity_follows_the_selection(tmp_path, monkeypatch):
    """Two same-length selections of one mapped file share its cache path; the source fingerprint is what keeps their
    coordinated pack outputs from keying alike."""
    source = tmp_path / "raw"
    Dataset.from_dict({"text": ["one", "two", "one two"]}).save_to_disk(source)
    base = load_from_disk(str(source), keep_in_memory=False)
    identities = []

    def capture_pack(rows, *args, **kwargs):
        identities.append(rank_stable_dataset_id(rows))
        return rows

    monkeypatch.setattr(packed_text_module, "coordinated_pack", capture_pack)
    tokenizer = word_level_tokenizer(["one", "two"])
    config = PreprocessingConfig(model_name_or_path="word-level", mode="text", pack_sequences=True, num_proc=1)

    for order in ([0, 2], [2, 0]):
        pack_text_dataset(base.select(order, keep_in_memory=True), tokenizer, config, "train")

    assert identities[0] != identities[1]


def test_all_empty_strings_refuse_the_split(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    config = PreprocessingConfig(model_name_or_path="word-level", mode="text", pack_sequences=True, num_proc=1)
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        preprocess_dataset(Dataset.from_dict({"text": ["", None]}), word_level_tokenizer(), config)


@pytest.mark.parametrize("split_special_tokens", [True, False])
def test_batch_ids_match_scalar_with_stale_padding_and_truncation(split_special_tokens):
    tokenizer = word_level_tokenizer(["one", "two"])
    tokenizer.split_special_tokens = split_special_tokens
    texts = ["one<eos>two", " \t\n", "one two one", "<unk><eos>", "\u00e9", ""]
    eos = tokenizer.eos_token_id
    expected = [encode_text_document(text, tokenizer, eos, None) for text in texts]
    tokenizer.backend_tokenizer.enable_padding(length=8)
    tokenizer.backend_tokenizer.enable_truncation(max_length=1)
    tokenizer.backend_tokenizer.encode_special_tokens = not split_special_tokens
    assert _encode_documents(pa.table({"body": texts}), tokenizer, eos, "body")["input_ids"].to_pylist() == expected


def test_pack_encoder_uses_custom_call_not_forwarded_backend():
    class ScalarTokenizer:
        backend_tokenizer = word_level_tokenizer().backend_tokenizer

        def __call__(self, text, *, add_special_tokens, truncation):
            assert not add_special_tokens and not truncation
            return {"input_ids": list(text.encode())}

    texts, tokenizer, eos = ["<eos>", " ", "two"], ScalarTokenizer(), 1
    expected = [encode_text_document(text, tokenizer, eos, None) for text in texts]
    assert _encode_documents(pa.table({"body": texts}), tokenizer, eos, "body")["input_ids"].to_pylist() == expected


def test_empty_zero_row_arrow_split_raises_value_error_not_segfault(tmp_path, monkeypatch):
    """A 0-row saved Arrow dataset has a 0-chunk ChunkedArray; packing must raise ValueError cleanly."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    source = tmp_path / "empty_raw"
    Dataset.from_dict({"text": []}, features=Features({"text": Value("string")})).save_to_disk(str(source))
    empty = load_from_disk(str(source), keep_in_memory=False)
    config = PreprocessingConfig(model_name_or_path="word-level", mode="text", pack_sequences=True, num_proc=1)
    with pytest.raises(ValueError, match="Cannot pack"):
        pack_text_dataset(empty, word_level_tokenizer(["one"]), config, "train")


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
    assert packed_text_module._is_stock_fast_tokenizer(inherited) is True
    assert packed_text_module._is_stock_fast_tokenizer(overridden) is False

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
