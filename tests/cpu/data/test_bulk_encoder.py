"""Zero-copy bulk ``gigatoken`` encoding matches HF ``encode_batch_fast`` bit-for-bit across Arrow layouts and edge
cases, and falls back cleanly whenever a tokenizer is ineligible or diverges."""

import json
import queue
import shutil
import threading
import time

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, load_from_disk
from datasets.table import InMemoryTable, MemoryMappedTable
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import GraniteConfig, PreTrainedTokenizerFast
from trl.data_utils import pack_dataset

from halo.data.pipeline import bulk_encoder
from halo.data.pipeline.bulk_encoder import (
    INT32_MAX,
    _arrow_string_chunk_to_awkward,
    is_stock_fast_tokenizer,
    prepare_bulk_encoder,
)
from halo.data.pipeline.coordinated_map import resolve_pack_strategy, save_arrow_tables, scratch_dataset_maps
from halo.data.pipeline.map_cache_key import CACHE_KEY_ATTR
from halo.data.preprocessed import packed_text, prepare_dataset_tool
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.packed_text import pack_text_dataset, stream_pack_parquet_batches
from halo.data.preprocessed.prepare_dataset_tool import (
    PrepareDatasetArguments,
    load_tokenizer,
    run_dataset_preparation,
)
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources import loading
from halo.data.sources.loading import load_dataset_from_source
from tests.common.tiny_models import word_level_tokenizer

MISTRAL_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?"
    r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
QWEN_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
ADDED = ["<s>", "</s>", "[INST]", "[/INST]"]
CORPUS = [
    "©ªBß AªA ªAª 1ªA 2ºB NºA AºA ºAº",
    "The tokenizer splits text into pieces, then merges bytes.",
    "Über 2026 Straßen führen nach Köln; naïve café owners agree.",
    "中文分词和日本語のテキスト、한국어 문장도 있습니다。",
    "Здравствуйте, мир! مرحبا بالعالم שלום עולם",
    "Emoji 😀🎉👍🏽 and symbols ©®™ ±×÷ … “quotes”",
    "def encode(texts):\n    return [t.ids for t in texts]\r\n",
] * 20
TEXTS = [
    "",
    " ",
    "\n\n\n",
    "  leading and trailing  ",
    "CamelCase wordsAND MORE caps'S it'll",
    "numbers 1234567 and 3.14159",
    "a\r\nb\rc\n\td",
    "tabs\t\tand\u00a0nbsp\u2009thin\u3000ideographic",
    "e\u0301cole combining\u0300 marks",
    "controls \x00\x1c\x1f\x85\ufeff\u200b",
    "©ªBß AªA ªAª 1ªA 2ºB NºA AºA ºAº",
    "an added token [INST] mid-text and </s> at the end",
    "a near miss [INS and <s",
    *CORPUS[:6],
    " ".join(CORPUS[:6]) * 3,
]


def _bpe_fast_tokenizer(pattern: str = MISTRAL_PATTERN, *, ignore_merges: bool = True) -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.BPE(ignore_merges=ignore_merges))
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=700, special_tokens=ADDED, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False
    )
    backend.train_from_iterator(CORPUS, trainer=trainer)
    return PreTrainedTokenizerFast(tokenizer_object=backend, bos_token="<s>", eos_token="</s>", unk_token="<s>")


def _stock_ids(tokenizer: PreTrainedTokenizerFast, texts: list[str]) -> list[list[int]]:
    return [enc.ids for enc in tokenizer.backend_tokenizer.encode_batch_fast(texts, add_special_tokens=False)]


@pytest.mark.parametrize("pattern", [MISTRAL_PATTERN, QWEN_PATTERN], ids=["mistral", "qwen"])
@pytest.mark.parametrize("ignore_merges", [True, False], ids=["ignore_merges", "merges"])
def test_bulk_encoder_matches_hf_across_patterns_and_edge_cases(pattern, ignore_merges):
    pytest.importorskip("gigatoken")
    tokenizer = _bpe_fast_tokenizer(pattern, ignore_merges=ignore_merges)
    encoder = prepare_bulk_encoder(tokenizer)
    assert encoder is not None
    expected = _stock_ids(tokenizer, TEXTS)
    eos = tokenizer.eos_token_id

    col = pa.array(TEXTS, type=pa.string())
    assert encoder.encode_arrow(col, parallel=False).to_pylist() == expected
    assert encoder.encode_arrow(col, eos_id=eos, parallel=False).to_pylist() == [row + [eos] for row in expected]
    assert encoder.encode_arrow(col, eos_id=eos, cap=4, parallel=False).to_pylist() == [
        row[:4] + [eos] for row in expected
    ]
    assert encoder.encode_arrow(col, eos_id=eos, cap=0, parallel=False).to_pylist() == [[eos] for _ in expected]


def test_arrow_layouts_sliced_chunked_large_string_empty_and_null_guard(monkeypatch):
    pytest.importorskip("gigatoken")
    tokenizer = _bpe_fast_tokenizer()
    encoder = prepare_bulk_encoder(tokenizer)
    assert encoder is not None
    samples = TEXTS[1:12]
    expected = _stock_ids(tokenizer, samples)

    # Sliced pa.StringArray (non-zero offset and non-zero start byte).
    str_arr = pa.array(["prefix_ignored", "also_ignored", *samples, "suffix_ignored"], type=pa.string())
    sliced_str = str_arr.slice(2, len(samples))
    assert sliced_str.offset == 2
    assert encoder.encode_arrow(sliced_str, parallel=False).to_pylist() == expected

    # Un-sliced and sliced pa.LargeStringArray (int64 offsets).
    large_arr = pa.array(["head_skip", *samples, "tail_skip"], type=pa.large_string())
    assert encoder.encode_arrow(large_arr, parallel=False).to_pylist() == _stock_ids(
        tokenizer, ["head_skip", *samples, "tail_skip"]
    )
    assert encoder.encode_arrow(large_arr.slice(1, len(samples)), parallel=False).to_pylist() == expected

    # Multi-chunk ChunkedArray (both combined small chunks and uncombined multi-chunk path).
    chunked = pa.chunked_array([pa.array(samples[:4]), pa.array([], type=pa.string()), pa.array(samples[4:])])
    assert encoder.encode_arrow(chunked, parallel=False).to_pylist() == expected
    monkeypatch.setattr(bulk_encoder, "_SMALL_CHUNK_COMBINE_ROWS", 0)
    assert encoder.encode_arrow(chunked, parallel=False).to_pylist() == expected

    # 0-row string, large_string, 0-chunk ChunkedArray, and all-empty strings (0 byte data buffer).
    for empty in (
        pa.array([], type=pa.string()),
        pa.array([], type=pa.large_string()),
        pa.chunked_array([], type=pa.string()),
    ):
        encoded = encoder.encode_arrow(empty, eos_id=1, parallel=False)
        assert len(encoded) == 0 and encoded.type == pa.list_(pa.int32())
    assert encoder.encode_arrow(pa.array(["", ""], type=pa.string()), eos_id=1, parallel=False).to_pylist() == [
        [1],
        [1],
    ]

    # Nullable Arrow column with null_count == 0 succeeds; null_count > 0 raises loudly.
    bitmap = pa.py_buffer(bytes([0b11111111]))
    raw = pa.array(samples[:4], type=pa.string())
    nullable_no_nulls = pa.Array.from_buffers(
        pa.string(), 4, [bitmap, raw.buffers()[1], raw.buffers()[2]], null_count=0
    )
    assert encoder.encode_arrow(nullable_no_nulls, parallel=False).to_pylist() == expected[:4]
    with pytest.raises(ValueError, match="Null string"):
        _arrow_string_chunk_to_awkward(pa.array(["ok", None], type=pa.string()))
    with pytest.raises(ValueError, match="eos_id"):
        encoder.encode_arrow(pa.array(["ok"]), eos_id=INT32_MAX + 1, parallel=False)


def test_incompatible_tokenizers_and_diverging_backend_are_refused(monkeypatch):
    pytest.importorskip("gigatoken")
    assert prepare_bulk_encoder(word_level_tokenizer(["one", "two"])) is None

    tok = _bpe_fast_tokenizer()
    tok.split_special_tokens = True
    assert prepare_bulk_encoder(tok) is None
    tok.split_special_tokens = False

    tok.backend_tokenizer.enable_padding(length=8)
    assert prepare_bulk_encoder(tok) is None
    tok.backend_tokenizer.no_padding()

    tok.backend_tokenizer.enable_truncation(max_length=8)
    assert prepare_bulk_encoder(tok) is None
    tok.backend_tokenizer.no_truncation()

    tok_drop = _bpe_fast_tokenizer()
    tok_drop.backend_tokenizer.model.dropout = 0.5
    assert prepare_bulk_encoder(tok_drop) is None

    class CustomCall(PreTrainedTokenizerFast):
        def __call__(self, *args, **kwargs):
            return super().__call__(*args, **kwargs)

    custom = CustomCall(tokenizer_object=tok.backend_tokenizer, eos_token="</s>")
    assert not is_stock_fast_tokenizer(custom)
    assert prepare_bulk_encoder(custom) is None

    # A gigatoken backend returning wrong IDs must be rejected by the equivalence probe.
    class _CorruptGT:
        class Tokenizer:
            @staticmethod
            def from_json(_data):
                class _Bad:
                    def encode_batch(self, arr, parallel=None):
                        return type("Out", (), {"to_list": lambda self: [[999]] * len(arr)})()

                return _Bad()

    fresh = _bpe_fast_tokenizer()
    monkeypatch.setattr(bulk_encoder, "gigatoken", _CorruptGT())
    assert prepare_bulk_encoder(fresh) is None


def test_prepare_bulk_encoder_rebuilds_after_add_tokens():
    pytest.importorskip("gigatoken")
    tok = _bpe_fast_tokenizer()
    sample = pa.array(["hello <NEW_TOK> world"], type=pa.string())
    enc1 = prepare_bulk_encoder(tok)
    assert enc1 is not None and prepare_bulk_encoder(tok) is enc1
    assert enc1.encode_arrow(sample, parallel=False).to_pylist() == _stock_ids(tok, ["hello <NEW_TOK> world"])

    tok.add_special_tokens({"additional_special_tokens": ["<NEW_TOK>"]})
    enc2 = prepare_bulk_encoder(tok)
    assert enc2 is not None and enc2 is not enc1
    assert enc2.encode_arrow(sample, parallel=False).to_pylist() == _stock_ids(tok, ["hello <NEW_TOK> world"])


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
def test_bulk_pack_text_dataset_matches_trl_and_handles_selection_and_empty(tmp_path, monkeypatch, strategy):
    pytest.importorskip("gigatoken")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = _bpe_fast_tokenizer()
    eos = tok.eos_token_id
    texts = [None, "", *TEXTS[1:], *CORPUS[:15]] * 40
    source = tmp_path / "raw"
    Dataset.from_dict({"body": texts}).save_to_disk(str(source))
    order = [*reversed(range(len(texts))), 2, 5]
    ds = load_from_disk(str(source), keep_in_memory=False).select(order)
    config = PreprocessingConfig(
        model_name_or_path="bpe",
        mode="text",
        text_field="body",
        pack_sequences=True,
        packing_strategy=strategy,
        max_length=32,
        num_proc=2,
    )
    packed = pack_text_dataset(ds, tok, config, "train")

    accepted = [texts[i] for i in order if texts[i]]
    docs = [ids + [eos] for ids in _stock_ids(tok, accepted)]
    ref = pack_dataset(Dataset.from_dict({"input_ids": docs}), 32, strategy, map_kwargs={"keep_in_memory": True})
    assert list(packed["input_ids"]) == list(ref["input_ids"])
    if strategy != "wrapped":
        assert list(packed["seq_lengths"]) == list(ref["seq_lengths"])

    # Empty 0-chunk Arrow table still raises ValueError("Cannot pack").
    empty = Dataset(pa.table({"body": pa.chunked_array([], type=pa.string())}))
    with pytest.raises(ValueError, match="Cannot pack"):
        pack_text_dataset(empty, tok, config, "train")


@pytest.mark.parametrize("pack_sequences,max_length", [(True, 16), (False, 8), (False, 1)])
def test_bulk_tokenize_dataset_parity_truncation_and_edge_cases(tmp_path, monkeypatch, pack_sequences, max_length):
    pytest.importorskip("gigatoken")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = _bpe_fast_tokenizer()
    eos = tok.eos_token_id
    texts = [None, "", "hello [INST] world ©ªBß 🚀", "a b c d e f g h i j k l m n o p", "   "]
    ds = Dataset.from_dict({"text": texts, "extra": list(range(len(texts)))})
    config = PreprocessingConfig(
        model_name_or_path="bpe",
        mode="text",
        pack_sequences=pack_sequences,
        max_length=max_length,
        num_proc=2,
    )
    cap = None if pack_sequences else max_length - 1
    expected_ids = [
        (ids[:cap] if cap is not None else ids) + [eos] for ids in _stock_ids(tok, [t for t in texts if t])
    ]
    expected_mask = [[1] * len(row) for row in expected_ids]

    # Cached (disk) path.
    cached = tokenize_dataset(ds, tok, config, "train")
    assert set(cached.column_names) == {"input_ids", "attention_mask"}
    assert cached["input_ids"] == expected_ids
    assert cached["attention_mask"] == expected_mask

    # Uncached scratch path (in-memory, zero-box int8 attention_mask).
    with scratch_dataset_maps(str(tmp_path / f"scratch-{pack_sequences}-{max_length}")):
        in_mem = tokenize_dataset(ds, tok, config, "train")
        assert isinstance(in_mem.data, InMemoryTable)
        assert in_mem.data.schema.field("input_ids").type == pa.list_(pa.int32())
        assert in_mem.data.schema.field("attention_mask").type == pa.list_(pa.int8())
        assert in_mem["input_ids"] == expected_ids
        assert in_mem["attention_mask"] == expected_mask


def test_bulk_tokenize_dataset_zero_rows_split_specials_and_selection_cache_keys(tmp_path, monkeypatch):
    pytest.importorskip("gigatoken")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = _bpe_fast_tokenizer()
    config = PreprocessingConfig(
        model_name_or_path="bpe", mode="text", pack_sequences=False, max_length=16, num_proc=1
    )

    # 0-row dataset returns empty 0-row Dataset without raising (stock parity).
    empty = Dataset(pa.table({"text": pa.array([], type=pa.string())}))
    assert len(tokenize_dataset(empty, tok, config, "train")) == 0

    # All-empty split raises ValueError.
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(Dataset.from_dict({"text": ["", None]}), tok, config, "train")

    # split_special_tokens=True falls back and matches scalar HF.
    ds = Dataset.from_dict({"text": ["hello [INST] world </s>", "second row"]})
    tok.split_special_tokens = True
    split_res = tokenize_dataset(ds, tok, config, "train")
    assert split_res["input_ids"] == [
        tok(t, add_special_tokens=False)["input_ids"][:15] + [tok.eos_token_id] for t in ds["text"]
    ]
    tok.split_special_tokens = False

    # Reordered selections get distinct cache keys.
    src = tmp_path / "sel"
    ds.save_to_disk(str(src))
    loaded = load_from_disk(str(src), keep_in_memory=False)
    a = tokenize_dataset(loaded.select([0, 1]), tok, config, "train")
    b = tokenize_dataset(loaded.select([1, 0]), tok, config, "train")
    assert getattr(a, CACHE_KEY_ATTR) != getattr(b, CACHE_KEY_ATTR)
    assert a["input_ids"] == list(reversed(b["input_ids"]))


def test_prefer_in_memory_parquet_skips_arrow_copy_and_respects_ram_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    path = tmp_path / "sample.parquet"
    Dataset.from_dict({"text": ["doc one", "doc two", "doc three"]}).to_parquet(str(path))

    in_mem = load_dataset_from_source(str(path), prefer_in_memory_parquet=True)["train"]
    assert isinstance(in_mem.data, InMemoryTable)
    assert not list((tmp_path / "cache").glob("parquet-*.arrow")) if (tmp_path / "cache").exists() else True

    # Under an insufficient RAM budget, falls back to the streamed memory-mapped Arrow copy.
    monkeypatch.setattr(loading, "_available_host_ram_bytes", lambda: 1)
    mapped = load_dataset_from_source(str(path), prefer_in_memory_parquet=True)["train"]
    assert isinstance(mapped.data, MemoryMappedTable)
    assert list((tmp_path / "cache").glob("parquet-*.arrow"))


def test_direct_local_fast_tokenizer_matches_from_pretrained_and_respects_sidecars(tmp_path):
    tok = _bpe_fast_tokenizer()
    tok_dir = tmp_path / "tok"
    tok.save_pretrained(str(tok_dir))
    (tok_dir / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")

    expected = PreTrainedTokenizerFast.from_pretrained(str(tok_dir), trust_remote_code=False)
    direct = prepare_dataset_tool._load_local_fast_tokenizer(str(tok_dir))
    assert direct is not None
    actual, patched = direct
    assert patched is False
    assert type(actual) is type(expected)
    assert actual.backend_tokenizer.to_str() == expected.backend_tokenizer.to_str()
    assert actual.init_kwargs == expected.init_kwargs
    assert actual.chat_template == expected.chat_template
    assert actual.all_special_tokens == expected.all_special_tokens
    assert (actual.bos_token_id, actual.eos_token_id, actual.pad_token_id) == (
        expected.bos_token_id,
        expected.eos_token_id,
        expected.pad_token_id,
    )

    # Legacy sidecar falls back to stock from_pretrained.
    (tok_dir / "added_tokens.json").write_text("{}", encoding="utf-8")
    assert prepare_dataset_tool._load_local_fast_tokenizer(str(tok_dir)) is None


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
def test_stream_bake_local_parquet_matches_trl_across_nulls_and_batch_boundaries(tmp_path, monkeypatch, strategy):
    pytest.importorskip("gigatoken")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    # Force multiple streaming batches with nulls/empties crossing the 1,000-row TRL pack boundary.
    monkeypatch.setattr(prepare_dataset_tool, "_STREAM_PARQUET_BATCH_ROWS", 750)
    tok = _bpe_fast_tokenizer()
    model_dir = tmp_path / "model"
    tok.save_pretrained(str(model_dir))
    GraniteConfig(
        vocab_size=len(tok),
        hidden_size=8,
        intermediate_size=8,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        eos_token_id=tok.eos_token_id,
    ).save_pretrained(str(model_dir))

    texts = [None if i % 19 == 0 else ("" if i % 23 == 0 else TEXTS[1 + (i % (len(TEXTS) - 1))]) for i in range(2_417)]
    sample = tmp_path / "raw.parquet"
    pq.write_table(pa.table({"id": [str(i) for i in range(len(texts))], "text": pa.array(texts, pa.string())}), sample)
    out_dir = tmp_path / f"out-{strategy}"
    args = PrepareDatasetArguments(input=str(sample), output=str(out_dir))
    config = PreprocessingConfig(
        model_name_or_path=str(model_dir),
        mode="text",
        pack_sequences=True,
        packing_strategy=strategy,
        max_length=32,
        num_proc=2,
    )
    run_dataset_preparation(args, config)

    baked = load_from_disk(str(out_dir))["train"]
    docs = [ids + [tok.eos_token_id] for ids in _stock_ids(tok, [t for t in texts if t])]
    ref = pack_dataset(Dataset.from_dict({"input_ids": docs}), 32, strategy, map_kwargs={"keep_in_memory": True})
    assert list(baked["input_ids"]) == list(ref["input_ids"])
    if strategy != "wrapped":
        assert list(baked["seq_lengths"]) == list(ref["seq_lengths"])


def test_parallel_eos_scatter_matches_serial(monkeypatch):
    pytest.importorskip("gigatoken")
    monkeypatch.setattr(bulk_encoder, "_PARALLEL_EOS_MIN_ROWS", 8)
    tok = _bpe_fast_tokenizer()
    encoder = prepare_bulk_encoder(tok)
    assert encoder is not None
    col = pa.array(TEXTS[1:] * 4, type=pa.string())
    serial = encoder.encode_arrow(col, eos_id=tok.eos_token_id, parallel=False).to_pylist()
    parallel = encoder.encode_arrow(col, eos_id=tok.eos_token_id, parallel=None).to_pylist()
    assert parallel == serial


def test_stream_pack_delivers_eof_when_packed_queue_is_full(tmp_path, monkeypatch):
    """A full ``packed_q`` under slow disk writes must still deliver EOF rather than deadlocking ``write_stage``."""
    pytest.importorskip("gigatoken")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(packed_text, "_STREAM_QUEUE_DEPTH", 1)
    real_packer, _ = resolve_pack_strategy("bfd")
    monkeypatch.setattr(packed_text, "resolve_pack_strategy", lambda _s: (real_packer, 4))

    def slow_save(tables, cache_path):
        def delayed():
            for table in tables:
                time.sleep(0.02)
                yield table

        return save_arrow_tables(delayed(), cache_path)

    monkeypatch.setattr(packed_text, "save_arrow_tables", slow_save)
    tok = _bpe_fast_tokenizer()
    encoder = prepare_bulk_encoder(tok)
    assert encoder is not None
    texts = [TEXTS[1 + (i % (len(TEXTS) - 1))] for i in range(40)]
    pq_q: queue.Queue = queue.Queue()
    pq_q.put((pa.array(texts, type=pa.string()), None))
    pq_q.put((None, None))
    stop_event = threading.Event()
    config = PreprocessingConfig(model_name_or_path="bpe", mode="text", pack_sequences=True, max_length=32, num_proc=1)

    result_box: list[Dataset] = []
    err_box: list[BaseException] = []

    def run_stream():
        try:
            result_box.append(stream_pack_parquet_batches(pq_q, stop_event, encoder, tok, config, "train", 1))
        except BaseException as exc:
            err_box.append(exc)

    worker = threading.Thread(target=run_stream, daemon=True)
    worker.start()
    worker.join(timeout=10.0)
    assert not worker.is_alive(), "stream_pack_parquet_batches deadlocked when packed_q was full at EOF"
    assert not err_box, err_box[0]
    docs = [ids + [tok.eos_token_id] for ids in _stock_ids(tok, texts)]
    expected_rows = []
    for start in range(0, len(docs), 4):
        expected_rows.extend(
            pack_dataset(
                Dataset.from_dict({"input_ids": docs[start : start + 4]}),
                32,
                "bfd",
                map_kwargs={"keep_in_memory": True},
            )["input_ids"]
        )
    assert list(result_box[0]["input_ids"]) == expected_rows


def test_prebuilt_gt_mismatch_falls_back_to_backend_and_load_tokenizer_guards_mutated_state(tmp_path, monkeypatch):
    """A diverging ``prebuilt_gt`` must fall back to ``backend.to_str()`` without poisoning the cache, and
    ``load_tokenizer`` must not pass disk ``prebuilt_gt`` after ``from_pretrained`` fallback or ``add_tokens``."""
    pytest.importorskip("gigatoken")
    tok = _bpe_fast_tokenizer()

    class _StaleGT:
        def encode_batch(self, arr, parallel=None):
            return type("Out", (), {"to_list": lambda self: [[999]] * len(arr)})()

    enc = prepare_bulk_encoder(tok, prebuilt_gt=_StaleGT())
    assert enc is not None
    assert prepare_bulk_encoder(tok) is enc
    assert enc.encode_arrow(pa.array(TEXTS[:6], type=pa.string()), parallel=False).to_pylist() == _stock_ids(
        tok, TEXTS[:6]
    )

    # When _load_local_fast_tokenizer falls back to from_pretrained (legacy sidecar), preload_gigatoken_json is skipped.
    fallback_dir = tmp_path / "fallback"
    tok.save_pretrained(str(fallback_dir))
    (fallback_dir / "added_tokens.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        prepare_dataset_tool,
        "preload_gigatoken_json",
        lambda _p: pytest.fail("must not preload disk tokenizer.json when direct load fell back or mutated vocab"),
    )
    cfg_fb = PreprocessingConfig(model_name_or_path=str(fallback_dir), mode="text")
    loaded_fb = load_tokenizer(cfg_fb)
    assert prepare_bulk_encoder(loaded_fb) is not None

    # When _load_local_fast_tokenizer mutates vocab via add_tokens, backend_mutated=True and preload is skipped.
    mutated_dir = tmp_path / "mutated"
    tok.save_pretrained(str(mutated_dir))
    cfg_path = mutated_dir / "tokenizer_config.json"
    cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_data["extra_special_tokens"] = [*cfg_data.get("extra_special_tokens", []), "<EXTRA_UNSEEN>"]
    cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")
    direct = prepare_dataset_tool._load_local_fast_tokenizer(str(mutated_dir))
    assert direct is not None and direct[1] is True
    loaded_mut = load_tokenizer(PreprocessingConfig(model_name_or_path=str(mutated_dir), mode="text"))
    enc_mut = prepare_bulk_encoder(loaded_mut)
    assert enc_mut is not None
    sample = ["hello <EXTRA_UNSEEN> world"]
    assert enc_mut.encode_arrow(pa.array(sample, type=pa.string()), parallel=False).to_pylist() == _stock_ids(
        loaded_mut, sample
    )


def test_direct_local_fast_tokenizer_falls_back_on_chat_template_json_dict_specials_and_fix_mistral_regex(tmp_path):
    """``chat_template.json``, serialized ``AddedToken`` dicts, and ``fix_mistral_regex`` fall back to
    ``from_pretrained``."""
    tok = _bpe_fast_tokenizer()
    base_dir = tmp_path / "base"
    tok.save_pretrained(str(base_dir))
    assert prepare_dataset_tool._load_local_fast_tokenizer(str(base_dir)) is not None

    # 1. chat_template.json sidecar
    ct_json_dir = tmp_path / "ct_json"
    shutil.copytree(base_dir, ct_json_dir)
    (ct_json_dir / "chat_template.json").write_text(json.dumps({"chat_template": "{{ messages }}"}), encoding="utf-8")
    assert prepare_dataset_tool._load_local_fast_tokenizer(str(ct_json_dir)) is None

    # 2. Dict AddedToken in named special key and in extra_special_tokens
    dict_named_dir = tmp_path / "dict_named"
    shutil.copytree(base_dir, dict_named_dir)
    cfg = json.loads((dict_named_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    cfg["eos_token"] = {"__type": "AddedToken", "content": "</s>", "special": True}
    (dict_named_dir / "tokenizer_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    assert prepare_dataset_tool._load_local_fast_tokenizer(str(dict_named_dir)) is None

    dict_extra_dir = tmp_path / "dict_extra"
    shutil.copytree(base_dir, dict_extra_dir)
    cfg = json.loads((dict_extra_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    cfg["extra_special_tokens"] = [{"__type": "AddedToken", "content": "[INST]", "special": True}]
    (dict_extra_dir / "tokenizer_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    assert prepare_dataset_tool._load_local_fast_tokenizer(str(dict_extra_dir)) is None

    # 3. fix_mistral_regex on small vocab (<= 100k)
    mistral_fix_dir = tmp_path / "mistral_fix"
    shutil.copytree(base_dir, mistral_fix_dir)
    cfg = json.loads((mistral_fix_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    cfg["fix_mistral_regex"] = True
    (mistral_fix_dir / "tokenizer_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    assert prepare_dataset_tool._load_local_fast_tokenizer(str(mistral_fix_dir)) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
