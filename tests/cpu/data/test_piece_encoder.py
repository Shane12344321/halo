"""The piece encoder returns ``encode_batch_fast``'s ids for a byte-level BPE tokenizer, and leaves every document or
tokenizer it cannot reproduce exactly to it."""

import pyarrow as pa
import pytest
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from halo.data.pipeline import piece_encoder
from halo.data.pipeline.piece_encoder import (
    _INT32_MAX,
    _compile_ascii_pattern,
    _compile_latin1_pattern,
    _pattern_atoms,
    build_piece_encoder,
    encode_arrow_int32,
    encode_ids,
)

# Mistral Small 4's split pattern.
MISTRAL_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?"
    r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
QWEN_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
ADDED = ["<s>", "</s>", "[INST]", "[/INST]"]
# Code points Unicode assigned or reclassified lately, where the two regex engines' tables can differ.
RECENT = "\u0295\u088f\u0c5c\u1acf\U00016ea0\U00016ebb\U00011de0"
# Trained inside words, so a split that cuts at them differently changes the merges and the ids.
RECENT_WORDS = " ".join(f"ab{char}cd" for char in RECENT)
CORPUS = [
    RECENT_WORDS,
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
    "an added token [INST] mid-text and </s> at the end",
    "a near miss [INS and <s",
    f"recent code points {RECENT} inside words {RECENT_WORDS}",
    *CORPUS[:6],
    " ".join(CORPUS[:6]) * 3,
]


def _byte_level_bpe(pattern: str = MISTRAL_PATTERN) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE(ignore_merges=True))
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=700, special_tokens=ADDED, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False
    )
    tokenizer.train_from_iterator(CORPUS, trainer=trainer)
    return tokenizer


def _stock(backend: Tokenizer, texts: list[str]) -> list[list[int]]:
    return [encoding.ids for encoding in backend.encode_batch_fast(texts, add_special_tokens=False)]


@pytest.mark.parametrize("pattern", [MISTRAL_PATTERN, QWEN_PATTERN], ids=["mistral", "qwen"])
def test_piece_ids_match_encode_batch_fast(pattern):
    """Added tokens and recently assigned code points included: each needs its guard to come out the same."""
    backend = _byte_level_bpe(pattern)
    assert build_piece_encoder(backend) is not None
    assert encode_ids(backend, TEXTS) == _stock(backend, TEXTS)


def test_special_token_splitting_and_a_full_cache_keep_the_ids(monkeypatch):
    backend = _byte_level_bpe()
    monkeypatch.setattr(piece_encoder, "_MAX_CACHED_PIECES", 3)
    assert encode_ids(backend, TEXTS) == _stock(backend, TEXTS)
    assert len(piece_encoder._encoders[id(backend)][1]._piece_ids) == 3
    backend.encode_special_tokens = True
    assert encode_ids(backend, TEXTS) == _stock(backend, TEXTS)


@pytest.mark.parametrize(
    "change",
    [
        lambda tokenizer: setattr(tokenizer, "normalizer", normalizers.NFC()),
        lambda tokenizer: setattr(tokenizer, "pre_tokenizer", pre_tokenizers.ByteLevel(add_prefix_space=False)),
        lambda tokenizer: setattr(tokenizer, "pre_tokenizer", pre_tokenizers.Whitespace()),
        lambda tokenizer: setattr(tokenizer.model, "dropout", 0.5),
    ],
    ids=["normalizer", "byte-level-regex", "whitespace", "dropout"],
)
def test_a_pipeline_the_split_cannot_reproduce_gets_no_encoder(change):
    backend = _byte_level_bpe()
    change(backend)
    assert build_piece_encoder(backend) is None


def test_the_pattern_check_names_each_class_and_refuses_what_it_cannot_compare():
    assert _pattern_atoms(MISTRAL_PATTERN) == [
        r"\S",
        r"\p{Ll}",
        r"\p{Lm}",
        r"\p{Lo}",
        r"\p{Lt}",
        r"\p{Lu}",
        r"\p{L}",
        r"\p{M}",
        r"\p{N}",
        r"\s",
    ]
    assert {"(?i:s)", "(?i:t)", "(?i:r)", "(?i:e)", "(?i:v)", "(?i:m)", "(?i:l)", "(?i:d)"} <= set(
        _pattern_atoms(QWEN_PATTERN)
    )
    for refused in (
        r"\b\w+",
        r"(\w+)",
        r"a.b",
        r"^\s+",
        r"[a&&b]",
        r"[[:alpha:]]",
        r"(?i:[a-z])",
        r"(?i:\p{L})",
        "(?:a",
    ):
        assert _pattern_atoms(refused) is None, refused


def test_ascii_fast_pattern_compiles_for_supported_patterns_and_refuses_unsupported():
    assert _compile_ascii_pattern(MISTRAL_PATTERN) is not None
    assert _compile_ascii_pattern(QWEN_PATTERN) is not None
    assert _compile_latin1_pattern(MISTRAL_PATTERN) is not None
    assert _compile_latin1_pattern(QWEN_PATTERN) is not None
    for unsupported in (r"\P{L}+", r"\p{M}+", r"[\p{M}]+", r"\D+"):
        assert _compile_ascii_pattern(unsupported) is None, unsupported


def test_non_ascii_punctuation_uses_ascii_re_while_latin1_and_unicode_route_to_their_tiers():
    backend = _byte_level_bpe(MISTRAL_PATTERN)
    encoder = build_piece_encoder(backend)
    assert encoder is not None
    assert encoder._is_total is True
    punct_doc = "Smart “quotes” — em-dash ©®™ ±×÷ … 😀"
    latin1_doc = "Über Straßen\u00a0café naïve"
    unicode_doc = "e\u0301cole 中文"
    docs = [punct_doc, latin1_doc, unicode_doc]
    assert encoder.encode(docs) == _stock(backend, docs)
    punct_na = {ch for ch in punct_doc if ord(ch) >= 128}
    latin1_na = {ch for ch in latin1_doc if ord(ch) >= 128}
    assert encoder._non_ascii_atom_hits.isdisjoint(punct_na)
    assert {"Ü", "ß", "\u00a0", "é", "ï"} <= encoder._non_ascii_atom_hits
    assert encoder._non_lat1_atom_hits.isdisjoint(latin1_na)
    assert {"\u0301", "中", "文"} <= encoder._non_lat1_atom_hits


def test_findall_completeness_guard_falls_back_to_split_when_pattern_has_gaps():
    gap_pattern = r"[A-Za-z]+|[0-9]+"
    backend = _byte_level_bpe(gap_pattern)
    encoder = build_piece_encoder(backend)
    assert encoder is not None
    assert encoder._is_total is False
    samples = ["hello, world! 123 --- foo\nbar", "   ", "café! 42", "中文 99"]
    assert encoder.encode(samples) == _stock(backend, samples)


def test_piece_encoder_matches_stock_when_ignore_merges_is_false():
    backend = Tokenizer(models.BPE(ignore_merges=False))
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(MISTRAL_PATTERN), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=700, special_tokens=ADDED, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False
    )
    backend.train_from_iterator(CORPUS, trainer=trainer)
    assert encode_ids(backend, TEXTS) == _stock(backend, TEXTS)
    table = encode_arrow_int32(backend, TEXTS, eos_id=2)
    assert table is not None
    assert table["input_ids"].to_pylist() == [row + [2] for row in _stock(backend, TEXTS)]


@pytest.mark.parametrize("pattern", [MISTRAL_PATTERN, QWEN_PATTERN], ids=["mistral", "qwen"])
def test_encode_arrow_int32_matches_stock_with_eos_and_guards_bounds(pattern):
    backend = _byte_level_bpe(pattern)
    table = encode_arrow_int32(backend, TEXTS, eos_id=2)
    assert table is not None
    assert table.schema == pa.schema([pa.field("input_ids", pa.list_(pa.int32()))])
    assert table["input_ids"].to_pylist() == [row + [2] for row in _stock(backend, TEXTS)]
    empty = encode_arrow_int32(backend, [], eos_id=2)
    assert empty is not None and empty.num_rows == 0
    assert encode_arrow_int32(backend, TEXTS, eos_id=_INT32_MAX + 1) is None


def test_latin1_case_overlap_ordinals_stay_bit_exact():
    """Latin-1 ``\\p{Lo}`` chars ``ª``/``º`` sit in both upper and lower classes and must not hit possessive factoring."""
    ordinal_corpus = [*CORPUS, "©ªBß AªA ªAª 1ªA 2ºB NºA"]
    backend = Tokenizer(models.BPE(ignore_merges=True))
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(MISTRAL_PATTERN), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=700, special_tokens=ADDED, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False
    )
    backend.train_from_iterator(ordinal_corpus, trainer=trainer)
    samples = ["©ªBß", "AªA", "ªAª", "1ªA 2ºB NºA", "AºA", "ºAº"]
    assert encode_ids(backend, samples) == _stock(backend, samples)
    table = encode_arrow_int32(backend, samples, eos_id=2)
    assert table is not None
    assert table["input_ids"].to_pylist() == [row + [2] for row in _stock(backend, samples)]


def test_dual_branch_factoring_requires_matching_punct_arm_and_ascii_fold():
    """Do not inject ``[.,](?= )`` when the punct arm differs, and do not compile non-ASCII ``(?i:...)`` with re.ASCII."""
    custom_punct = (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
        r"[.,] |\p{N}+|\s+|[^\s\p{L}\p{N}]+"
    )
    backend = _byte_level_bpe(custom_punct)
    samples = ["a. b, c.", "Hello. World, test"]
    assert encode_ids(backend, samples) == _stock(backend, samples)
    non_ascii_fold = r"(?i:é)1|\p{L}+|\p{N}+|\s+|[^\s\p{L}\p{N}]+"
    assert _compile_ascii_pattern(non_ascii_fold) is None
    assert _compile_latin1_pattern(non_ascii_fold) is None
    fold_backend = _byte_level_bpe(non_ascii_fold)
    assert encode_ids(fold_backend, ["É1 é1 a1"]) == _stock(fold_backend, ["É1 é1 a1"])


def test_prepare_piece_encoder_rebuilds_after_add_tokens():
    backend = _byte_level_bpe()
    assert encode_ids(backend, ["hello <NEW_TOK> world"]) == _stock(backend, ["hello <NEW_TOK> world"])
    backend.add_special_tokens(["<NEW_TOK>"])
    assert encode_ids(backend, ["hello <NEW_TOK> world"]) == _stock(backend, ["hello <NEW_TOK> world"])
    table = encode_arrow_int32(backend, ["hello <NEW_TOK> world"], eos_id=2)
    assert table is not None
    assert table["input_ids"].to_pylist() == [row + [2] for row in _stock(backend, ["hello <NEW_TOK> world"])]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
