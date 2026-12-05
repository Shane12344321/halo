"""Token ids of a byte-level BPE tokenizer without its offset bookkeeping: each document splits on the tokenizer's own
pattern in Python ``regex``, and each piece's ids come from a per-process cache filled by the tokenizer's own model.
Web text repeats its pieces, so most cost a dict lookup. A document the split might cut otherwise, one holding an added
token, and every other tokenizer encode through ``encode_batch_fast``."""

import itertools
import json
import logging

import regex
from tokenizers import Regex, Tokenizer, models, pre_tokenizers

logger = logging.getLogger(__name__)

# Pieces one process caches; past it a miss still encodes through the model, uncached, so memory stays bounded.
_MAX_CACHED_PIECES = 1 << 20

# One step of a split pattern outside and inside a character class, whose meaning the two regex engines share once
# their character classes agree. A step neither matches (a capture group, an anchor, ``.``, ``\b``, a nested or
# intersected class) refuses the pattern.
_PATTERN_STEP = regex.compile(
    r"(?P<atom>\\[pP]\{\w+\}|\\[sSdDwW])"
    r"|(?P<fold>\(\?i:)"
    r"|(?P<group>\(\?(?:[:!=]|<[!=]))"
    r"|(?P<close>\))"
    r"|(?P<set>\[\^?)"
    r"|(?P<syntax>[|*+?]|\{\d+(?:,\d*)?\})"
    r"|(?P<literal>\\[rntfv]|\\[^\w\s]|[^\\()\[\]{}|*+?.^$])"
)
_SET_STEP = regex.compile(
    r"(?P<atom>\\[pP]\{\w+\}|\\[sSdDwW])|(?P<end>\])|(?P<literal>\\[rntfv]|\\[^\w\s]|[^\\\[\]&])"
)

# Code points sampling every byte a UTF-8 encoding can hold, to read the byte-level alphabet off the pre-tokenizer.
_BYTE_SAMPLE = "".join(
    chr(point)
    for point in (*range(0x800), *range(0x800, 0x10000, 0x40), *range(0x10000, 0x110000, 0x1000))
    if not 0xD800 <= point < 0xE000
)

_encoders: dict[int, tuple[Tokenizer, "PieceEncoder | None"]] = {}


def _pattern_atoms(pattern: str) -> list[str] | None:
    """The single-character matchers whose membership decides ``pattern``'s pieces, or ``None`` for syntax the check
    does not cover, a class or a set inside a case-insensitive group included."""
    atoms, groups, in_set, position = set(), [], False, 0
    while position < len(pattern):
        step = (_SET_STEP if in_set else _PATTERN_STEP).match(pattern, position)
        if step is None:
            return None
        kind, text = step.lastgroup, step.group()
        folded = "fold" in groups
        if kind == "atom" or (kind == "set" and folded):
            if folded:
                return None
            atoms.add(text)
        elif kind in ("fold", "group"):
            groups.append(kind)
        elif kind == "close":
            if not groups:
                return None
            groups.pop()
        elif kind in ("set", "end"):
            in_set = kind == "set"
        elif kind == "literal" and folded and text.lower() != text.upper():
            atoms.add(f"(?i:{regex.escape(text)})")
        position = step.end()
    return sorted(atoms) if not groups and not in_set else None


def _trie_pattern(words: list[str]) -> str:
    """One alternation matching any of ``words``, factored by prefix so a search tests each position once."""
    trie: dict = {}
    for word in words:
        node = trie
        for char in word:
            node = node.setdefault(char, {})
        node[""] = {}

    def branch(node: dict) -> str:
        arms = [regex.escape(char) + branch(child) for char, child in sorted(node.items()) if char]
        if not arms:
            return ""
        body = arms[0] if len(arms) == 1 and "" not in node else f"(?:{'|'.join(arms)})"
        return body + ("?" if "" in node else "")

    return branch(trie)


class _PieceIds(dict):
    """Piece to ids, each miss encoded by ``model`` on the piece's byte-level form."""

    def __init__(self, model: models.Model, byte_chars: dict[int, str]) -> None:
        super().__init__()
        self._model = model
        self._byte_chars = byte_chars

    def __missing__(self, piece: str) -> list[int]:
        byte_level = piece.encode().decode("latin-1").translate(self._byte_chars)
        ids = [token.id for token in self._model.tokenize(byte_level)]
        if len(self) < _MAX_CACHED_PIECES:
            self[piece] = ids
        return ids


class PieceEncoder:
    """``encode_batch_fast``'s ids for one backend, a document at a time through its pieces."""

    def __init__(self, backend: Tokenizer, pattern: str, atoms: list[str], byte_chars: dict[int, str]) -> None:
        self._backend = backend
        self._split = regex.compile(f"({pattern})").split
        self._atoms = [(regex.compile(atom), pre_tokenizers.Split(Regex(atom), behavior="removed")) for atom in atoms]
        self._piece_ids = _PieceIds(backend.model, byte_chars)
        added = [token.content for token in backend.get_added_tokens_decoder().values() if token.content]
        self._added_firsts = frozenset(word[0] for word in added)
        self._added = regex.compile(_trie_pattern(added)) if added else None
        self._checked: set[str] = set()
        self._disputed: set[str] = set()

    def encode(self, texts: list[str]) -> list[list[int]]:
        ids: list[list[int] | None] = []
        stock = []
        for index, text in enumerate(texts):
            if self._splits_alike(text):
                ids.append(list(itertools.chain.from_iterable(map(self._piece_ids.__getitem__, self._split(text)))))
            else:
                ids.append(None)
                stock.append(index)
        if stock:
            encodings = self._backend.encode_batch_fast([texts[index] for index in stock], add_special_tokens=False)
            for index, encoding in zip(stock, encodings, strict=True):
                ids[index] = encoding.ids
        return ids

    def classes_alike(self, chars: set[str]) -> bool:
        """Whether every atom classes each of ``chars`` alike in ``tokenizers``' engine and in ``regex``; the verdict
        is kept per character."""
        unchecked = chars - self._checked
        if unchecked:
            sample = "".join(sorted(unchecked))
            for matcher, split in self._atoms:
                outside = set("".join(piece for piece, _ in split.pre_tokenize_str(sample)))
                self._disputed |= (unchecked - outside) ^ set(matcher.findall(sample))
            self._checked |= unchecked
        return self._disputed.isdisjoint(chars)

    def _splits_alike(self, text: str) -> bool:
        """Whether the stock encoder cuts ``text`` into these pieces: no added token inside, no disputed character."""
        if self._added is not None and not self._added_firsts.isdisjoint(text) and self._added.search(text):
            return False
        return text.isascii() or self.classes_alike(set(text))


def _byte_chars(byte_level: pre_tokenizers.ByteLevel) -> dict[int, str] | None:
    """The byte-level alphabet as a ``str.translate`` table from each byte, read off ``byte_level`` itself."""
    encoded = _BYTE_SAMPLE.encode()
    mapped = "".join(piece for piece, _ in byte_level.pre_tokenize_str(_BYTE_SAMPLE))
    return dict(zip(encoded, mapped, strict=True)) if len(mapped) == len(encoded) else None


def build_piece_encoder(backend: Tokenizer) -> PieceEncoder | None:
    """A :class:`PieceEncoder` for a backend with no normalizer, a deterministic BPE model, an isolating ``Split`` then
    a regex-free ``ByteLevel`` pre-tokenizer and a post-processor that adds nothing without special tokens; ``None``
    for any other backend, or when the engines class an ASCII character differently."""
    if backend.normalizer is not None or not isinstance(backend.model, models.BPE) or backend.model.dropout:
        return None
    post = json.loads(backend.post_processor.__getstate__())["type"] if backend.post_processor else None
    if post not in (None, "ByteLevel", "TemplateProcessing"):
        return None
    steps = json.loads(backend.pre_tokenizer.__getstate__()).get("pretokenizers") if backend.pre_tokenizer else None
    if not steps or len(steps) != 2:
        return None
    split, byte_level = steps
    if (
        split["type"] != "Split"
        or split["behavior"] != "Isolated"
        or split["invert"]
        or "Regex" not in split["pattern"]
    ):
        return None
    if byte_level["type"] != "ByteLevel" or byte_level["add_prefix_space"] or byte_level["use_regex"]:
        return None
    pattern = split["pattern"]["Regex"]
    atoms = _pattern_atoms(pattern)
    byte_chars = _byte_chars(pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False))
    if atoms is None or byte_chars is None:
        return None
    encoder = PieceEncoder(backend, pattern, atoms, byte_chars)
    return encoder if encoder.classes_alike({chr(point) for point in range(128)}) else None


def encode_ids(backend: Tokenizer, texts: list[str]) -> list[list[int]]:
    """``[encoding.ids for encoding in backend.encode_batch_fast(texts, add_special_tokens=False)]``, through the
    backend's :class:`PieceEncoder`, built once per process, while padding, truncation and special-token splitting
    are off."""
    entry = _encoders.get(id(backend))
    if entry is None:
        # The entry holds the backend, so its id cannot pass to another tokenizer while the encoder lives.
        entry = _encoders[id(backend)] = (backend, build_piece_encoder(backend))
        logger.debug(f"Piece encoder for this process's tokenizer: {'on' if entry[1] else 'off'}")
    encoder = entry[1]
    if encoder is None or backend.padding or backend.truncation or backend.encode_special_tokens:
        return [encoding.ids for encoding in backend.encode_batch_fast(texts, add_special_tokens=False)]
    return encoder.encode(texts)
