"""Token ids of a byte-level BPE tokenizer without its offset bookkeeping: each document splits on the tokenizer's own
pattern in Python ``regex``, and each piece's ids come from a per-process cache filled by the tokenizer's own model.
Web text repeats its pieces, so most cost a dict lookup. A document the split might cut otherwise, one holding an added
token, and every other tokenizer encode through ``encode_batch_fast``."""

import functools
import itertools
import json
import logging
import re
import struct

import numpy as np
import pyarrow as pa
import regex
from tokenizers import Regex, Tokenizer, models, pre_tokenizers

logger = logging.getLogger(__name__)

# Pieces one process caches; past it a miss still encodes through the model, uncached, so memory stays bounded.
_MAX_CACHED_PIECES = 1 << 20
_INT32_MAX = (1 << 31) - 1
_PACK_INT32 = struct.Struct("<i").pack

# Extracts only non-ASCII characters in C so non-ASCII documents avoid boxing every ASCII character into a set.
_NON_ASCII_CHARS = re.compile(r"[^\x00-\x7f]").findall

# ASCII equivalents for Unicode character-class atoms inside and outside ``[...]``.
_ASCII_SET_ATOMS = {
    r"\p{L}": "A-Za-z",
    r"\p{Lu}": "A-Z",
    r"\p{Ll}": "a-z",
    r"\p{Lt}": "",
    r"\p{Lm}": "",
    r"\p{Lo}": "",
    r"\p{M}": "",
    r"\p{N}": "0-9",
    r"\s": r" \t\n\r\f\v",
    r"\d": "0-9",
    r"\w": "A-Za-z0-9_",
}
_ASCII_OUTSIDE_ATOMS = {
    r"\p{L}": "[A-Za-z]",
    r"\p{Lu}": "[A-Z]",
    r"\p{Ll}": "[a-z]",
    r"\p{N}": "[0-9]",
    r"\s": r"[ \t\n\r\f\v]",
    r"\S": r"[^ \t\n\r\f\v]",
    r"\d": "[0-9]",
    r"\w": "[A-Za-z0-9_]",
}
# Complement shorthands agree with ASCII negation on any non-ASCII char that does not match their positive class.
_COMPLEMENT_POSITIVE = {r"\S": r"\s", r"\D": r"\d", r"\W": r"\w"}

# Exact algebraic factoring of the Mistral/Tekken upper+lower dual branch to eliminate C-engine backtracking.
_MISTRAL_DUAL_ASCII = r"[^\r\nA-Za-z0-9]?[A-Z]*[a-z]+|[^\r\nA-Za-z0-9]?[A-Z]+[a-z]*"
_MISTRAL_FACTORED_ASCII = (
    r" (?:[a-z]++|[A-Z]++[a-z]*+)|[.,](?= )|[a-z]++|[A-Z]++[a-z]*+|[^\r\nA-Za-z0-9](?:[a-z]++|[A-Z]++[a-z]*+)"
)
_LATIN1_SAMPLE = "".join(chr(point) for point in range(256))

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


def _translate_atoms(pattern: str, set_atoms: dict[str, str], outside_atoms: dict[str, str]) -> str | None:
    """Rewrite Unicode class atoms in ``pattern`` using ``set_atoms``/``outside_atoms``, or ``None`` if unsupported."""
    parts: list[str] = []
    in_set = False
    set_has_item = False
    position = 0
    while position < len(pattern):
        step = (_SET_STEP if in_set else _PATTERN_STEP).match(pattern, position)
        if step is None:
            return None
        kind, text = step.lastgroup, step.group()
        if kind == "atom":
            mapped = (set_atoms if in_set else outside_atoms).get(text)
            if mapped is None:
                return None
            if mapped:
                parts.append(mapped)
                if in_set:
                    set_has_item = True
        elif kind == "set":
            in_set = True
            set_has_item = False
            parts.append(text)
        elif kind == "end":
            if not set_has_item:
                return None
            in_set = False
            parts.append(text)
        else:
            parts.append(text)
            if in_set:
                set_has_item = True
        position = step.end()
    return None if in_set else "".join(parts)


def _compile_ascii_pattern(pattern: str) -> re.Pattern | None:
    """Stdlib C ``re`` pattern matching ``pattern`` on ASCII and non-atom Unicode punctuation, or ``None`` if an atom
    has no ASCII equivalent."""
    ascii_pat = _translate_atoms(pattern, _ASCII_SET_ATOMS, _ASCII_OUTSIDE_ATOMS)
    if ascii_pat is None:
        return None
    if _MISTRAL_DUAL_ASCII in ascii_pat:
        ascii_pat = ascii_pat.replace(_MISTRAL_DUAL_ASCII, _MISTRAL_FACTORED_ASCII)
        ascii_pat = ascii_pat.replace(r" ?[^ \t\n\r\f\vA-Za-z0-9]+[\r\n/]*", r" ?[^ \t\n\r\f\vA-Za-z0-9]++[\r\n/]*+")
        ascii_pat = ascii_pat.replace(r"[ \t\n\r\f\v]*[\r\n]+", r"[ \t\n\r\f\v]*[\r\n]++")
    try:
        return re.compile(ascii_pat, re.ASCII)
    except re.error:
        return None


@functools.lru_cache(maxsize=1)
def _latin1_atom_maps() -> tuple[dict[str, str], dict[str, str]]:
    """Exact ``0..255`` character-class maps for stdlib ``re``, read directly from ``regex`` once per process."""
    set_map: dict[str, str] = {}
    outside_map: dict[str, str] = {}
    for atom in _ASCII_SET_ATOMS:
        escaped = "".join(re.escape(ch) for ch in regex.findall(atom, _LATIN1_SAMPLE))
        set_map[atom] = escaped
        if escaped:
            outside_map[atom] = f"[{escaped}]"
    outside_map[r"\S"] = f"[^{set_map[r'\s']}]"
    return set_map, outside_map


def _compile_latin1_pattern(pattern: str) -> re.Pattern | None:
    """Stdlib C ``re`` pattern matching ``pattern`` on Latin-1 (``0..255``) plus non-atom Unicode punctuation."""
    set_map, outside_map = _latin1_atom_maps()
    lat1_pat = _translate_atoms(pattern, set_map, outside_map)
    if lat1_pat is None:
        return None
    l_cls = set_map[r"\p{L}"]
    n_cls = set_map[r"\p{N}"]
    u_cls = f"{set_map[r'\p{Lu}']}{set_map[r'\p{Lt}']}{set_map[r'\p{Lm}']}{set_map[r'\p{Lo}']}{set_map[r'\p{M}']}"
    lo_cls = f"{set_map[r'\p{Ll}']}{set_map[r'\p{Lm}']}{set_map[r'\p{Lo}']}{set_map[r'\p{M}']}"
    s_cls = set_map[r"\s"]
    dual = rf"[^\r\n{l_cls}{n_cls}]?[{u_cls}]*[{lo_cls}]+|[^\r\n{l_cls}{n_cls}]?[{u_cls}]+[{lo_cls}]*"
    if dual in lat1_pat:
        factored = (
            rf" (?:[{lo_cls}]++|[{u_cls}]++[{lo_cls}]*+)"
            rf"|[.,](?= )"
            rf"|[{lo_cls}]++|[{u_cls}]++[{lo_cls}]*+"
            rf"|[^\r\n{l_cls}{n_cls}](?:[{lo_cls}]++|[{u_cls}]++[{lo_cls}]*+)"
        )
        lat1_pat = lat1_pat.replace(dual, factored)
        lat1_pat = lat1_pat.replace(rf" ?[^{s_cls}{l_cls}{n_cls}]+[\r\n/]*", rf" ?[^{s_cls}{l_cls}{n_cls}]++[\r\n/]*+")
        lat1_pat = lat1_pat.replace(rf"[{s_cls}]*[\r\n]+", rf"[{s_cls}]*[\r\n]++")
    try:
        return re.compile(lat1_pat, re.ASCII)
    except re.error:
        return None


def _top_level_arms(pattern: str) -> list[str]:
    """Split ``pattern`` on top-level ``|`` outside groups and character classes."""
    arms: list[str] = []
    start = 0
    depth = 0
    in_set = False
    position = 0
    while position < len(pattern):
        step = (_SET_STEP if in_set else _PATTERN_STEP).match(pattern, position)
        if step is None:
            return []
        kind, text = step.lastgroup, step.group()
        if kind == "set":
            in_set = True
        elif kind == "end":
            in_set = False
        elif not in_set:
            if kind in ("fold", "group"):
                depth += 1
            elif kind == "close":
                depth -= 1
            elif kind == "syntax" and text == "|" and depth == 0:
                arms.append(pattern[start:position])
                start = step.end()
        position = step.end()
    arms.append(pattern[start:])
    return arms


def _is_total_partition(pattern: str, ascii_re: re.Pattern | None) -> bool:
    """Whether ``pattern`` unconditionally covers every character, so ``findall`` never leaves an unmatched gap."""
    if ascii_re is None or not all(ascii_re.findall(chr(cp)) == [chr(cp)] for cp in range(128)):
        return False
    arms = set(_top_level_arms(pattern))
    has_space = r"\s+" in arms
    has_digit = r"\p{N}" in arms or r"\p{N}+" in arms
    has_punct = any(
        arm in (r" ?[^\s\p{L}\p{N}]+[\r\n/]*", r" ?[^\s\p{L}\p{N}]+[\r\n]*", r"[^\s\p{L}\p{N}]+") for arm in arms
    )
    has_letter = r"[^\r\n\p{L}\p{N}]?\p{L}+" in arms or (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+" in arms
        and r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*" in arms
    )
    return has_space and has_digit and has_punct and has_letter


def _trie_pattern(words: list[str]) -> str:
    """One alternation matching any of ``words``, factored by prefix so a search tests each position once."""
    trie: dict = {}
    for word in words:
        node = trie
        for char in word:
            node = node.setdefault(char, {})
        node[""] = {}

    def branch(node: dict) -> str:
        arms = [re.escape(char) + branch(child) for char, child in sorted(node.items()) if char]
        if not arms:
            return ""
        body = arms[0] if len(arms) == 1 and "" not in node else f"(?:{'|'.join(arms)})"
        return body + ("?" if "" in node else "")

    return branch(trie)


class _PieceIds(dict):
    """Piece to ids tuple, each miss encoded by ``model`` on the piece's byte-level form."""

    def __init__(self, model: models.Model, byte_chars: dict[int, str], *, ignore_merges: bool = False) -> None:
        super().__init__()
        self._model = model
        self._byte_chars = byte_chars
        self._token_to_id = model.token_to_id if ignore_merges else None

    def __missing__(self, piece: str) -> tuple[int, ...]:
        if not piece:
            return ()
        byte_level = (
            piece.translate(self._byte_chars)
            if piece.isascii()
            else piece.encode().decode("latin-1").translate(self._byte_chars)
        )
        if self._token_to_id is not None:
            token_id = self._token_to_id(byte_level)
            if token_id is not None:
                ids = (token_id,)
                if len(self) < _MAX_CACHED_PIECES:
                    self[piece] = ids
                return ids
        ids = tuple(token.id for token in self._model.tokenize(byte_level))
        if len(self) < _MAX_CACHED_PIECES:
            self[piece] = ids
        return ids


class _PieceInt32Bytes(dict):
    """Piece to packed little-endian ``int32`` bytes, enabling zero-copy Arrow buffer assembly via ``b"".join``."""

    def __init__(self, model: models.Model, byte_chars: dict[int, str], *, ignore_merges: bool = False) -> None:
        super().__init__()
        self._model = model
        self._byte_chars = byte_chars
        self._token_to_id = model.token_to_id if ignore_merges else None

    def __missing__(self, piece: str) -> bytes:
        if not piece:
            return b""
        byte_level = (
            piece.translate(self._byte_chars)
            if piece.isascii()
            else piece.encode().decode("latin-1").translate(self._byte_chars)
        )
        if self._token_to_id is not None:
            token_id = self._token_to_id(byte_level)
            if token_id is not None:
                packed = _PACK_INT32(token_id)
                if len(self) < _MAX_CACHED_PIECES:
                    self[piece] = packed
                return packed
        ids = [token.id for token in self._model.tokenize(byte_level)]
        packed = struct.pack(f"<{len(ids)}i", *ids) if ids else b""
        if len(self) < _MAX_CACHED_PIECES:
            self[piece] = packed
        return packed


class PieceEncoder:
    """``encode_batch_fast``'s ids for one backend, a document at a time through its pieces."""

    def __init__(self, backend: Tokenizer, pattern: str, atoms: list[str], byte_chars: dict[int, str]) -> None:
        self._backend = backend
        self._uni_findall = regex.compile(pattern).findall
        self._uni_split = regex.compile(f"({pattern})").split
        ascii_re = _compile_ascii_pattern(pattern)
        self._ascii_findall = ascii_re.findall if ascii_re is not None else None
        self._ascii_split = re.compile(f"({ascii_re.pattern})", re.ASCII).split if ascii_re is not None else None
        lat1_re = _compile_latin1_pattern(pattern) if ascii_re is not None else None
        self._lat1_findall = lat1_re.findall if lat1_re is not None else None
        self._lat1_split = re.compile(f"({lat1_re.pattern})", re.ASCII).split if lat1_re is not None else None
        self._is_total = _is_total_partition(pattern, ascii_re)
        self._atoms = [(regex.compile(atom), pre_tokenizers.Split(Regex(atom), behavior="removed")) for atom in atoms]
        positive_atoms = sorted({_COMPLEMENT_POSITIVE.get(atom, atom) for atom in atoms})
        self._positive_atoms = [regex.compile(atom) for atom in positive_atoms]
        ignore_merges = bool(getattr(backend.model, "ignore_merges", False))
        self._piece_ids = _PieceIds(backend.model, byte_chars, ignore_merges=ignore_merges)
        self._piece_bytes = _PieceInt32Bytes(backend.model, byte_chars, ignore_merges=ignore_merges)
        added = [token.content for token in backend.get_added_tokens_decoder().values() if token.content]
        self._added_firsts = tuple(sorted({word[0] for word in added}))
        self._added = re.compile(_trie_pattern(added)) if added else None
        self._checked: set[str] = set()
        self._disputed: set[str] = set()
        self._non_ascii_atom_hits: set[str] = set()
        self._non_lat1_atom_hits: set[str] = set()

    def encode(self, texts: list[str]) -> list[list[int]]:
        ids: list[list[int] | None] = []
        stock = []
        piece_get = self._piece_ids.__getitem__
        chain_iter = itertools.chain.from_iterable
        added_firsts = self._added_firsts
        n_firsts = len(added_firsts)
        c0 = added_firsts[0] if n_firsts >= 1 else ""
        c1 = added_firsts[1] if n_firsts >= 2 else ""
        added_search = self._added.search if self._added is not None else None
        ascii_findall = self._ascii_findall
        ascii_split = self._ascii_split
        lat1_findall = self._lat1_findall
        lat1_split = self._lat1_split
        uni_findall = self._uni_findall
        uni_split = self._uni_split
        is_total = self._is_total
        non_ascii_atom_hits = self._non_ascii_atom_hits
        non_lat1_atom_hits = self._non_lat1_atom_hits
        non_ascii_chars = _NON_ASCII_CHARS

        for index, text in enumerate(texts):
            if added_search is not None:
                if n_firsts == 2:
                    has_first = c0 in text or c1 in text
                elif n_firsts == 1:
                    has_first = c0 in text
                else:
                    has_first = any(ch in text for ch in added_firsts)
                if has_first and added_search(text) is not None:
                    ids.append(None)
                    stock.append(index)
                    continue

            if text.isascii():
                if ascii_findall is not None:
                    pieces = ascii_findall(text)
                    if not is_total and sum(map(len, pieces)) != len(text):
                        assert ascii_split is not None
                        pieces = ascii_split(text)
                else:
                    pieces = uni_findall(text)
                    if not is_total and sum(map(len, pieces)) != len(text):
                        pieces = uni_split(text)
            else:
                na_chars = set(non_ascii_chars(text))
                if not self.classes_alike(na_chars):
                    ids.append(None)
                    stock.append(index)
                    continue
                if ascii_findall is not None and non_ascii_atom_hits.isdisjoint(na_chars):
                    pieces = ascii_findall(text)
                    if not is_total and sum(map(len, pieces)) != len(text):
                        assert ascii_split is not None
                        pieces = ascii_split(text)
                elif lat1_findall is not None and non_lat1_atom_hits.isdisjoint(na_chars):
                    pieces = lat1_findall(text)
                    if not is_total and sum(map(len, pieces)) != len(text):
                        assert lat1_split is not None
                        pieces = lat1_split(text)
                else:
                    pieces = uni_findall(text)
                    if not is_total and sum(map(len, pieces)) != len(text):
                        pieces = uni_split(text)
            ids.append(list(chain_iter(map(piece_get, pieces))))
        if stock:
            encodings = self._backend.encode_batch_fast([texts[index] for index in stock], add_special_tokens=False)
            for index, encoding in zip(stock, encodings, strict=True):
                ids[index] = encoding.ids
        return ids

    def encode_arrow_int32(self, texts: list[str], eos_id: int) -> pa.Table:
        """Encode ``texts`` with appended ``eos_id`` directly into a zero-copy ``list<item: int32>`` Arrow table."""
        n_rows = len(texts)
        chunks: list[bytes | None] = [None] * n_rows
        stock: list[int] = []
        piece_get = self._piece_bytes.__getitem__
        join_bytes = b"".join
        eos_bytes = _PACK_INT32(eos_id)
        added_firsts = self._added_firsts
        n_firsts = len(added_firsts)
        c0 = added_firsts[0] if n_firsts >= 1 else ""
        c1 = added_firsts[1] if n_firsts >= 2 else ""
        added_search = self._added.search if self._added is not None else None
        ascii_findall = self._ascii_findall
        ascii_split = self._ascii_split
        lat1_findall = self._lat1_findall
        lat1_split = self._lat1_split
        uni_findall = self._uni_findall
        uni_split = self._uni_split
        is_total = self._is_total
        non_ascii_atom_hits = self._non_ascii_atom_hits
        non_lat1_atom_hits = self._non_lat1_atom_hits
        non_ascii_chars = _NON_ASCII_CHARS

        for index, text in enumerate(texts):
            if added_search is not None:
                if n_firsts == 2:
                    has_first = c0 in text or c1 in text
                elif n_firsts == 1:
                    has_first = c0 in text
                else:
                    has_first = any(ch in text for ch in added_firsts)
                if has_first and added_search(text) is not None:
                    stock.append(index)
                    continue

            if text.isascii():
                if ascii_findall is not None:
                    pieces = ascii_findall(text)
                    if not is_total and sum(map(len, pieces)) != len(text):
                        assert ascii_split is not None
                        pieces = ascii_split(text)
                else:
                    pieces = uni_findall(text)
                    if not is_total and sum(map(len, pieces)) != len(text):
                        pieces = uni_split(text)
            else:
                na_chars = set(non_ascii_chars(text))
                if not self.classes_alike(na_chars):
                    stock.append(index)
                    continue
                if ascii_findall is not None and non_ascii_atom_hits.isdisjoint(na_chars):
                    pieces = ascii_findall(text)
                    if not is_total and sum(map(len, pieces)) != len(text):
                        assert ascii_split is not None
                        pieces = ascii_split(text)
                elif lat1_findall is not None and non_lat1_atom_hits.isdisjoint(na_chars):
                    pieces = lat1_findall(text)
                    if not is_total and sum(map(len, pieces)) != len(text):
                        assert lat1_split is not None
                        pieces = lat1_split(text)
                else:
                    pieces = uni_findall(text)
                    if not is_total and sum(map(len, pieces)) != len(text):
                        pieces = uni_split(text)
            chunks[index] = join_bytes(map(piece_get, pieces)) + eos_bytes

        if stock:
            encodings = self._backend.encode_batch_fast([texts[index] for index in stock], add_special_tokens=False)
            for index, encoding in zip(stock, encodings, strict=True):
                row_ids = encoding.ids
                chunks[index] = (struct.pack(f"<{len(row_ids)}i", *row_ids) if row_ids else b"") + eos_bytes

        offsets = np.empty(n_rows + 1, dtype=np.int32)
        offsets[0] = 0
        if n_rows:
            lengths = np.fromiter((len(chunk) >> 2 for chunk in chunks), dtype=np.int32, count=n_rows)
            np.cumsum(lengths, out=offsets[1:])
            flat_bytes = join_bytes(chunks)
            total_tokens = int(offsets[-1])
        else:
            flat_bytes = b""
            total_tokens = 0
        values = pa.Array.from_buffers(pa.int32(), total_tokens, [None, pa.py_buffer(flat_bytes)])
        list_array = pa.ListArray.from_arrays(pa.array(offsets, type=pa.int32()), values)
        return pa.Table.from_arrays([list_array], names=["input_ids"])

    def classes_alike(self, chars: set[str]) -> bool:
        """Whether every atom classes each of ``chars`` alike in ``tokenizers``' engine and in ``regex``; the verdict
        is kept per character."""
        unchecked = chars - self._checked
        if unchecked:
            sample = "".join(sorted(unchecked))
            for matcher, split in self._atoms:
                outside = set("".join(piece for piece, _ in split.pre_tokenize_str(sample)))
                self._disputed |= (unchecked - outside) ^ set(matcher.findall(sample))
            non_ascii = {char for char in unchecked if ord(char) >= 128}
            if non_ascii:
                na_sample = "".join(sorted(non_ascii))
                for matcher in self._positive_atoms:
                    hits = matcher.findall(na_sample)
                    if hits:
                        self._non_ascii_atom_hits.update(hits)
                        self._non_lat1_atom_hits.update(ch for ch in hits if ord(ch) >= 256)
            self._checked |= unchecked
        return self._disputed.isdisjoint(chars)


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


def prepare_piece_encoder(backend: Tokenizer) -> PieceEncoder | None:
    """Build and cache ``backend``'s :class:`PieceEncoder` once per process so forked workers inherit it COW."""
    entry = _encoders.get(id(backend))
    if entry is None:
        # The entry holds the backend, so its id cannot pass to another tokenizer while the encoder lives.
        entry = _encoders[id(backend)] = (backend, build_piece_encoder(backend))
        logger.debug(f"Piece encoder for this process's tokenizer: {'on' if entry[1] else 'off'}")
    return entry[1]


def encode_ids(backend: Tokenizer, texts: list[str]) -> list[list[int]]:
    """``[encoding.ids for encoding in backend.encode_batch_fast(texts, add_special_tokens=False)]``, through the
    backend's :class:`PieceEncoder`, built once per process, while padding, truncation and special-token splitting
    are off."""
    encoder = prepare_piece_encoder(backend)
    if encoder is None or backend.padding or backend.truncation or backend.encode_special_tokens:
        return [encoding.ids for encoding in backend.encode_batch_fast(texts, add_special_tokens=False)]
    return encoder.encode(texts)


def encode_arrow_int32(backend: Tokenizer, texts: list[str], eos_id: int) -> pa.Table | None:
    """Zero-copy ``input_ids`` ``list<item: int32>`` Arrow table with ``eos_id`` appended, or ``None`` when the
    backend is ineligible or ids exceed signed ``int32``."""
    encoder = prepare_piece_encoder(backend)
    if (
        encoder is None
        or backend.padding
        or backend.truncation
        or backend.encode_special_tokens
        or not 0 <= eos_id <= _INT32_MAX
        or backend.get_vocab_size() > _INT32_MAX
    ):
        return None
    return encoder.encode_arrow_int32(texts, eos_id)
