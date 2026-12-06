"""Zero-copy Arrow-to-Awkward bulk Rust tokenization via ``gigatoken`` with strict HF bit-exact verification."""

import logging
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast

from halo.hardware import available_cpu_count

try:
    import awkward as ak
    import gigatoken
except ImportError:
    ak = None
    gigatoken = None

logger = logging.getLogger(__name__)

INT32_MAX = (1 << 31) - 1
_MAX_CACHED_ENCODERS = 16
_MAX_SPECIAL_PROBES = 8
_SMALL_CHUNK_COMBINE_ROWS = 512
_SMALL_CHUNK_COMBINE_BYTES = 128 << 20
_PARALLEL_EOS_MIN_ROWS = 16_384
_PARALLEL_EOS_MAX_WORKERS = 8
_EQUIVALENCE_PROBES = (
    "",
    "The quick brown fox jumps over the lazy dog. 12345",
    "©ªBß AªA 1ªA 2ºB NºA café Über Straßen\u00a0nbsp",
    "e\u0301cole combining\u0300 — “quotes” 🚀🔥 中文 Здравствуйте",
    "def f(x):\r\n\treturn x * 2  # \x00\n\n   trailing   ",
)

_encoders: dict[int, tuple[Tokenizer, "BulkEncoder | None", tuple[int, int]]] = {}
_cache_lock = threading.Lock()


def is_stock_fast_tokenizer(tokenizer: PreTrainedTokenizer) -> bool:
    """Whether ``tokenizer`` inherits stock ``PreTrainedTokenizerFast`` encoding unmodified."""
    cls = type(tokenizer)
    return (
        issubclass(cls, PreTrainedTokenizerFast)
        and cls.__call__ is PreTrainedTokenizerFast.__call__
        and getattr(cls, "_encode_plus", None) is getattr(PreTrainedTokenizerFast, "_encode_plus", None)
    )


def _arrow_string_chunk_to_awkward(chunk: pa.Array):
    """Zero-copy ``ak.Array`` of UTF-8 strings built directly from a non-null Arrow string/large_string array."""
    if not (pa.types.is_string(chunk.type) or pa.types.is_large_string(chunk.type)):
        raise ValueError(f"Expected string or large_string Arrow array, got {chunk.type}.")
    if chunk.null_count:
        raise ValueError("Null string entries are not supported; filter nulls before bulk encoding.")
    n_rows = len(chunk)
    if n_rows == 0:
        offs64, data_u8 = np.zeros(1, dtype=np.int64), np.empty(0, dtype=np.uint8)
    else:
        _, offs_buf, data_buf = chunk.buffers()
        odtype = np.int64 if pa.types.is_large_string(chunk.type) else np.int32
        raw = np.frombuffer(offs_buf, dtype=odtype)[chunk.offset : chunk.offset + n_rows + 1]
        start_byte, end_byte = int(raw[0]), int(raw[-1])
        offs64 = raw if (odtype is np.int64 and start_byte == 0) else raw.astype(np.int64) - start_byte
        data_u8 = (
            np.frombuffer(data_buf, dtype=np.uint8)[start_byte:end_byte]
            if (data_buf is not None and end_byte > start_byte)
            else np.empty(0, dtype=np.uint8)
        )
    return ak.Array(
        ak.contents.ListOffsetArray(
            ak.index.Index64(offs64),
            ak.contents.NumpyArray(data_u8, parameters={"__array__": "char"}),
            parameters={"__array__": "string"},
        )
    )


def _wrap_int32_list_chunks(offs: np.ndarray, toks_i32: np.ndarray) -> list[pa.ListArray]:
    """Wrap ``(int64 offsets, int32 values)`` into one or more ``list<item: int32>`` arrays within ``INT32_MAX``."""
    n_rows = len(offs) - 1
    if n_rows == 0:
        return [pa.ListArray.from_arrays(pa.array([0], type=pa.int32()), pa.array([], type=pa.int32()))]
    if int(offs[-1]) <= INT32_MAX:
        return [
            pa.ListArray.from_arrays(
                pa.array(offs.astype(np.int32, copy=False), type=pa.int32()), pa.array(toks_i32, type=pa.int32())
            )
        ]
    chunks, start = [], 0
    while start < n_rows:
        base = int(offs[start])
        end = int(np.searchsorted(offs, base + INT32_MAX, side="right")) - 1
        if end <= start:
            raise ValueError("Single tokenized row exceeds signed int32 Arrow list offset capacity.")
        sub_offs = (offs[start : end + 1] - base).astype(np.int32, copy=False)
        chunks.append(
            pa.ListArray.from_arrays(
                pa.array(sub_offs, type=pa.int32()), pa.array(toks_i32[base : int(offs[end])], type=pa.int32())
            )
        )
        start = end
    return chunks


def _append_eos_slice(offs: np.ndarray, toks_i32: np.ndarray, eos_id: int) -> list[pa.ListArray]:
    """Append ``eos_id`` to every row in ``(offs, toks_i32)`` via vectorized boolean scatter."""
    n_rows = len(offs) - 1
    out_offs = offs + np.arange(n_rows + 1, dtype=np.int64)
    total = int(out_offs[-1])
    out_toks, mask, eos_pos = np.empty(total, dtype=np.int32), np.ones(total, dtype=np.bool_), out_offs[1:] - 1
    mask[eos_pos] = False
    out_toks[mask] = toks_i32
    out_toks[eos_pos] = eos_id
    return _wrap_int32_list_chunks(out_offs, out_toks)


def _finalize_token_arrays(
    offs: np.ndarray, toks: np.ndarray, *, eos_id: int | None, cap: int | None, parallel: bool | None = False
) -> list[pa.ListArray]:
    """Optionally truncate to ``cap``, append ``eos_id``, and wrap into signed-``int32`` ``list<int32>`` chunks."""
    toks_i32, n_rows = toks.view(np.int32), len(offs) - 1
    if n_rows == 0:
        return [pa.ListArray.from_arrays(pa.array([0], type=pa.int32()), pa.array([], type=pa.int32()))]
    if cap is not None:
        lengths = offs[1:] - offs[:-1]
        over = np.flatnonzero(lengths > cap)
        if len(over):
            keep = np.ones(len(toks_i32), dtype=np.bool_)
            for idx in over.tolist():
                keep[offs[idx] + cap : offs[idx + 1]] = False
            toks_i32 = toks_i32[keep]
            offs = np.concatenate(([0], np.cumsum(np.minimum(lengths, cap), dtype=np.int64)))
    if eos_id is not None:
        workers = min(_PARALLEL_EOS_MAX_WORKERS, available_cpu_count()) if parallel is not False else 1
        if workers > 1 and n_rows >= _PARALLEL_EOS_MIN_ROWS:
            step = (n_rows + workers - 1) // workers
            slices = [
                (
                    offs[s : min(s + step, n_rows) + 1] - offs[s],
                    toks_i32[int(offs[s]) : int(offs[min(s + step, n_rows)])],
                )
                for s in range(0, n_rows, step)
            ]
            with ThreadPoolExecutor(max_workers=len(slices)) as pool:
                nested = list(pool.map(lambda item: _append_eos_slice(item[0], item[1], eos_id), slices))
            return [chunk for group in nested for chunk in group]
        return _append_eos_slice(offs, toks_i32, eos_id)
    return _wrap_int32_list_chunks(offs, toks_i32)


def _verify_equivalence(tokenizer: PreTrainedTokenizer, backend: Tokenizer, gt: object) -> bool:
    """Whether ``gt.encode_batch`` matches ``backend.encode_batch_fast(..., add_special_tokens=False)`` on probes."""
    probes = list(_EQUIVALENCE_PROBES)
    specials = [tok for tok in tokenizer.all_special_tokens if tok]
    if specials:
        probes.append(" mid ".join(specials[:_MAX_SPECIAL_PROBES]))
        if len(specials) > _MAX_SPECIAL_PROBES:
            probes.append(" mid ".join(specials[-_MAX_SPECIAL_PROBES:]))
    try:
        expected = [enc.ids for enc in backend.encode_batch_fast(probes, add_special_tokens=False)]
        probe_ak = _arrow_string_chunk_to_awkward(pa.array(probes, type=pa.string()))
        actual = gt.encode_batch(probe_ak, parallel=False).to_list()
    except Exception:
        return False
    return actual == expected


class BulkEncoder:
    """Zero-copy bulk ``gigatoken`` encoder verified bit-exact against its HF ``tokenizers.Tokenizer`` backend."""

    def __init__(self, gt: object) -> None:
        self._gt = gt

    def encode_arrow(
        self,
        col: pa.Array | pa.ChunkedArray,
        *,
        eos_id: int | None = None,
        cap: int | None = None,
        parallel: bool | None = None,
    ) -> pa.ChunkedArray:
        """Encode a non-null Arrow string column into ``list<item: int32>`` chunks with optional truncation and EOS."""
        if eos_id is not None and not 0 <= eos_id <= INT32_MAX:
            raise ValueError(f"eos_id={eos_id} exceeds signed int32 range.")
        if cap is not None and cap < 0:
            raise ValueError(f"cap must be non-negative, got {cap}.")
        non_empty = [c for c in (col.chunks if isinstance(col, pa.ChunkedArray) else [col]) if len(c) > 0]
        if not non_empty:
            empty = pa.ListArray.from_arrays(pa.array([0], type=pa.int32()), pa.array([], type=pa.int32()))
            return pa.chunked_array([empty], type=pa.list_(pa.int32()))
        if (
            len(non_empty) > 1
            and sum(len(c) for c in non_empty) // len(non_empty) < _SMALL_CHUNK_COMBINE_ROWS
            and sum(c.nbytes for c in non_empty) <= _SMALL_CHUNK_COMBINE_BYTES
        ):
            non_empty = [pa.concat_arrays(non_empty)]
        out_chunks: list[pa.ListArray] = []
        for chunk in non_empty:
            encoded = self._gt.encode_batch(_arrow_string_chunk_to_awkward(chunk), parallel=parallel)
            out_chunks.extend(
                _finalize_token_arrays(
                    encoded.layout.offsets.data,
                    encoded.layout.content.data,
                    eos_id=eos_id,
                    cap=cap,
                    parallel=parallel,
                )
            )
        return pa.chunked_array(out_chunks, type=pa.list_(pa.int32()))


def preload_gigatoken_json(tokenizer_json_path: str) -> object | None:
    """Parse ``tokenizer.json`` into a ``gigatoken.Tokenizer`` for overlap with HF load, or ``None`` if unsupported."""
    if gigatoken is None or ak is None:
        return None
    try:
        with open(tokenizer_json_path, "rb") as fh:
            return gigatoken.Tokenizer.from_json(fh.read())
    except Exception:
        return None


def prepare_bulk_encoder(
    tokenizer: PreTrainedTokenizer, *, prebuilt_gt: object | None = None, reset_backend: bool = False
) -> BulkEncoder | None:
    """Build, verify, and cache a :class:`BulkEncoder` for ``tokenizer``, or ``None`` when ineligible or divergent."""
    if gigatoken is None or ak is None or not is_stock_fast_tokenizer(tokenizer) or tokenizer.split_special_tokens:
        return None
    backend = tokenizer.backend_tokenizer
    if reset_backend:
        backend.no_padding()
        backend.no_truncation()
        backend.encode_special_tokens = tokenizer.split_special_tokens
    if (
        backend.padding
        or backend.truncation
        or backend.encode_special_tokens
        or getattr(backend.model, "dropout", None)
    ):
        return None
    vocab_size = backend.get_vocab_size(with_added_tokens=True)
    if vocab_size > INT32_MAX:
        return None
    version = (vocab_size, len(tokenizer.all_special_tokens))
    key = id(backend)
    with _cache_lock:
        entry = _encoders.get(key)
        if entry is not None and entry[2] == version:
            return entry[1]
    encoder: BulkEncoder | None = None
    if prebuilt_gt is not None and _verify_equivalence(tokenizer, backend, prebuilt_gt):
        encoder = BulkEncoder(prebuilt_gt)
    else:
        try:
            gt = gigatoken.Tokenizer.from_json(backend.to_str())
        except Exception:
            gt = None
        if gt is not None and _verify_equivalence(tokenizer, backend, gt):
            encoder = BulkEncoder(gt)
    with _cache_lock:
        if len(_encoders) >= _MAX_CACHED_ENCODERS and key not in _encoders:
            _encoders.pop(next(iter(_encoders)))
        _encoders[key] = (backend, encoder, version)
    logger.debug("Bulk gigatoken encoder for this process's tokenizer: %s", "on" if encoder else "off")
    return encoder
