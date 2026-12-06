"""Packing raw strings whose appended EOS makes row validity known before tokenization."""

import contextlib
import functools
import os
import queue
import sys
import threading
import uuid

import datasets
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, Value
from datasets.table import ConcatenationTable, MemoryMappedTable
from transformers import PreTrainedTokenizer

from halo.data.pipeline.bulk_encoder import INT32_MAX, BulkEncoder, is_stock_fast_tokenizer, prepare_bulk_encoder
from halo.data.pipeline.coordinated_map import (
    coordinated_dataset_operation,
    coordinated_pack,
    is_scratch_cache_active,
    resolve_map_num_proc,
    resolve_pack_strategy,
    save_arrow_tables,
)
from halo.data.pipeline.map_cache_key import keyed_by_fingerprint, map_cache_file_name
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.pipeline.text_rows import encode_text_document
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.model_loading.tokenizer_backend import resolve_tokenizer_backend
from halo.runtime.ranks import is_multi_rank_run

_is_stock_fast_tokenizer = is_stock_fast_tokenizer
# Pack batches per bulk Rust encode call (exact multiple of TRL's pack batch size, capping peak RAM on huge corpora).
_BULK_ENCODE_BATCH_GROUPS = 100
_STREAM_QUEUE_DEPTH = 16


def _is_mapped_source(dataset: Dataset) -> bool:
    table = dataset.data
    if isinstance(table, ConcatenationTable):
        return all(isinstance(block, MemoryMappedTable) for row in table.blocks for block in row)
    return isinstance(table, MemoryMappedTable)


def supports_text_pack(dataset: Dataset, tokenizer: PreTrainedTokenizer, config: PreprocessingConfig) -> bool:
    """With EOS, every nonempty string yields at least one id, even when the tokenizer normalizes it to nothing."""
    workers = resolve_map_num_proc(config.num_proc)
    return (
        config.pack_sequences
        and config.mode == "text"
        and config.append_eos
        and tokenizer.eos_token_id is not None
        and not is_multi_rank_run()
        and dataset.format["type"] is None
        and (config.text_field in dataset.format["columns"] or dataset.format["output_all_columns"])
        and dataset.features.get(config.text_field) in (Value("string"), Value("large_string"))
        # Linux pack workers fork after the table is built and inherit it copy-on-write. Elsewhere datasets.map
        # would pickle an in-memory corpus whole to every worker, so multiprocess packing needs a mapped source.
        and (workers == 1 or _is_mapped_source(dataset) or sys.platform == "linux")
    )


def _encode_documents(batch: pa.Table, tokenizer: PreTrainedTokenizer, eos_id: int, text_field: str) -> pa.Table:
    if _is_stock_fast_tokenizer(tokenizer):
        backend = tokenizer.backend_tokenizer
        backend.no_padding()
        backend.no_truncation()
        backend.encode_special_tokens = tokenizer.split_special_tokens
        if 0 <= eos_id <= INT32_MAX:
            encoder = prepare_bulk_encoder(tokenizer)
            col = batch.column(text_field)
            if encoder is not None and col.null_count == 0:
                return pa.Table.from_arrays(
                    [encoder.encode_arrow(col, eos_id=eos_id, parallel=False)], names=["input_ids"]
                )
        ids = [
            enc.ids + [eos_id]
            for enc in backend.encode_batch_fast(batch[text_field].to_pylist(), add_special_tokens=False)
        ]
    else:
        ids = [encode_text_document(text, tokenizer, eos_id, None) for text in batch[text_field].to_pylist()]
    return pa.Table.from_arrays([pa.array(ids, type=pa.list_(pa.int64()))], names=["input_ids"])


def _filter_nonempty_strings(col: pa.Array) -> pa.Array:
    """Return non-null, non-empty strings from ``col`` zero-copy when every entry already qualifies."""
    valid = pc.greater(pc.binary_length(col), 0)
    if col.null_count == 0 and pc.all(valid).as_py():
        return col
    indices = pc.indices_nonzero(valid)
    return pc.take(col, indices) if len(indices) else col.slice(0, 0)


def _put_or_stop(target_queue: queue.Queue, item: object, stop_event: threading.Event) -> bool:
    """Enqueue ``item`` while polling ``stop_event``, preventing stage deadlocks if a downstream thread fails."""
    while not stop_event.is_set():
        try:
            target_queue.put(item, timeout=0.05)
            return True
        except queue.Full:
            continue
    return False


def stream_pack_parquet_batches(
    parquet_queue: queue.Queue[tuple[pa.Array | None, BaseException | None]],
    stop_event: threading.Event,
    encoder: BulkEncoder,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split: str,
    num_proc: int,
) -> Dataset:
    """4-stage streaming raw-text pack: consume Arrow string batches from ``parquet_queue`` aligned to TRL's pack
    batch boundary, bulk-encode on Rayon threads, pack on a packer thread, and stream Arrow IPC on a writer thread."""
    packer, batch_rows = resolve_pack_strategy(config.packing_strategy)
    cache_strategy = "wrapped_documents" if config.packing_strategy == "wrapped" else config.packing_strategy
    cache_file_name = f"scratch-pack-{cache_strategy}-{config.max_length}-{split}-{uuid.uuid4().hex}.arrow"
    eos_id = tokenizer.eos_token_id
    parallel = None if num_proc > 1 else False

    def pack_rows(cache_file_name: str, **_kwargs) -> Dataset:
        enc_q: queue.Queue[pa.Table | None] = queue.Queue(maxsize=_STREAM_QUEUE_DEPTH)
        packed_q: queue.Queue[pa.Table | None] = queue.Queue(maxsize=_STREAM_QUEUE_DEPTH * 4)
        writer_result: list[Dataset] = []
        stage_error: list[BaseException] = []

        def pack_stage() -> None:
            try:
                while not stop_event.is_set():
                    try:
                        encoded = enc_q.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    if encoded is None:
                        break
                    for start in range(0, encoded.num_rows, batch_rows):
                        if not _put_or_stop(
                            packed_q, packer(encoded.slice(start, batch_rows), config.max_length), stop_event
                        ):
                            return
            except BaseException as exc:
                stage_error.append(exc)
                stop_event.set()
            finally:
                with contextlib.suppress(queue.Full):
                    packed_q.put_nowait(None)

        def write_stage() -> None:
            try:

                def iter_packed():
                    while True:
                        if stop_event.is_set() and packed_q.empty():
                            break
                        try:
                            item = packed_q.get(timeout=0.05)
                        except queue.Empty:
                            continue
                        if item is None:
                            break
                        yield item

                writer_result.append(save_arrow_tables(iter_packed(), cache_file_name))
            except BaseException as exc:
                stage_error.append(exc)
                stop_event.set()

        packer_thread = threading.Thread(target=pack_stage, name="pack-bfd", daemon=True)
        writer_thread = threading.Thread(target=write_stage, name="pack-write", daemon=True)
        packer_thread.start()
        writer_thread.start()
        total_input = 0
        total_accepted = 0
        carry: list[pa.Array] = []
        carry_len = 0
        try:
            while True:
                col, reader_err = parquet_queue.get()
                if reader_err is not None:
                    raise reader_err
                if col is None:
                    break
                if stage_error:
                    raise stage_error[0]
                total_input += len(col)
                accepted = _filter_nonempty_strings(col)
                if not len(accepted):
                    continue
                total_accepted += len(accepted)
                carry.append(accepted)
                carry_len += len(accepted)
                if carry_len >= batch_rows:
                    emit_n = (carry_len // batch_rows) * batch_rows
                    if len(carry) == 1 and carry_len == emit_n:
                        to_encode: pa.Array | pa.ChunkedArray = carry[0]
                        carry, carry_len = [], 0
                    else:
                        combined = pa.chunked_array(carry)
                        to_encode = combined.slice(0, emit_n)
                        rem = combined.slice(emit_n)
                        carry, carry_len = list(rem.chunks), len(rem)
                    ids = encoder.encode_arrow(to_encode, eos_id=eos_id, parallel=parallel)
                    if not _put_or_stop(enc_q, pa.Table.from_arrays([ids], names=["input_ids"]), stop_event):
                        break
            if carry_len > 0 and not stop_event.is_set():
                ids = encoder.encode_arrow(pa.chunked_array(carry), eos_id=eos_id, parallel=parallel)
                _put_or_stop(enc_q, pa.Table.from_arrays([ids], names=["input_ids"]), stop_event)
            if stage_error:
                raise stage_error[0]
            if total_input == 0:
                raise ValueError(f"Cannot pack the {split} split: it has no rows.")
            if total_accepted == 0:
                raise ValueError(
                    f"Every example in the '{split}' split was dropped during tokenization: "
                    f"{config.text_field!r} contains no nonempty text. Check text_field and the source rows."
                )
        except BaseException:
            stop_event.set()
            with contextlib.suppress(queue.Full):
                enc_q.put_nowait(None)
            packer_thread.join()
            writer_thread.join()
            raise
        _put_or_stop(enc_q, None, stop_event)
        packer_thread.join()
        writer_thread.join()
        if stage_error:
            raise stage_error[0]
        report_rejected_rows(total_input, total_accepted, f"tokenization of '{split}'")
        return writer_result[0]

    return coordinated_dataset_operation(
        pack_rows,
        dataset=Dataset.from_dict({}),
        operation_name=f"packing the {split} split",
        num_proc=1,
        cache_file_name=cache_file_name,
    ).with_format(None)


def _pack_bulk_text(
    rows: Dataset,
    encoder: BulkEncoder,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split: str,
    num_proc: int,
) -> Dataset:
    """Single-process zero-copy Rayon bulk encode and in-process TRL-identical packing into one Arrow cache file."""
    packer, batch_rows = resolve_pack_strategy(config.packing_strategy)
    cache_strategy = "wrapped_documents" if config.packing_strategy == "wrapped" else config.packing_strategy
    cache_file_name = (
        f"scratch-pack-{cache_strategy}-{config.max_length}-{split}-{uuid.uuid4().hex}.arrow"
        if is_scratch_cache_active()
        else map_cache_file_name(
            "bulk_encode_pack",
            _pack_bulk_text,
            rows,
            split,
            {
                "strategy": cache_strategy,
                "seq_length": config.max_length,
                "selection": rows._fingerprint,
                "tokenizer": tokenizer,
                "eos_id": tokenizer.eos_token_id,
                "split_special_tokens": tokenizer.split_special_tokens,
            },
        )
    )
    eos_id = tokenizer.eos_token_id
    parallel = None if num_proc > 1 else False
    superbatch = batch_rows * _BULK_ENCODE_BATCH_GROUPS

    def pack_rows(cache_file_name: str, load_from_cache_file: bool, **_kwargs) -> Dataset:
        if not len(rows):
            raise ValueError(f"Cannot pack the {split} split: it has no rows.")
        if load_from_cache_file and datasets.is_caching_enabled() and os.path.exists(cache_file_name):
            return Dataset.from_file(cache_file_name)
        text_col = rows.data.column(config.text_field)
        if rows._indices is not None:
            text_col = pc.take(text_col, rows._indices.column(0))

        def iter_packed_batches():
            for super_start in range(0, len(text_col), superbatch):
                encoded = pa.Table.from_arrays(
                    [encoder.encode_arrow(text_col.slice(super_start, superbatch), eos_id=eos_id, parallel=parallel)],
                    names=["input_ids"],
                )
                for start in range(0, encoded.num_rows, batch_rows):
                    yield packer(encoded.slice(start, batch_rows), config.max_length)

        return save_arrow_tables(iter_packed_batches(), cache_file_name)

    return coordinated_dataset_operation(
        pack_rows,
        dataset=rows,
        operation_name=f"packing the {split} split",
        num_proc=1,
        cache_file_name=cache_file_name,
    ).with_format(None)


def pack_text_dataset(
    dataset: Dataset, tokenizer: PreTrainedTokenizer, config: PreprocessingConfig, split: str
) -> Dataset:
    """Pack accepted documents in logical row order via bulk Rust encoding or worker-pooled fallback."""
    tokenizer = resolve_tokenizer_backend(tokenizer, config.tokenizer_backend)
    encoder = (
        prepare_bulk_encoder(tokenizer, reset_backend=True)
        if config.tokenizer_backend == "hf" and 0 <= tokenizer.eos_token_id <= INT32_MAX
        else None
    )
    rows = keyed_by_fingerprint(dataset).select_columns(config.text_field)
    if len(rows):
        valid = pc.greater(pc.binary_length(rows.data.column(config.text_field)), 0)
        if rows._indices is not None:
            valid = pc.take(valid, rows._indices.column(0))
        accepted = pc.indices_nonzero(valid)
        if len(accepted) != len(rows):
            if not len(accepted):
                raise ValueError(
                    f"Every example in the '{split}' split was dropped during tokenization: "
                    f"{config.text_field!r} contains no nonempty text. Check text_field and the source rows."
                )
            rows = rows.select(accepted.to_numpy(), keep_in_memory=True)
    report_rejected_rows(len(dataset), len(rows), f"tokenization of '{split}'")
    num_proc = resolve_map_num_proc(config.num_proc)
    if encoder is not None:
        return _pack_bulk_text(rows, encoder, tokenizer, config, split, num_proc)
    encode = functools.partial(
        _encode_documents, tokenizer=tokenizer, eos_id=tokenizer.eos_token_id, text_field=config.text_field
    )
    return coordinated_pack(rows, config.max_length, config.packing_strategy, split, num_proc, encode_batch=encode)
