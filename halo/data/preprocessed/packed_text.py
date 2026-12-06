"""Packing raw strings whose appended EOS makes row validity known before tokenization."""

import functools
import sys

import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, Value
from datasets.table import ConcatenationTable, MemoryMappedTable
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import coordinated_pack, resolve_map_num_proc
from halo.data.pipeline.map_cache_key import keyed_by_fingerprint
from halo.data.pipeline.piece_encoder import encode_arrow_int32, encode_ids, prepare_piece_encoder
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.pipeline.text_rows import encode_text_document
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.model_loading.tokenizer_backend import resolve_tokenizer_backend
from halo.runtime.ranks import is_multi_rank_run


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


def _is_stock_fast_tokenizer(tokenizer: PreTrainedTokenizer) -> bool:
    """Whether ``tokenizer`` inherits stock ``PreTrainedTokenizerFast`` encoding unmodified (excluding proxies and
    subclasses overriding ``__call__`` or ``_encode_plus``)."""
    cls = type(tokenizer)
    return (
        issubclass(cls, PreTrainedTokenizerFast)
        and cls.__call__ is PreTrainedTokenizerFast.__call__
        and getattr(cls, "_encode_plus", None) is getattr(PreTrainedTokenizerFast, "_encode_plus", None)
    )


def _encode_documents(batch: pa.Table, tokenizer: PreTrainedTokenizer, eos_id: int, text_field: str) -> pa.Table:
    texts = batch[text_field].to_pylist()
    if _is_stock_fast_tokenizer(tokenizer):
        backend = tokenizer.backend_tokenizer
        backend.no_padding()
        backend.no_truncation()
        backend.encode_special_tokens = tokenizer.split_special_tokens
        table = encode_arrow_int32(backend, texts, eos_id)
        if table is not None:
            return table
        ids = encode_ids(backend, texts)
        for row in ids:
            row.append(eos_id)
    else:
        ids = [encode_text_document(text, tokenizer, eos_id, None) for text in texts]
    return pa.Table.from_arrays([pa.array(ids, type=pa.list_(pa.int64()))], names=["input_ids"])


def pack_text_dataset(
    dataset: Dataset, tokenizer: PreTrainedTokenizer, config: PreprocessingConfig, split: str
) -> Dataset:
    """Pack accepted documents in logical row order, with each worker encoding its own complete pack batches."""
    tokenizer = resolve_tokenizer_backend(tokenizer, config.tokenizer_backend)
    if _is_stock_fast_tokenizer(tokenizer):
        prepare_piece_encoder(tokenizer.backend_tokenizer)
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
    encode = functools.partial(
        _encode_documents, tokenizer=tokenizer, eos_id=tokenizer.eos_token_id, text_field=config.text_field
    )
    return coordinated_pack(
        rows,
        config.max_length,
        config.packing_strategy,
        split,
        resolve_map_num_proc(config.num_proc),
        encode_batch=encode,
    )
