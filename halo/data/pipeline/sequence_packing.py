"""Bit-identical sequence packing (BFD, BFD-split and wrapped) over PyArrow list tables."""

from collections import deque
from typing import Literal

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

# Threshold above which best-fit search switches from a flat Python-int bitmask to a two-level 64-bit block bitset.
_FLAT_BITMASK_MAX_SEQ_LENGTH = 65_536
_BLOCK_SHIFT = 6
_BLOCK_MASK = (1 << _BLOCK_SHIFT) - 1


def _resolve_list_columns(examples: pa.Table) -> tuple[list[pa.Array], np.ndarray]:
    """Validate that every column is a list/large_list with matching per-row lengths; return chunks and row lengths."""
    if examples.num_columns == 0:
        raise ValueError("Cannot pack a table with zero columns.")
    columns = [col.chunks[0] if col.num_chunks == 1 else col.combine_chunks() for col in examples.columns]
    lengths0: np.ndarray | None = None
    for name, col in zip(examples.column_names, columns, strict=True):
        if not (pa.types.is_list(col.type) or pa.types.is_large_list(col.type)):
            raise ValueError(f"Column {name!r} has type {col.type}; sequence packing requires list or large_list.")
        if col.null_count:
            raise ValueError(f"Column {name!r} contains null rows, which cannot be packed.")
        offsets = col.offsets.to_numpy(zero_copy_only=False)
        lengths = offsets[1:] - offsets[:-1]
        if lengths0 is None:
            lengths0 = lengths
        elif not np.array_equal(lengths, lengths0):
            raise ValueError(
                f"Column {name!r} has row lengths that differ from {examples.column_names[0]!r}; "
                "all packed columns must align per row."
            )
    assert lengths0 is not None
    return columns, lengths0


def _empty_packed_table(examples: pa.Table, columns: list[pa.Array], length_type: pa.DataType) -> pa.Table:
    """Zero-row packed table preserving every input column's exact Arrow list type plus ``seq_lengths``."""
    empty_cols = [
        type(col).from_arrays(pa.array([0], type=col.offsets.type), pa.array([], type=col.type.value_type))
        for col in columns
    ]
    seq_lengths = pa.ListArray.from_arrays(pa.array([0], type=pa.int32()), pa.array([], type=length_type))
    return pa.Table.from_arrays([*empty_cols, seq_lengths], names=[*examples.column_names, "seq_lengths"])


def _assign_bfd_bins_flat(
    sorted_lens: list[int], sorted_ids: list[int], seq_length: int
) -> tuple[list[list[int]], list[int]]:
    """Best-fit decreasing bin assignment using a single Python-int bitmask for O(1) C-level lowest-set-bit search."""
    avail = 1 << seq_length
    space_to_bins: list[deque[int] | None] = [None] * (seq_length + 1)
    bins: list[list[int]] = []
    bin_lens: list[int] = []
    for length, idx in zip(sorted_lens, sorted_ids, strict=True):
        masked = avail >> length
        space = length + (masked & -masked).bit_length() - 1
        if space < seq_length:
            queue = space_to_bins[space]
            assert queue is not None
            bin_idx = queue.popleft()
            if not queue:
                avail ^= 1 << space
            bins[bin_idx].append(idx)
            bin_lens[bin_idx] += length
        else:
            bin_idx = len(bins)
            bins.append([idx])
            bin_lens.append(length)
        rem = space - length
        if rem > 0:
            rem_queue = space_to_bins[rem]
            if rem_queue is None:
                rem_queue = deque()
                space_to_bins[rem] = rem_queue
            if not rem_queue:
                avail |= 1 << rem
            rem_queue.append(bin_idx)
    return bins, bin_lens


def _assign_bfd_bins_block(
    sorted_lens: list[int], sorted_ids: list[int], seq_length: int
) -> tuple[list[list[int]], list[int]]:
    """Best-fit decreasing bin assignment using a two-level 64-bit block bitset for very large ``seq_length``."""
    top_block = seq_length >> _BLOCK_SHIFT
    blocks: dict[int, int] = {top_block: 1 << (seq_length & _BLOCK_MASK)}
    top_mask = 1 << top_block
    space_to_bins: dict[int, deque[int]] = {}
    bins: list[list[int]] = []
    bin_lens: list[int] = []
    for length, idx in zip(sorted_lens, sorted_ids, strict=True):
        blk = length >> _BLOCK_SHIFT
        bit = length & _BLOCK_MASK
        cur = blocks.get(blk, 0) >> bit
        if cur:
            space = length + (cur & -cur).bit_length() - 1
        else:
            higher = top_mask >> (blk + 1)
            next_blk = blk + 1 + (higher & -higher).bit_length() - 1
            word = blocks[next_blk]
            space = (next_blk << _BLOCK_SHIFT) + (word & -word).bit_length() - 1
        if space < seq_length:
            queue = space_to_bins[space]
            bin_idx = queue.popleft()
            if not queue:
                del space_to_bins[space]
                s_blk = space >> _BLOCK_SHIFT
                new_word = blocks[s_blk] ^ (1 << (space & _BLOCK_MASK))
                if new_word:
                    blocks[s_blk] = new_word
                else:
                    del blocks[s_blk]
                    top_mask ^= 1 << s_blk
            bins[bin_idx].append(idx)
            bin_lens[bin_idx] += length
        else:
            bin_idx = len(bins)
            bins.append([idx])
            bin_lens.append(length)
        rem = space - length
        if rem > 0:
            rem_queue = space_to_bins.get(rem)
            if rem_queue is None:
                rem_queue = deque()
                space_to_bins[rem] = rem_queue
                r_blk = rem >> _BLOCK_SHIFT
                prev = blocks.get(r_blk, 0)
                if not prev:
                    top_mask |= 1 << r_blk
                blocks[r_blk] = prev | (1 << (rem & _BLOCK_MASK))
            rem_queue.append(bin_idx)
    return bins, bin_lens


def _split_fragments(
    keep: np.ndarray | None, lengths: np.ndarray, seq_length: int
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Expand documents longer than ``seq_length`` into contiguous fragments of at most ``seq_length`` tokens."""
    if int(lengths.max()) <= seq_length:
        src_rows = keep if keep is not None else np.arange(len(lengths), dtype=np.int64)
        return src_rows, None, lengths.astype(np.int64, copy=False)
    num_frags = (lengths.astype(np.int64, copy=False) + seq_length - 1) // seq_length
    total_frags = int(num_frags.sum())
    base_rows = keep if keep is not None else np.arange(len(lengths), dtype=np.int64)
    frag_src_rows = np.repeat(base_rows, num_frags)
    frag_ends = np.cumsum(num_frags)
    frag_starts = frag_ends - num_frags
    intra_idx = np.arange(total_frags, dtype=np.int64) - np.repeat(frag_starts, num_frags)
    frag_rel_offsets = intra_idx * seq_length
    frag_lens = np.full(total_frags, seq_length, dtype=np.int64)
    rem = lengths.astype(np.int64, copy=False) % seq_length
    frag_lens[frag_ends - 1] = np.where(rem == 0, seq_length, rem)
    return frag_src_rows, frag_rel_offsets, frag_lens


def _gather_column_fallback(
    col: pa.Array,
    non_empty_mask: np.ndarray | None,
    frag_order: list[int],
    out_offsets: np.ndarray,
    seq_length: int,
    on_seq_length_overflow: Literal["truncate", "split"],
    non_empty_lengths: np.ndarray,
) -> pa.Array:
    """Arrow fallback for non-primitive or nullable list value types (e.g. strings, booleans, nested lists)."""
    filtered = pc.filter(col, pa.array(non_empty_mask)) if non_empty_mask is not None else col
    if on_seq_length_overflow == "truncate":
        prepared = pc.list_slice(filtered, 0, seq_length)
    else:
        num_frags = (non_empty_lengths.astype(np.int64, copy=False) + seq_length - 1) // seq_length
        offsets = np.arange(int(num_frags.sum()) + 1, dtype=np.int64) * seq_length
        diff = np.zeros_like(offsets)
        diff[np.cumsum(num_frags)] = -non_empty_lengths.astype(np.int64, copy=False) % seq_length
        offsets -= np.cumsum(diff)
        # Re-base onto filtered.flatten() so a non-zero slice offset on filtered is preserved.
        flat = filtered.flatten()
        prepared = type(col).from_arrays(offsets.astype(col.offsets.type.to_pandas_dtype(), copy=False), flat)
    taken = pc.take(prepared, frag_order)
    odtype = col.offsets.type.to_pandas_dtype()
    return type(col).from_arrays(out_offsets.astype(odtype, copy=False), taken.flatten())


def pack_bfd(
    examples: pa.Table,
    seq_length: int,
    on_seq_length_overflow: Literal["truncate", "split"] = "truncate",
) -> pa.Table:
    """Pack sequences in a PyArrow table using Best Fit Decreasing, bit-identical to TRL's ``_pack_bfd``."""
    if on_seq_length_overflow not in ("truncate", "split"):
        raise ValueError(f"Invalid `on_seq_length_overflow`: {on_seq_length_overflow}. Use 'truncate' or 'split'.")
    if seq_length <= 0:
        raise ValueError(f"seq_length must be positive, got {seq_length}.")

    columns, raw_lens = _resolve_list_columns(examples)
    length_type = columns[0].offsets.type
    if len(raw_lens) == 0:
        return _empty_packed_table(examples, columns, length_type)

    non_empty_mask = raw_lens > 0
    if non_empty_mask.all():
        keep: np.ndarray | None = None
        non_empty_lens = raw_lens
        mask_for_fallback: np.ndarray | None = None
    else:
        keep = np.flatnonzero(non_empty_mask)
        if len(keep) == 0:
            return _empty_packed_table(examples, columns, length_type)
        non_empty_lens = raw_lens[keep]
        mask_for_fallback = non_empty_mask

    if on_seq_length_overflow == "truncate":
        frag_src_rows = keep if keep is not None else np.arange(len(raw_lens), dtype=np.int64)
        frag_rel_offsets: np.ndarray | None = None
        frag_lens = np.minimum(non_empty_lens, seq_length).astype(np.int64, copy=False)
    else:
        frag_src_rows, frag_rel_offsets, frag_lens = _split_fragments(keep, non_empty_lens, seq_length)

    order = np.argsort(-frag_lens, kind="stable")
    sorted_lens = frag_lens[order].tolist()
    sorted_ids = order.tolist()

    if seq_length <= _FLAT_BITMASK_MAX_SEQ_LENGTH:
        bins, bin_lens = _assign_bfd_bins_flat(sorted_lens, sorted_ids, seq_length)
    else:
        bins, bin_lens = _assign_bfd_bins_block(sorted_lens, sorted_ids, seq_length)

    flat_ids = [idx for bin_items in bins for idx in bin_items]
    flat_ids_arr = np.asarray(flat_ids, dtype=np.int64)
    ordered_src_rows = frag_src_rows[flat_ids_arr]
    ordered_rel_offsets = frag_rel_offsets[flat_ids_arr] if frag_rel_offsets is not None else None
    ordered_frag_lens = frag_lens[flat_ids_arr]

    out_offsets = np.empty(len(bins) + 1, dtype=np.int64)
    out_offsets[0] = 0
    np.cumsum(bin_lens, out=out_offsets[1:])
    total_tokens = int(out_offsets[-1])

    seq_len_offsets = np.empty(len(bins) + 1, dtype=np.int32)
    seq_len_offsets[0] = 0
    np.cumsum([len(bin_items) for bin_items in bins], out=seq_len_offsets[1:])

    lens_list = ordered_frag_lens.tolist()
    out_cols: list[pa.Array] = []
    for col in columns:
        value_type = col.type.value_type
        if pa.types.is_primitive(value_type) and not pa.types.is_boolean(value_type) and col.values.null_count == 0:
            c_offs = col.offsets.to_numpy(zero_copy_only=False)
            vals = col.values.to_numpy(zero_copy_only=False)
            starts = c_offs[ordered_src_rows].astype(np.int64, copy=False)
            if ordered_rel_offsets is not None:
                starts = starts + ordered_rel_offsets
            out_buf = np.empty(total_tokens, dtype=vals.dtype)
            pos = 0
            for start, length in zip(starts.tolist(), lens_list, strict=True):
                out_buf[pos : pos + length] = vals[start : start + length]
                pos += length
            odtype = col.offsets.type.to_pandas_dtype()
            out_cols.append(
                type(col).from_arrays(out_offsets.astype(odtype, copy=False), pa.array(out_buf, type=value_type))
            )
        else:
            out_cols.append(
                _gather_column_fallback(
                    col,
                    mask_for_fallback,
                    flat_ids,
                    out_offsets,
                    seq_length,
                    on_seq_length_overflow,
                    non_empty_lens,
                )
            )

    length_dtype = length_type.to_pandas_dtype()
    seq_lengths = pa.ListArray.from_arrays(
        seq_len_offsets, pa.array(ordered_frag_lens.astype(length_dtype, copy=False), type=length_type)
    )
    return pa.Table.from_arrays([*out_cols, seq_lengths], names=[*examples.column_names, "seq_lengths"])


def pack_wrapped(examples: pa.Table, seq_length: int) -> pa.Table:
    """Concatenate and chunk sequences to ``seq_length`` plus per-row document ``seq_lengths``."""
    if seq_length <= 0:
        raise ValueError(f"seq_length must be positive, got {seq_length}.")
    columns, raw_lens = _resolve_list_columns(examples)
    values = [col.flatten() for col in columns]
    num_elements = len(values[0])
    offsets = np.concatenate((np.arange(0, num_elements, seq_length, dtype=np.int64), [num_elements]))
    out_cols = [
        type(col).from_arrays(offsets.astype(col.offsets.type.to_pandas_dtype(), copy=False), col_values)
        for col, col_values in zip(columns, values, strict=True)
    ]

    document_ends = np.cumsum(raw_lens, dtype=np.int64)
    total = int(document_ends[-1]) if len(document_ends) else 0
    chunk_starts = np.arange(0, total, seq_length, dtype=np.int64)
    cuts = np.unique(np.concatenate(([0], document_ends, chunk_starts, [total])))
    pieces = np.diff(cuts).astype(np.int32)
    row_of_piece = cuts[:-1] // seq_length
    len_offsets = np.concatenate(([0], np.cumsum(np.bincount(row_of_piece, minlength=len(chunk_starts))))).astype(
        np.int32
    )
    seq_lengths = pa.ListArray.from_arrays(len_offsets, pa.array(pieces, type=pa.int32()))
    return pa.Table.from_arrays([*out_cols, seq_lengths], names=[*examples.column_names, "seq_lengths"])
