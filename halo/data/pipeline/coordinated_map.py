"""Rank-coordinated dataset map, filter, whole-dataset transform and pack: the load rank runs each operation to a
deterministic cache file and the others load it back. Set ``HF_DATASETS_CACHE`` to a directory all ranks share."""

import contextlib
import functools
import inspect
import json
import logging
import multiprocessing
import os
import shutil
import sys
import traceback
import types
import uuid
from collections.abc import Callable, Iterable
from multiprocessing.connection import wait as wait_connections
from typing import Any

import datasets
import pyarrow as pa
from datasets import Dataset, DatasetDict, Features, load_from_disk
from datasets import fingerprint as hf_fingerprint
from multiprocess.reduction import ForkingPickler

from halo.data.pipeline.map_cache_key import (
    map_cache_file_name,
    packed_cache_file_name,
    stamp_cache_key,
    transform_cache_name,
)
from halo.data.pipeline.map_column_types import (
    build_pinned_map_fn,
    build_typed_map_fn,
    has_json_columns,
    has_json_leaves,
    merge_retyped_columns,
)
from halo.data.pipeline.rejected_rows import dataset_total_size, is_valid_example, report_rejected_rows
from halo.data.pipeline.sequence_packing import pack_bfd, pack_wrapped
from halo.data.sources.dataset_cache import publish_cached_download
from halo.env import env_int
from halo.hardware import available_cpu_count
from halo.runtime.collectives import broadcast_from_rank0
from halo.runtime.consensus import store_join_recorded_failure
from halo.runtime.filesystem import fs_aware_makedirs, is_fs_load_rank
from halo.runtime.ranks import get_global_rank, get_local_world_size, is_local_main_process, is_multi_rank_run

logger = logging.getLogger(__name__)

# Where :func:`scratch_dataset_maps` redirects coordinated operations, for its block.
_scratch_cache_dir: str | None = None

# The rows TRL's ``pack_dataset`` packs as one unit: its batched map leaves ``batch_size`` at the datasets default.
_PACK_BATCH_ROWS = inspect.signature(Dataset.map).parameters["batch_size"].default


_TRL_PACKERS = {
    "bfd": functools.partial(pack_bfd, on_seq_length_overflow="truncate"),
    "bfd_split": functools.partial(pack_bfd, on_seq_length_overflow="split"),
    "wrapped": pack_wrapped,
}

# Sentinel prefix on a pack worker's pipe indicating a raised exception traceback rather than a batch index.
_PACK_WORKER_ERROR_SENTINEL = 0xFFFFFFFF
# Sub-chunks per 1,000-row encode batch in the tail window: whole batches pack inside their worker early,
# while finer tail sub-chunks keep live encodings cache-resident and narrow worker stragglers.
_PACK_ENCODE_TAIL_SUBCHUNKS = 8
_PACK_SUBCHUNK_MIN_ROWS = 64


def dataset_num_proc_override() -> int | None:
    """``None`` while unset; below 1 raises."""
    name = "HALO_DATASET_NUM_PROC"
    override = env_int(name, None)
    if override is not None and override < 1:
        raise ValueError(
            f"{name}={override} is invalid: the num_proc override must be >= 1 "
            f"(use 1 to disable dataset-map multiprocessing)."
        )
    return override


def _resolve_dataset_num_proc() -> int:
    """Three quarters of the CPUs this process may use, at most 64. The load rank runs a coordinated operation while
    its node's other ranks wait and read its cache files back; those ranks compute only on a per-rank key (a
    pre-sharded load), sharing the count then."""
    override = dataset_num_proc_override()
    if override is not None:
        return override
    # max(1, ...): datasets reads 0 as "no multiprocessing" on some paths and rejects it on others.
    return max(1, min(available_cpu_count() * 3 // 4, 64))


DATASET_NUM_PROC = _resolve_dataset_num_proc()


def resolve_map_num_proc(configured: int | None) -> int:
    """Unset means the toolkit default, not 1 worker."""
    return configured or DATASET_NUM_PROC


def _maps_in_workers(num_proc: int | None) -> bool:
    """At 1 or below ``datasets`` gets ``None`` and maps in process."""
    return num_proc is not None and num_proc > 1


def datasets_cache_dir() -> str:
    return os.environ.get("HF_DATASETS_CACHE") or str(datasets.config.HF_DATASETS_CACHE)


def is_scratch_cache_active() -> bool:
    """Whether coordinated operations are currently writing into a temporary :func:`scratch_dataset_maps` directory."""
    return _scratch_cache_dir is not None


def resolve_pack_strategy(strategy: str) -> tuple[Callable[[pa.Table, int], pa.Table], int]:
    """Return ``(packer_fn, batch_rows)`` for ``strategy``, raising ``ValueError`` for unknown strategies."""
    if strategy not in _TRL_PACKERS:
        raise ValueError(f"Invalid packing strategy {strategy!r}: TRL packs with one of {sorted(_TRL_PACKERS)}.")
    return _TRL_PACKERS[strategy], _PACK_BATCH_ROWS


def save_arrow_tables(tables: Iterable[pa.Table], cache_path: str) -> Dataset:
    """Stream ``tables`` atomically into one HF-annotated Arrow IPC file at ``cache_path`` and return it mapped."""
    tmp_path = f"{cache_path}.tmp-{os.getpid()}"
    hf_meta: dict[bytes, bytes] | None = None
    out_stream: pa.ipc.RecordBatchStreamWriter | None = None
    try:
        with contextlib.ExitStack() as stack:
            for table in tables:
                if out_stream is None:
                    features = Features.from_arrow_schema(table.schema)
                    hf_meta = {b"huggingface": json.dumps({"info": {"features": features.to_dict()}}).encode("utf-8")}
                    sink = stack.enter_context(pa.OSFile(tmp_path, "wb"))
                    out_stream = stack.enter_context(pa.ipc.new_stream(sink, table.schema.with_metadata(hf_meta)))
                assert hf_meta is not None
                out_stream.write_table(table.replace_schema_metadata(hf_meta))
            assert out_stream is not None
        os.replace(tmp_path, cache_path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp_path)
        raise
    return Dataset.from_file(cache_path)


def ensure_cache_dir() -> str:
    """COLLECTIVE: :func:`datasets_cache_dir` (inside :func:`scratch_dataset_maps`, its staging dir), so a read-only or
    full volume raises on every rank."""
    cache_dir = _scratch_cache_dir or datasets_cache_dir()
    fs_aware_makedirs(cache_dir, writer_rank=is_local_main_process)
    return cache_dir


def reject_self_capturing_fn(func: Callable, num_proc: int | None, operation: str) -> None:
    """Refuse a bound method as a multi-worker map callable: at ``num_proc > 1`` dill pickles its whole ``self``
    graph to every worker, the model and under EP the unpicklable process groups included."""
    if not _maps_in_workers(num_proc):
        return
    target = func.func if isinstance(func, functools.partial) else func
    if inspect.ismethod(target):
        owner = type(getattr(target, "__self__", None)).__name__
        raise TypeError(
            f"{operation} got the bound method {owner}.{target.__name__} with num_proc={num_proc}. "
            f"Every worker would pickle its `self` — including the model and, under EP, the DeepEP/"
            f"NCCL process groups. Use a module-level function and pass its state via fn_kwargs."
        )


def _load_map_callable(payload: bytes, cache_key: str) -> Callable:
    """The bare callable a :class:`_PickledOnceCallable` pickled; ``cache_key`` only enters the fingerprint."""
    return ForkingPickler.loads(payload)


class _PickledOnceCallable:
    """A multi-worker map callable that pickles itself once: ``datasets`` pickles the callable into each task serially,
    about a second each for a captured tokenizer. ``cache_key`` rides along so the fingerprint ``datasets`` takes of
    the bytes, which hold no helper's source, changes with the cache name."""

    def __init__(self, fn: Callable, fn_kwargs: dict | None, cache_key: str):
        self._fn = functools.partial(fn, **fn_kwargs) if fn_kwargs else fn
        self._cache_key = cache_key
        self._payload: bytes | None = None

    def __call__(self, *args, **kwargs):
        return self._fn(*args, **kwargs)

    def __reduce__(self):
        if self._payload is None:
            # The pickler the pool's task queue uses, so a worker rebuilds what a per-task pickle would carry.
            self._payload = bytes(ForkingPickler.dumps(self._fn))
        return _load_map_callable, (self._payload, self._cache_key)


def _remove_columns_by_split(
    dataset: DatasetDict, remove_columns: str | list[str] | None
) -> dict[str, list[str]] | None:
    """Each split's own list where a split lacks a column another split holds, a source's schemas not matching; None
    where the one list fits every split. A column no split holds stays listed, for ``datasets`` to refuse the typo."""
    if not remove_columns:
        return None
    listed = [remove_columns] if isinstance(remove_columns, str) else remove_columns
    held = set().union(*(split.column_names for split in dataset.values()))
    by_split = {
        name: [column for column in listed if column in split.column_names or column not in held]
        for name, split in dataset.items()
    }
    return None if all(len(columns) == len(listed) for columns in by_split.values()) else by_split


def _split_map_work(
    dataset: DatasetDict,
    fns: dict[str, Callable],
    remove_columns: dict[str, str | list[str] | None],
    desc: str | None,
    op_kwargs: dict,
) -> Callable[..., DatasetDict]:
    """``DatasetDict.map`` per split, each with its own function and columns to remove, as
    :func:`coordinated_dataset_operation` work. Not ``Dataset.map``, whose ``on_mixed_types`` default turns a mixed-type
    column into JSON where ``DatasetDict.map`` raises."""
    map_kwargs = {key: value for key, value in op_kwargs.items() if key != "remove_columns"}
    return lambda cache_file_names, **kwargs: DatasetDict(
        {
            name: DatasetDict({name: split}).map(
                fns[name],
                remove_columns=remove_columns[name],
                cache_file_names={name: cache_file_names[name]},
                desc=desc,
                **map_kwargs,
                **kwargs,
            )[name]
            for name, split in dataset.items()
        }
    )


def _operation_work(
    operation: str, dataset: Dataset | DatasetDict, fn: Callable, desc: str | None, op_kwargs: dict
) -> Callable[..., Dataset | DatasetDict]:
    """``datasets``' own map or filter of ``fn`` as :func:`coordinated_dataset_operation` work. A ``DatasetDict`` whose
    splits differ in the columns ``remove_columns`` lists maps per split."""
    if operation == "map" and isinstance(dataset, DatasetDict):
        by_split = _remove_columns_by_split(dataset, op_kwargs.get("remove_columns"))
        if by_split is not None:
            return _split_map_work(dataset, dict.fromkeys(dataset, fn), by_split, desc, op_kwargs)
    run_operation = getattr(dataset, operation)
    return lambda **kwargs: run_operation(fn, desc=desc, **op_kwargs, **kwargs)


def _typed_map_work(
    dataset: Dataset | DatasetDict, fn: Callable, desc: str | None, op_kwargs: dict, operation_name: str
) -> Callable[..., Dataset | DatasetDict]:
    """The map as :func:`coordinated_dataset_operation` work over a dataset with a ``Json``-bearing column: each split
    maps ``fn`` typed by its own such columns (:func:`build_typed_map_fn`), then :func:`merge_retyped_columns`."""
    remove_columns = op_kwargs.get("remove_columns")
    typed = functools.partial(
        build_typed_map_fn,
        fn,
        batched=op_kwargs.get("batched", False),
        writer_batch_size=op_kwargs.get("writer_batch_size"),
        operation=operation_name,
    )
    if isinstance(dataset, Dataset):
        run = _operation_work("map", dataset, typed(dataset.features, remove_columns), desc, op_kwargs)
    else:
        by_split = _remove_columns_by_split(dataset, remove_columns) or dict.fromkeys(dataset, remove_columns)
        fns = {name: typed(split.features, by_split[name]) for name, split in dataset.items()}
        run = _split_map_work(dataset, fns, by_split, desc, op_kwargs)
    return lambda **kwargs: merge_retyped_columns(run(**kwargs), operation_name)


def _cached_map_or_filter(
    operation: str,
    dataset: Dataset | DatasetDict,
    fn: Callable,
    desc: str | None,
    num_proc: int,
    op_kwargs: dict,
    cache_key_extras: dict | None = None,
) -> Dataset | DatasetDict:
    """Shared body of the map and filter seams, so they cannot drift on which kwargs they refuse, which callables they
    reject or what enters the cache name."""
    operation_name = f"{operation} operation ({desc})" if desc else f"{operation} operation"
    # Execution knobs coordinated_dataset_operation sets itself: the on-disk cache is the cross-rank transport.
    owned = sorted(set(op_kwargs) & {"keep_in_memory", "load_from_cache_file"})
    if owned:
        raise TypeError(
            f"{operation_name} does not accept {owned}: coordinated dataset operations own these "
            f"execution knobs, so the value would be ignored. Drop them; the worker count is the "
            f"op's own num_proc parameter."
        )
    reject_self_capturing_fn(fn, num_proc, operation_name)
    # A map given ``features`` types every column by them.
    pinned = op_kwargs.get("features") if operation == "map" else None
    json_typed = operation == "map" and pinned is None and has_json_columns(dataset)
    json_pinned = pinned is not None and has_json_leaves(pinned)
    cache_file_name = map_cache_file_name(
        operation,
        fn,
        dataset,
        desc,
        op_kwargs,
        cache_key_extras=cache_key_extras,
        json_typed=json_typed or json_pinned,
    )
    # Wrapped after the naming, which reads the bare callable's source and closure. A coroutine function stays bare:
    # datasets' map and filter pick their async path off the callable they are handed.
    if _maps_in_workers(num_proc) and not inspect.iscoroutinefunction(fn):
        fn = _PickledOnceCallable(fn, op_kwargs.pop("fn_kwargs", None), cache_file_name)

    if json_typed:
        work = _typed_map_work(dataset, fn, desc, op_kwargs, operation_name)
    else:
        if json_pinned:
            fn = build_pinned_map_fn(fn, pinned, batched=op_kwargs.get("batched", False))
        work = _operation_work(operation, dataset, fn, desc, op_kwargs)

    return coordinated_dataset_operation(
        work,
        dataset=dataset,
        operation_name=operation_name,
        num_proc=num_proc,
        cache_file_name=cache_file_name,
    )


def coordinated_map(
    dataset: Dataset | DatasetDict,
    map_fn: Callable,
    desc: str | None = None,
    num_proc: int = DATASET_NUM_PROC,
    cache_key_extras: dict | None = None,
    **map_kwargs,
) -> Dataset | DatasetDict:
    """COLLECTIVE: a deterministically-cached ``dataset.map``; ``cache_key_extras`` keys the output-affecting tunables
    the function's source and closure do not show."""
    return _cached_map_or_filter("map", dataset, map_fn, desc, num_proc, map_kwargs, cache_key_extras)


def coordinated_filter(
    dataset: Dataset | DatasetDict,
    filter_fn: Callable,
    desc: str | None = None,
    num_proc: int = DATASET_NUM_PROC,
    **filter_kwargs,
) -> Dataset | DatasetDict:
    """COLLECTIVE: a deterministically-cached ``dataset.filter``."""
    return _cached_map_or_filter("filter", dataset, filter_fn, desc, num_proc, filter_kwargs)


def _run_or_record(work: Callable[[], Any], label: str) -> tuple[Any, BaseException | None]:
    """``(result, failure)``, any ``BaseException`` recorded: a rank-local raise would strand the peers in the join
    that follows, which raises it on every rank."""
    logger.info(f"{label}...")
    try:
        result = work()
    except BaseException as e:
        return None, e
    logger.info(f"{label} completed")
    return result, None


def _reject_operation_failure(failure: BaseException | None, operation_name: str) -> None:
    """COLLECTIVE (store join): the failing rank re-raises its own exception, whose type callers rely on, the peers a
    ``RuntimeError`` with the cause. The store carries the join, since peers wait out the writer's whole map."""
    store_join_recorded_failure("dataset_op", failure, f"Dataset operation {operation_name!r}")


def run_load_rank_first(work: Callable[[], Any], operation_name: str) -> Any:
    """COLLECTIVE (two store joins): run ``work`` on the load rank first, then every other rank, for work whose first
    run fills a cache. A failure in either phase raises on every rank. Never call it inside a main-first block, which
    would hold the peers outside both joins."""
    global_rank = get_global_rank()
    is_main = is_fs_load_rank()
    result, failure = None, None
    if is_main:
        result, failure = _run_or_record(work, f"[{operation_name}] Main (rank {global_rank})")
    _reject_operation_failure(failure, operation_name)
    if not is_main:
        result, failure = _run_or_record(work, f"[{operation_name}] Rank {global_rank} from the main rank's output")
    _reject_operation_failure(failure, operation_name)
    return result


def coordinated_dataset_operation(
    operation_fn: Callable,
    dataset: Dataset | DatasetDict,
    operation_name: str,
    num_proc: int | None,
    cache_file_name: str,
) -> Dataset | DatasetDict:
    """COLLECTIVE: run a dataset op under :func:`run_load_rank_first` into ``cache_file_name``, which other ranks load.
    In a main-first block ``ensure_cache_dir``'s barrier would run on the main rank alone, skewing the store joins."""
    cache_dir = ensure_cache_dir()

    # A follower computes only on a per-rank key, when all the node's followers map at once, so each takes its share.
    if _maps_in_workers(num_proc) and not is_fs_load_rank():
        num_proc = max(1, num_proc // get_local_world_size())
    # None, not 1: HF still spawns a subprocess at num_proc=1.
    effective_num_proc = num_proc if _maps_in_workers(num_proc) else None
    operation_kwargs = {"num_proc": effective_num_proc, "load_from_cache_file": True}

    if isinstance(dataset, DatasetDict):
        split_cache_names = {split: cache_file_name.replace(".arrow", f"_{split}.arrow") for split in dataset}
        operation_kwargs["cache_file_names"] = {
            split: os.path.join(cache_dir, name) for split, name in split_cache_names.items()
        }
    else:
        operation_kwargs["cache_file_name"] = os.path.join(cache_dir, cache_file_name)

    result = run_load_rank_first(functools.partial(operation_fn, **operation_kwargs), operation_name)

    # HF's _fingerprint/cache_files diverge between writer and loader ranks, so stamp a rank-stable key.
    if isinstance(dataset, DatasetDict):
        for split, split_ds in result.items():
            stamp_cache_key(split_ds, split_cache_names[split])
    else:
        stamp_cache_key(result, cache_file_name)

    return result


@contextlib.contextmanager
def scratch_dataset_maps(staging_dir: str):
    """Every map inside the block writes under ``staging_dir``, removed on exit, including maps that would otherwise
    sit in the process-lifetime ``$TMPDIR/hf_datasets-*`` (``datasets`` has no setting, so its module-level holder is
    swapped). For work no later run re-reads, done by one process: other ranks would key elsewhere."""
    global _scratch_cache_dir
    caching = datasets.is_caching_enabled()
    held_temp_dir, held_cache_dir = hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES, _scratch_cache_dir
    os.makedirs(staging_dir)
    hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES = types.SimpleNamespace(name=staging_dir)
    _scratch_cache_dir = staging_dir
    datasets.disable_caching()
    try:
        yield
    finally:
        if caching:
            datasets.enable_caching()
        hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES = held_temp_dir
        _scratch_cache_dir = held_cache_dir
        try:
            shutil.rmtree(staging_dir)
        except OSError as exc:  # never in place of the block's own error
            logger.warning(f"Could not remove the dataset-preparation staging directory {staging_dir}: {exc}")


def coordinated_dataset_transform(
    dataset: Dataset,
    transform: Callable[[], Dataset],
    operation_name: str,
    cache_key_extras: dict,
) -> Dataset:
    """COLLECTIVE: run a transform that cannot take a cache file (TRL's ``_prepare_dataset``, whose maps key random
    fingerprints) once per filesystem scope, publishing it for other ranks and later runs. ``transform`` runs on the
    load rank alone, so it issues no collective."""
    run_token = broadcast_from_rank0(uuid.uuid4().hex)
    target = os.path.join(
        ensure_cache_dir(), transform_cache_name(operation_name, dataset, cache_key_extras, run_token)
    )

    def prepare_into(tmp_path: str) -> None:
        # Named like the publish's own temp dirs, so its stale-publish reaper collects one a crash left.
        with scratch_dataset_maps(f"{target}.tmp-{uuid.uuid4().hex}"):
            transform().save_to_disk(tmp_path)

    def publish_and_load() -> Dataset:
        publish_cached_download(
            target,
            f"{target}.lock",
            operation_name,
            prepare_into,
            live_fingerprint=None,
            fresh_fingerprint=lambda: None,
        )
        return load_from_disk(target)

    result = run_load_rank_first(publish_and_load, operation_name)
    stamp_cache_key(result, os.path.basename(target))
    return result


def coordinated_map_and_filter(
    dataset: Dataset | DatasetDict,
    process_fn: Callable,
    filter_field: str = "input_ids",
    num_proc: int = DATASET_NUM_PROC,
    remove_columns: list[str] | None = None,
    desc: str | None = None,
    cache_key_extras: dict | None = None,
    **map_kwargs,
) -> Dataset | DatasetDict:
    """COLLECTIVE: :func:`coordinated_map`, given ``map_kwargs`` too, then a filter dropping the rejection rows."""
    original_size = dataset_total_size(dataset)

    processed = coordinated_map(
        dataset,
        process_fn,
        desc=desc,
        num_proc=num_proc,
        remove_columns=remove_columns,
        cache_key_extras=cache_key_extras,
        **map_kwargs,
    )

    filtered = coordinated_filter(
        processed,
        functools.partial(is_valid_example, filter_field=filter_field),
        desc=f"filtering rejected {filter_field}",
        num_proc=num_proc,
    )

    report_rejected_rows(original_size, dataset_total_size(filtered), f"processing (checked via {filter_field})")
    return filtered


def _build_pack_tasks(
    num_rows: int, num_workers: int, subchunk_encode: bool
) -> tuple[list[tuple[int, int, int, int]], list[int]]:
    """In-order ``(batch_idx, sub_idx, start, end)`` tasks plus each batch's sub-chunk count. When encoding is fused,
    early batches stay whole so their worker packs them too; the tail splits finer so workers finish together."""
    num_batches = (num_rows + _PACK_BATCH_ROWS - 1) // _PACK_BATCH_ROWS
    tail_start = max(0, num_batches - max(1, num_workers // 2))
    tasks: list[tuple[int, int, int, int]] = []
    batch_sub_counts: list[int] = []
    for batch_idx in range(num_batches):
        b_start = batch_idx * _PACK_BATCH_ROWS
        b_end = min(b_start + _PACK_BATCH_ROWS, num_rows)
        b_len = b_end - b_start
        if subchunk_encode and b_len >= _PACK_SUBCHUNK_MIN_ROWS and batch_idx >= tail_start:
            n_sub = min(_PACK_ENCODE_TAIL_SUBCHUNKS, b_len)
        else:
            n_sub = 1
        step = (b_len + n_sub - 1) // n_sub
        count = 0
        for sub_idx in range(n_sub):
            cs = b_start + sub_idx * step
            ce = min(cs + step, b_end)
            if cs < ce:
                tasks.append((batch_idx, count, cs, ce))
                count += 1
        batch_sub_counts.append(count)
    return tasks, batch_sub_counts


def _pack_in_fork_pool(
    documents: Dataset,
    seq_length: int,
    strategy: str,
    encode_batch: Callable[[pa.Table], pa.Table] | None,
    num_workers: int,
    cache_path: str,
    load_from_cache_file: bool,
) -> Dataset:
    """Dynamic work-stealing fork pool that inherits ``encode_batch`` COW without pickling, stages sub-chunk Arrow IPC
    files directly on disk (avoiding multi-hundred-MB Unix pipe copies), and streams packed batches in order into one
    Arrow cache file while workers compute."""
    if load_from_cache_file and datasets.is_caching_enabled() and os.path.exists(cache_path):
        return Dataset.from_file(cache_path)

    subchunk_encode = encode_batch is not None
    tasks, batch_sub_counts = _build_pack_tasks(len(documents), num_workers, subchunk_encode=subchunk_encode)
    num_batches = len(batch_sub_counts)
    num_tasks = len(tasks)
    arrow_rows = documents.with_format("arrow")
    packer = _TRL_PACKERS[strategy]
    sub_dir = f"{cache_path}.parts-{os.getpid()}"
    os.makedirs(sub_dir, exist_ok=True)
    ctx = multiprocessing.get_context("fork")
    counter = ctx.Value("i", 0)

    def _worker(conn) -> None:
        try:
            while True:
                with counter.get_lock():
                    slot = counter.value
                    if slot >= num_tasks:
                        break
                    counter.value = slot + 1
                batch_idx, sub_idx, start, end = tasks[slot]
                batch = arrow_rows[start:end]
                out_table = encode_batch(batch) if encode_batch is not None else packer(batch, seq_length)
                if encode_batch is not None and batch_sub_counts[batch_idx] == 1:
                    out_table = packer(out_table, seq_length)
                part_path = os.path.join(sub_dir, f"p_{batch_idx:05d}_{sub_idx:02d}.arrow")
                with pa.OSFile(part_path, "wb") as sink, pa.ipc.new_stream(sink, out_table.schema) as stream_writer:
                    stream_writer.write_table(out_table)
                conn.send_bytes(batch_idx.to_bytes(4, "little") + sub_idx.to_bytes(4, "little"))
            conn.send_bytes(b"")
        except BaseException:
            with contextlib.suppress(OSError):
                conn.send_bytes(_PACK_WORKER_ERROR_SENTINEL.to_bytes(4, "little") + traceback.format_exc().encode())
        finally:
            conn.close()

    tmp_path = f"{cache_path}.tmp-{os.getpid()}"
    procs = []
    active = []
    out_sink: pa.OSFile | None = None
    out_stream: pa.ipc.RecordBatchStreamWriter | None = None
    hf_meta: dict[bytes, bytes] | None = None
    promoted = False

    def _write_packed(table: pa.Table) -> None:
        nonlocal out_sink, out_stream, hf_meta
        if out_stream is None:
            features = Features.from_arrow_schema(table.schema)
            hf_meta = {b"huggingface": json.dumps({"info": {"features": features.to_dict()}}).encode("utf-8")}
            schema = table.schema.with_metadata(hf_meta)
            out_sink = pa.OSFile(tmp_path, "wb")
            out_stream = pa.ipc.new_stream(out_sink, schema)
        assert hf_meta is not None
        out_stream.write_table(table.replace_schema_metadata(hf_meta))

    try:
        for _ in range(num_workers):
            parent_conn, child_conn = ctx.Pipe(duplex=False)
            proc = ctx.Process(target=_worker, args=(child_conn,))
            proc.start()
            child_conn.close()
            procs.append(proc)
            active.append(parent_conn)

        sub_done: dict[int, int] = {}
        ready_packed: dict[int, pa.Table | str] = {}
        next_write = 0

        def _flush_ready(item: pa.Table | str) -> None:
            if isinstance(item, str):
                with pa.memory_map(item, "rb") as mapped, pa.ipc.open_stream(mapped) as reader:
                    _write_packed(reader.read_all())
                os.unlink(item)
            else:
                _write_packed(item)

        while active:
            for conn in wait_connections(active):
                try:
                    msg = conn.recv_bytes()
                except EOFError as exc:
                    raise RuntimeError("Pack worker exited unexpectedly without completing its work.") from exc
                if not msg:
                    conn.close()
                    active.remove(conn)
                    continue
                batch_idx = int.from_bytes(msg[:4], "little")
                if batch_idx == _PACK_WORKER_ERROR_SENTINEL:
                    raise RuntimeError(f"Pack worker failed:\n{msg[4:].decode()}")
                done_count = sub_done.get(batch_idx, 0) + 1
                expected_count = batch_sub_counts[batch_idx]
                if done_count < expected_count:
                    sub_done[batch_idx] = done_count
                    continue
                sub_done.pop(batch_idx, None)

                part_paths = [os.path.join(sub_dir, f"p_{batch_idx:05d}_{k:02d}.arrow") for k in range(expected_count)]
                if subchunk_encode and expected_count > 1:
                    tables: list[pa.Table] = []
                    for part_path in part_paths:
                        with pa.memory_map(part_path, "rb") as mapped, pa.ipc.open_stream(mapped) as reader:
                            tables.append(reader.read_all())
                        os.unlink(part_path)
                    packed: pa.Table | str = packer(pa.concat_tables(tables), seq_length)
                    del tables
                else:
                    packed = part_paths[0]

                if batch_idx == next_write:
                    _flush_ready(packed)
                    next_write += 1
                    while next_write in ready_packed:
                        _flush_ready(ready_packed.pop(next_write))
                        next_write += 1
                else:
                    ready_packed[batch_idx] = packed

        if next_write != num_batches:
            raise RuntimeError(f"Pack pool wrote {next_write}/{num_batches} batches before all workers exited.")
        for proc in procs:
            proc.join()
        failed = [proc.exitcode for proc in procs if proc.exitcode != 0]
        if failed:
            raise RuntimeError(f"Pack worker(s) exited with non-zero status: {failed}.")
        assert out_stream is not None and out_sink is not None
        out_stream.close()
        out_stream = None
        out_sink.close()
        out_sink = None
        os.replace(tmp_path, cache_path)
        promoted = True
    finally:
        for conn in active:
            conn.close()
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
            proc.join()
        if out_stream is not None:
            out_stream.close()
        if out_sink is not None:
            out_sink.close()
        if not promoted and os.path.exists(tmp_path):
            with contextlib.suppress(OSError):
                os.remove(tmp_path)
        shutil.rmtree(sub_dir, ignore_errors=True)

    return Dataset.from_file(cache_path)


def _pack_batches(
    batch_starts: pa.Table, rows: Dataset, seq_length: int, strategy: str, encode_batch: Callable | None
) -> pa.Table:
    """Packed rows of each ``_PACK_BATCH_ROWS``-row batch from a ``batch_start``, packed alone as in TRL's map."""
    packer = _TRL_PACKERS[strategy]
    starts = batch_starts.column("batch_start").to_pylist()
    batches = (rows[start : start + _PACK_BATCH_ROWS] for start in starts)
    return pa.concat_tables([packer(encode_batch(batch) if encode_batch else batch, seq_length) for batch in batches])


def coordinated_pack(
    dataset: Dataset,
    seq_length: int,
    strategy: str = "bfd",
    split: str = "train",
    num_proc: int = DATASET_NUM_PROC,
    *,
    encode_batch: Callable[[pa.Table], pa.Table] | None = None,
) -> Dataset:
    """COLLECTIVE: TRL's ``pack_dataset`` into a deterministic cache file the other ranks reuse. Workers pack whole
    batches, so rows match TRL's single-process pack at any worker count. The packed rows carry no ``attention_mask``:
    the packing collator builds its own and drops it. ``encode_batch`` tokenizes a batch of already accepted documents
    in its pack worker, without caching the unpacked tokens."""
    if strategy not in _TRL_PACKERS:
        raise ValueError(f"Invalid packing strategy {strategy!r}: TRL packs with one of {sorted(_TRL_PACKERS)}.")
    operation_name = f"packing the {split} split"
    # Wrapped rows once packed without ``seq_lengths``: a distinct name never serves those.
    cache_strategy = "wrapped_documents" if strategy == "wrapped" else strategy
    documents = (
        dataset
        if encode_batch is not None
        else (dataset.remove_columns("attention_mask") if "attention_mask" in dataset.column_names else dataset)
    )
    if _scratch_cache_dir is not None:
        cache_file_name = f"scratch-pack-{cache_strategy}-{seq_length}-{split}-{uuid.uuid4().hex}.arrow"
    elif encode_batch is None:
        cache_file_name = packed_cache_file_name(documents, cache_strategy, seq_length, split)
    else:
        cache_file_name = map_cache_file_name(
            "encode_pack",
            encode_batch,
            documents,
            split,
            {"strategy": cache_strategy, "seq_length": seq_length, "selection": documents._fingerprint},
        )
    # Workers split the map's input contiguously at any boundary, so its rows are the batches, never the documents.
    num_batches = (len(dataset) + _PACK_BATCH_ROWS - 1) // _PACK_BATCH_ROWS
    num_proc = max(1, min(num_proc, num_batches))  # no idle worker, and no datasets warning about one
    use_fork_pool = _maps_in_workers(num_proc) and sys.platform == "linux" and not is_multi_rank_run()

    def pack_rows(**operation_kwargs) -> Dataset:
        if not len(dataset):  # inside the work, so a rank's empty shard raises on every rank
            raise ValueError(f"Cannot pack the {split} split: it has no rows.")
        if use_fork_pool and _maps_in_workers(operation_kwargs["num_proc"]):
            return _pack_in_fork_pool(
                documents,
                seq_length,
                strategy,
                encode_batch,
                operation_kwargs["num_proc"],
                operation_kwargs["cache_file_name"],
                operation_kwargs["load_from_cache_file"],
            )
        batch_starts = Dataset.from_dict({"batch_start": list(range(0, len(dataset), _PACK_BATCH_ROWS))})
        pack: Callable = functools.partial(
            _pack_batches,
            rows=documents.with_format("arrow"),
            seq_length=seq_length,
            strategy=strategy,
            encode_batch=encode_batch,
        )
        if _maps_in_workers(operation_kwargs["num_proc"]):
            pack = _PickledOnceCallable(pack, None, cache_file_name)
        return batch_starts.with_format("arrow").map(
            pack, batched=True, batch_size=1, remove_columns=["batch_start"], desc=operation_name, **operation_kwargs
        )

    packed = coordinated_dataset_operation(
        pack_rows, dataset=dataset, operation_name=operation_name, num_proc=num_proc, cache_file_name=cache_file_name
    )
    if encode_batch is not None:
        return packed.with_format(None)
    # TRL's own restore: the input's format, its format columns joined by the ones the packer added.
    source_format = documents.format
    added = [name for name in packed.column_names if name not in documents.column_names]
    return packed.with_format(
        source_format["type"],
        columns=source_format["columns"] + added,
        output_all_columns=source_format["output_all_columns"],
        **source_format["format_kwargs"],
    )
