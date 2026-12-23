'''vLLM sparse weight reader.

Resolve every writer rank's published object, work out which payload bytes this
reader's target views actually need, have Mooncake range-read them straight into
registered GPU staging, then run the GPU accumulate.  Writer ranks are fetched
concurrently and each fetch is one batched range read, so the per-record cost
stays on the GPU: nothing here loops over records in Python on the update path.

Geometry comes from vllm_geometry and the tensor math from gpu_delta_codec.
The reader never negotiates with a writer; it reads what was published.
'''

from __future__ import annotations

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import torch

from .contracts import (
    ManifestNotReady,
    SparseUpdateMetadata,
    read_manifest_object,
    read_manifest_slots,
    sparse_object_keys,
    static_digest,
    static_record_key,
)
from .gpu_delta_codec import (
    COORD_MEMBER,
    DENSE_MEMBER,
    TILE_OFFSET_DTYPE,
    TILE_OFFSETS_MEMBER,
    VALUE_MEMBER,
    SparseApplyPlan,
    _pad2,
    apply_sparse_scatter_all,
    build_sparse_apply_plan,
    prepare_sparse_apply_targets,
)
from .vllm_geometry import TargetView, build_target_views

logger = logging.getLogger(__name__)

# Registered receive windows for dense publication: two of them, so the next
# batched read overlaps the GPU apply of the current one.  The sparse windows are
# sized per writer rank on first use, from the bytes that reader consumes.
_DENSE_STAGING_BYTES = 64 << 20
_DENSE_WINDOW_COUNT = 2
_STAGING_GROWTH_BYTES = 4 << 20
_DIRECT_BATCH_RANGES = 4096


def _itemsize(dtype: torch.dtype) -> int:
    return torch.empty(0, dtype=dtype).element_size()


def _torch_dtype(name: str) -> torch.dtype:
    return getattr(torch, str(name).split('.')[-1])


@dataclass
class _Fetch:
    '''Everything one writer rank contributed to this generation.'''

    writer_rank: int
    spec: Any
    metadata: SparseUpdateMetadata
    plan: SparseApplyPlan
    dtype: torch.dtype = torch.bfloat16
    buffers: dict = field(default_factory=dict)
    fragments: list = field(default_factory=list)
    sparse_bytes: int = 0
    index_bytes: int = 0
    sparse_ranges: int = 0
    read_seconds: float = 0.0


class VllmSparseReader:
    '''Reads rank-local published payloads and applies them on the GPU.'''

    def __init__(
        self,
        model: Optional[torch.nn.Module] = None,
        pipeline_config: Any = None,
        model_update_name: str = 'model',
        rank: int = 0,
    ) -> None:
        self.model = model
        self.pipeline_config = pipeline_config
        self.model_update_name = model_update_name
        self.rank = rank
        self.views: dict = {}
        self._view_list: list = []
        self._columns: dict = {}
        self._sparse_plan_targets = None
        self._transfer: Any = None
        self._store: Any = None
        self._te: Any = None
        self._staging: dict = {}
        self._skeletons: dict = {}
        self._record_tables: dict = {}
        self._index_reads: dict = {}
        self._direct_owners: dict = {}
        self._owned_registrations: set = set()
        self._pool: Any = None
        self._pool_size = 0
        self._dense_pool = ThreadPoolExecutor(max_workers=1)
        self._direct_pool = ThreadPoolExecutor(max_workers=1)
        self._early_direct_futures: list = []
        self._staging_lock = threading.Lock()
        self._window_events: dict = {}
        self._view_rows: list = []
        self._view_cols: list = []
        self._preregistered = True
        self._primed = False

    # ------------------------------------------------------------------- setup

    def _ensure_transfer(self) -> None:
        if self._transfer is not None:
            return
        from .te_direct import open_engine, requested
        if requested():
            self._te = open_engine()
            self._transfer = self._te
            return
        # Fail loudly: a reader that silently applies nothing leaves vLLM serving
        # stale weights while the benchmark still reports success.
        from mooncake.structured_object_store import MooncakeBundleTransfer
        from roll.mooncake.store import get_mooncake_storage_client

        self._store = get_mooncake_storage_client()
        self._transfer = MooncakeBundleTransfer(self._store)

    def prime(self, writer_world_size: int = 0, at_startup: bool = False) -> dict:
        '''Prewarm target geometry, transport client and staging registration.

        Everything here is generation independent, so the updater runs it once
        before the training loop starts.  The cost is accounted separately as
        startup work and stays out of the update-weight window.  A repeat call
        after a successful prime is a no-op so an apply path cannot silently
        redo the registration inside a timed update.
        '''

        if self._primed:
            report = dict(getattr(self, '_prime_report', {}) or {})
            report.update({
                'bound_targets': len(getattr(self, 'views', {}) or {}),
                'prime_seconds': 0.0,
                'plan_count': len(self._skeletons),
                'preregistered': self._preregistered,
                'already_primed': True,
                'built_at_startup': bool(getattr(self, '_built_at_startup', False)),
            })
            return report
        began = time.perf_counter()
        self._ensure_transfer()
        self.views = build_target_views(self.model)
        if not self.views:
            raise RuntimeError('sparse reader resolved no vLLM target views')
        self._view_list = [view for _name, view in self.views.items()]
        self._columns = self._view_columns()
        self._sparse_plan_targets = prepare_sparse_apply_targets(self._columns)
        # Geometry is rebuilt whenever prime runs; cached plans must follow it.
        self._skeletons.clear()
        self._record_tables.clear()
        self._index_reads.clear()
        self._view_rows = self._columns['rows'].tolist()
        self._view_cols = self._columns['columns'].tolist()
        # The shared dense windows are worth prewarming; the per-writer-rank
        # sparse windows are created on the first sparse generation, which the
        # benchmark runs as an untimed warmup sample.
        for parity in range(_DENSE_WINDOW_COUNT):
            self._staging_buffer(f'dense:{parity}', _DENSE_STAGING_BYTES)
        register_began = time.perf_counter()
        registered = failed = 0
        from .dense_direct import direct_owner_candidates, owner_registration_key

        direct_owners = direct_owner_candidates(self._view_list)
        for owner in direct_owners:
            key = owner_registration_key(owner)
            if key in self._direct_owners:
                continue
            owner_id = key[0]
            for stale in tuple(self._direct_owners):
                if stale == owner_id or (
                    isinstance(stale, tuple) and stale[0] == owner_id
                ):
                    self._direct_owners.pop(stale, None)
                    forget = getattr(self, '_forget_registration', None)
                    if callable(forget):
                        forget(stale)
            try:
                self._register(owner)
            except Exception as error:
                logger.warning(
                    '[VllmSparseReader] target registration failed during prime: %s',
                    error,
                )
                self._direct_owners[key] = False
                failed += 1
            else:
                self._direct_owners[key] = True
                registered += 1
        register_seconds = time.perf_counter() - register_began
        owner_spans = sorted(
            (
                int(owner.data_ptr()),
                int(owner.data_ptr()) + owner.numel() * owner.element_size(),
            )
            for owner in direct_owners
        )
        adjacent_pairs = sum(
            previous[1] == current[0]
            for previous, current in zip(owner_spans, owner_spans[1:])
        )
        logger.info(
            '[VllmSparseReader] primed %d/%d direct owners in %.3fs '
            '(registered %d, failed %d, adjacent %d)',
            len(owner_spans), len(self._columns['physical']), register_seconds,
            registered, failed, adjacent_pairs,
        )
        plan_began = time.perf_counter()
        plan_count = 0
        if int(writer_world_size or 0) > 0:
            plan_count = self._prebuild_read_plans(int(writer_world_size))
        plan_seconds = time.perf_counter() - plan_began
        self._primed = True
        self._built_at_startup = bool(at_startup)
        seconds = time.perf_counter() - began
        logger.info(
            '[VllmSparseReader] primed %d target views on rank %d in %.3fs '
            '(plans %d in %.3fs, startup=%s)',
            len(self.views), self.rank, seconds, plan_count, plan_seconds, at_startup,
        )
        report = {
            'bound_targets': len(self.views),
            'prime_seconds': seconds,
            'register_seconds': register_seconds,
            'plan_build_seconds': plan_seconds,
            'plan_count': plan_count,
            'preregistered': self._preregistered,
            'already_primed': False,
            'built_at_startup': bool(at_startup),
        }
        self._prime_report = report
        return report

    def _prebuild_read_plans(self, writer_world_size: int) -> int:
        '''Build this reader's dense and sparse plans for every writer rank.

        The static tables are published by the writers. Plan construction uses
        this reader's target views, so it stays on the reader and on this
        thread: the sparse plan moves tensors onto the reader device.
        '''

        slots = [
            static_record_key(self.model_update_name, rank)
            for rank in range(writer_world_size)
        ]
        bodies = read_manifest_slots(self._store, slots)
        built = 0
        for writer_rank, body in enumerate(bodies):
            payload = json.loads(body)
            table = payload.get('record_table') if isinstance(payload, dict) else None
            digest = payload.get('static_digest') if isinstance(payload, dict) else None
            if not isinstance(table, dict) or not isinstance(digest, str):
                raise RuntimeError(
                    f'writer rank {writer_rank} static record table has no digest'
                )
            if static_digest(table) != digest:
                raise RuntimeError(
                    f'writer rank {writer_rank} static record digest mismatch'
                )
            for full_sync in (True, False):
                metadata = SparseUpdateMetadata(
                    generation=0,
                    writer_rank=writer_rank,
                    writer_world_size=writer_world_size,
                    static_digest=digest,
                    value_dtype='torch.bfloat16',
                    coord_dtype='torch.int32',
                    is_full_sync=full_sync,
                    record_table=table,
                )
                self._skeleton(writer_rank, metadata)
                built += 1
        logger.info(
            '[VllmSparseReader] rank %d prebuilt %d read plans for %d writers',
            self.rank, built, writer_world_size,
        )
        return built

    def invalidate_registrations(self) -> None:
        """Release direct/staging registrations before GPU storage is replaced.

        vLLM sleep level 2 discards parameter allocations.  Keeping the old
        addresses in the direct cache would let a later generation ACK writes
        to stale registrations.  Level 1 keeps weights resident and does not
        call this hook, so its hot path stays cache-only.
        """

        self._drain_early_direct(cancel=True)
        for pointer in list(self._owned_registrations):
            self._release_owned_pointer(pointer)
        self._owned_registrations.clear()
        self._direct_owners.clear()
        self._staging.clear()
        self._index_reads.clear()
        self._window_events.clear()
        self._skeletons.clear()
        self._record_tables.clear()
        self.views = {}
        self._view_list = []
        self._columns = {}
        self._sparse_plan_targets = None
        self._view_rows = []
        self._view_cols = []
        self._primed = False

    @property
    def _device(self) -> torch.device:
        for view in self._view_list:
            return view.tensor.device
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def _view_columns(self) -> dict:
        '''Batched per-view geometry in the stable order plans index into.'''

        device = self._device
        physical: list = []
        physical_index, rows, columns = [], [], []
        row_lo, row_hi, col_lo, col_hi, base, stride = [], [], [], [], [], []
        for view in self._view_list:
            physical_index.append(id(view.physical))
            shape = _pad2(tuple(int(value) for value in view.tensor.shape))
            offset = _pad2(tuple(int(value) for value in view.global_offset))
            rows.append(shape[0])
            columns.append(shape[1])
            row_lo.append(offset[0])
            row_hi.append(offset[0] + shape[0])
            col_lo.append(offset[1])
            col_hi.append(offset[1] + shape[1])
            base.append(int(view.element_offset))
            stride.append(shape[1])
        owners: dict = {}
        for view in self._view_list:
            owners.setdefault(id(view.physical), view.physical)
        ordered = list(owners)
        slot = {key: position for position, key in enumerate(ordered)}

        def column(values, dtype=torch.int64) -> torch.Tensor:
            return torch.tensor(values, dtype=dtype, device=device)

        descriptors = []
        for name, view in self.views.items():
            descriptors.append((
                name,
                _pad2(tuple(int(value) for value in view.global_offset)),
                _pad2(tuple(int(value) for value in view.tensor.shape)),
                view.tensor.element_size(),
            ))
        return {
            'index': {name: position for position, name in enumerate(self.views)},
            'descriptors': tuple(descriptors),
            'physical': tuple(owners[key] for key in ordered),
            'physical_index': column([slot[key] for key in physical_index], torch.int32),
            'rows': column(rows),
            'columns': column(columns),
            'row_lo': column(row_lo),
            'row_hi': column(row_hi),
            'col_lo': column(col_lo),
            'col_hi': column(col_hi),
            'base': column(base),
            'stride': column(stride),
        }

    # ----------------------------------------------------------------- staging

    def _staging_buffer(self, kind: str, nbytes: int,
                        device: Optional[torch.device] = None) -> torch.Tensor:
        '''Return a registered byte window of at least nbytes on the requested device.'''

        device = self._device if device is None else torch.device(device)
        with self._staging_lock:
            buffer = self._staging.get(kind)
            if buffer is not None and buffer.device == device and buffer.numel() >= nbytes:
                return buffer
            if buffer is not None:
                self._release_registration(buffer)
            needed = max(nbytes, 1)
            capacity = min(1 << (needed - 1).bit_length(), needed + _STAGING_GROWTH_BYTES)
            buffer = torch.empty(capacity, dtype=torch.uint8, device=device)
            self._register(buffer)
            self._staging[kind] = buffer
            return buffer

    def _register(self, buffer: torch.Tensor) -> None:
        if self._te is not None:
            pointer = int(buffer.data_ptr())
            self._te.register(pointer, int(buffer.numel() * buffer.element_size()))
            self._owned_registrations.add(pointer)
            return
        register = getattr(self._store, 'register_buffer', None)
        if not callable(register):
            self._preregistered = False
            return
        pointer = int(buffer.data_ptr())
        status = register(pointer, buffer.numel() * buffer.element_size())
        # -600 means the buffer is already registered by the transfer layer.
        if status not in (None, 0, -600):
            raise RuntimeError(f'Mooncake register_buffer failed with status {status}')
        if status == 0:
            self._owned_registrations.add(pointer)

    def _release_owned_pointer(self, pointer: int) -> None:
        pointer = int(pointer)
        if pointer not in self._owned_registrations:
            return
        if self._te is not None:
            self._te.forget(pointer)
            self._owned_registrations.discard(pointer)
            return
        unregister = getattr(self._store, 'unregister_buffer', None)
        if self._preregistered and callable(unregister):
            try:
                unregister(pointer)
            except Exception as error:
                logger.warning(
                    '[VllmSparseReader] unregister stale direct target %x: %s',
                    pointer, error,
                )
        self._owned_registrations.discard(pointer)

    def _forget_registration(self, key) -> None:
        if isinstance(key, tuple) and len(key) >= 3:
            self._release_owned_pointer(int(key[1]))

    def _release_registration(self, buffer: torch.Tensor) -> None:
        self._release_owned_pointer(int(buffer.data_ptr()))

    def _materialize(self, spec, arena: torch.Tensor, regions: dict, items: Sequence) -> None:
        from .te_direct import TeReadSpec
        if isinstance(spec, TeReadSpec):
            if items:
                spec.read_items(arena, items)
            return
        '''One batched Mooncake range read of member byte spans into one arena.

        'regions' maps a member to its (start, length) byte window in the arena,
        because Mooncake gives every member one destination and places each of its
        ranges by byte offset inside it.  'items' are
        (member, source_byte, nbytes, dest_byte).
        '''

        request = self._range_request(arena, regions, items)
        if request is None:
            return
        ranges, destinations = request
        self._transfer.materialize_ranges_into(spec, ranges, destinations)

    def _range_request(self, arena: torch.Tensor, regions: dict, items: Sequence):
        '''Build one destination's structured ranges. None when there is nothing to read.'''

        from mooncake.structured_object_store import StructuredMemberRange, raw_destination

        if not items:
            return None
        base = arena.data_ptr()
        ranges = tuple(
            StructuredMemberRange(
                member_name=member,
                source_byte_offset=source_byte,
                byte_length=nbytes,
                destination_byte_offset=dest_byte - regions[member][0],
                alignment=1,
            )
            for member, source_byte, nbytes, dest_byte in items
        )
        destinations = {
            member: raw_destination(
                base + start, length, arena, pre_registered=self._preregistered
            )
            for member, (start, length) in regions.items()
        }
        return ranges, destinations

    def _materialize_groups_batch(self, spec_groups: Sequence) -> int:
        '''Read destinations from many writers while sharing one range budget.

        Each group is (arena, regions, items), the same triple as _materialize.
        Each writer manifest is resolved once. Calls are split only so one call
        stays within the structured range budget. The bytes and destinations
        are unchanged.
        '''

        from .te_direct import TeReadSpec
        if spec_groups and isinstance(spec_groups[0][0], TeReadSpec):
            calls = 0
            jobs = []
            engine = None
            for spec, groups in spec_groups:
                for arena, _regions, items in groups:
                    if not items:
                        continue
                    endpoint, ptr, nbytes, remote_groups = spec.plan_items(arena, items)
                    if remote_groups:
                        jobs.append((endpoint, ptr, nbytes, remote_groups))
                    if engine is None:
                        engine = spec.engine
                    calls += 1
            if jobs:
                engine.submit_ranges(jobs)
            self._direct_read_calls = getattr(self, '_direct_read_calls', 0) + calls
            return calls
        from mooncake._structured_ranges import bind_prepared, execute_ranges, prepare_ranges

        requests_in = []
        transport = None
        for spec, groups in spec_groups:
            local = []
            for arena, regions, items in groups:
                request = self._range_request(arena, regions, items)
                if request is not None:
                    local.append(request)
            if not local:
                continue
            store = self._transfer._structured_store
            metadata, buffers, selected = store._resolve_structured_read(spec)
            if transport is None:
                transport = store._bundle_store._transport._get_into_ranges
            for ranges, destinations in local:
                requests_in.append(
                    (metadata, buffers, selected, ranges, destinations)
                )
        if not requests_in:
            return 0
        calls = 0
        batch = []
        pending = 0
        range_count = 0
        prepare_seconds = 0.0
        execute_seconds = 0.0

        def flush(chunk) -> None:
            nonlocal calls, prepare_seconds, execute_seconds
            if not chunk:
                return
            began = time.perf_counter()
            prepared = []
            for metadata, buffers, selected, ranges, destinations in chunk:
                plans = prepare_ranges(
                    metadata, buffers, selected, ranges, destinations
                )
                for name, plan in plans.items():
                    keys = bind_prepared(
                        metadata, buffers, selected, plan, destinations[name]
                    )
                    prepared.append((destinations[name], keys, plan))
            prepare_seconds += time.perf_counter() - began
            began = time.perf_counter()
            execute_ranges(transport, prepared)
            execute_seconds += time.perf_counter() - began
            calls += 1

        for metadata, buffers, selected, ranges, destinations in requests_in:
            offset = 0
            total = len(ranges)
            while offset < total:
                count = min(_DIRECT_BATCH_RANGES - pending, total - offset)
                batch.append(
                    (
                        metadata, buffers, selected,
                        ranges[offset:offset + count], destinations,
                    )
                )
                offset += count
                pending += count
                range_count += count
                if pending == _DIRECT_BATCH_RANGES:
                    flush(batch)
                    batch = []
                    pending = 0
        flush(batch)
        self._direct_range_count = getattr(self, '_direct_range_count', 0) + range_count
        self._direct_prepare_seconds = (
            getattr(self, '_direct_prepare_seconds', 0.0) + prepare_seconds
        )
        self._direct_execute_seconds = (
            getattr(self, '_direct_execute_seconds', 0.0) + execute_seconds
        )
        return calls

    def _skeleton(self, writer_rank: int, metadata: SparseUpdateMetadata) -> SparseApplyPlan:
        '''Cached static skeleton for one writer rank, keyed by its geometry digest.'''

        key = (writer_rank, metadata.static_digest, bool(metadata.is_full_sync))
        plan = self._skeletons.get(key)
        if plan is not None:
            return plan
        table_key = (writer_rank, metadata.static_digest)
        table = metadata.record_table
        if table is not None:
            self._record_tables[table_key] = table
        else:
            # Sparse generations carry only the static digest. Reuse the geometry
            # from the bootstrap full sync while keeping full/sparse plans distinct.
            table = self._record_tables.get(table_key)
        if table is None:
            raise RuntimeError(
                f'writer rank {writer_rank} published digest {metadata.static_digest} with no '
                'record table; the bootstrap full sync must precede sparse generations'
            )
        plan = build_sparse_apply_plan(
            self._columns, table, metadata.static_digest, self._device,
            prepared_targets=self._sparse_plan_targets,
            dense_only=metadata.is_full_sync,
        )
        if self.rank == 0:
            profile = getattr(plan, 'build_profile', {})
            logger.info(
                '[VllmSparseReader] plan build writer %d layout %.3fs targets %.3fs '
                'read_plan %.3fs tensors %.3fs pairs %.3fs arrays %.3fs picks %.3fs '
                'init %.3fs meta %.3fs',
                writer_rank,
                profile.get('layout', 0.0), profile.get('targets', 0.0),
                profile.get('read_plan', 0.0), profile.get('tensors', 0.0),
                profile.get('pairs', 0.0), profile.get('arrays', 0.0),
                profile.get('picks', 0.0), profile.get('plan_init', 0.0),
                profile.get('record_meta', 0.0),
            )
        self._skeletons[key] = plan
        return plan

    def _reset_direct_stats(self) -> None:
        self._direct_register_seconds = 0.0
        self._direct_register_count = 0
        self._direct_read_calls = 0
        self._direct_range_count = 0
        self._direct_prepare_seconds = 0.0
        self._direct_execute_seconds = 0.0
        self._early_direct_futures = []

    def _maybe_early_direct(self, fetch: _Fetch) -> None:
        """Overlap direct dense RDMA placement with sparse index/stream fetches."""

        metadata = fetch.metadata
        sparse_dense = bool(getattr(metadata, "dense_records", ()))
        if not metadata.is_full_sync and not sparse_dense:
            return
        # Full-sync plans are already cached for steady dense generations; keep
        # their existing batched path. Sparse dense records are newly bound on
        # every generation and can overlap with this writer's sparse reads.
        if metadata.is_full_sync and getattr(fetch, "_plan_cached", False):
            return
        tp = int(getattr(metadata, "column_group_tp", 0) or 0)
        if tp <= 1:
            return
        from .dense_direct import _place, collect_fetch_spans

        spans, staged_bytes, frag_s, span_s = collect_fetch_spans(self, fetch)
        fetch._early_direct_collected = True
        fetch._early_direct_stats = (len(spans), staged_bytes, frag_s, span_s)
        if not spans:
            fetch._early_direct_result = (0, 0, 0)
            return
        future = self._direct_pool.submit(_place, self, spans)
        fetch._early_direct_future = future
        self._early_direct_futures.append((fetch, future))

    def _wait_early_direct(self) -> float:
        futures = getattr(self, "_early_direct_futures", [])
        self._early_direct_futures = []
        began = time.perf_counter()
        first_error = None
        for fetch, future in futures:
            try:
                fetch._early_direct_result = future.result()
            except BaseException as error:
                fetch._early_direct_result = (0, 0, 0)
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error
        return time.perf_counter() - began

    def _drain_early_direct(self, cancel: bool = False) -> None:
        futures = getattr(self, "_early_direct_futures", [])
        self._early_direct_futures = []
        for fetch, future in futures:
            if cancel:
                future.cancel()
            try:
                future.result()
            except BaseException:
                pass
            fetch._early_direct_result = getattr(fetch, "_early_direct_result", (0, 0, 0))

    # ------------------------------------------------------------------ update

    def update(self, generation: int, writer_world_size: int = 1, sources=None) -> dict:
        '''Read every writer rank's changed values and apply them on the GPU.

        Zero collectives.  The published values are the trainer's own, so the
        apply overwrites instead of accumulating.
        '''

        if not self._primed:
            self.prime(writer_world_size)
        self._reset_direct_stats()
        began = time.perf_counter()
        fetches = self._fetch_all(generation, writer_world_size, sources)
        fetch_seconds = time.perf_counter() - began
        early_direct_seconds = self._wait_early_direct()
        apply_began = time.perf_counter()
        # Writer shards are disjoint, so every rank's decode folds into one
        # grouped accumulate per target instead of one pass per writer rank.
        touched = apply_sparse_scatter_all([(fetch.plan, fetch.buffers) for fetch in fetches])
        payload_bytes = sum(fetch.sparse_bytes for fetch in fetches)
        apply_seconds = time.perf_counter() - apply_began
        dense_began = time.perf_counter()
        dense_fragments, dense_bytes = self._apply_dense(fetches)
        if self._device.type == 'cuda':
            # ACK only after the last target write completes, including dense
            # fragments. This wait belongs inside update latency.
            torch.cuda.current_stream(self._device).synchronize()
        elapsed = time.perf_counter() - began
        result = {
            'generation': generation,
            'writer_ranks': len(fetches),
            'touched_targets': touched,
            'dense_fragments': dense_fragments,
            'payload_bytes': payload_bytes + dense_bytes,
            'tile_index_bytes': sum(fetch.index_bytes for fetch in fetches),
            'sparse_range_count': sum(fetch.sparse_ranges for fetch in fetches),
            'fetch_seconds': fetch_seconds,
            'early_direct_seconds': early_direct_seconds,
            'apply_seconds': apply_seconds,
            'dense_seconds': time.perf_counter() - dense_began,
            'strategy_seconds': elapsed,
        }
        logger.info(
            '[VllmSparseReader] gen %d rank %d applied %d targets, %d dense fragments, '
            '%.1f MiB in %.3fs (fetch %.3fs, apply %.3fs, dense %.3fs)', generation,
            self.rank, touched, dense_fragments, result['payload_bytes'] / 2 ** 20, elapsed,
            fetch_seconds, apply_seconds, result['dense_seconds'],
        )
        return result

    def _fetch_all(self, generation: int, writer_world_size: int, sources=None) -> list:
        '''Fetch ready ranks while batched polling waits for the remaining publishers.'''

        ranks = list(range(writer_world_size))
        if sources is not None:
            if len(sources) != writer_world_size:
                raise RuntimeError(
                    'transfer-engine reshard expected %s writer sources, got %s'
                    % (writer_world_size, len(sources))
                )
            if self._pool is None or self._pool_size != len(ranks):
                self._pool = ThreadPoolExecutor(max_workers=len(ranks))
                self._pool_size = len(ranks)
            futures = {
                rank: self._pool.submit(self._fetch_source, rank, generation, sources[rank])
                for rank in ranks
            }
            try:
                return [futures[rank].result() for rank in ranks]
            except BaseException:
                pool, self._pool = self._pool, None
                self._pool_size = 0
                pool.shutdown(wait=True, cancel_futures=True)
                self._drain_early_direct(cancel=True)
                raise
        slots = [
            sparse_object_keys(self.model_update_name, generation, rank)[1] for rank in ranks
        ]
        if self._pool is None or self._pool_size != len(ranks):
            self._pool = ThreadPoolExecutor(max_workers=len(ranks))
            self._pool_size = len(ranks)
        futures = {}

        def fetch_ready(rank, manifest_key):
            futures[rank] = self._pool.submit(
                self._fetch_rank, rank, generation, manifest_key
            )

        try:
            deadline = time.perf_counter() + 30.0
            while True:
                read_manifest_slots(self._store, slots, on_ready=fetch_ready)
                try:
                    return [futures[rank].result() for rank in ranks]
                except ManifestNotReady:
                    if time.perf_counter() >= deadline:
                        raise TimeoutError('sparse weight manifest was not readable')
                    futures.clear()
                    time.sleep(0.05)
        except BaseException:
            # A failed rank must not return while siblings still write registered
            # windows that a retry will reuse. submit() can enqueue a task and
            # then raise while starting a thread, before returning its future.
            # Drain the whole pool, including such unrecorded submissions.
            pool, self._pool = self._pool, None
            self._pool_size = 0
            pool.shutdown(wait=True, cancel_futures=True)
            self._drain_early_direct(cancel=True)
            raise

    def _fetch_source(self, writer_rank: int, generation: int, source: dict) -> _Fetch:
        from .te_direct import TeReadSpec
        if self._te is None:
            self._ensure_transfer()
        spec = TeReadSpec(self._te, source)
        metadata = SparseUpdateMetadata.from_dict(source['metadata'])
        if int(metadata.writer_rank) != int(writer_rank):
            raise RuntimeError(
                'transfer-engine source rank %s does not match %s' % (metadata.writer_rank, writer_rank)
            )
        members = {name: True for name in spec.members}
        return self._finish_fetch(writer_rank, generation, spec, metadata, members, 0.0)

    def _fetch_rank(self, writer_rank: int, generation: int, manifest_key: str) -> _Fetch:
        '''Resolve one writer rank and range-read exactly the bytes this reader needs.'''

        began = time.perf_counter()
        try:
            description = read_manifest_object(self._transfer, manifest_key)
        except ManifestNotReady:
            raise
        spec = self._transfer.read_spec({'manifest_key': manifest_key})
        metadata = SparseUpdateMetadata.from_dict(description.metadata)
        members = {item.name: item for item in description.members}
        return self._finish_fetch(
            writer_rank, generation, spec, metadata, members, time.perf_counter() - began
        )

    def _finish_fetch(self, writer_rank, generation, spec, metadata, members, describe_seconds):
        began = time.perf_counter() - describe_seconds
        plan_began = time.perf_counter()
        metadata = SparseUpdateMetadata.from_dict(description.metadata)
        members = {item.name: item for item in description.members}
        plan_cached = (
            writer_rank, metadata.static_digest, bool(metadata.is_full_sync)
        ) in self._skeletons
        plan = self._skeleton(writer_rank, metadata)
        plan_seconds = time.perf_counter() - plan_began
        fetch = _Fetch(writer_rank, spec, metadata, plan, _torch_dtype(metadata.value_dtype))
        fetch._plan_cached = plan_cached
        self._maybe_early_direct(fetch)
        coord_elements = int(metadata.counters.get('coord_elements', 0))
        index_member = members.get(TILE_OFFSETS_MEMBER)
        if coord_elements and index_member is None:
            raise RuntimeError('sparse payload has coordinates but no tile offset directory')
        index_seconds = stream_seconds = 0.0
        if coord_elements and not plan.empty:
            index_began = time.perf_counter()
            index_itemsize = _itemsize(TILE_OFFSET_DTYPE)
            index_bytes = plan.mooncake_plan.offset_buffer_elements * index_itemsize
            arena = self._staging_buffer(
                f'index:{writer_rank}', index_bytes, device=torch.device('cpu')
            )
            self._read_index(spec, plan, metadata, writer_rank, arena, index_bytes)
            # Mooncake may choose bounded-gap windows. Project only the required
            # endpoints, so Python work follows model geometry, not padding.
            np.take(
                arena[:index_bytes].view(TILE_OFFSET_DTYPE).numpy(),
                plan.index_gather_indices,
                out=plan.index_offsets,
            )
            bound = plan.bind_offsets(plan.index_offsets)
            plan.bind(bound)
            index_seconds = time.perf_counter() - index_began
            stream_began = time.perf_counter()
            fetch.buffers, stream_bytes = self._read_stream(
                spec, plan, metadata, writer_rank, members
            )
            fetch.index_bytes = index_bytes
            fetch.sparse_ranges = len(plan.mooncake_plan.offset_ranges) + 2 * len(plan.payload_ranges)
            fetch.sparse_bytes = index_bytes + stream_bytes
            stream_seconds = time.perf_counter() - stream_began
        fetch.read_seconds = time.perf_counter() - began
        if self.rank == 0:
            logger.info(
                '[VllmSparseReader] gen %d writer %d fetch %.3fs'
                ' (describe %.3fs, plan %.3fs, index %.3fs, stream %.3fs)',
                generation, writer_rank, fetch.read_seconds,
                describe_seconds, plan_seconds, index_seconds, stream_seconds,
            )
        return fetch

    def _read_index(self, spec, plan: SparseApplyPlan, metadata: SparseUpdateMetadata,
                    writer_rank: int, arena: torch.Tensor, index_bytes: int) -> None:
        '''Reuse static index geometry, never a generation's directory contents.'''

        from mooncake.structured_object_store import PreparedRangeLayoutChanged, raw_destination

        destination = raw_destination(
            arena.data_ptr(), index_bytes, arena, pre_registered=self._preregistered
        )
        key = (writer_rank, metadata.static_digest, bool(metadata.is_full_sync))
        prepared = self._index_reads.get(key)
        if prepared is None:
            prepared = self._prepare_index_read(spec, plan, destination)
            self._index_reads[key] = prepared
        try:
            self._transfer.materialize_prepared_ranges_into(spec, prepared, destination)
        except PreparedRangeLayoutChanged:
            self._index_reads.pop(key, None)
            prepared = self._prepare_index_read(spec, plan, destination)
            self._index_reads[key] = prepared
            self._transfer.materialize_prepared_ranges_into(spec, prepared, destination)

    def _prepare_index_read(self, spec, plan: SparseApplyPlan, destination):
        from mooncake.structured_object_store import StructuredMemberRange

        itemsize = _itemsize(TILE_OFFSET_DTYPE)
        ranges = tuple(
            StructuredMemberRange(
                TILE_OFFSETS_MEMBER, item.source_index * itemsize,
                item.count * itemsize, item.destination_index * itemsize,
            )
            for item in plan.mooncake_plan.offset_ranges
        )
        return self._transfer.prepare_member_ranges(spec, ranges, destination)

    def _read_stream(self, spec, plan: SparseApplyPlan, metadata: SparseUpdateMetadata,
                     writer_rank: int, members: dict) -> tuple:
        '''One batched read of the coordinate and value runs the plan consumes.'''

        coord_member, value_member = members.get(COORD_MEMBER), members.get(VALUE_MEMBER)
        if coord_member is None or value_member is None or plan.entry_count == 0:
            return {}, 0
        coord_dtype = _torch_dtype(metadata.coord_dtype)
        value_dtype = _torch_dtype(metadata.value_dtype)
        coord_size, value_size = _itemsize(coord_dtype), _itemsize(value_dtype)
        elements = plan.entry_count
        if elements <= 0:
            return {}, 0
        coord_bytes, value_bytes = elements * coord_size, elements * value_size
        alignment = max(8, value_size)
        value_offset = (coord_bytes + alignment - 1) // alignment * alignment
        arena = self._staging_buffer(f'stream:{writer_rank}', value_offset + value_bytes)
        items = []
        for payload_range in plan.payload_ranges:
            first = payload_range.source_entry
            count = payload_range.count
            compact = payload_range.destination_entry
            items.append((
                COORD_MEMBER, int(first) * coord_size, count * coord_size,
                int(compact) * coord_size,
            ))
            items.append((
                VALUE_MEMBER, int(first) * value_size, count * value_size,
                value_offset + int(compact) * value_size,
            ))
        self._materialize(
            spec, arena,
            {COORD_MEMBER: (0, coord_bytes), VALUE_MEMBER: (value_offset, value_bytes)},
            items,
        )
        buffers = {
            COORD_MEMBER: arena[:coord_bytes].view(coord_dtype),
            VALUE_MEMBER: arena[value_offset:value_offset + value_bytes].view(value_dtype),
        }
        return buffers, coord_bytes + value_bytes

    # ------------------------------------------------------- dense publication

    def _dense_fragments(self, fetch: _Fetch) -> list:
        staged = getattr(fetch, '_staged_fragments', None)
        if staged is not None:
            return staged
        '''Bind Mooncake's cached dense placement spans to ROLL target views.'''

        plan, metadata = fetch.plan, fetch.metadata
        itemsize = _itemsize(fetch.dtype)
        if metadata.is_full_sync:
            cached = getattr(plan, '_full_dense_fragments', None)
            if cached is None or cached[0] != itemsize:
                fast = plan.fast_full_dense_fragments(itemsize)
                if fast is None:
                    fast = [
                        (
                            fragment.source_byte_offset,
                            fragment.source_byte_count,
                            fragment.row_count,
                            fragment.source_row_elements,
                            plan.target_indices[fragment.target_fragment_id],
                            fragment.target_row_offset,
                            fragment.target_column_offset,
                            fragment.source_column_offset,
                            fragment.column_count,
                        )
                        for fragment in plan.mooncake_plan.bind_dense(None, itemsize)
                    ]
                cached = (itemsize, fast)
                plan._full_dense_fragments = cached
            return cached[1]
        fragments = plan.mooncake_plan.bind_dense(metadata.dense_records, itemsize)
        return [
            (
                fragment.source_byte_offset,
                fragment.source_byte_count,
                fragment.row_count,
                fragment.source_row_elements,
                plan.target_indices[fragment.target_fragment_id],
                fragment.target_row_offset,
                fragment.target_column_offset,
                fragment.source_column_offset,
                fragment.column_count,
            )
            for fragment in fragments
        ]

    def _dense_batches(self, fetches: Sequence[_Fetch]) -> list:
        '''Group fragments into window-sized batches, alternating the two windows.'''

        batches = []
        for fetch in fetches:
            pending, pending_bytes = [], 0
            for fragment in self._dense_fragments(fetch):
                if pending and pending_bytes + fragment[1] > _DENSE_STAGING_BYTES:
                    batches.append((fetch.spec, pending, fetch.dtype))
                    pending, pending_bytes = [], 0
                pending.append(fragment)
                pending_bytes += fragment[1]
            if pending:
                batches.append((fetch.spec, pending, fetch.dtype))
        return [
            (spec, fragments, dtype, index % _DENSE_WINDOW_COUNT)
            for index, (spec, fragments, dtype) in enumerate(batches)
        ]

    def _apply_dense(self, fetches: Sequence[_Fetch]) -> tuple:
        from .dense_direct import take_direct
        began = time.perf_counter()
        fetches, _direct_bytes = take_direct(self, fetches)
        direct_seconds = time.perf_counter() - began
        began = time.perf_counter()
        result = self._apply_dense_window(fetches)
        window_seconds = time.perf_counter() - began
        logger.info(
            '[VllmSparseReader] dense split direct %.3fs window %.3fs',
            direct_seconds, window_seconds,
        )
        return result

    def _apply_dense_window(self, fetches: Sequence[_Fetch]) -> tuple:
        '''Read and apply dense fragments, overlapping each read with the previous apply.

        A shared pair of registered windows is reused batch after batch, so a
        full-model bootstrap never needs a full-model staging buffer, and the
        network read of the next batch runs while the current one is applied.
        '''

        batches = self._dense_batches(fetches)
        if not batches:
            return 0, 0
        fragments = payload_bytes = 0
        inflight = self._dense_pool.submit(self._read_dense_batch, batches[0])
        try:
            for index, (_spec, group, dtype, window) in enumerate(batches):
                arena, cursor = inflight.result()
                if index + 1 < len(batches):
                    inflight = self._dense_pool.submit(
                        self._read_dense_batch, batches[index + 1]
                    )
                try:
                    self._apply_dense_batch(group, dtype, arena)
                finally:
                    self._mark_window(window)
                fragments += len(group)
                payload_bytes += cursor
        except BaseException:
            try:
                inflight.result()
            except BaseException:
                pass
            raise
        return fragments, payload_bytes

    def _read_dense_batch(self, batch) -> tuple:
        '''One batched range read of a fragment group into a registered window.'''

        spec, fragments, _dtype, window = batch
        self._await_window(window)
        arena = self._staging_buffer(f'dense:{window}',
                                     sum(fragment[1] for fragment in fragments))
        cursor = 0
        ranges = []
        for source_byte, nbytes, *_rest in fragments:
            ranges.append((DENSE_MEMBER, source_byte, nbytes, cursor))
            cursor += nbytes
        self._materialize(spec, arena, {DENSE_MEMBER: (0, cursor)}, ranges)
        return arena, cursor

    def _apply_dense_batch(self, fragments, dtype: torch.dtype, arena: torch.Tensor) -> None:
        '''One fused multi-tensor copy of a staged fragment group into its targets.'''

        destinations, sources, offset = [], [], 0
        for (_source, nbytes, rows, columns, view_id, dest_row, dest_column,
             src_column, src_columns) in fragments:
            if self._view_list[view_id].tensor.dtype != dtype:
                raise TypeError('dense source and target dtypes must match for lossless transfer')
            destinations.append(
                self._view_list[view_id].tensor.view(
                    self._view_rows[view_id], self._view_cols[view_id]
                )[dest_row:dest_row + rows, dest_column:dest_column + src_columns]
            )
            sources.append(
                arena[offset:offset + nbytes].view(dtype).view(rows, columns)[
                    :, src_column:src_column + src_columns
                ]
            )
            offset += nbytes
        torch._foreach_copy_(
            [target.view(torch.uint8) for target in destinations],
            [source.view(torch.uint8) for source in sources],
        )

    def _await_window(self, window: int) -> None:
        '''Wait for the GPU to finish consuming a window before it is refilled.'''

        event = self._window_events.get(window)
        if event is not None:
            event.synchronize()

    def _mark_window(self, window: int) -> None:
        '''Record that a window has pending GPU consumers.'''

        if self._device.type == 'cuda':
            event = self._window_events.get(window)
            if event is None:
                event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(self._device))
            self._window_events[window] = event
