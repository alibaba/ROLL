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

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import torch

from .contracts import SparseUpdateMetadata, read_manifest_slots, sparse_object_keys
from .gpu_delta_codec import (
    COORD_DTYPE,
    COORD_MEMBER,
    DENSE_MEMBER,
    RECORD_NNZ_MEMBER,
    VALUE_MEMBER,
    ScatterPlan,
    _pad2,
    apply_sparse_scatter_all,
    build_scatter_plan,
)
from .vllm_geometry import TargetView, build_target_views

logger = logging.getLogger(__name__)

# Registered receive windows for dense publication: two of them, so the next
# batched read overlaps the GPU apply of the current one.  The sparse windows are
# sized per writer rank on first use, from the bytes that reader consumes.
_DENSE_STAGING_BYTES = 64 << 20
_DENSE_WINDOW_COUNT = 2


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
    plan: ScatterPlan
    dtype: torch.dtype = torch.bfloat16
    buffers: dict = field(default_factory=dict)
    fragments: list = field(default_factory=list)
    sparse_bytes: int = 0
    read_seconds: float = 0.0


class VllmSparseReader:
    '''Reads rank-local published payloads and applies them on the GPU.'''

    def __init__(
        self,
        model: Optional[torch.nn.Module] = None,
        worker_config: Any = None,
        pipeline_config: Any = None,
        model_update_name: str = 'model',
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self.model = model
        self.worker_config = worker_config
        self.pipeline_config = pipeline_config
        self.model_update_name = model_update_name
        self.rank = rank
        self.world_size = world_size
        self.views: dict = {}
        self._view_list: list = []
        self._columns: dict = {}
        self._transfer: Any = None
        self._store: Any = None
        self._staging: dict = {}
        self._skeletons: dict = {}
        self._pool: Any = None
        self._pool_size = 0
        self._staging_lock = threading.Lock()
        self._window_events: dict = {}
        self._view_rows: list = []
        self._view_cols: list = []
        self._preregistered = True
        self._primed = False
        if model is not None:
            self.prime()

    # ------------------------------------------------------------------- setup

    def _ensure_transfer(self) -> None:
        if self._transfer is not None:
            return
        # Fail loudly: a reader that silently applies nothing leaves vLLM serving
        # stale weights while the benchmark still reports success.
        from mooncake.structured_object_store import MooncakeBundleTransfer
        from roll.mooncake.store import get_mooncake_storage_client

        config = getattr(self.pipeline_config, 'mooncake_config', None)
        self._store = get_mooncake_storage_client(config=config)
        self._transfer = MooncakeBundleTransfer(self._store)

    def prime(self) -> dict:
        '''Prewarm target geometry, transport client and staging registration.

        Everything here is generation independent, so running it before the first
        timed update keeps client setup, RDMA registration and view resolution off
        the measured critical path.
        '''

        began = time.perf_counter()
        self._ensure_transfer()
        self.views = build_target_views(self.model)
        if not self.views:
            raise RuntimeError('sparse reader resolved no vLLM target views')
        self._view_list = [view for _name, view in self.views.items()]
        self._columns = self._view_columns()
        self._view_rows = self._columns['rows'].tolist()
        self._view_cols = self._columns['columns'].tolist()
        # The shared dense windows are worth prewarming; the per-writer-rank
        # sparse windows are created on the first sparse generation, which the
        # benchmark runs as an untimed warmup sample.
        for parity in range(_DENSE_WINDOW_COUNT):
            self._staging_buffer(f'dense:{parity}', _DENSE_STAGING_BYTES)
        self._primed = True
        seconds = time.perf_counter() - began
        logger.info(
            '[VllmSparseReader] primed %d target views on rank %d in %.3fs',
            len(self.views), self.rank, seconds,
        )
        return {
            'bound_targets': len(self.views),
            'prime_seconds': seconds,
            'preregistered': self._preregistered,
        }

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

        return {
            'index': {name: position for position, name in enumerate(self.views)},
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

    def _staging_buffer(self, kind: str, nbytes: int) -> torch.Tensor:
        '''Return a registered GPU byte window of at least nbytes.'''

        with self._staging_lock:
            buffer = self._staging.get(kind)
            if buffer is not None and buffer.numel() >= nbytes:
                return buffer
            if buffer is not None:
                self._release_registration(buffer)
            buffer = torch.empty(max(nbytes, 1), dtype=torch.uint8, device=self._device)
            self._register(buffer)
            self._staging[kind] = buffer
            return buffer

    def _register(self, buffer: torch.Tensor) -> None:
        register = getattr(self._store, 'register_buffer', None)
        if not callable(register):
            self._preregistered = False
            return
        status = register(buffer.data_ptr(), buffer.numel() * buffer.element_size())
        if status not in (None, 0):
            raise RuntimeError(f'Mooncake register_buffer failed with status {status}')

    def _release_registration(self, buffer: torch.Tensor) -> None:
        unregister = getattr(self._store, 'unregister_buffer', None)
        if self._preregistered and callable(unregister):
            unregister(buffer.data_ptr())

    def _materialize(self, spec, arena: torch.Tensor, regions: dict, items: Sequence) -> None:
        '''One batched Mooncake range read of member byte spans into one arena.

        'regions' maps a member to its (start, length) byte window in the arena,
        because Mooncake gives every member one destination and places each of its
        ranges by byte offset inside it.  'items' are
        (member, source_byte, nbytes, dest_byte).
        '''

        from mooncake.structured_object_store import StructuredMemberRange, raw_destination

        if not items:
            return
        base = arena.data_ptr()
        ranges = [
            StructuredMemberRange(
                member_name=member,
                source_byte_offset=source_byte,
                byte_length=nbytes,
                destination_byte_offset=dest_byte - regions[member][0],
                alignment=1,
            )
            for member, source_byte, nbytes, dest_byte in items
        ]
        destinations = {
            member: raw_destination(
                base + start, length, arena, pre_registered=self._preregistered
            )
            for member, (start, length) in regions.items()
        }
        self._transfer.materialize_ranges_into(spec, tuple(ranges), destinations)

    def _skeleton(self, writer_rank: int, metadata: SparseUpdateMetadata) -> ScatterPlan:
        '''Cached static skeleton for one writer rank, keyed by its geometry digest.'''

        key = (writer_rank, metadata.static_digest)
        plan = self._skeletons.get(key)
        if plan is not None:
            return plan
        table = metadata.record_table
        if table is None:
            raise RuntimeError(
                f'writer rank {writer_rank} published digest {metadata.static_digest} with no '
                'record table; the bootstrap full sync must precede sparse generations'
            )
        plan = build_scatter_plan(self._columns, table, metadata.static_digest, self._device)
        self._skeletons[key] = plan
        return plan

    # ------------------------------------------------------------------ update

    def update(self, generation: int, writer_world_size: int = 1) -> dict:
        '''Read every writer rank's delta and apply it on the GPU. Zero collectives.'''

        if not self._primed:
            self.prime()
        began = time.perf_counter()
        fetches = self._fetch_all(generation, writer_world_size)
        fetch_seconds = time.perf_counter() - began
        apply_began = time.perf_counter()
        # Writer shards are disjoint, so every rank's decode folds into one
        # grouped accumulate per target instead of one pass per writer rank.
        touched = apply_sparse_scatter_all([(fetch.plan, fetch.buffers) for fetch in fetches])
        payload_bytes = sum(fetch.sparse_bytes for fetch in fetches)
        apply_seconds = time.perf_counter() - apply_began
        dense_began = time.perf_counter()
        dense_fragments, dense_bytes = self._apply_dense(fetches)
        elapsed = time.perf_counter() - began
        result = {
            'generation': generation,
            'writer_ranks': len(fetches),
            'touched_targets': touched,
            'dense_fragments': dense_fragments,
            'payload_bytes': payload_bytes + dense_bytes,
            'fetch_seconds': fetch_seconds,
            'apply_seconds': apply_seconds,
            'dense_seconds': time.perf_counter() - dense_began,
            'strategy_seconds': elapsed,
        }
        logger.info(
            '[VllmSparseReader] gen %d rank %d applied %d targets, %d dense fragments, '
            '%.1f MiB in %.3fs', generation, self.rank, touched, dense_fragments,
            result['payload_bytes'] / 2 ** 20, elapsed,
        )
        return result

    def _fetch_all(self, generation: int, writer_world_size: int) -> list:
        '''Resolve every handle in one batched call, then fetch the ranks concurrently.'''

        ranks = list(range(writer_world_size))
        slots = [
            sparse_object_keys(self.model_update_name, generation, rank)[1] for rank in ranks
        ]
        manifest_keys = read_manifest_slots(self._store, slots)
        if self._pool is None or self._pool_size != len(ranks):
            self._pool = ThreadPoolExecutor(max_workers=len(ranks))
            self._pool_size = len(ranks)
        return list(self._pool.map(
            lambda rank: self._fetch_rank(rank, generation, manifest_keys[rank]), ranks
        ))

    def _fetch_rank(self, writer_rank: int, generation: int, manifest_key: str) -> _Fetch:
        '''Resolve one writer rank and range-read exactly the bytes this reader needs.'''

        began = time.perf_counter()
        spec = self._transfer.read_spec({'manifest_key': manifest_key})
        description = self._transfer.describe(spec)
        metadata = SparseUpdateMetadata.from_dict(description.metadata)
        members = {item.name: item for item in description.members}
        plan = self._skeleton(writer_rank, metadata)
        fetch = _Fetch(writer_rank, spec, metadata, plan, _torch_dtype(metadata.value_dtype))
        nnz = members.get(RECORD_NNZ_MEMBER)
        if nnz is not None and not plan.empty:
            arena = self._staging_buffer(f'nnz:{writer_rank}', nnz.nbytes)
            self._materialize(
                spec, arena, {RECORD_NNZ_MEMBER: (0, nnz.nbytes)},
                [(RECORD_NNZ_MEMBER, 0, nnz.nbytes, 0)],
            )
            plan.bind(arena[:nnz.nbytes].view(COORD_DTYPE))
            fetch.buffers, fetch.sparse_bytes = self._read_stream(
                spec, plan, metadata, writer_rank, members
            )
        fetch.read_seconds = time.perf_counter() - began
        return fetch

    def _read_stream(self, spec, plan: ScatterPlan, metadata: SparseUpdateMetadata,
                     writer_rank: int, members: dict) -> tuple:
        '''One batched read of the coordinate and value runs the plan consumes.'''

        coord_member, value_member = members.get(COORD_MEMBER), members.get(VALUE_MEMBER)
        if coord_member is None or value_member is None or plan.runs.numel() == 0:
            return {}, 0
        coord_dtype = _torch_dtype(metadata.coord_dtype)
        value_dtype = _torch_dtype(metadata.value_dtype)
        coord_size, value_size = _itemsize(coord_dtype), _itemsize(value_dtype)
        runs = plan.runs.tolist()
        elements = sum(int(last) - int(first) for first, last, _compact in runs)
        if elements <= 0:
            return {}, 0
        coord_bytes, value_bytes = elements * coord_size, elements * value_size
        # Eight byte alignment keeps the value region viewable in its own dtype.
        value_offset = (coord_bytes + 7) // 8 * 8
        arena = self._staging_buffer(f'stream:{writer_rank}', value_offset + value_bytes)
        items = []
        for first, last, compact in runs:
            count = int(last) - int(first)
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
        '''Dense byte ranges this reader needs, merged into as few fragments as possible.

        Bootstrap publishes every record densely and the sparse path only its
        fail-closed fallbacks.  Selection, box clipping and the merge test are
        tensor and numpy ops over the cached skeleton, read back in one host
        transfer, so a generation costs merged fragments rather than a Python walk
        per record.  A fragment is (source_byte, nbytes, rows, columns, view_id,
        dest_row, dest_column, source_column, source_columns): whole record rows
        are fetched, and the column window is cut on the GPU.
        '''

        plan, metadata = fetch.plan, fetch.metadata
        if plan.empty:
            return []
        device = plan.table_numel.device
        itemsize = _itemsize(fetch.dtype)
        if metadata.is_full_sync:
            selected = torch.ones(plan.record_count, dtype=torch.bool, device=device)
            bases = plan.table_dense_base.index_select(0, plan.record_index)
        elif metadata.dense_records:
            indices = torch.tensor(metadata.dense_records, dtype=torch.int64, device=device)
            numels = plan.table_numel.index_select(0, indices)
            dense_base = torch.zeros_like(plan.table_numel)
            dense_base.index_copy_(0, indices, torch.cumsum(numels, 0) - numels)
            flags = torch.zeros_like(plan.table_numel, dtype=torch.bool)
            flags.index_fill_(0, indices, True)
            selected = flags.index_select(0, plan.record_index)
            bases = dense_base.index_select(0, plan.record_index)
        else:
            return []
        positions = selected.nonzero().view(-1)
        if positions.numel() == 0:
            return []
        gathered = torch.cat((
            plan.dense_columns.index_select(0, positions),
            bases.index_select(0, positions).unsqueeze(1),
        ), dim=1).cpu().numpy()
        (rows, columns, record_row, record_column, row_lo, row_hi, col_lo, col_hi,
         view_id, base) = (gathered[:, position] for position in range(10))
        row_start = np.maximum(record_row, row_lo)
        row_stop = np.minimum(record_row + rows, row_hi)
        col_start = np.maximum(record_column, col_lo)
        col_stop = np.minimum(record_column + columns, col_hi)
        live = (row_start < row_stop) & (col_start < col_stop)
        if not live.any():
            return []
        kept = (row_start, row_stop, col_start, col_stop, record_row, record_column,
                columns, row_lo, col_lo, view_id, base)
        row_start, row_stop, col_start, col_stop, record_row, record_column, \
            columns, row_lo, col_lo, view_id, base = (value[live] for value in kept)
        heights = row_stop - row_start
        source = (base + (row_start - record_row) * columns) * itemsize
        nbytes = heights * columns * itemsize
        dest_row, dest_column = row_start - row_lo, col_start - col_lo
        src_column, src_columns = col_start - record_column, col_stop - col_start
        # Records contiguous in the published arena and in the target view are one
        # range read and one copy, so merge exactly those.
        order = np.lexsort((source, view_id))
        source, nbytes, heights, columns = (value[order] for value in
                                            (source, nbytes, heights, columns))
        view_id, dest_row, dest_column = (value[order] for value in
                                          (view_id, dest_row, dest_column))
        src_column, src_columns = (value[order] for value in (src_column, src_columns))
        boundary = np.empty(source.size, dtype=bool)
        boundary[0] = True
        boundary[1:] = (
            (view_id[1:] != view_id[:-1])
            | (columns[1:] != columns[:-1])
            | (src_column[1:] != src_column[:-1])
            | (src_columns[1:] != src_columns[:-1])
            | (dest_column[1:] != dest_column[:-1])
            | (source[1:] != source[:-1] + nbytes[:-1])
            | (dest_row[1:] != dest_row[:-1] + heights[:-1])
        )
        starts = np.flatnonzero(boundary)
        merged_rows = np.add.reduceat(heights, starts)
        merged_bytes = np.add.reduceat(nbytes, starts)
        return [
            (int(source[start]), int(merged_bytes[group]), int(merged_rows[group]),
             int(columns[start]), int(view_id[start]), int(dest_row[start]),
             int(dest_column[start]), int(src_column[start]), int(src_columns[start]))
            for group, start in enumerate(starts)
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
        '''Read and apply dense fragments, overlapping each read with the previous apply.

        A shared pair of registered windows is reused batch after batch, so a
        full-model bootstrap never needs a full-model staging buffer, and the
        network read of the next batch runs while the current one is applied.
        '''

        batches = self._dense_batches(fetches)
        if not batches:
            return 0, 0
        fragments = payload_bytes = 0
        with ThreadPoolExecutor(max_workers=1) as prefetch:
            inflight = prefetch.submit(self._read_dense_batch, batches[0])
            for index, (_spec, group, dtype, window) in enumerate(batches):
                arena, cursor = inflight.result()
                if index + 1 < len(batches):
                    inflight = prefetch.submit(self._read_dense_batch, batches[index + 1])
                self._apply_dense_batch(group, dtype, arena)
                self._mark_window(window)
                fragments += len(group)
                payload_bytes += cursor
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
        torch._foreach_copy_(destinations, sources)

    def _await_window(self, window: int) -> None:
        '''Wait for the GPU to finish consuming a window before it is refilled.'''

        event = self._window_events.get(window)
        if event is not None:
            event.synchronize()
            self._window_events[window] = None

    def _mark_window(self, window: int) -> None:
        '''Record that a window has pending GPU consumers.'''

        if self._device.type == 'cuda':
            event = torch.cuda.Event()
            event.record()
            self._window_events[window] = event

    # ------------------------------------------------------------ verification

    def read_probe_values(self, probes: Sequence) -> dict:
        '''Values this reader owns at the requested global coordinates.

        A probe outside this rank's shard is omitted, not an error: the reader
        is TP/EP sharded, and the benchmark merges the per-participant reports
        and checks coverage itself.  Coordinates are unravelled with numpy and
        read with one grouped index_select per distinct tensor.
        '''

        if not self._primed:
            self.prime()
        grouped: dict = {}
        for position, probe in enumerate(probes):
            grouped.setdefault(probe['tensor_id'], []).append((position, probe))
        owned: dict = {}
        for name, entries in grouped.items():
            view = self.views.get(name)
            if view is None:
                continue
            keep, linear = self._local_linear_indices(
                view, [probe['global_linear_index'] for _slot, probe in entries]
            )
            if not keep.any():
                continue
            selected = view.tensor.reshape(-1).index_select(
                0, torch.from_numpy(linear[keep]).to(view.tensor.device)
            ).tolist()
            for slot, value in zip(np.flatnonzero(keep).tolist(), selected):
                owned[entries[slot][0]] = float(value)
        return {
            'participant_id': f'{self.model_update_name}:{self.rank}',
            'values': [
                {
                    'tensor_id': probe['tensor_id'],
                    'global_linear_index': int(probe['global_linear_index']),
                    'kind': probe['kind'],
                    'value': owned[position],
                }
                for position, probe in enumerate(probes)
                if position in owned
            ],
        }

    @staticmethod
    def _local_linear_indices(view: TargetView, indices: Sequence[int]) -> tuple:
        '''Vectorized global flat index to reader-local flat index.

        Returns (keep, linear) aligned with 'indices'; keep is False wherever
        the coordinate falls outside this reader's shard.
        '''

        shape = [int(value) for value in view.global_shape]
        local_shape = np.asarray([int(value) for value in view.tensor.shape], dtype=np.int64)
        offset = np.asarray([int(value) for value in view.global_offset], dtype=np.int64)
        remaining = np.asarray(indices, dtype=np.int64)
        coordinates = np.empty((remaining.size, len(shape)), dtype=np.int64)
        for axis in range(len(shape)):
            divisor = int(np.prod(shape[axis + 1:], dtype=np.int64))
            coordinates[:, axis], remaining = np.divmod(remaining, divisor)
        local = coordinates - offset
        keep = np.all((local >= 0) & (local < local_shape), axis=1)
        strides = np.concatenate((np.cumprod(local_shape[1:][::-1])[::-1], [1]))
        return keep, (local * strides).sum(axis=1)
