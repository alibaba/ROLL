'''GPU delta codec.

Writer side runs one chunked vectorised pass over the rank-local FSDP shards
and emits three flat buffers -- a per-record nnz vector, record-local flat
indices and the post-update values -- straight into pre-registered GPU arenas.
A generation is therefore a zero-copy batched Mooncake PUT with no host staging
and no per-record Python anywhere on the update path.

The wire carries the current value of every changed element, not the difference
against the baseline.  The baseline still decides what changed, but the reader
overwrites instead of accumulating, so no arithmetic happens in the target
dtype: the bits the trainer computed are the bits inference runs on.

Reader side keeps a static skeleton per writer rank and rebinds it to that nnz
vector with tensor ops.  Binding also merges the records this reader owns into
contiguous coordinate-stream runs, so the reader fetches only the bytes its
plan actually consumes.

Coordinates travel as record-local flat indices: six bytes per changed element
on the wire, and the writer never touches reader geometry.  Readers turn them
back into global row and column with the record geometry they cached when the
writer first published its static table.
'''

from __future__ import annotations

import contextlib
import os
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch

from .contracts import static_digest

COORD_DTYPE = torch.int32
NNZ_DTYPE = torch.int32
TILE_OFFSET_DTYPE = torch.int32


@contextlib.contextmanager
def registerable_allocations(device: torch.device):
    '''Allocate publish arenas so that GPUDirect RDMA can map them.

    CUDA expandable segments are virtual-memory backed, and nvidia_peermem
    cannot map them: ibv_reg_mr answers EFAULT ("Bad address [14]"), while the
    store still returns the already-registered code, so the failure only shows
    up generations later as AddressNotRegistered on the PUT.  Publish arenas
    are therefore taken with expandable segments off and the training
    allocator setting is restored immediately afterwards; existing segments
    keep their mode, only these allocations are affected.
    '''

    if device.type != 'cuda':
        yield
        return
    setter = getattr(torch.cuda.memory, '_set_allocator_settings', None)
    configured = os.environ.get('PYTORCH_CUDA_ALLOC_CONF', '')
    expandable = 'expandable_segments:true' in configured.replace(' ', '').lower()
    if not callable(setter) or not expandable:
        yield
        return
    try:
        setter('expandable_segments:False')
    except Exception:
        yield
        return
    try:
        yield
    finally:
        with contextlib.suppress(Exception):
            setter('expandable_segments:True')

# Records and reader views are normalised to two axes: a rank-1 parameter is
# published as (numel, 1) so one box test and one scatter cover the inventory.
RANK = 2

# Elements per fused writer pass.  Large enough to amortise kernel launches,
# small enough that the transient work/delta/mask buffers stay near 0.6 GiB on
# a 22 GiB GPU that already holds parameters plus the packed baseline.
CHUNK_ELEMENTS = 128 << 20

# Coordinate elements materialised per reader scatter chunk.
SCATTER_CHUNK_ELEMENTS = 4 << 20

# Writer publish arenas, sized for the production MoE case (about 6.7M changed
# elements per rank per generation) with an order of magnitude of headroom.
# Overflow raises SparseCapacityError carrying what the generation actually
# needed, so the writer grows the arena and re-encodes: a delta that is larger
# than expected never turns into a whole-rank dense publish.
COORD_CAPACITY = 64 << 20
DENSE_CAPACITY = 32 << 20

RECORD_NNZ_MEMBER = 'record_nnz'
TILE_OFFSETS_MEMBER = 'tile_offsets'
COORD_MEMBER = 'all_local_flat'
VALUE_MEMBER = 'all_values'
DENSE_MEMBER = 'dense'


def _bitwise_view(tensor: torch.Tensor) -> torch.Tensor:
    '''Expose element storage for exact comparison and copying, without casts.'''

    word_dtype = {
        1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64,
    }.get(tensor.element_size())
    flat = tensor.view(-1)
    if word_dtype is not None:
        return flat.view(word_dtype)
    return flat.view(torch.uint8).reshape(tensor.numel(), tensor.element_size())


class SparseCapacityError(RuntimeError):
    '''A generation did not fit one of the publish arenas.

    Carries which arena overflowed and how many elements the generation needed,
    so the writer can grow exactly that arena and re-encode the same generation
    instead of falling back to a whole-rank dense publish.
    '''

    def __init__(
        self, message: str, kind: str = 'coord', required: int = 0, capacity: int = 0
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.required = int(required)
        self.capacity = int(capacity)


def _pad2(values: tuple) -> tuple:
    '''Normalise rank-1 geometry to (numel, 1); rank-2 passes through.'''

    if len(values) == RANK:
        return values
    if len(values) == 1:
        return (values[0], 1)
    raise ValueError(f'sparse geometry must be rank 1 or 2, got {values}')


def _product(shape: Sequence[int]) -> int:
    total = 1
    for extent in shape:
        total *= int(extent)
    return total


@dataclass
class _Chunk:
    '''One fused writer pass over a contiguous run of records.'''

    start: int
    stop: int
    numel: int
    base_offset: int
    views: list = field(default_factory=list)
    bounds: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class EncodeResult:
    '''Published members plus the rank-local counters the profile reports.'''

    members: dict
    dense_records: tuple
    counters: dict
    encode_seconds: float


class GpuDeltaEncoder:
    '''Fused rank-local delta/COO encoder owning one packed GPU baseline.

    Record geometry is static for the life of the model, so chunk views, arena
    bounds, publish arenas and the packed baseline are all built once and reused
    every generation.  One generation costs a single device sync per chunk
    (inside nonzero) plus one summary sync: the sparse/dense decision, the
    fail-closed reconstruction check and every counter are tensor ops.
    '''

    def __init__(
        self,
        specs: Sequence,
        chunk_elements: int = CHUNK_ELEMENTS,
        coord_capacity: int = COORD_CAPACITY,
        dense_capacity: int = DENSE_CAPACITY,
        publish_dtype: Optional[torch.dtype] = None,
        tile_shape: Optional[tuple[int, int]] = None,
    ) -> None:
        if not specs:
            raise ValueError('sparse encoder requires at least one shard')
        for spec in specs:
            if spec.tensor.dim() > RANK:
                raise ValueError(f'sparse encoder does not support rank > {RANK}: {spec.tensor_id}')
        self.names: tuple = tuple(spec.tensor_id for spec in specs)
        self.shapes: tuple = tuple(_pad2(tuple(spec.tensor.shape)) for spec in specs)
        self.global_offsets: tuple = tuple(
            _pad2(tuple(int(value) for value in spec.global_offset)) for spec in specs
        )
        self.global_shapes: tuple = tuple(
            tuple(int(value) for value in spec.global_shape) for spec in specs
        )
        self.unpadded_offsets: tuple = tuple(
            tuple(int(value) for value in spec.global_offset) for spec in specs
        )
        self.numels: tuple = tuple(int(spec.tensor.numel()) for spec in specs)
        # Arena views keep each shard's own rank so one fused foreach copy can
        # pack the whole chunk; published geometry is the padded rank-2 form.
        self.source_shapes: tuple = tuple(tuple(spec.tensor.shape) for spec in specs)
        # The wire carries the bits inference runs on.  FSDP2 keeps float32
        # master weights while the forward runs in param_dtype, so the storage
        # dtype would publish twice the bytes and report every element changed.
        # The cast happens once, in the copy into the publish buffer; every
        # comparison and copy after that keeps those bits.
        self.dtype: torch.dtype = (
            publish_dtype if publish_dtype is not None else specs[0].tensor.dtype
        )
        self.device: torch.device = specs[0].tensor.device
        self.count = len(self.names)
        self.total_elements = sum(self.numels)
        self._coord_capacity = int(coord_capacity)
        self._dense_capacity = int(dense_capacity)
        from mooncake.reshard.weight import TiledCOOLayout

        self.layout = TiledCOOLayout.build(
            self.names,
            self.shapes,
            self.global_offsets,
            tile_shape=(128, 64) if tile_shape is None else tile_shape,
        )
        self._chunks = self._plan_chunks(chunk_elements)
        self._table: Optional[dict] = None
        self._digest: Optional[str] = None
        self._baseline: Optional[torch.Tensor] = None
        self._work: Optional[torch.Tensor] = None
        self._delta: Optional[torch.Tensor] = None
        self._mask: Optional[torch.Tensor] = None
        self._nnz: Optional[torch.Tensor] = None
        self._tile_offsets: Optional[torch.Tensor] = None
        self._raw_coord: Optional[torch.Tensor] = None
        self._raw_value: Optional[torch.Tensor] = None
        self._coord: Optional[torch.Tensor] = None
        self._value: Optional[torch.Tensor] = None
        self._dense: Optional[torch.Tensor] = None
        self._numel_tensor: Optional[torch.Tensor] = None
        self._tile_counts: Optional[torch.Tensor] = None
        self._tile_one: Optional[torch.Tensor] = None
        self._cuda_group = None

    # ------------------------------------------------------------ static setup

    def _plan_chunks(self, budget: int) -> list:
        chunks: list = []
        start = base_offset = 0
        while start < self.count:
            stop, numel = start, 0
            while stop < self.count and (stop == start or numel + self.numels[stop] <= budget):
                numel += self.numels[stop]
                stop += 1
            chunks.append(_Chunk(start, stop, numel, base_offset))
            base_offset += numel
            start = stop
        return chunks

    def _prepare(self) -> None:
        '''Allocate arenas and cache every per-chunk flat view and bound once.'''

        if self._baseline is not None:
            return
        widest = max(chunk.numel for chunk in self._chunks)
        self._work = torch.empty(widest, dtype=self.dtype, device=self.device)
        self._delta = torch.empty(widest, dtype=self.dtype, device=self.device)
        self._mask = torch.empty(widest, dtype=torch.bool, device=self.device)
        with registerable_allocations(self.device):
            # Keep the previous-generation snapshot on the device.  Re-packing it
            # from pinned host memory every generation moved the whole shard over
            # PCIe and made the steady-state diff H2D-bound.  On H20 the snapshot
            # fits alongside the training state; the publish arenas remain in the
            # same registration window.
            self._baseline = torch.empty(
                self.total_elements, dtype=self.dtype, device=self.device
            )
            self._nnz = torch.zeros(self.count, dtype=NNZ_DTYPE, device=self.device)
            self._tile_offsets = torch.zeros(
                self.layout.total_tiles + 1, dtype=TILE_OFFSET_DTYPE, device=self.device
            )
            self._coord = torch.empty(self._coord_capacity, dtype=COORD_DTYPE, device=self.device)
            self._value = torch.empty(self._coord_capacity, dtype=self.dtype, device=self.device)
            self._dense = torch.empty(self._dense_capacity, dtype=self.dtype, device=self.device)
        self._raw_coord = torch.empty_like(self._coord)
        self._raw_value = torch.empty_like(self._value)
        self._numel_tensor = torch.tensor(self.numels, dtype=torch.float64, device=self.device)
        record_offsets: list = []
        for chunk in self._chunks:
            offsets, cursor = [], 0
            for index in range(chunk.start, chunk.stop):
                numel = self.numels[index]
                shape = self.source_shapes[index]
                chunk.views.append(self._work[cursor:cursor + numel].view(shape))
                offsets.append(cursor)
                record_offsets.append(chunk.base_offset + cursor)
                cursor += numel
            chunk.bounds = torch.tensor(offsets + [cursor], dtype=torch.int64, device=self.device)
        self._record_offsets = torch.tensor(
            record_offsets, dtype=torch.int64, device=self.device
        )
        self._record_tile_base = torch.tensor(
            [record.tile_base for record in self.layout.records],
            dtype=torch.int64, device=self.device,
        )
        self._record_tile_end = torch.tensor(
            [record.tile_base + record.tile_count for record in self.layout.records],
            dtype=torch.int64, device=self.device,
        )
        self._record_columns = torch.tensor(
            [record.local_shape[1] for record in self.layout.records],
            dtype=torch.int64, device=self.device,
        )
        self._record_global_offsets = torch.tensor(
            [record.global_offset for record in self.layout.records],
            dtype=torch.int64, device=self.device,
        ).reshape(-1, RANK)
        self._record_tile_origins = torch.tensor(
            [record.tile_origin for record in self.layout.records],
            dtype=torch.int64, device=self.device,
        ).reshape(-1, RANK)
        self._record_tile_columns = torch.tensor(
            [record.tile_grid[1] for record in self.layout.records],
            dtype=torch.int64, device=self.device,
        )
        if self.device.type == 'cuda':
            from .gpu_tile_group import CudaTileGrouper

            self._cuda_group = CudaTileGrouper(self)
        else:
            self._tile_counts = torch.zeros(
                self.layout.total_tiles, dtype=torch.int64, device=self.device,
            )
            self._tile_one = torch.ones(1, dtype=torch.int64, device=self.device)

    def registered_arenas(self) -> tuple:
        '''GPU buffers publication reads from; register them once, up front.'''

        self._prepare()
        arenas = [
            self._baseline, self._nnz, self._tile_offsets,
            self._coord, self._value, self._dense,
        ]
        grouped = getattr(self, '_grouped', None)
        if grouped is not None:
            arenas.append(grouped)
        return tuple(arenas)

    def publish_arenas(self, kind: str) -> tuple:
        '''The live buffers of one publish arena, for registration bookkeeping.'''

        self._prepare()
        if kind == 'coord':
            return (self._coord, self._value)
        if kind == 'dense':
            return (self._dense,)
        raise ValueError(f'unknown publish arena {kind!r}')

    def grow_publish_arena(self, kind: str, required: int) -> tuple:
        '''Resize one publish arena after an overflow; return the buffers to register.

        Growth happens before anything is published, so a generation is either
        encoded into arenas that fit it or not encoded at all.  The new capacity
        covers what this generation actually needed with headroom and is kept for
        every later generation, so a workload with a larger delta pays for the
        resize once instead of republishing its whole rank on every update.

        Returns an empty tuple when the arena already covers the whole shard and
        cannot grow further: the caller treats that as the real error case.
        '''

        self._prepare()
        ceiling = self.total_elements
        if kind == 'coord':
            capacity = min(max(2 * self._coord_capacity, required + (required >> 2) + 1), ceiling)
            if capacity <= self._coord_capacity:
                return ()
            self._coord_capacity = capacity
            with registerable_allocations(self.device):
                self._coord = torch.empty(capacity, dtype=COORD_DTYPE, device=self.device)
                self._value = torch.empty(capacity, dtype=self.dtype, device=self.device)
            self._raw_coord = torch.empty_like(self._coord)
            self._raw_value = torch.empty_like(self._value)
            if self.device.type == 'cuda':
                from .gpu_tile_group import CudaTileGrouper

                self._cuda_group = CudaTileGrouper(self)
            return (self._coord, self._value)
        if kind == 'dense':
            capacity = min(max(2 * self._dense_capacity, required + (required >> 2) + 1), ceiling)
            if capacity <= self._dense_capacity:
                return ()
            self._dense_capacity = capacity
            with registerable_allocations(self.device):
                self._dense = torch.empty(capacity, dtype=self.dtype, device=self.device)
            return (self._dense,)
        raise ValueError(f'unknown publish arena {kind!r}')

    def store_baseline(self, currents: Sequence[torch.Tensor]) -> None:
        '''Pack current shards into the baseline arena in one fused pass.'''

        self._prepare()
        if len(currents) != self.count:
            raise ValueError('shard inventory changed since the encoder was built')
        for chunk in self._chunks:
            torch._foreach_copy_(chunk.views, list(currents[chunk.start:chunk.stop]))
            self._baseline[chunk.base_offset:chunk.base_offset + chunk.numel].copy_(
                self._work[:chunk.numel]
            )

    def advance_baseline(self, currents: Sequence[torch.Tensor], dense_records: Sequence[int]) -> None:
        '''Fold the published values into the device baseline in place.

        The baseline differs from the previous generation only where a record
        changed, so advancing it overwrites just the published coordinates.
        Keeping both sides on the device removes the per-generation D2H scatter
        and leaves the baseline ready for the next compare without a round trip.
        Records that went down the dense path are absent from the sparse stream,
        so they are refreshed straight from the shard.
        '''

        counts = self._nnz.to(torch.int64)
        total = int(counts.sum().item())
        if total:
            positions = self._record_offsets.repeat_interleave(
                counts, output_size=total
            )
            positions += self._coord[:total].to(torch.int64)
            # Published values are the shard's current values, so the baseline
            # advances by overwriting exactly those positions.  Each element
            # appears at most once in the stream, which index_copy_ requires.
            self._baseline.index_copy_(0, positions, self._value[:total])
        for position in dense_records:
            numel = self.numels[position]
            start = int(self._record_offsets[position].item())
            self._baseline[start:start + numel].copy_(currents[position].reshape(-1))

    def mark_full_sync(self) -> None:
        '''Drop stale per-record counts after a whole-shard dense publish.

        store_baseline already replaced the baseline. A later baseline advance
        must not replay the previous generation coordinates on that image.
        '''

        self._prepare()
        self._nnz.zero_()

    def changed_count(self, currents: Sequence[torch.Tensor]) -> int:
        '''Count BF16-bitwise changes in this rank's shards without publishing.'''

        self._prepare()
        if len(currents) != self.count:
            raise ValueError('shard inventory changed since the encoder was built')
        changed = torch.zeros((), dtype=torch.int64, device=self.device)
        for chunk in self._chunks:
            start, stop = chunk.start, chunk.stop
            torch._foreach_copy_(chunk.views, list(currents[start:stop]))
            work = self._work[:chunk.numel]
            base = self._baseline[chunk.base_offset:chunk.base_offset + chunk.numel]
            changed += torch.count_nonzero(torch.ne(work, base))
        return int(changed.item())

    def record_table(self) -> dict:
        '''Columnar static geometry, published once so readers cache a skeleton.'''

        if self._table is None:
            self._table = self.layout.to_dict()
            self._digest = static_digest(self._table)
        return self._table

    @property
    def digest(self) -> str:
        self.record_table()
        return str(self._digest)

    def dense_promotion_ratio(self) -> float:
        '''Change fraction at which a dense record is no larger than its COO.

        Each changed element publishes an int32 coordinate plus the value. A
        dense record publishes every element. The cluster route has already
        selected this generation, so a record stays in the COO stream until
        the dense image would be smaller.
        '''

        value_bytes = int(torch.empty((), dtype=self.dtype).element_size())
        coord_bytes = int(torch.empty((), dtype=COORD_DTYPE).element_size())
        return value_bytes / float(value_bytes + coord_bytes)

    # ------------------------------------------------------------------ encode

    def encode(
        self,
        currents: Sequence[torch.Tensor],
        sparsity_ratio_threshold: float = 0.002,
        threshold: float = 0.0,
    ) -> EncodeResult:
        '''Diff every shard against the packed baseline, emit flat COO of the new values.'''

        began = time.perf_counter()
        self._prepare()
        if len(currents) != self.count:
            raise ValueError('shard inventory changed since the encoder was built')
        device = self.device
        inverse_ratio = 1.0 / max(sparsity_ratio_threshold, 1e-9)
        changed = torch.zeros(self.count, dtype=torch.int64, device=device)
        published = torch.zeros(self.count, dtype=torch.int64, device=device)
        dense_parts: list = []
        coord_locals: list = []
        coord_values: list = []
        coord_total = 0

        for chunk in self._chunks:
            start, stop = chunk.start, chunk.stop
            torch._foreach_copy_(chunk.views, list(currents[start:stop]))
            work = self._work[:chunk.numel]
            base = self._baseline[chunk.base_offset:chunk.base_offset + chunk.numel]
            delta = self._delta[:chunk.numel]
            mask = self._mask[:chunk.numel]
            if threshold > 0.0:
                torch.sub(work, base, out=delta)
                torch.gt(delta.abs(), threshold, out=mask)
            else:
                # The common path compares the published dtype bits directly.
                # It avoids materialising a difference tensor for every chunk.
                torch.ne(work, base, out=mask)
            index = mask.nonzero().view(-1)
            if index.numel() == 0:
                continue
            record_ids = torch.searchsorted(chunk.bounds[1:], index, right=True)
            local = index - chunk.bounds[:-1].index_select(0, record_ids)
            # The wire carries the post-update value, not the delta: the reader
            # overwrites instead of accumulating, so the transfer cannot change
            # the number the trainer produced.
            values = work.index_select(0, index)
            # scatter instead of bincount: bincount reads the maximum back to the
            # host, and a chunk already pays one unavoidable sync in nonzero.
            counts = torch.zeros(stop - start, dtype=torch.int64, device=device)
            counts.scatter_add_(0, record_ids, torch.ones_like(record_ids))
            changed[start:stop] = counts
            # Fail closed on the selected elements only, so the check costs nnz
            # instead of a full arena pass: a value that is not finite sends its
            # whole record down the dense path.  There is no reconstruction check
            # left to run: the published value is the shard's own bits, so a
            # target-dtype round trip cannot lose the update.
            broken = torch.logical_not(torch.isfinite(values))
            acceptable = counts.to(torch.float64) * inverse_ratio < self._numel_tensor[start:stop]
            # Reduce the element verdicts onto their record on the GPU: no nonzero
            # and no host round trip to find out whether a record was rejected.
            rejected = torch.zeros(stop - start, dtype=torch.int8, device=device)
            rejected.scatter_reduce_(
                0, record_ids, broken.to(torch.int8), reduce='amax', include_self=False
            )
            acceptable &= rejected == 0
            sparse = acceptable & (counts > 0)
            published[start:stop] = counts * sparse.to(torch.int64)
            rejected_records = torch.logical_not(acceptable) & (counts > 0)
            dense_local = rejected_records.nonzero().view(-1)
            if dense_local.numel():
                keep = sparse.index_select(0, record_ids).nonzero().view(-1)
                local = local.index_select(0, keep)
                values = values.index_select(0, keep)
                dense_parts.append(dense_local + start)
            count = int(local.numel())
            if count:
                # The next chunk reuses the work buffer. Hold this chunk's
                # sparse values until the generation-wide capacity check.
                coord_locals.append(local.clone())
                coord_values.append(values.clone())
                coord_total += count

        dense_index = (
            torch.cat(dense_parts)
            if dense_parts
            else torch.zeros(0, dtype=torch.int64, device=device)
        )
        # The overflow used to be raised at the first chunk that did not fit,
        # so four growths walked only part of the shard and the last grown
        # arena was never encoded. Report the whole generation instead.
        dense_required = 0
        if dense_index.numel():
            dense_required = int(self._numel_tensor.index_select(0, dense_index).sum().item())
        if dense_required > self._dense_capacity:
            raise SparseCapacityError(
                f'dense records need {dense_required} elements, '
                f'arena holds {self._dense_capacity}',
                kind='dense',
                required=dense_required,
                capacity=self._dense_capacity,
            )
        if coord_total > self._coord_capacity:
            raise SparseCapacityError(
                f'sparse coordinate stream needs {coord_total} elements, '
                f'arena holds {self._coord_capacity}',
                kind='coord',
                required=coord_total,
                capacity=self._coord_capacity,
            )
        dense_cursor = self._pack_dense(dense_index, currents, 0) if dense_required else 0
        coord_cursor = coord_total
        if coord_total:
            self._raw_coord[:coord_total].copy_(torch.cat(coord_locals))
            self._raw_value[:coord_total].copy_(torch.cat(coord_values))
        dense_mask = torch.zeros(self.count, dtype=torch.bool, device=device)
        dense_mask.index_fill_(0, dense_index, True)
        self._nnz.copy_(published)
        self._group_tensor_coo(published, coord_cursor)
        summary = torch.stack(
            [changed.sum(), (published > 0).sum(), dense_mask.sum(), (changed == 0).sum()]
        ).tolist()
        members = {RECORD_NNZ_MEMBER: self._nnz}
        if coord_cursor:
            members[TILE_OFFSETS_MEMBER] = self._tile_offsets
            members[COORD_MEMBER] = self._coord[:coord_cursor]
            members[VALUE_MEMBER] = self._value[:coord_cursor]
        members.update(self._dense_member(self._dense, dense_cursor))
        counters = {
            'record_count': self.count,
            'changed_elements': int(summary[0]),
            'total_elements': self.total_elements,
            'sparse_count': int(summary[1]),
            'dense_count': int(summary[2]),
            'unchanged_count': int(summary[3]),
            'coord_elements': coord_cursor,
            'tile_count': self.layout.total_tiles,
            'tile_index_bytes': (
                self._tile_offsets.numel() * self._tile_offsets.element_size()
                if coord_cursor else 0
            ),
        }
        return EncodeResult(
            members=members,
            dense_records=tuple(dense_index.tolist()),
            counters=counters,
            encode_seconds=time.perf_counter() - began,
        )

    def _group_tensor_coo(self, published: torch.Tensor, total: int) -> None:
        '''Reorder the sparse stream into canonical 2-D tiles and build offsets.'''

        if self._cuda_group is not None:
            if total >= 2 ** 31:
                raise SparseCapacityError(
                    'sparse coordinate stream exceeds int32 tile offsets',
                    kind='coord', required=total, capacity=self._coord_capacity,
                )
            self._cuda_group.group(published, total)
            return
        self._tile_offsets.zero_()
        if total == 0:
            return
        if total >= 2 ** 31:
            raise SparseCapacityError(
                'sparse coordinate stream exceeds int32 tile offsets',
                kind='coord', required=total, capacity=self._coord_capacity,
            )
        counts = published.to(torch.int64)
        records = torch.repeat_interleave(
            torch.arange(self.count, dtype=torch.int64, device=self.device),
            counts, output_size=total,
        )
        local = self._raw_coord[:total].to(torch.int64)
        columns = self._record_columns.index_select(0, records)
        local_row = torch.div(local, columns, rounding_mode='floor')
        local_column = local - local_row * columns
        global_offsets = self._record_global_offsets.index_select(0, records)
        origins = self._record_tile_origins.index_select(0, records)
        tile_rows, tile_columns = self.layout.tile_shape
        tile_row = torch.div(
            local_row + global_offsets.select(1, 0), tile_rows, rounding_mode='floor'
        ) - origins.select(1, 0)
        tile_column = torch.div(
            local_column + global_offsets.select(1, 1), tile_columns, rounding_mode='floor'
        ) - origins.select(1, 1)
        tile_ids = (
            self._record_tile_base.index_select(0, records)
            + tile_row * self._record_tile_columns.index_select(0, records)
            + tile_column
        )
        order = torch.argsort(tile_ids, stable=False)
        sorted_coord = self._raw_coord[:total].index_select(0, order)
        sorted_value = _bitwise_view(self._raw_value[:total]).index_select(0, order)
        self._coord[:total].copy_(sorted_coord)
        _bitwise_view(self._value[:total]).copy_(sorted_value)
        tile_counts = self._tile_counts.zero_()
        tile_counts.scatter_add_(0, tile_ids, self._tile_one.expand(total))
        self._tile_offsets[1:].copy_(
            torch.cumsum(tile_counts, 0).to(TILE_OFFSET_DTYPE)
        )

    def regroup_dense(self, packed, record_ids, tp: int):
        # Repack full-width row-parallel records into one contiguous block per
        # infer TP rank. The baseline stays row-major. Only the published dense
        # buffer is rewritten, and only for records that still hold every column.
        from .column_group import can_regroup, regroup_flat

        element_count = int(packed.numel())
        identities = [int(record) for record in record_ids]
        if element_count <= 0 or tp <= 1 or not identities:
            return self._dense_member(packed, element_count), ()
        records = []
        for record in identities:
            shape = tuple(int(v) for v in self.source_shapes[record])
            numel = 1
            for value in shape:
                numel *= value
            if len(shape) == 2:
                rows, cols = shape
                group = can_regroup(
                    self.names[record], rows, cols, numel, int(tp),
                    self.global_shapes[record], self.unpadded_offsets[record],
                )
            else:
                rows, cols, group = numel, 1, False
            records.append((self.names[record], rows, cols, numel, group))
        if not any(record[-1] for record in records):
            return self._dense_member(packed, element_count), ()
        grouped_now = getattr(self, '_grouped', None)
        if (
            grouped_now is None
            or grouped_now.numel() < element_count
            or grouped_now.dtype != packed.dtype
            or grouped_now.device != packed.device
        ):
            with registerable_allocations(self.device):
                self._grouped = torch.empty(
                    element_count, dtype=packed.dtype, device=packed.device
                )
        grouped, positions = regroup_flat(
            packed, records, int(tp), self._grouped[:element_count]
        )
        ids = tuple(identities[index] for index in positions)
        return self._dense_member(grouped, element_count), ids

    def full_members(self) -> dict:
        '''Publish the packed baseline arena as one dense member.'''

        self._prepare()
        return self._dense_member(self._baseline, self.total_elements)

    def _pack_dense(self, positions: torch.Tensor, currents, cursor: int) -> int:
        '''Pack whole dense records into the publish arena in one fused copy.'''

        positions = positions.tolist()
        required = cursor + sum(self.numels[position] for position in positions)
        views, sources = [], []
        for position in positions:
            numel = self.numels[position]
            views.append(self._dense[cursor:cursor + numel])
            sources.append(currents[position].reshape(-1))
            cursor += numel
        if views:
            torch._foreach_copy_(views, sources)
        return cursor

    @staticmethod
    def _dense_member(arena: torch.Tensor, element_count: int) -> dict:
        '''Expose a packed arena as one member without copying it.

        Mooncake chunks the payload itself, so publication stays one batched
        zero-copy PUT while the reader range-reads only the rows it needs.
        '''

        if element_count <= 0:
            return {}
        return {DENSE_MEMBER: arena[:element_count]}


# ----------------------------------------------------------------- reader side

_PLAN_COLUMNS = (
    'physical_index', 'row_lo', 'row_hi', 'col_lo', 'col_hi',
    'base', 'stride', 'rec_row_off', 'rec_col_off', 'rec_stride',
)


class SparseApplyPlan:
    '''Torch execution adapter for a Mooncake tiled-COO placement plan.'''

    def __init__(self, digest: str, physical: tuple,
                 columns: Optional[Mapping[str, torch.Tensor]],
                 mooncake_plan, target_indices: Mapping[str, int],
                 dense_only: bool = False) -> None:
        self.digest = digest
        self.physical = physical
        self.mooncake_plan = mooncake_plan
        self.target_indices = dict(target_indices)
        self._cache_offset_positions()
        if dense_only:
            # A full-sync bootstrap publishes only the dense member. Its plan is
            # used for bind_dense() and record metadata; no sparse decoder runs.
            self.index_gather_indices = np.empty(0, dtype=np.intp)
            self.index_gather_indices.setflags(write=False)
            self.index_offsets = np.empty(0, dtype=np.int32)
            self.record_count = 0
            self.static_run_count = 0
            self._dynamic_host = None
            self._dynamic = None
            self.coord_count = None
            self.stream_offset = None
            self._upload_done = None
            self.host_counts = None
            self.payload_ranges = ()
            self.entry_count = 0
            return
        # Only geometry is cached. Fresh directory reads overwrite every selected
        # endpoint before binding; no values/distribution survive a generation.
        self.index_gather_indices = np.asarray(mooncake_plan.offset_gather_indices, dtype=np.intp)
        self.index_gather_indices.setflags(write=False)
        self.index_offsets = np.empty(len(mooncake_plan.offset_indices), dtype=np.int32)
        assert columns is not None
        for name in _PLAN_COLUMNS:
            setattr(self, name, columns[name])
        self.record_count = int(columns['physical_index'].numel())
        self.static_run_count = self.record_count
        device = columns['physical_index'].device
        self._dynamic_host = torch.zeros(
            (2, self.record_count), dtype=torch.int64, pin_memory=device.type == 'cuda',
        )
        self._dynamic = self._dynamic_host.to(device)
        self.coord_count, self.stream_offset = self._dynamic.unbind(0)
        self._upload_done = None
        self.host_counts = self._dynamic_host[0].numpy()
        self.payload_ranges: tuple = ()
        self.entry_count = 0

    def _cache_offset_positions(self) -> None:
        '''Keep endpoint positions of the compact index buffer as arrays.'''

        self._offset_first_positions = None
        self._offset_last_positions = None
        self._offset_value_count = None
        positions = getattr(self.mooncake_plan, '_offset_positions', None)
        offset_indices = getattr(self.mooncake_plan, 'offset_indices', None)
        if positions is None or offset_indices is None:
            return
        count = len(positions)
        value_count = len(offset_indices)
        if count:
            try:
                positions = np.asarray(positions)
            except (OverflowError, TypeError, ValueError):
                return
        else:
            positions = np.empty((0, 2), dtype=np.int64)
        if positions.shape != (count, 2) or positions.dtype.kind not in 'iu':
            return
        if count:
            low, high = int(positions.min()), int(positions.max())
            if low < np.iinfo(np.intp).min or high > np.iinfo(np.intp).max:
                return
        positions = positions.astype(np.intp, copy=False)
        if count and (
            low < 0
            or high >= value_count
            or np.any(positions[:, 0] > positions[:, 1])
        ):
            # Let Mooncake handle malformed or unfamiliar private geometry.
            return
        first_positions = np.ascontiguousarray(positions[:, 0])
        last_positions = np.ascontiguousarray(positions[:, 1])
        first_positions.setflags(write=False)
        last_positions.setflags(write=False)
        self._offset_first_positions = first_positions
        self._offset_last_positions = last_positions
        self._offset_value_count = value_count

    def bind_offsets(self, values):
        '''Bind compacted tile offsets without per-run Python iteration.

        Mooncake owns the plan and remains the fallback for unexpected inputs
        and the oracle for the static tiled-COO semantics.  Sparse index reads
        use the cached endpoint positions and vectorized lengths/runs here.
        '''

        first_positions = getattr(self, '_offset_first_positions', None)
        last_positions = getattr(self, '_offset_last_positions', None)
        value_count = getattr(self, '_offset_value_count', None)
        if (
            first_positions is None
            or last_positions is None
            or value_count is None
            or type(values) is not np.ndarray
            or values.ndim != 1
            or values.dtype.kind != 'i'
        ):
            if isinstance(values, np.ndarray):
                values = values.tolist()
            return self.mooncake_plan.bind_offsets(values)
        if len(values) != value_count:
            raise ValueError(
                'tile offset value count differs from the planned compact index buffer'
            )
        if np.any(values < 0):
            raise ValueError('tile offsets must be non-negative integers')
        if values.size > 1 and np.any(values[1:] < values[:-1]):
            raise ValueError('tile offsets are not monotonic')

        if values.size and first_positions.size and (
            int(values[-1]) * first_positions.size
            > np.iinfo(np.int64).max
        ):
            return self.mooncake_plan.bind_offsets(values.tolist())
        first = values[first_positions]
        last = values[last_positions]
        counts = last - first
        ends = np.cumsum(counts, dtype=np.int64)
        starts = ends - counts
        compact_entries = np.where(counts != 0, starts, 0)
        entry_count = int(ends[-1]) if ends.size else 0

        from mooncake.reshard.weight.tiled_coo import (
            BoundTiledCOOReadPlan,
            TiledCOOPayloadRange,
        )

        payload_ranges = ()
        present = np.flatnonzero(counts != 0)
        if present.size:
            sources = first[present]
            lengths = counts[present]
            destinations = starts[present]
            new_range = np.empty(sources.size, dtype=np.bool_)
            new_range[0] = True
            if sources.size > 1:
                # Zero-count runs are absent above, so they cannot break a
                # pending contiguous payload interval.
                new_range[1:] = (
                    sources[1:] != sources[:-1] + lengths[:-1]
                )
            begins = np.flatnonzero(new_range)
            payload_ranges = tuple(
                TiledCOOPayloadRange(int(source), int(count), int(destination))
                for source, count, destination in zip(
                    sources[begins].tolist(),
                    np.add.reduceat(lengths, begins).tolist(),
                    destinations[begins].tolist(),
                )
            )
        return BoundTiledCOOReadPlan(
            self.mooncake_plan,
            tuple(counts.tolist()),
            tuple(compact_entries.tolist()),
            payload_ranges,
            entry_count,
        )

    def fast_full_dense_fragments(self, itemsize: int):
        """Build full-sync dense spans without temporary dataclasses or sorting.

        The direct path coalesces compatible spans after mapping them to the
        target views, so rebuilding and sorting the same adjacency list here is
        redundant.  Fall back to Mooncake's bind_dense for any unexpected plan.
        """

        if type(itemsize) is not int or itemsize <= 0:
            return None
        mooncake_plan = self.mooncake_plan
        geometry = getattr(mooncake_plan, '_dense_geometry', None)
        record_numels = getattr(mooncake_plan, 'record_numels', None)
        if geometry is None or record_numels is None or len(geometry) != len(record_numels):
            return None
        target_indices = self.target_indices
        fragments = []
        base = 0
        for record_index, pieces in enumerate(geometry):
            for piece in pieces:
                view_id = target_indices.get(piece.target_fragment_id)
                if view_id is None:
                    return None
                fragments.append((
                    (base + piece.source_row_offset) * itemsize,
                    piece.row_count * piece.source_row_elements * itemsize,
                    piece.row_count,
                    piece.source_row_elements,
                    view_id,
                    piece.target_row_offset,
                    piece.target_column_offset,
                    piece.source_column_offset,
                    piece.column_count,
                ))
            base += record_numels[record_index]
        return fragments

    @property
    def empty(self) -> bool:
        return self.static_run_count == 0

    def bind(self, bound_plan) -> 'SparseApplyPlan':
        '''Bind generation counts on the CPU; upload on the applying CUDA stream.'''

        if (bound_plan.read_plan is not self.mooncake_plan
                or len(bound_plan.counts) != self.record_count
                or len(bound_plan.compact_entries) != self.record_count):
            raise ValueError('dynamic columns do not belong to this static apply plan')
        # NumPy performs checked integer conversion before touching the pinned
        # upload source. No per-run Python stores or zero-fill are needed.
        columns = np.asarray(
            (bound_plan.counts, bound_plan.compact_entries), dtype=np.int64
        ).reshape(2, self.record_count)
        if self._upload_done is not None:
            self._upload_done.synchronize()
        np.copyto(self._dynamic_host.numpy(), columns)
        self.payload_ranges = bound_plan.payload_ranges
        self.entry_count = bound_plan.entry_count
        return self

    def prepare_apply(self) -> None:
        '''Keep the pinned upload and decode on the same explicit consumer stream.'''

        if self._dynamic is not self._dynamic_host:
            stream = torch.cuda.current_stream(self._dynamic.device)
            self._dynamic.copy_(self._dynamic_host, non_blocking=True)
            if self._upload_done is None:
                self._upload_done = torch.cuda.Event()
            self._upload_done.record(stream)


def prepare_sparse_apply_targets(view_columns: Mapping[str, Any]) -> tuple:
    '''Build the immutable vLLM placement targets reused by every writer plan.'''

    from mooncake.reshard.weight import ParallelRank, PlacementFragment

    targets = []
    target_indices = {}
    for index, (name, offset, shape, itemsize) in enumerate(
        view_columns['descriptors']
    ):
        target = PlacementFragment(
            name,
            offset,
            shape,
            _product(shape) * itemsize,
            ParallelRank(),
        )
        targets.append(target)
        target_indices[target.placement_fragment_id] = index
    return tuple(targets), target_indices


def _fast_tiled_coo_layout(table: Mapping[str, Any]):
    '''Build the validated Mooncake tiled layout without dataclass re-validation.

    The writer publishes a table it already built through TiledCOOLayout and
    readers pin it by static_digest.  Keep a strict lightweight validation and
    fall back to Mooncake's own parser whenever anything is unexpected.
    '''

    from mooncake.reshard.weight.tiled_coo import TiledCOOLayout, TiledCOORecord

    tile_shape = table.get('tile_shape')
    names = table.get('names')
    shapes = table.get('shapes')
    offsets = table.get('offsets')
    if (
        type(tile_shape) not in (list, tuple)
        or len(tile_shape) != 2
        or type(names) not in (list, tuple)
        or not names
        or type(shapes) not in (list, tuple)
        or type(offsets) not in (list, tuple)
    ):
        return TiledCOOLayout.from_dict(table)
    tile_rows, tile_cols = tile_shape
    count = len(names)
    if (
        type(tile_rows) is not int
        or type(tile_cols) is not int
        or tile_rows < 1
        or tile_cols < 1
        or len(shapes) != count * 2
        or len(offsets) != count * 2
    ):
        return TiledCOOLayout.from_dict(table)
    records = [None] * count
    tile_base = 0
    for index in range(count):
        name = names[index]
        rows = shapes[2 * index]
        cols = shapes[2 * index + 1]
        row_offset = offsets[2 * index]
        col_offset = offsets[2 * index + 1]
        if (
            type(name) is not str
            or not name
            or type(rows) is not int
            or type(cols) is not int
            or rows < 1
            or cols < 1
            or type(row_offset) is not int
            or type(col_offset) is not int
            or row_offset < 0
            or col_offset < 0
        ):
            return TiledCOOLayout.from_dict(table)
        origin_rows = row_offset // tile_rows
        origin_cols = col_offset // tile_cols
        end_rows = (row_offset + rows + tile_rows - 1) // tile_rows
        end_cols = (col_offset + cols + tile_cols - 1) // tile_cols
        tile_rows_n = end_rows - origin_rows
        tile_cols_n = end_cols - origin_cols
        record = object.__new__(TiledCOORecord)
        record.__dict__.update(
            record_index=index,
            tensor_id=name,
            global_offset=(row_offset, col_offset),
            local_shape=(rows, cols),
            tile_origin=(origin_rows, origin_cols),
            tile_grid=(tile_rows_n, tile_cols_n),
            tile_base=tile_base,
        )
        records[index] = record
        tile_base += tile_rows_n * tile_cols_n
    layout = object.__new__(TiledCOOLayout)
    layout.__dict__.update(
        tile_shape=(tile_rows, tile_cols),
        records=tuple(records),
        total_tiles=tile_base,
    )
    return layout


def _fast_dense_read_plan(layout, targets):
    """Lower only the dense geometry needed by a full-sync bootstrap."""

    from mooncake.reshard.geometry import box_intersection
    from mooncake.reshard.weight import PlacementFragment
    from mooncake.reshard.weight.tiled_coo import (
        TiledCOOReadPlan, TiledCOOLayout, _TiledCOODenseGeometry,
    )

    if not isinstance(layout, TiledCOOLayout):
        return None
    normalized_targets = tuple(targets)
    if any(not isinstance(target, PlacementFragment) for target in normalized_targets):
        return None
    if any(
        len(target.global_offset) != 2 or len(target.local_shape) != 2
        for target in normalized_targets
    ):
        return None
    target_ids = [target.placement_fragment_id for target in normalized_targets]
    if len(target_ids) != len(set(target_ids)):
        return None
    targets_by_tensor: dict[str, list] = {}
    for target in normalized_targets:
        targets_by_tensor.setdefault(target.tensor_id, []).append(target)
    for tensor_targets in targets_by_tensor.values():
        tensor_targets.sort(key=lambda target: target.placement_fragment_id)
    dense_geometry = [[] for _record in layout.records]
    for record in layout.records:
        for target in targets_by_tensor.get(record.tensor_id, ()):
            intersection = box_intersection(
                record.global_offset,
                record.local_shape,
                target.global_offset,
                target.local_shape,
            )
            if intersection is None:
                continue
            lo, hi = intersection
            source_row_elements = record.local_shape[1]
            dense_geometry[record.record_index].append(
                _TiledCOODenseGeometry(
                    source_row_offset=(lo[0] - record.global_offset[0])
                    * source_row_elements,
                    row_count=hi[0] - lo[0],
                    source_row_elements=source_row_elements,
                    target_fragment_id=target.placement_fragment_id,
                    target_row_offset=lo[0] - target.global_offset[0],
                    target_column_offset=lo[1] - target.global_offset[1],
                    source_column_offset=lo[1] - record.global_offset[1],
                    column_count=hi[1] - lo[1],
                )
            )
    return TiledCOOReadPlan(
        (),
        (),
        (),
        (),
        0,
        tuple(
            record.local_shape[0] * record.local_shape[1]
            for record in layout.records
        ),
        tuple(tuple(items) for items in dense_geometry),
        (),
    )


def build_sparse_apply_plan(
    view_columns: Mapping[str, Any],
    table: Mapping[str, Any],
    digest: str,
    device,
    prepared_targets: Optional[tuple] = None,
    dense_only: bool = False,
) -> SparseApplyPlan:
    '''Adapt Mooncake's placement/tile plan to the reader's torch tensors.'''

    from mooncake.reshard.weight import TiledCOOLayout, plan_tiled_coo_read

    began = time.perf_counter()
    try:
        layout = _fast_tiled_coo_layout(table)
    except Exception:
        layout = TiledCOOLayout.from_dict(table)
    layout_seconds = time.perf_counter() - began
    began = time.perf_counter()
    if prepared_targets is None:
        targets, target_indices = prepare_sparse_apply_targets(view_columns)
    else:
        targets, target_indices = prepared_targets
    targets_seconds = time.perf_counter() - began
    began = time.perf_counter()
    mooncake_plan = None
    if dense_only:
        try:
            mooncake_plan = _fast_dense_read_plan(layout, targets)
        except Exception:
            mooncake_plan = None
    if mooncake_plan is None:
        mooncake_plan = plan_tiled_coo_read(layout, targets)
    read_plan_seconds = time.perf_counter() - began
    if dense_only:
        began = time.perf_counter()
        plan = SparseApplyPlan(
            digest,
            tuple(view_columns['physical']),
            None,
            mooncake_plan,
            target_indices,
            dense_only=True,
        )
        plan_init_seconds = time.perf_counter() - began
        began = time.perf_counter()
        plan.build_profile = {
            'layout': layout_seconds,
            'targets': targets_seconds,
            'read_plan': read_plan_seconds,
            'tensors': plan_init_seconds,
            'pairs': 0.0,
            'arrays': 0.0,
            'picks': 0.0,
            'plan_init': plan_init_seconds,
        }
        plan.record_names = tuple(record.tensor_id for record in layout.records)
        plan.record_shapes = tuple(
            tuple(int(v) for v in record.local_shape) for record in layout.records
        )
        plan.build_profile['record_meta'] = time.perf_counter() - began
        plan.build_profile['tensors'] += plan.build_profile['record_meta']
        return plan
    began = time.perf_counter()
    pairs = [(run.record, run.target) for run in mooncake_plan.tile_runs]
    pairs_seconds = time.perf_counter() - began
    began = time.perf_counter()
    run_count = len(pairs)
    packed = np.empty((run_count, 1 + 2 * RANK), dtype=np.int64)
    for index, (record, target) in enumerate(pairs):
        packed[index, 0] = target_indices[target.placement_fragment_id]
        packed[index, 1:1 + RANK] = record.global_offset
        packed[index, 1 + RANK:] = record.local_shape
    packed_device = torch.from_numpy(packed).to(device)
    view_id = packed_device[:, 0].contiguous()
    rec_offset = packed_device[:, 1:1 + RANK]
    rec_shape = packed_device[:, 1 + RANK:]
    arrays_seconds = time.perf_counter() - began

    def pick(key: str) -> torch.Tensor:
        return view_columns[key].index_select(0, view_id)

    began = time.perf_counter()
    columns: dict[str, torch.Tensor] = {
        'physical_index': pick('physical_index').to(torch.int32),
        'row_lo': pick('row_lo'),
        'row_hi': pick('row_hi'),
        'col_lo': pick('col_lo'),
        'col_hi': pick('col_hi'),
        'base': pick('base'),
        'stride': pick('stride'),
        'rec_row_off': rec_offset.select(1, 0),
        'rec_col_off': rec_offset.select(1, 1),
        'rec_stride': rec_shape.select(1, 1).clamp(min=1),
    }
    picks_seconds = time.perf_counter() - began
    began = time.perf_counter()
    plan = SparseApplyPlan(
        digest,
        tuple(view_columns['physical']),
        columns,
        mooncake_plan,
        target_indices,
    )
    plan_init_seconds = time.perf_counter() - began
    began = time.perf_counter()
    plan.build_profile = {
        'layout': layout_seconds,
        'targets': targets_seconds,
        'read_plan': read_plan_seconds,
        'tensors': pairs_seconds + arrays_seconds + picks_seconds + plan_init_seconds,
        'pairs': pairs_seconds,
        'arrays': arrays_seconds,
        'picks': picks_seconds,
        'plan_init': plan_init_seconds,
    }
    plan.record_names = tuple(record.tensor_id for record in layout.records)
    plan.record_shapes = tuple(tuple(int(v) for v in record.local_shape) for record in layout.records)
    plan.build_profile['record_meta'] = time.perf_counter() - began
    plan.build_profile['tensors'] += plan.build_profile['record_meta']
    return plan


def _chunk_bounds(counts: Sequence[int], budget: int) -> list:
    '''Split record ranges so no chunk materialises much more than budget coordinates.

    Record counts already come from Mooncake's CPU offset directory; no GPU
    reduction or device-to-host transfer is needed to determine chunk sizes.
    '''

    bounds, start, total = [], 0, 0
    for index, count in enumerate(counts):
        total += int(count)
        if total >= budget:
            bounds.append((start, index + 1, total))
            start, total = index + 1, 0
    if total:
        bounds.append((start, len(counts), total))
    return bounds


def _decode_chunk(plan: SparseApplyPlan, buffers: Mapping[str, torch.Tensor],
                  start: int, stop: int, total: int) -> Optional[tuple]:
    '''Decode one record range into (target slot, flat index, value) tensors.

    Coordinates are expanded, turned back into global row and column, clipped to
    the reader's box and mapped onto its physical parameters, all with tensor ops.
    '''

    coords = buffers[COORD_MEMBER]
    values = buffers[VALUE_MEMBER]
    device = coords.device
    counts = plan.coord_count[start:stop]
    if total == 0:
        return None
    rows = torch.arange(start, stop, dtype=torch.int64, device=device)
    record_ids = torch.repeat_interleave(rows, counts, output_size=total)
    compact_start = torch.cumsum(counts, 0) - counts
    positions = torch.arange(total, dtype=torch.int64, device=device) - torch.repeat_interleave(
        compact_start, counts, output_size=total
    )
    coord_index = plan.stream_offset[start:stop].index_select(0, record_ids - start) + positions
    local_flat = coords.index_select(0, coord_index).to(torch.int64)
    rec_stride = plan.rec_stride.index_select(0, record_ids)
    row_local = torch.div(local_flat, rec_stride, rounding_mode='floor')
    row = row_local + plan.rec_row_off.index_select(0, record_ids)
    col = local_flat - row_local * rec_stride + plan.rec_col_off.index_select(0, record_ids)
    row_lo = plan.row_lo.index_select(0, record_ids)
    row_hi = plan.row_hi.index_select(0, record_ids)
    col_lo = plan.col_lo.index_select(0, record_ids)
    col_hi = plan.col_hi.index_select(0, record_ids)
    selected = ((row >= row_lo) & (row < row_hi) & (col >= col_lo) & (col < col_hi)).nonzero().view(-1)
    if selected.numel() == 0:
        return None
    owners = record_ids.index_select(0, selected)
    flat = (
        plan.base.index_select(0, owners)
        + (row.index_select(0, selected) - row_lo.index_select(0, selected))
        * plan.stride.index_select(0, owners)
        + (col.index_select(0, selected) - col_lo.index_select(0, selected))
    )
    payload = _bitwise_view(values).index_select(
        0, coord_index.index_select(0, selected)
    ).view(values.dtype).reshape(-1)
    owner_ids = plan.physical_index.index_select(0, owners).to(torch.int64)
    return owner_ids, flat, payload


def apply_sparse_scatter_all(pairs: Sequence[tuple]) -> int:
    '''Copy every writer rank's changed weights into the physical vLLM parameters.

    Writer shards are disjoint, so each element receives exactly one value and the
    per-writer decodes can be concatenated: a generation costs one sort and one
    fused index_copy_ per touched parameter instead of one per parameter per writer.
    '''

    owners: list = []
    flats: list = []
    payloads: list = []
    physical: tuple = ()
    for plan, buffers in pairs:
        if plan.empty or plan.entry_count == 0:
            continue
        if buffers.get(COORD_MEMBER) is None or buffers.get(VALUE_MEMBER) is None:
            continue
        plan.prepare_apply()
        physical = physical or plan.physical
        for start, stop, total in _chunk_bounds(plan.host_counts, SCATTER_CHUNK_ELEMENTS):
            decoded = _decode_chunk(plan, buffers, start, stop, total)
            if decoded is not None:
                owners.append(decoded[0])
                flats.append(decoded[1])
                payloads.append(decoded[2])
    if not owners:
        return 0
    owner_ids = torch.cat(owners)
    order = torch.argsort(owner_ids, stable=True)
    sorted_ids = owner_ids.index_select(0, order)
    sorted_flat = torch.cat(flats).index_select(0, order)
    value_dtype = payloads[0].dtype
    sorted_values = torch.cat([_bitwise_view(value) for value in payloads]).index_select(0, order)
    unique_ids, group_sizes = torch.unique_consecutive(sorted_ids, return_counts=True)
    # One host transfer for both columns instead of one sync each.
    groups = torch.stack((unique_ids, group_sizes), dim=1).cpu().tolist()
    cursor = touched = 0
    for owner_id, size in groups:
        target = physical[int(owner_id)]
        if target.dtype != value_dtype:
            raise TypeError('sparse source and target dtypes must match for lossless transfer')
        _bitwise_view(target).index_copy_(
            0,
            sorted_flat[cursor:cursor + size],
            sorted_values[cursor:cursor + size],
        )
        cursor += size
        touched += 1
    return touched
