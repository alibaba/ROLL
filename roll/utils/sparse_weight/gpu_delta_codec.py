'''GPU delta codec.

Writer side runs one chunked vectorised pass over the rank-local FSDP shards
and emits three flat buffers -- a per-record nnz vector, record-local flat
indices and delta values -- straight into pre-registered GPU arenas.  A
generation is therefore a zero-copy batched Mooncake PUT with no host staging
and no per-record Python anywhere on the update path.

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

import time
from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

import torch

from .contracts import pack_record_mask, static_digest

COORD_DTYPE = torch.int32
NNZ_DTYPE = torch.int32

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
# Overflow raises SparseCapacityError so the writer republishes the generation
# in full instead of silently truncating a delta.
COORD_CAPACITY = 64 << 20
DENSE_CAPACITY = 32 << 20

RECORD_NNZ_MEMBER = 'record_nnz'
COORD_MEMBER = 'all_local_flat'
VALUE_MEMBER = 'all_values'
DENSE_MEMBER = 'dense'


class SparseCapacityError(RuntimeError):
    '''A generation did not fit the publish arenas; republish it in full.'''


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
    changed_mask: str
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
        self.numels: tuple = tuple(int(spec.tensor.numel()) for spec in specs)
        # Arena views keep each shard's own rank so one fused foreach copy can
        # pack the whole chunk; published geometry is the padded rank-2 form.
        self.source_shapes: tuple = tuple(tuple(spec.tensor.shape) for spec in specs)
        self.dtype: torch.dtype = specs[0].tensor.dtype
        self.device: torch.device = specs[0].tensor.device
        self.count = len(self.names)
        self.total_elements = sum(self.numels)
        self.global_elements = sum(_product(spec.global_shape) for spec in specs)
        self._coord_capacity = int(coord_capacity)
        self._dense_capacity = int(dense_capacity)
        self._chunks = self._plan_chunks(chunk_elements)
        self._table: Optional[dict] = None
        self._digest: Optional[str] = None
        self._baseline: Optional[torch.Tensor] = None
        self._baseline_chunk: Optional[list] = None
        self._h2d = None
        self._loaded: tuple = ()
        self._compute_barrier = None
        self._work: Optional[torch.Tensor] = None
        self._delta: Optional[torch.Tensor] = None
        self._mask: Optional[torch.Tensor] = None
        self._nnz: Optional[torch.Tensor] = None
        self._coord: Optional[torch.Tensor] = None
        self._value: Optional[torch.Tensor] = None
        self._dense: Optional[torch.Tensor] = None
        self._numel_tensor: Optional[torch.Tensor] = None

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
        pin = torch.cuda.is_available() and self.device.type == 'cuda'
        # Two chunk buffers so the side stream can fetch the next chunk's
        # baseline while the compute stream is still diffing this one.
        self._baseline_chunk = [
            torch.empty(widest, dtype=self.dtype, device=self.device) for _ in range(2)
        ]
        if pin:
            self._h2d = torch.cuda.Stream()
            self._loaded = tuple(torch.cuda.Event() for _ in range(2))
            self._compute_barrier = torch.cuda.Event()
            self._compute_barrier.record()
        self._baseline = torch.empty(
            self.total_elements, dtype=self.dtype, device='cpu', pin_memory=pin
        )
        self._nnz = torch.zeros(self.count, dtype=NNZ_DTYPE, device=self.device)
        self._coord = torch.empty(self._coord_capacity, dtype=COORD_DTYPE, device=self.device)
        self._value = torch.empty(self._coord_capacity, dtype=self.dtype, device=self.device)
        self._dense = torch.empty(self._dense_capacity, dtype=self.dtype, device=self.device)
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
        self._record_offsets = torch.tensor(record_offsets, dtype=torch.int64)

    def registered_arenas(self) -> tuple:
        '''GPU buffers publication reads from; register them once, up front.'''

        self._prepare()
        return (self._baseline, self._nnz, self._coord, self._value, self._dense)

    def store_baseline(self, currents: Sequence[torch.Tensor]) -> None:
        '''Pack current shards into the baseline arena in one fused pass.'''

        self._prepare()
        if len(currents) != self.count:
            raise ValueError('shard inventory changed since the encoder was built')
        for chunk in self._chunks:
            torch._foreach_copy_(chunk.views, list(currents[chunk.start:chunk.stop]))
            self._baseline[chunk.base_offset:chunk.base_offset + chunk.numel].copy_(
                self._work[:chunk.numel], non_blocking=True
            )

    def advance_baseline(self, currents: Sequence[torch.Tensor], dense_records: Sequence[int]) -> None:
        '''Fold the published delta into the host baseline in place.

        The baseline differs from the previous generation only where the delta
        was non-zero, so advancing it is one small device-to-host copy of the
        published coordinate/value stream plus a host scatter.  That replaces
        re-packing the whole shard over PCIe, which at eight concurrent ranks
        is host-bandwidth bound and costs more than the delta computation
        itself.  Records that fell back to dense are absent from the sparse
        stream, so they are refreshed straight from the shard.
        '''

        counts = self._nnz.to('cpu').to(torch.int64)
        total = int(counts.sum())
        if total:
            positions = self._record_offsets.repeat_interleave(counts)
            positions += self._coord[:total].to('cpu').to(torch.int64)
            self._baseline.index_add_(0, positions, self._value[:total].to('cpu'))
        for position in dense_records:
            numel = self.numels[position]
            start = int(self._record_offsets[position])
            self._baseline[start:start + numel].copy_(currents[position].reshape(-1))

    def record_table(self) -> dict:
        '''Columnar static geometry, published once so readers cache a skeleton.'''

        if self._table is None:
            self._table = {
                'names': list(self.names),
                'shapes': [value for shape in self.shapes for value in shape],
                'offsets': [value for offset in self.global_offsets for value in offset],
            }
            self._digest = static_digest(self._table)
        return self._table

    @property
    def digest(self) -> str:
        self.record_table()
        return str(self._digest)

    def _prefetch(self, position: int) -> None:
        '''Stream one chunk's baseline in on a side stream, off the compute path.'''

        chunk = self._chunks[position]
        slot = position & 1
        target = self._baseline_chunk[slot][:chunk.numel]
        source = self._baseline[chunk.base_offset:chunk.base_offset + chunk.numel]
        if self._h2d is None:
            target.copy_(source)
            return
        # The barrier covers every chunk enqueued so far except the one about to
        # be computed, which is exactly the last reader of the buffer being refilled.
        self._compute_barrier.record()
        with torch.cuda.stream(self._h2d):
            self._h2d.wait_event(self._compute_barrier)
            target.copy_(source, non_blocking=True)
            self._loaded[slot].record(self._h2d)

    # ------------------------------------------------------------------ encode

    def encode(
        self,
        currents: Sequence[torch.Tensor],
        sparsity_ratio_threshold: float = 0.002,
        threshold: float = 0.0,
    ) -> EncodeResult:
        '''Delta every shard against the packed baseline and emit flat COO buffers.'''

        began = time.perf_counter()
        self._prepare()
        if len(currents) != self.count:
            raise ValueError('shard inventory changed since the encoder was built')
        device = self.device
        inverse_ratio = 1.0 / max(sparsity_ratio_threshold, 1e-9)
        changed = torch.zeros(self.count, dtype=torch.int64, device=device)
        published = torch.zeros(self.count, dtype=torch.int64, device=device)
        dense_parts: list = []
        coord_cursor = 0
        dense_cursor = 0

        last = len(self._chunks) - 1
        self._prefetch(0)
        for position, chunk in enumerate(self._chunks):
            start, stop = chunk.start, chunk.stop
            if position < last:
                self._prefetch(position + 1)
            if self._h2d is not None:
                torch.cuda.current_stream().wait_event(self._loaded[position & 1])
            torch._foreach_copy_(chunk.views, list(currents[start:stop]))
            work = self._work[:chunk.numel]
            base = self._baseline_chunk[position & 1][:chunk.numel]
            delta = self._delta[:chunk.numel]
            mask = self._mask[:chunk.numel]
            torch.sub(work, base, out=delta)
            if threshold > 0.0:
                torch.gt(delta.abs(), threshold, out=mask)
            else:
                torch.ne(delta, 0, out=mask)
            index = mask.nonzero().view(-1)
            if index.numel() == 0:
                continue
            record_ids = torch.searchsorted(chunk.bounds[1:], index, right=True)
            local = index - chunk.bounds[:-1].index_select(0, record_ids)
            values = delta.index_select(0, index)
            # scatter instead of bincount: bincount reads the maximum back to the
            # host, and a chunk already pays one unavoidable sync in nonzero.
            counts = torch.zeros(stop - start, dtype=torch.int64, device=device)
            counts.scatter_add_(0, record_ids, torch.ones_like(record_ids))
            changed[start:stop] = counts
            # Fail closed on the selected elements only, so both checks cost nnz
            # instead of a full arena pass: a delta that is not finite, or that
            # does not reconstruct the current value exactly in the target dtype,
            # sends its whole record down the dense path.
            broken = torch.logical_not(torch.isfinite(values))
            broken |= (base.index_select(0, index) + values) != work.index_select(0, index)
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
                dense_records = dense_local + start
                dense_parts.append(dense_records)
                dense_cursor = self._pack_dense(dense_records, currents, dense_cursor)
            count = int(local.numel())
            if count:
                if coord_cursor + count > self._coord_capacity:
                    raise SparseCapacityError(
                        f'sparse coordinate stream exceeds {self._coord_capacity} elements'
                    )
                self._coord[coord_cursor:coord_cursor + count].copy_(local)
                self._value[coord_cursor:coord_cursor + count].copy_(values)
                coord_cursor += count

        dense_index = (
            torch.cat(dense_parts)
            if dense_parts
            else torch.zeros(0, dtype=torch.int64, device=device)
        )
        dense_mask = torch.zeros(self.count, dtype=torch.bool, device=device)
        dense_mask.index_fill_(0, dense_index, True)
        self._nnz.copy_(published)
        summary = torch.stack(
            [changed.sum(), (published > 0).sum(), dense_mask.sum(), (changed == 0).sum()]
        ).tolist()
        changed_mask = pack_record_mask(changed > 0)
        members = {RECORD_NNZ_MEMBER: self._nnz}
        if coord_cursor:
            members[COORD_MEMBER] = self._coord[:coord_cursor]
            members[VALUE_MEMBER] = self._value[:coord_cursor]
        members.update(self._dense_member(self._dense, dense_cursor))
        counters = {
            'record_count': self.count,
            'changed_elements': int(summary[0]),
            'total_elements': self.global_elements,
            'sparse_count': int(summary[1]),
            'dense_count': int(summary[2]),
            'unchanged_count': int(summary[3]),
            'coord_elements': coord_cursor,
        }
        return EncodeResult(
            members=members,
            dense_records=tuple(dense_index.tolist()),
            counters=counters,
            changed_mask=changed_mask,
            encode_seconds=time.perf_counter() - began,
        )

    def full_members(self) -> dict:
        '''Publish the packed baseline arena as one dense member.'''

        self._prepare()
        return self._dense_member(self._baseline, self.total_elements)

    def _pack_dense(self, positions: torch.Tensor, currents, cursor: int) -> int:
        '''Pack whole dense records into the publish arena in one fused copy.'''

        views, sources = [], []
        for position in positions.tolist():
            numel = self.numels[position]
            if cursor + numel > self._dense_capacity:
                raise SparseCapacityError(
                    f'dense fallback exceeds {self._dense_capacity} elements'
                )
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
    'record_index', 'physical_index', 'row_lo', 'row_hi', 'col_lo', 'col_hi',
    'base', 'stride', 'rec_row_off', 'rec_col_off', 'rec_rows', 'rec_stride',
    'view_index',
)

# The static per-record columns the dense fragment builder needs, in one stack so
# a generation reads them back with a single host transfer.
DENSE_PLAN_COLUMNS = (
    'rec_rows', 'rec_stride', 'rec_row_off', 'rec_col_off',
    'row_lo', 'row_hi', 'col_lo', 'col_hi', 'view_index',
)


class ScatterPlan:
    '''Static record-to-target skeleton for one writer rank.

    Built once from the writer's published record table, then rebound every
    generation to the published nnz vector, which is the only record-axis data
    that changes.  Binding merges the owned records into contiguous coordinate
    stream runs, so one batched range read fetches exactly the bytes this
    reader's plan consumes.
    '''

    def __init__(self, digest: str, physical: tuple, columns: Mapping[str, torch.Tensor],
                 table_numel: torch.Tensor, table_dense_base: torch.Tensor) -> None:
        self.digest = digest
        self.physical = physical
        for name in _PLAN_COLUMNS:
            setattr(self, name, columns[name])
        self.record_count = int(columns['record_index'].numel())
        self.table_numel = table_numel
        self.table_dense_base = table_dense_base
        self.coord_count = columns['record_index'].new_zeros(0)
        self.stream_offset = columns['record_index'].new_zeros(0)
        self.runs = torch.zeros(0, 3, dtype=torch.int64)
        self.dense_columns = torch.stack([columns[name] for name in DENSE_PLAN_COLUMNS], dim=1)

    @property
    def empty(self) -> bool:
        return self.record_count == 0

    def bind(self, record_nnz: torch.Tensor) -> 'ScatterPlan':
        '''Attach this generation's stream layout with batched tensor ops only.'''

        counts = record_nnz.to(torch.int64)
        offsets = torch.cumsum(counts, 0) - counts
        index = self.record_index
        device = index.device
        self.coord_count = counts.index_select(0, index)
        stream_offsets = offsets.index_select(0, index)
        live = self.coord_count > 0
        if self.empty or not bool(live.any().item()):
            self.stream_offset = torch.zeros_like(stream_offsets)
            self.runs = torch.zeros(0, 3, dtype=torch.int64, device=device)
            return self
        previous = torch.full_like(index, -2)
        previous[1:] = index[:-1]
        previous_live = torch.zeros_like(live)
        previous_live[1:] = live[:-1]
        starts = live & ((index != previous + 1) | torch.logical_not(previous_live))
        run_id = torch.cumsum(starts, 0) - 1
        run_count = int(run_id.max().item()) + 1
        live_positions = live.nonzero().view(-1)
        live_runs = run_id.index_select(0, live_positions)
        live_first = stream_offsets.index_select(0, live_positions)
        live_last = live_first + self.coord_count.index_select(0, live_positions)
        run_first = torch.full((run_count,), 1 << 62, dtype=torch.int64, device=device)
        run_first.scatter_reduce_(0, live_runs, live_first, reduce='amin', include_self=False)
        run_last = torch.zeros(run_count, dtype=torch.int64, device=device)
        run_last.scatter_reduce_(0, live_runs, live_last, reduce='amax', include_self=False)
        sizes = (run_last - run_first).clamp(min=0)
        compact_base = torch.cumsum(sizes, 0) - sizes
        safe_run = run_id.clamp(min=0)
        self.stream_offset = (
            compact_base.index_select(0, safe_run)
            + stream_offsets
            - run_first.index_select(0, safe_run)
        )
        self.runs = torch.stack((run_first, run_last, compact_base), dim=1)
        return self


def blank_plan(digest: str, device, table_numel: torch.Tensor,
               table_dense_base: torch.Tensor) -> ScatterPlan:
    '''No-op plan for a writer rank that owns nothing on this reader.'''

    empty = torch.zeros(0, dtype=torch.int64, device=device)
    columns = {name: empty.clone() for name in _PLAN_COLUMNS}
    columns['physical_index'] = torch.zeros(0, dtype=torch.int32, device=device)
    return ScatterPlan(digest, (), columns, table_numel, table_dense_base)


def build_scatter_plan(view_columns: Mapping[str, Any], table: Mapping[str, Any],
                       digest: str, device) -> ScatterPlan:
    '''Resolve a writer's static record table against this reader's views.

    Only the name join runs in Python, one dict lookup per record; every box
    test, offset and stride is a batched tensor op over the whole inventory.
    '''

    names = table['names']
    shapes = torch.as_tensor(table['shapes'], dtype=torch.int64).view(-1, RANK).to(device)
    offsets = torch.as_tensor(table['offsets'], dtype=torch.int64).view(-1, RANK).to(device)
    table_numel = shapes.prod(dim=1)
    table_dense_base = torch.cumsum(table_numel, 0) - table_numel
    lookup = view_columns['index']
    view_ids = torch.tensor(
        [lookup.get(name, -1) for name in names], dtype=torch.int64, device=device
    )
    record_index = (view_ids >= 0).nonzero().view(-1)
    if record_index.numel() == 0:
        return blank_plan(digest, device, table_numel, table_dense_base)
    view_id = view_ids.index_select(0, record_index)
    rec_lo = offsets.index_select(0, record_index)
    rec_hi = rec_lo + shapes.index_select(0, record_index)
    view_lo = torch.stack((view_columns['row_lo'], view_columns['col_lo']), dim=1)
    view_hi = torch.stack((view_columns['row_hi'], view_columns['col_hi']), dim=1)
    lo = torch.maximum(rec_lo, view_lo.index_select(0, view_id))
    hi = torch.minimum(rec_hi, view_hi.index_select(0, view_id))
    kept = (lo < hi).all(dim=1).nonzero().view(-1)
    if kept.numel() == 0:
        return blank_plan(digest, device, table_numel, table_dense_base)
    record_index = record_index.index_select(0, kept)
    view_id = view_id.index_select(0, kept)
    rec_offset = offsets.index_select(0, record_index)
    rec_shape = shapes.index_select(0, record_index)

    def pick(key: str) -> torch.Tensor:
        return view_columns[key].index_select(0, view_id)

    columns = {
        'record_index': record_index,
        'physical_index': pick('physical_index').to(torch.int32),
        'view_index': view_id,
        'row_lo': pick('row_lo'),
        'row_hi': pick('row_hi'),
        'col_lo': pick('col_lo'),
        'col_hi': pick('col_hi'),
        'base': pick('base'),
        'stride': pick('stride'),
        'rec_row_off': rec_offset.select(1, 0),
        'rec_col_off': rec_offset.select(1, 1),
        'rec_rows': rec_shape.select(1, 0),
        'rec_stride': rec_shape.select(1, 1).clamp(min=1),
    }
    return ScatterPlan(digest, tuple(view_columns['physical']), columns,
                       table_numel, table_dense_base)


def _chunk_bounds(counts: torch.Tensor, budget: int) -> list:
    '''Split record ranges so no chunk materialises much more than budget coordinates.

    Records are never split across chunks, and the cut points come from one
    searchsorted over the prefix sums instead of a Python walk of every record.
    '''

    total = int(counts.sum().item())
    if total == 0:
        return []
    if total <= budget:
        return [(0, counts.numel())]
    prefix = torch.cumsum(counts, 0)
    marks = torch.arange(budget, total, budget, dtype=torch.int64, device=counts.device)
    bounds, start = [], 0
    for cut in torch.searchsorted(prefix, marks, side='left').tolist():
        stop = min(int(cut) + 1, counts.numel())
        if stop > start:
            bounds.append((start, stop))
            start = stop
    if start < counts.numel():
        bounds.append((start, counts.numel()))
    return bounds


def _decode_chunk(plan: ScatterPlan, buffers: Mapping[str, torch.Tensor],
                  start: int, stop: int) -> Optional[tuple]:
    '''Decode one record range into (target slot, flat index, value) tensors.

    Coordinates are expanded, turned back into global row and column, clipped to
    the reader's box and mapped onto its physical parameters, all with tensor ops.
    '''

    coords = buffers[COORD_MEMBER]
    values = buffers[VALUE_MEMBER]
    device = coords.device
    counts = plan.coord_count[start:stop]
    total = int(counts.sum().item())
    if total == 0:
        return None
    rows = torch.arange(start, stop, dtype=torch.int64, device=device)
    record_ids = torch.repeat_interleave(rows, counts)
    compact_start = torch.cumsum(counts, 0) - counts
    positions = torch.arange(total, dtype=torch.int64, device=device) - torch.repeat_interleave(
        compact_start, counts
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
    payload = values.index_select(0, coord_index.index_select(0, selected))
    owner_ids = plan.physical_index.index_select(0, owners).to(torch.int64)
    return owner_ids, flat, payload


def apply_sparse_scatter_all(pairs: Sequence[tuple]) -> int:
    '''Accumulate every writer rank's COO delta into the physical vLLM parameters.

    Writer shards are disjoint, so each element receives exactly one delta and the
    per-writer decodes can be concatenated: a generation costs one sort and one
    fused index_add_ per touched parameter instead of one per parameter per writer.
    '''

    owners: list = []
    flats: list = []
    payloads: list = []
    physical: tuple = ()
    for plan, buffers in pairs:
        if plan.empty or plan.runs.numel() == 0:
            continue
        if buffers.get(COORD_MEMBER) is None or buffers.get(VALUE_MEMBER) is None:
            continue
        physical = physical or plan.physical
        for start, stop in _chunk_bounds(plan.coord_count, SCATTER_CHUNK_ELEMENTS):
            decoded = _decode_chunk(plan, buffers, start, stop)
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
    sorted_values = torch.cat(payloads).index_select(0, order)
    unique_ids, group_sizes = torch.unique_consecutive(sorted_ids, return_counts=True)
    # One host transfer for both columns instead of one sync each.
    groups = torch.stack((unique_ids, group_sizes), dim=1).cpu().tolist()
    cursor = touched = 0
    for owner_id, size in groups:
        target = physical[int(owner_id)]
        target.view(-1).index_add_(
            0,
            sorted_flat[cursor:cursor + size],
            sorted_values[cursor:cursor + size].to(target.dtype),
        )
        cursor += size
        touched += 1
    return touched

