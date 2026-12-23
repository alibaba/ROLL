'''CUDA record-major scratch to registered tile-major publish arenas.

Only static geometry/workspaces are retained. Counts and tile positions are
rebuilt for each generation; tile-local order is deliberately unspecified.
Imported only when preparing a CUDA writer, never by the CPU encoder/reader.
'''

import torch
import triton
import triton.language as tl


@triton.jit
def _histogram_or_scatter(
    Coord, RawValue, RecordEnds, Columns, GlobalOffsets, TileOrigins,
    TileBases, TileColumns, TileCounts, TileOffsets, Cursors, OutCoord,
    OutRawValue, TILE_ROWS: tl.constexpr, TILE_COLUMNS: tl.constexpr,
    ITEM_BYTES: tl.constexpr, SCATTER: tl.constexpr, BLOCK: tl.constexpr,
):
    record = tl.program_id(0)
    begin = tl.load(RecordEnds + record - 1, mask=record > 0, other=0)
    end = tl.load(RecordEnds + record)
    columns = tl.maximum(tl.load(Columns + record), 1)
    row_offset = tl.load(GlobalOffsets + 2 * record)
    column_offset = tl.load(GlobalOffsets + 2 * record + 1)
    row_origin = tl.load(TileOrigins + 2 * record)
    column_origin = tl.load(TileOrigins + 2 * record + 1)
    tile_base = tl.load(TileBases + record)
    grid_columns = tl.load(TileColumns + record)
    lanes = tl.arange(0, BLOCK)
    cursor = begin
    while cursor < end:
        source = cursor + lanes
        active = source < end
        local = tl.load(Coord + source, mask=active, other=0).to(tl.int64)
        row = local // columns
        column = local - row * columns
        tile = (
            tile_base
            + ((row + row_offset) // TILE_ROWS - row_origin) * grid_columns
            + (column + column_offset) // TILE_COLUMNS - column_origin
        )
        if SCATTER:
            ordinal = tl.atomic_add(Cursors + tile, 1, mask=active)
            target = tl.load(TileOffsets + tile, mask=active, other=0).to(tl.int64)
            target += ordinal.to(tl.int64)
            tl.store(OutCoord + target, local.to(tl.int32), mask=active)
            byte = tl.arange(0, ITEM_BYTES)
            bits = tl.load(
                RawValue + source[:, None] * ITEM_BYTES + byte[None, :],
                mask=active[:, None], other=0,
            )
            tl.store(
                OutRawValue + target[:, None] * ITEM_BYTES + byte[None, :],
                bits, mask=active[:, None],
            )
        else:
            tl.atomic_add(TileCounts + tile, 1, mask=active)
        cursor += BLOCK


class CudaTileGrouper:
    '''One writer owns scratch/workspaces through its existing completion fence.'''

    def __init__(self, encoder):
        self.device = encoder.device
        self.count = encoder.count
        self.offsets = encoder._tile_offsets
        self.counts = torch.empty(encoder.layout.total_tiles, dtype=torch.int32,
                                  device=self.device)
        self.cursors = torch.empty_like(self.counts)
        self.record_ends = torch.empty(self.count, dtype=torch.int64, device=self.device)
        self.arguments = (
            encoder._raw_coord, encoder._raw_value.view(torch.uint8), self.record_ends,
            encoder._record_columns, encoder._record_global_offsets,
            encoder._record_tile_origins, encoder._record_tile_base,
            encoder._record_tile_columns, self.counts, self.offsets, self.cursors,
            encoder._coord, encoder._value.view(torch.uint8),
        )
        self.launch = dict(TILE_ROWS=encoder.layout.tile_shape[0],
                           TILE_COLUMNS=encoder.layout.tile_shape[1],
                           ITEM_BYTES=encoder.dtype.itemsize, BLOCK=128, num_warps=4)
        # Compile the static geometry/dtype kernel during baseline preparation.
        # warmup compiles only: no weights or generation data are read/written.
        with torch.cuda.device(self.device):
            for scatter in (False, True):
                _histogram_or_scatter.warmup(
                    *self.arguments, SCATTER=scatter, grid=(self.count,), **self.launch
                )

    def group(self, published, total):
        with torch.cuda.device(self.device):
            if not total:
                self.offsets.zero_()
                return
            self.counts.zero_()
            self.cursors.zero_()
            self.offsets[:1].zero_()
            torch.cumsum(published, 0, out=self.record_ends)
            _histogram_or_scatter[(self.count,)](
                *self.arguments, SCATTER=False, **self.launch
            )
            torch.cumsum(self.counts, 0, dtype=torch.int32, out=self.offsets[1:])
            _histogram_or_scatter[(self.count,)](
                *self.arguments, SCATTER=True, **self.launch
            )
