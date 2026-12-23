"""Column-group dense layout shared by the writer and the reader.

A full-width row-parallel weight is repacked once, into one contiguous column
block per inference TP rank. The reader range-reads only its own block. A
shard that does not hold every column stays in its original order, and the
writer publishes the record ids it actually regrouped.
"""

from __future__ import annotations

ROW_PARALLEL_SUFFIXES = (".down_proj.weight", ".o_proj.weight")


def infer_tensor_parallel(pipeline_config) -> int:
    actor = getattr(pipeline_config, "actor_infer", None)
    strategy = getattr(actor, "strategy_args", None)
    config = getattr(strategy, "strategy_config", None)
    value = None
    if isinstance(config, dict):
        value = config.get("tensor_parallel_size")
    elif config is not None:
        value = getattr(config, "tensor_parallel_size", None)
        if value is None and hasattr(config, "get"):
            value = config.get("tensor_parallel_size")
    try:
        tp = int(value or 1)
    except (TypeError, ValueError):
        return 1
    return tp if tp > 1 else 1


def is_column_grouped(name: str, columns: int, tp: int) -> bool:
    return (
        isinstance(name, str)
        and isinstance(columns, int)
        and isinstance(tp, int)
        and tp > 1
        and columns > 0
        and columns % tp == 0
        and name.endswith(ROW_PARALLEL_SUFFIXES)
    )


def can_regroup(name, rows, cols, numel, tp, global_shape, global_offset) -> bool:
    """A writer shard can be repacked only when it still holds every column.

    A shard that is already a column slice must stay in its original order.
    Row slices of a full-width matrix are safe: each inference rank still owns
    the same column block of those rows.
    """

    if len(global_shape) != 2 or len(global_offset) != 2:
        return False
    if int(global_offset[1]) != 0 or int(global_shape[1]) != int(cols):
        return False
    return numel == rows * cols and is_column_grouped(name, int(cols), tp)


def wire_element(local_row: int, local_col: int, shard_rows: int, columns: int, tp: int) -> int:
    group_cols = columns // tp
    group = local_col // group_cols
    return group * shard_rows * group_cols + local_row * group_cols + (local_col % group_cols)


def regroup_flat(flat, records, tp: int, out=None):
    """Return (buffer, grouped_positions).

    records is (name, rows, cols, numel, group) in payload order. group is the
    writer's can_regroup decision. The buffer has the same dtype, device and
    element count. When nothing is regrouped the original buffer is returned
    unchanged.
    """

    import torch

    grouped_positions = [index for index, record in enumerate(records) if record[4]]
    if tp <= 1 or not grouped_positions:
        return flat, ()
    if out is None or out.numel() < flat.numel() or out.dtype != flat.dtype or out.device != flat.device:
        out = torch.empty(flat.shape[0], dtype=flat.dtype, device=flat.device)
    else:
        out = out[:flat.shape[0]]
    sources = []
    destinations = []
    src = dst = 0
    for name, rows, cols, numel, group in records:
        piece = flat[src:src + numel]
        src += numel
        if numel == 0:
            dst += numel
            continue
        if group:
            if numel != rows * cols or cols % tp:
                raise RuntimeError(f"column-group record {name} is not a full-width TP matrix")
            group_cols = cols // tp
            destinations.append(out[dst:dst + numel].view(tp, rows, group_cols))
            sources.append(piece.view(rows, tp, group_cols).permute(1, 0, 2))
        else:
            destinations.append(out[dst:dst + numel])
            sources.append(piece)
        dst += numel
    if src != flat.shape[0] or dst != flat.shape[0]:
        raise RuntimeError("column-group pack changed the dense payload size")
    if destinations:
        torch._foreach_copy_(destinations, sources)
    return out, tuple(grouped_positions)
