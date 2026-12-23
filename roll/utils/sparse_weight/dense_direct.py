"""Place contiguous dense spans into target weights.

Records listed in metadata.column_grouped_records are stored as one contiguous
block per inference TP rank. The reader range-reads that block. Every other
fragment keeps the original row-major layout. A regrouped record is never
interpreted as row-major, including when the target cannot be registered.
"""

from __future__ import annotations

import logging
import time
from bisect import bisect_right
from collections import defaultdict

from .column_group import wire_element

logger = logging.getLogger(__name__)


def published_indices(fetch) -> list:
    metadata = fetch.metadata
    count = len(fetch.plan.record_names)
    if metadata.is_full_sync:
        return list(range(count))
    return [int(index) for index in metadata.dense_records]


def record_prefix(plan, indices) -> list:
    prefix = []
    cursor = 0
    for index in indices:
        prefix.append(cursor)
        rows, cols = plan.record_shapes[index]
        cursor += int(rows) * int(cols)
    prefix.append(cursor)
    return prefix


def locate(prefix, element: int) -> int:
    slot = bisect_right(prefix, element) - 1
    if slot >= 0 and prefix[slot] <= element < prefix[slot + 1]:
        return slot
    raise RuntimeError("dense fragment does not fall inside a published record")


def direct_span(reader, fetch, fragment, tp, indices, prefix, grouped_ids):
    source_byte, nbytes, rows, source_cols, view_id, dest_row, dest_col, src_col, src_cols = fragment
    itemsize = fetch.dtype.itemsize
    if nbytes <= 0 or nbytes % itemsize or source_byte % itemsize:
        return None
    plan = fetch.plan
    element = source_byte // itemsize
    slot = locate(prefix, element)
    record = indices[slot]
    name = plan.record_names[record]
    shard_rows, cols = plan.record_shapes[record]
    if cols != source_cols or cols <= 0:
        return None
    base_element = prefix[slot]
    local = element - base_element
    local_row, local_col = divmod(local, cols)
    view = reader._view_list[view_id]
    tensor = view.tensor
    grouped = record in grouped_ids
    if grouped:
        if tp <= 1 or cols % tp:
            raise RuntimeError(f"column-grouped record {name} has no TP width")
        group_cols = cols // tp
        record_elems = shard_rows * cols
        consumed = int(rows) * cols
        if (
            local_col != 0
            or src_cols != group_cols
            or src_col % group_cols
            or rows <= 0
            or local + consumed > record_elems
        ):
            raise RuntimeError(
                f"column-grouped record {name} is not a single contiguous TP block"
            )
        # source_byte addresses the original row start. The column block lives
        # at the published TP group, not at that row-major column.
        wire = wire_element(local_row, src_col, shard_rows, cols, tp)
        wire_bytes = (base_element + wire) * itemsize
        span_bytes = rows * group_cols * itemsize
    elif local_col == 0 and src_col == 0 and src_cols == cols:
        wire_bytes = source_byte
        span_bytes = nbytes
        if span_bytes != rows * cols * itemsize:
            return None
    else:
        return None
    if tensor.dim() == 1:
        if grouped:
            raise RuntimeError(f"column-grouped record {name} is not a matrix on the reader")
        if (
            cols != 1
            or local_col != 0
            or src_col != 0
            or src_cols != 1
            or dest_col != 0
            or dest_row < 0
            or dest_row + rows > tensor.numel()
        ):
            return None
        contiguous = tensor.is_contiguous()
    elif tensor.dim() == 2:
        contiguous = (
            tensor.is_contiguous()
            and dest_col == 0
            and src_cols == tensor.shape[1]
        )
    else:
        if grouped:
            raise RuntimeError(f"column-grouped record {name} is not a matrix on the reader")
        return None
    span = {
        "spec": fetch.spec,
        "source_byte": wire_bytes,
        "nbytes": span_bytes,
        "record": record,
        "name": name,
        "dtype": fetch.dtype,
        "rows": rows,
        "copy_cols": src_cols,
        "dest_row": dest_row,
        "dest_col": dest_col,
        "tensor": tensor,
    }
    if not contiguous:
        if not grouped:
            return None
        span["mode"] = "slice"
        return span
    owner = view.physical
    if tensor.dim() == 1:
        dest_byte = (view.element_offset + dest_row) * itemsize
    else:
        dest_byte = (view.element_offset + dest_row * tensor.shape[1] + dest_col) * itemsize
    owner_bytes = owner.numel() * owner.element_size()
    if dest_byte < 0 or dest_byte + span_bytes > owner_bytes:
        raise RuntimeError(f"direct dense span falls outside {name}")
    span["mode"] = "direct"
    span["owner"] = owner
    span["dest_byte"] = dest_byte
    return span


def owner_registration_key(owner) -> tuple:
    """Identity of the physical allocation a direct destination will write.

    The Python object id alone is insufficient after a weight reload or a
    sleep/wake cycle replaces its storage at the same object identity.
    """

    return (
        id(owner),
        int(owner.data_ptr()),
        int(owner.numel() * owner.element_size()),
        str(owner.device),
    )


def direct_owner_candidates(views) -> tuple:
    """Owners that the direct dense path can possibly write."""

    owners = {}
    for view in views:
        tensor = view.tensor
        if tensor.dim() in (1, 2) and tensor.is_contiguous():
            owners.setdefault(id(view.physical), view.physical)
    return tuple(owners.values())


def _registered(reader, owner) -> bool:
    seen = getattr(reader, "_direct_owners", None)
    if seen is None:
        reader._direct_owners = {}
        seen = reader._direct_owners
    key = owner_registration_key(owner)
    if key in seen:
        return seen[key]
    owner_id = key[0]
    for stale in tuple(seen):
        if stale == owner_id or (isinstance(stale, tuple) and stale[0] == owner_id):
            seen.pop(stale, None)
            forget = getattr(reader, "_forget_registration", None)
            if callable(forget):
                forget(stale)
    began = time.perf_counter()
    try:
        reader._register(owner)
    except Exception as error:
        logger.warning(
            "[VllmSparseReader] target registration failed, copying contiguous span: %s",
            error,
        )
        seen[key] = False
        return False
    finally:
        reader._direct_register_seconds = (
            getattr(reader, '_direct_register_seconds', 0.0)
            + time.perf_counter() - began
        )
        reader._direct_register_count = getattr(reader, '_direct_register_count', 0) + 1
    seen[key] = True
    return True


def _read_span(reader, span, arena):
    from .gpu_delta_codec import DENSE_MEMBER
    reader._materialize(
        span["spec"], arena, {DENSE_MEMBER: (0, span["nbytes"])},
        [(DENSE_MEMBER, span["source_byte"], span["nbytes"], 0)],
    )


def _copy_span(reader, span) -> None:
    import torch
    arena = reader._staging_buffer("direct-fallback", span["nbytes"])
    _read_span(reader, span, arena)
    if span["mode"] == "slice":
        src = arena[:span["nbytes"]].view(span["dtype"]).view(span["rows"], span["copy_cols"])
        dest = span["tensor"][
            span["dest_row"]:span["dest_row"] + span["rows"],
            span["dest_col"]:span["dest_col"] + span["copy_cols"],
        ]
        dest.copy_(src)
        return
    flat = span["owner"].view(torch.uint8)
    flat[span["dest_byte"]:span["dest_byte"] + span["nbytes"]].copy_(arena[:span["nbytes"]])


def _coalesce(spans) -> list:
    ordered = sorted(spans, key=lambda span: (id(span["owner"]), span["source_byte"], span["dest_byte"]))
    merged = []
    for span in ordered:
        if merged:
            previous = merged[-1]
            if (
                previous["owner"] is span["owner"]
                and previous["spec"] is span["spec"]
                and previous["source_byte"] + previous["nbytes"] == span["source_byte"]
                and previous["dest_byte"] + previous["nbytes"] == span["dest_byte"]
            ):
                previous["nbytes"] += span["nbytes"]
                continue
        merged.append(dict(span))
    return merged


def _place(reader, spans) -> tuple:
    direct = _coalesce([span for span in spans if span["mode"] == "direct"])
    slices = [span for span in spans if span["mode"] == "slice"]
    grouped = defaultdict(list)
    for span in direct:
        grouped[(id(span["spec"]), id(span["owner"]))].append(span)
    by_spec = defaultdict(list)
    for batch in grouped.values():
        by_spec[id(batch[0]["spec"])].append(batch)
    placed = copied = reads = 0
    ready_specs = []
    for batches in by_spec.values():
        ready = []
        for batch in batches:
            if _registered(reader, batch[0]["owner"]):
                ready.append(batch)
            else:
                copied += _copy_batch(reader, batch)
        if not ready:
            continue
        spec = ready[0][0]["spec"]
        ready_specs.append((spec, [_owner_group(batch) for batch in ready], ready))
    if ready_specs:
        try:
            reads += reader._materialize_groups_batch(
                [(spec, groups) for spec, groups, _ready in ready_specs]
            )
            placed += sum(
                span["nbytes"]
                for _spec, _groups, ready in ready_specs
                for batch in ready
                for span in batch
            )
        except Exception as error:
            logger.warning(
                "[VllmSparseReader] batched direct placement failed, retrying each target: %s",
                error,
            )
            for _spec, _groups, ready in ready_specs:
                for batch in ready:
                    owner_placed, owner_copied, owner_reads = _place_owner(reader, batch)
                    placed += owner_placed
                    copied += owner_copied
                    reads += owner_reads
    for span in slices:
        _copy_span(reader, span)
        copied += span["nbytes"]
    reader._direct_read_calls = getattr(reader, "_direct_read_calls", 0) + reads
    return placed, copied, len(direct)


def _owner_group(batch):
    from .gpu_delta_codec import DENSE_MEMBER
    owner = batch[0]["owner"]
    items = [
        (DENSE_MEMBER, span["source_byte"], span["nbytes"], span["dest_byte"])
        for span in batch
    ]
    regions = {DENSE_MEMBER: (0, owner.numel() * owner.element_size())}
    return owner, regions, items


def _copy_batch(reader, batch) -> int:
    copied = 0
    for span in batch:
        _copy_span(reader, span)
        copied += span["nbytes"]
    return copied


def _place_owner(reader, batch) -> tuple:
    spec = batch[0]["spec"]
    owner, regions, items = _owner_group(batch)
    if _registered(reader, owner):
        try:
            reader._materialize(spec, owner, regions, items)
            return sum(span["nbytes"] for span in batch), 0, 1
        except Exception as error:
            logger.warning(
                "[VllmSparseReader] direct placement failed, copying contiguous span: %s",
                error,
            )
            reader._direct_owners[owner_registration_key(owner)] = False
    return 0, _copy_batch(reader, batch), 0


def take_direct(reader, fetches):
    direct = []
    staged_bytes = 0
    fragment_seconds = 0.0
    span_seconds = 0.0
    early_spans = 0
    early_placed = early_copied = 0
    early_ranges = 0
    for fetch in fetches:
        if getattr(fetch, "_early_direct_collected", False):
            spans_count, staged, frag_s, span_s = fetch._early_direct_stats
            early_spans += spans_count
            staged_bytes += staged
            fragment_seconds += frag_s
            span_seconds += span_s
            placed, copied, fetch_ranges = fetch._early_direct_result
            early_placed += placed
            early_copied += copied
            early_ranges += fetch_ranges
            continue
        spans, staged, frag_s, span_s = collect_fetch_spans(reader, fetch)
        direct.extend(spans)
        staged_bytes += staged
        fragment_seconds += frag_s
        span_seconds += span_s
    began = time.perf_counter()
    placed, copied, ranges = _place(reader, direct) if direct else (0, 0, 0)
    place_seconds = time.perf_counter() - began
    placed += early_placed
    copied += early_copied
    total_spans = early_spans + len(direct)
    total_ranges = early_ranges + ranges
    if total_spans or copied:
        calls = int(getattr(reader, "_direct_read_calls", 0) or 0)
        range_count = int(getattr(reader, "_direct_range_count", 0) or 0)
        prepare_seconds = float(getattr(reader, "_direct_prepare_seconds", 0.0) or 0.0)
        execute_seconds = float(getattr(reader, "_direct_execute_seconds", 0.0) or 0.0)
        register_seconds = float(getattr(reader, "_direct_register_seconds", 0.0) or 0.0)
        register_count = int(getattr(reader, "_direct_register_count", 0) or 0)
        logger.info(
            "[VllmSparseReader] direct dense %d spans, %d ranges, %.1f MiB placed, %.1f MiB copied, %.1f MiB still staged, %d reads, %d issued, prep %.3fs exec %.3fs, frag %.3fs span %.3fs place %.3fs reg %.3fs (%d)",
            total_spans, total_ranges, placed / 2 ** 20, copied / 2 ** 20, staged_bytes / 2 ** 20,
            calls, range_count, prepare_seconds, execute_seconds,
            fragment_seconds, span_seconds, place_seconds, register_seconds, register_count,
        )
    return fetches, placed + copied


def collect_fetch_spans(reader, fetch):
    """Map one writer fetch into direct spans plus the fragments left staged."""

    tp = int(getattr(fetch.metadata, "column_group_tp", 0) or 0)
    if tp <= 1:
        return [], 0, 0.0, 0.0
    names = getattr(fetch.plan, "record_names", None)
    if not names:
        raise RuntimeError("column-grouped update has no cached record names")
    grouped_ids = {
        int(index)
        for index in (getattr(fetch.metadata, "column_grouped_records", ()) or ())
    }
    began = time.perf_counter()
    fragments = reader._dense_fragments(fetch)
    fragment_seconds = time.perf_counter() - began
    indices = published_indices(fetch)
    prefix = record_prefix(fetch.plan, indices)
    direct = []
    keep = []
    staged_bytes = 0
    span_seconds = 0.0
    for fragment in fragments:
        began = time.perf_counter()
        span = direct_span(reader, fetch, fragment, tp, indices, prefix, grouped_ids)
        span_seconds += time.perf_counter() - began
        if span is None:
            keep.append(fragment)
            staged_bytes += int(fragment[1])
        else:
            direct.append(span)
    fetch._staged_fragments = keep
    return direct, staged_bytes, fragment_seconds, span_seconds
