"""Materialize Mooncake column rows into consumer-process tensor buffers."""

import math

import torch


def release_pending_direct_registrations(backend):
    """Retry deregistrations left by an earlier failed direct read."""
    pending = backend._roll_pending_direct_registrations
    backend._roll_pending_direct_registrations = []
    for target in pending:
        try:
            status = backend.store.unregister_buffer(target.data_ptr())
            if status != 0:
                raise RuntimeError(f"Mooncake pending deregistration failed: {status}")
        except Exception:
            backend._roll_pending_direct_registrations.append(target)
    if backend._roll_pending_direct_registrations:
        raise RuntimeError("Mooncake has pending direct destination deregistrations")


def _power_of_two(value):
    return (
        not isinstance(value, bool)
        and isinstance(value, int)
        and value > 0
        and value & (value - 1) == 0
    )


def _used_sources(sources, key, row_plan):
    used = {source for source, _row in row_plan}
    if used:
        return used
    return {
        next(
            index
            for index, source in enumerate(sources)
            if source[key].get("schema", {}).get("direct_alignment") is not None
        )
    }


def _aligned_view(spec, rows, alignment, device):
    dtype = getattr(torch, spec["dtype"].removeprefix("torch."))
    if not isinstance(dtype, torch.dtype) or torch.device(device).type not in {"cpu", "cuda"}:
        raise ValueError("direct destination requires a CPU/CUDA tensor dtype")
    if not spec["shape"] or any(
        isinstance(dim, bool) or not isinstance(dim, int) or dim < 0 for dim in spec["shape"]
    ):
        raise ValueError("direct tensor shape must contain non-negative dimensions")
    shape = (rows, *spec["shape"][1:])
    nbytes = math.prod(shape) * torch.empty([], dtype=dtype).element_size()
    backing = torch.empty(nbytes + alignment - 1, dtype=torch.uint8, device=device)
    offset = -backing.data_ptr() % alignment
    return backing[offset : offset + nbytes].view(dtype).view(shape), nbytes


def _row_runs(row_plan):
    start = 0
    while start < len(row_plan):
        source_index = row_plan[start][0]
        stop = start + 1
        while stop < len(row_plan) and row_plan[stop][0] == source_index:
            stop += 1
        yield source_index, start, stop
        start = stop


def read_direct_columns(backend, keys, sources, row_plan, *, device):
    """DMA selected rows into one consumer tensor per field.

    ``row_plan`` is ``(source index, source row)`` after the RemoteBatch
    operators have already run. The caller keeps the returned tensors.
    """
    from mooncake.structured_object_store import tensor_destination

    release_pending_direct_registrations(backend)
    output = {}
    registrations = []
    failure = None
    try:
        for key in keys:
            used = _used_sources(sources, key, row_plan)
            alignments = [
                sources[index][key].get("schema", {}).get("direct_alignment") for index in used
            ]
            if any(not _power_of_two(alignment) for alignment in alignments):
                raise ValueError(
                    "direct sources require schemas with a positive power-of-two direct_alignment"
                )
            alignment = max(alignments)
            spec = sources[min(used)][key]
            target, nbytes = _aligned_view(spec, len(row_plan), alignment, device)
            output[key] = target
            if not nbytes:
                continue
            status = backend.store.register_buffer(target.data_ptr(), nbytes)
            if status != 0:
                raise RuntimeError(f"Mooncake direct destination registration failed: {status}")
            registrations.append(target)
            for source_index, start, stop in _row_runs(row_plan):
                field = sources[source_index][key]
                if field["shape"][1:] != spec["shape"][1:] or field["dtype"] != spec["dtype"]:
                    raise ValueError("Mooncake direct sources have incompatible tensor schemas")
                destination = target[start:stop]
                result = backend.get(
                    field["ref"],
                    type="dataproto",
                    batch_fields=[key],
                    non_tensor_fields=[],
                    meta_info_keys=[],
                    data_cls=dict,
                    rows=[row for _, row in row_plan[start:stop]],
                    destinations={
                        key: tensor_destination(
                            destination,
                            alignment=alignment,
                            pre_registered=True,
                            allocation=target,
                        )
                    },
                )
                if result["batch"][key] is not destination:
                    raise RuntimeError("Mooncake direct read replaced the consumer destination")
    except BaseException as exc:
        failure = exc
        raise
    finally:
        cleanup_error = _deregister(backend, registrations, failure)
        if failure is None and cleanup_error is not None:
            raise cleanup_error
    return output


def _deregister(backend, registrations, failure):
    cleanup_error = None
    for target in reversed(registrations):
        try:
            status = backend.store.unregister_buffer(target.data_ptr())
            if status != 0:
                raise RuntimeError(f"Mooncake direct destination deregistration failed: {status}")
        except Exception as exc:
            backend._roll_pending_direct_registrations.append(target)
            cleanup_error = cleanup_error or exc
            if failure is not None:
                failure.add_note(str(exc))
    return cleanup_error
