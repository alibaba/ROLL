"""Transfer Engine direct reshard transport.

Payload bytes move from a writer-registered buffer to a reader-registered
buffer. The Mooncake Store is not used for publication, manifests, or reads.

The read prefers scatter_transfer_sync_read_with_ticket. That is the call the
per-lane small-RDMA work optimizes, and it is not replaced by a flattened
batch_transfer_sync_read. The batch call remains only when the installed
engine does not expose scatter yet. Until those engine changes are merged,
test this path with a wheel that contains them.
"""

from __future__ import annotations

import os
import socket
import time
import subprocess
import threading
from typing import Any, Callable, Optional, Sequence

# Same operation budget as MooncakeTransferEngineReader. A split is still one
# scatter call, not a downgrade to the unoptimized batch path.
_SCATTER_OPS = 1024


def enabled(worker_config: Any) -> bool:
    """True only when reshard is on and the caller selected Transfer Engine."""

    master = bool(getattr(worker_config, "enable_mooncake_reshard", False)) or bool(
        getattr(worker_config, "enable_sparse_model_update", False)
    )
    return master and bool(getattr(worker_config, "enable_reshard_transfer_engine", False))


def requested() -> bool:
    """Process-wide signal for vLLM workers that do not see the train config."""

    return os.environ.get("ROLL_RESHARD_TRANSFER_ENGINE") == "1"


def _host() -> str:
    explicit = os.environ.get("MOONCAKE_TE_HOST") or os.environ.get("MOONCAKE_NODE_ADDR")
    if explicit:
        return explicit.split()[0]
    try:
        result = subprocess.run(
            ["hostname", "-i"], capture_output=True, text=True, check=True
        )
        token = result.stdout.split()[0]
        if token:
            return token
    except Exception:
        pass
    return socket.gethostbyname(socket.gethostname())


def _completed(status: Any) -> bool:
    if status in (None, 0, "COMPLETED"):
        return True
    return "COMPLETED" in str(status)


class TeEngine:
    """One process-local Transfer Engine and the ranges it has registered."""

    def __init__(self, engine: Any, endpoint: str) -> None:
        self.engine = engine
        self.endpoint = endpoint
        self.held: list = []
        self._ranges: list[tuple[int, int]] = []
        self._lock = threading.Lock()
        self.scatter_calls = 0
        self.scatter_seconds = 0.0
        self.scatter_bytes = 0
        self.scatter_impl = ""

    def covers(self, ptr: int, nbytes: int) -> bool:
        end = int(ptr) + int(nbytes)
        return any(start <= int(ptr) and end <= stop for start, stop in self._ranges)

    def register(self, ptr: int, nbytes: int) -> None:
        ptr = int(ptr)
        nbytes = int(nbytes)
        if nbytes <= 0:
            return
        with self._lock:
            if self.covers(ptr, nbytes):
                return
            single = getattr(self.engine, "register_memory", None)
            if callable(single):
                status = single(ptr, nbytes)
            else:
                batch = getattr(self.engine, "batch_register_memory", None)
                if not callable(batch):
                    raise RuntimeError("TransferEngine has no register_memory")
                status = batch([ptr], [nbytes])
            if status not in (0, None):
                raise RuntimeError(f"TransferEngine register_memory failed: {status}")
            self._ranges.append((ptr, ptr + nbytes))

    def forget(self, ptr: int) -> None:
        ptr = int(ptr)
        with self._lock:
            self._ranges = [item for item in self._ranges if item[0] != ptr]

    def read(
        self,
        endpoint: str,
        local_base: int,
        local_capacity: int,
        remote_groups: Sequence[tuple[int, int, Sequence[tuple[int, int, int]]]],
    ) -> None:
        """Read grouped fragments with one scatter call per operation budget.

        remote_groups is (remote_base, remote_capacity, fragments).
        Each fragment is (source_offset, dest_offset, length).
        """

        groups = []
        for remote_base, remote_capacity, fragments in remote_groups:
            kept = [
                (int(source), int(dest), int(length))
                for source, dest, length in fragments
                if int(length) > 0
            ]
            if kept:
                groups.append((int(remote_base), int(remote_capacity), kept))
        if not groups:
            return
        scatter = getattr(self.engine, "scatter_transfer_sync_read_with_ticket", None)
        with self._lock:
            if callable(scatter):
                self._scatter(scatter, endpoint, int(local_base), int(local_capacity), groups)
                return
            self._batch_fallback(endpoint, int(local_base), groups)

    def _scatter(self, scatter, endpoint, local_base, local_capacity, groups) -> None:
        pending = list(groups)
        while pending:
            local_bases, local_caps = [], []
            remote_bases, remote_caps = [], []
            local_offsets, remote_offsets, sizes = [], [], []
            used = 0
            rest = []
            for remote_base, remote_capacity, fragments in pending:
                room = _SCATTER_OPS - used
                if room <= 0:
                    rest.append((remote_base, remote_capacity, fragments))
                    continue
                chosen, left = fragments[:room], fragments[room:]
                used += len(chosen)
                local_bases.append(local_base)
                local_caps.append(local_capacity)
                remote_bases.append(remote_base)
                remote_caps.append(remote_capacity)
                local_offsets.append([dest for _source, dest, _length in chosen])
                remote_offsets.append([source for source, _dest, _length in chosen])
                sizes.append([length for _source, _dest, length in chosen])
                if left:
                    rest.append((remote_base, remote_capacity, left))
            nbytes = sum(sum(group) for group in sizes)
            began = time.perf_counter()
            self.scatter_impl = "scatter"
            ticket = scatter(
                endpoint,
                local_bases,
                local_caps,
                remote_bases,
                remote_caps,
                local_offsets,
                remote_offsets,
                sizes,
            )
            status = getattr(ticket, "status", ticket)
            if not _completed(status):
                drain = getattr(ticket, "drain", None)
                if callable(drain):
                    status = drain(1000)
            if not _completed(status):
                raise RuntimeError(f"TransferEngine scatter read failed: {status}")
            self.scatter_calls += 1
            self.scatter_seconds += time.perf_counter() - began
            self.scatter_bytes += nbytes
            pending = rest

    def submit_ranges(self, jobs: Sequence) -> None:
        from mooncake.reshard.transfer_engine import (
            MooncakeTransferEngineExecutor,
            TransferBatch,
            TransferBatchRange,
            TransferDirection,
        )

        by_endpoint: dict[str, list] = {}
        for endpoint, local_base, local_cap, groups in jobs:
            ranges = by_endpoint.setdefault(str(endpoint), [])
            for remote_base, remote_cap, fragments in groups:
                kept = [
                    (int(source), int(dest), int(length))
                    for source, dest, length in fragments
                    if int(length) > 0
                ]
                if not kept:
                    continue
                ranges.append(
                    TransferBatchRange(
                        int(remote_base),
                        int(remote_cap),
                        int(local_base),
                        int(local_cap),
                        tuple(source for source, _dest, _length in kept),
                        tuple(dest for _source, dest, _length in kept),
                        tuple(length for _source, _dest, length in kept),
                    )
                )
        batches = []
        nbytes = 0
        for endpoint, ranges in by_endpoint.items():
            if not ranges:
                continue
            batch = TransferBatch.from_ranges(endpoint=endpoint, ranges=tuple(ranges))
            nbytes += batch.nbytes
            batches.append(batch)
        if not batches:
            return
        executor = getattr(self, "_executor", None)
        if executor is None or executor.engine is not self.engine:
            executor = MooncakeTransferEngineExecutor(
                self.engine,
                max_completion_drain_attempts=120,
                completion_drain_timeout_ms=1000,
            )
            self._executor = executor
        began = time.perf_counter()
        with self._lock:
            with executor.submission() as submission:
                submission.execute_batches(
                    batches,
                    TransferDirection.READ,
                    max_inflight_batches=len(batches),
                )
        self.scatter_impl = "scatter"
        self.scatter_calls += len(batches)
        self.scatter_seconds += time.perf_counter() - began
        self.scatter_bytes += nbytes

    def _batch_fallback(self, endpoint, local_base, groups) -> None:
        batch = getattr(self.engine, "batch_transfer_sync_read", None)
        if not callable(batch):
            raise RuntimeError("TransferEngine has no scatter or batch read")
        local, remote, lengths = [], [], []
        for remote_base, _capacity, fragments in groups:
            for source, dest, length in fragments:
                local.append(local_base + dest)
                remote.append(remote_base + source)
                lengths.append(length)
        self.scatter_impl = "batch"
        began = time.perf_counter()
        status = batch(endpoint, local, remote, lengths)
        if status not in (0, None):
            raise RuntimeError(f"TransferEngine batch read failed: {status}")
        self.scatter_calls += 1
        self.scatter_seconds += time.perf_counter() - began
        self.scatter_bytes += sum(lengths)


def open_engine() -> TeEngine:
    """Open the stock Transfer Engine. Protocol defaults to rdma for this path."""

    from mooncake.engine import TransferEngine

    engine = TransferEngine()
    host = _host()
    protocol = os.environ.get("MOONCAKE_TE_PROTOCOL", "rdma")
    device = os.environ.get("MOONCAKE_DEVICE_NAME") or os.environ.get("MOONCAKE_INTERFACE", "")
    metadata = os.environ.get("MOONCAKE_TE_METADATA", "P2PHANDSHAKE")
    status = engine.initialize(host, metadata, protocol, device)
    if status not in (0, None):
        raise RuntimeError(f"TransferEngine initialize failed: {status}")
    return TeEngine(engine, f"{host}:{engine.get_rpc_port()}")


def publish_members(
    engine: TeEngine, members: dict, metadata: Any, rank: int, generation: int
) -> dict:
    """Register each member and return the descriptor a reader needs."""

    exported = {}
    held = []
    for name, tensor in members.items():
        if hasattr(tensor, "is_contiguous") and not tensor.is_contiguous():
            raise RuntimeError(f"transfer-engine reshard member {name} is not contiguous")
        ptr = int(tensor.data_ptr())
        nbytes = int(tensor.numel() * tensor.element_size())
        engine.register(ptr, nbytes)
        exported[str(name)] = {"ptr": ptr, "nbytes": nbytes}
        held.append(tensor)
    engine.held = held
    return {
        "endpoint": engine.endpoint,
        "rank": int(rank),
        "generation": int(generation),
        "metadata": metadata.to_dict(),
        "members": exported,
    }


def gather_sources(
    local: Optional[dict], world_size: int, all_gather: Callable[[list, dict], None]
) -> list:
    """Collect one descriptor per writer rank. Every rank must call this."""

    if world_size <= 1:
        if local is None:
            raise RuntimeError("transfer-engine reshard missing a writer source descriptor")
        return [local]
    gathered = [None] * world_size
    all_gather(gathered, local)
    if any(item is None for item in gathered):
        raise RuntimeError("transfer-engine reshard missing a writer source descriptor")
    return gathered


class TeReadSpec:
    """Remote registered members addressed by a writer descriptor."""

    def __init__(self, engine: TeEngine, source: dict) -> None:
        self.engine = engine
        self.endpoint = source["endpoint"]
        self.members = {
            str(name): (int(item["ptr"]), int(item["nbytes"]))
            for name, item in source["members"].items()
        }
        self.metadata = source["metadata"]

    def plan_items(self, arena: Any, items: Sequence):
        ptr = int(arena.data_ptr())
        nbytes = int(arena.numel() * arena.element_size())
        self.engine.register(ptr, nbytes)
        grouped: dict[str, list] = {}
        for member, source_byte, length, dest_byte in items:
            length = int(length)
            if length <= 0:
                continue
            if member not in self.members:
                raise RuntimeError(f"writer endpoint has no member {member}")
            remote_ptr, remote_nbytes = self.members[member]
            source_byte = int(source_byte)
            dest_byte = int(dest_byte)
            if source_byte + length > remote_nbytes or dest_byte + length > nbytes:
                raise RuntimeError(f"transfer-engine read exceeds registered {member}")
            grouped.setdefault(member, []).append((source_byte, dest_byte, length))
        groups = [
            (self.members[member][0], self.members[member][1], fragments)
            for member, fragments in grouped.items()
        ]
        return self.endpoint, ptr, nbytes, groups

    def read_items(self, arena: Any, items: Sequence) -> None:
        endpoint, ptr, nbytes, groups = self.plan_items(arena, items)
        self.engine.read(endpoint, ptr, nbytes, groups)
