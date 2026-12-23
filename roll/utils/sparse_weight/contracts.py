'''Sparse weight contracts.

Three responsibilities and nothing else: the rank-local FSDP shard inventory,
the deterministic Mooncake keys a writer publishes under, and the
per-generation wire metadata.  Static record geometry is published once per
digest and cached by readers, so the per-generation metadata stays constant
size plus the dense record list: nothing on the update path grows with the
number of records.
'''

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import torch


_EXPERT_PATTERN = re.compile(r"\.experts\.(\d+)\.")

MANIFEST_TIMEOUT_SECONDS = 300.0
MANIFEST_POLL_SECONDS = 0.002


def canonical_expert_id(tensor_id: str) -> Optional[int]:
    '''Expert index encoded in a canonical HF parameter name, if any.'''

    match = _EXPERT_PATTERN.search(tensor_id)
    return None if match is None else int(match.group(1))


def sparse_object_keys(model_update_name: str, generation: int, rank: int) -> tuple[str, str]:
    '''Derive the (partition, manifest slot) keys for one writer rank's published object.

    Mooncake rejects '/' inside a key segment while ROLL collective group names contain it,
    so the group name is flattened here. Writer and reader must derive keys identically.
    '''
    suffix = f'{model_update_name.replace("/", "_")}_{generation}_rank_{rank}'
    return f'sparse_update_{suffix}', f'sparse_manifest_{suffix}'


def static_record_key(model_update_name: str, rank: int) -> str:
    '''Key for one writer rank's static record table.

    The table is fixed for the life of the model-update group. Readers fetch it
    once during prime and build their own dense and sparse plans there, so plan
    construction stays off the weight-update path.
    '''

    suffix = f'{model_update_name.replace("/", "_")}_rank_{rank}'
    return f'sparse_static_{suffix}'


@dataclass(frozen=True)
class FSDPShardSpec:
    '''One rank-local FSDP parameter shard with global placement coordinates.'''

    tensor_id: str
    tensor: torch.Tensor
    global_shape: tuple[int, ...]
    global_offset: tuple[int, ...]
    expert_id: Optional[int] = None


def iter_fsdp2_local_canonical_shards(
    model: torch.nn.Module,
    is_lora: bool = False,
) -> tuple[FSDPShardSpec, ...]:
    '''Extract rank-local canonical FSDP2 shards directly from DTensors.'''

    # Imported here rather than at module scope: the distributed tensor module
    # only exists on the training side, and readers plus the CPU tests import
    # this contract without one.
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

    if is_lora:
        from peft.utils import get_peft_model_state_dict
        named_params = list(get_peft_model_state_dict(model).items())
    else:
        named_params = list(model.named_parameters())

    shards = []
    for name, param in named_params:
        source = param.data if hasattr(param, 'data') else param
        if isinstance(source, DTensor):
            local = source.to_local()
            _, global_offset = compute_local_shape_and_global_offset(
                source.shape, source.device_mesh, source.placements
            )
            shards.append(
                FSDPShardSpec(
                    tensor_id=name,
                    tensor=local,
                    global_shape=tuple(source.shape),
                    global_offset=tuple(global_offset),
                    expert_id=canonical_expert_id(name),
                )
            )
        elif isinstance(source, torch.Tensor):
            shards.append(
                FSDPShardSpec(
                    tensor_id=name,
                    tensor=source,
                    global_shape=tuple(source.shape),
                    global_offset=(0,) * source.dim(),
                    expert_id=canonical_expert_id(name),
                )
            )
    return tuple(shards)


def static_digest(table: dict) -> str:
    '''Cache key identifying one published static record table.'''

    encoded = json.dumps(table, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def read_manifest_slots(store: Any, slots: Sequence[str],
                        timeout: float = MANIFEST_TIMEOUT_SECONDS,
                        on_ready: Optional[Callable[[int, str], None]] = None) -> list:
    '''Resolve many published object handles with one batched store call per round.

    Poll only missing slots, in a batch rather than one call per rank. Optional
    on_ready starts dependent work as each handle arrives, without waiting for
    the slowest publisher. Callbacks run once per slot on the polling thread;
    their exceptions propagate to the caller. Stores without get_batch fall back
    to per-slot reads.
    '''

    batch_get = getattr(store, 'get_batch', None)
    deadline = time.perf_counter() + timeout
    keys: list = [None] * len(slots)
    pending = list(range(len(slots)))
    while pending:
        names = [slots[index] for index in pending]
        values = None
        if callable(batch_get):
            try:
                values = batch_get(names)
            except Exception:
                values = None
        if values is None or len(values) != len(names):
            values = [_read_slot(store, name) for name in names]
        missing = []
        for index, value in zip(pending, values):
            if value:
                keys[index] = value.decode() if isinstance(value, bytes) else str(value)
                if on_ready is not None:
                    on_ready(index, keys[index])
            else:
                missing.append(index)
        pending = missing
        if not pending:
            break
        if time.perf_counter() >= deadline:
            raise TimeoutError(
                'sparse weight manifest not published: '
                f'{[slots[index] for index in pending]}'
            )
        time.sleep(MANIFEST_POLL_SECONDS)
    return keys


class ManifestNotReady(KeyError):
    '''A published manifest key exists, but its JSON body is not readable yet.'''


def read_manifest_object(transfer, manifest_key: str, *, attempts: int = 200):
    '''Resolve one manifest, treating an empty body as not ready.

    The store compatibility layer converts a failed get into an empty byte
    string. Decoding that string raises JSONDecodeError even though the slot
    already names the object. Retrying stays outside the transport helper that
    must not reissue a read on an unsettled RDMA handshake.
    '''

    last_error = None
    for _ in range(attempts):
        try:
            return transfer.describe_concurrent(
                transfer.read_spec({'manifest_key': manifest_key})
            )
        except Exception as error:
            message = str(error)
            if (
                isinstance(error, KeyError)
                or 'Expecting value' in message
                or 'bundle manifest' in message
            ):
                last_error = error
                time.sleep(MANIFEST_POLL_SECONDS)
                continue
            raise
    raise ManifestNotReady(manifest_key) from last_error


def _read_slot(store: Any, slot: str) -> Any:
    '''One slot read; a not-yet-published slot is a miss, not an error.'''

    try:
        return store.get(slot)
    except Exception:
        return None


@dataclass(frozen=True)
class SparseUpdateMetadata:
    '''Per-generation wire metadata for one writer rank's published object.

    The record table rides along only when the writer publishes a geometry
    digest a reader has not seen; later generations carry counters and the
    dense record list alone.
    '''

    generation: int
    writer_rank: int
    writer_world_size: int
    static_digest: str
    value_dtype: str
    coord_dtype: str
    is_full_sync: bool
    dense_records: tuple = ()
    counters: dict = field(default_factory=dict)
    record_table: Optional[dict] = None
    column_group_tp: int = 0
    column_grouped_records: tuple = ()

    def to_dict(self) -> dict:
        '''Return the plain JSON structure stored as Mooncake metadata.'''

        data = {
            'generation': self.generation,
            'writer_rank': self.writer_rank,
            'writer_world_size': self.writer_world_size,
            'static_digest': self.static_digest,
            'value_dtype': self.value_dtype,
            'coord_dtype': self.coord_dtype,
            'is_full_sync': self.is_full_sync,
            'dense_records': list(self.dense_records),
            'counters': dict(self.counters),
        }
        if self.record_table is not None:
            data['record_table'] = self.record_table
        if self.column_group_tp:
            data['column_group_tp'] = int(self.column_group_tp)
        if self.column_grouped_records:
            data['column_grouped_records'] = [int(item) for item in self.column_grouped_records]
        return data

    @staticmethod
    def from_dict(payload: Any) -> 'SparseUpdateMetadata':
        '''Rebuild metadata from a decoded Mooncake metadata mapping.'''

        data = dict(payload or {})
        return SparseUpdateMetadata(
            generation=int(data.get('generation', 0)),
            writer_rank=int(data.get('writer_rank', 0)),
            writer_world_size=int(data.get('writer_world_size', 1)),
            static_digest=str(data.get('static_digest', '')),
            value_dtype=str(data.get('value_dtype', 'torch.bfloat16')),
            coord_dtype=str(data.get('coord_dtype', 'torch.int32')),
            is_full_sync=bool(data.get('is_full_sync', False)),
            dense_records=tuple(int(item) for item in data.get('dense_records', ())),
            counters=dict(data.get('counters') or {}),
            record_table=data.get('record_table'),
            column_group_tp=int(data.get('column_group_tp', 0) or 0),
            column_grouped_records=tuple(
                int(item) for item in (data.get('column_grouped_records') or ())
            ),
        )
