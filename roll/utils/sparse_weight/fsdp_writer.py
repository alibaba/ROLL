'''Rank-local FSDP sparse weight writer.

Each generation publishes exactly one Mooncake structured object per writer
rank, straight out of pre-registered GPU arenas, plus one deterministic
manifest key so readers can find it.  Nothing is gathered: the delta, the
sparse/dense decision and the payload are all rank-local.

Cluster-wide counters exist only for reporting.  The leader builds them after
the timed update has returned by describing what the other ranks already
published, concurrently, metadata only -- so no collective, no all-gather and
no O(records) payload ever crosses ranks.
'''

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

import torch
import torch.distributed as dist

from .contracts import (
    SparseUpdateMetadata,
    iter_fsdp2_local_canonical_shards,
    read_manifest_slots,
    sparse_object_keys,
    union_record_mask_count,
)
from .gpu_delta_codec import COORD_DTYPE, GpuDeltaEncoder, SparseCapacityError

logger = logging.getLogger(__name__)


def _flatten_reports(value: Any) -> list:
    '''Reader hooks answer per engine rank, nested once per inference actor.'''

    if isinstance(value, dict):
        return [value]
    if isinstance(value, (list, tuple)):
        return [report for item in value for report in _flatten_reports(item)]
    return []


def _zero_copy_members(members: dict) -> dict:
    '''Present arena-backed tensors as pre-registered Mooncake PUT sources.'''

    from mooncake.structured_object_store import RegisteredSourceBuffer

    return {
        name: RegisteredSourceBuffer(
            ptr=tensor.data_ptr(),
            nbytes=tensor.numel() * tensor.element_size(),
            owner=tensor,
            pre_registered=True,
        )
        for name, tensor in members.items()
    }


class FSDPSparseWriter:
    '''Rank-local FSDP weight updater. Zero collectives, 100% rank-local.'''

    def __init__(
        self,
        model: torch.nn.Module,
        worker_config: Any = None,
        pipeline_config: Any = None,
        model_update_name: str = 'model',
        is_lora: bool = False,
    ) -> None:
        self.model = model
        self.worker_config = worker_config
        self.pipeline_config = pipeline_config
        self.model_update_name = model_update_name
        self.is_lora = is_lora
        self.force_full_sync = False
        self.generation = 0
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self._transfer: Any = None
        self._store: Any = None
        self._encoder: Optional[GpuDeltaEncoder] = None
        self._currents: Optional[list] = None
        self._model_id: Optional[int] = None
        self._baseline_ready = False
        self._last_sparse_seconds = 0.0
        self._last_profile: dict = {}
        self._last_dense_records: tuple = ()
        self._last_changed_mask: str = ''
        self._profile_cache: Optional[tuple] = None
        self._pending_advance: Optional[tuple] = None

    # ------------------------------------------------------------------- setup

    def _ensure_transfer(self) -> None:
        if self._transfer is not None:
            return
        # Fail loudly: silently publishing nothing would make the reader apply a
        # stale baseline while the benchmark still reported success.
        from mooncake.structured_object_store import MooncakeBundleTransfer
        from roll.mooncake.store import get_mooncake_storage_client

        config = getattr(self.pipeline_config, 'mooncake_config', None)
        self._store = get_mooncake_storage_client(config=config)
        self._transfer = MooncakeBundleTransfer(self._store)

    def _inventory(self) -> tuple:
        '''Cached encoder plus the live rank-local shard tensors.

        The parameter set and its FSDP placement are fixed for the life of the
        model, so the 18k-parameter walk, the arena allocation and the RDMA
        registration all happen once.  A generation reuses the cached tensors
        and keeps its per-record work on the GPU.
        '''

        if self._encoder is None or self._model_id != id(self.model):
            shards = iter_fsdp2_local_canonical_shards(self.model, self.is_lora)
            self._encoder = GpuDeltaEncoder(shards)
            self._currents = [spec.tensor for spec in shards]
            self._model_id = id(self.model)
            self._baseline_ready = False
            self._register_arenas()
            logger.info(
                '[FSDPSparseWriter] rank %d encoder ready: %d records, %.2f GiB baseline',
                self.rank, self._encoder.count,
                self._encoder.total_elements * self._encoder.dtype.itemsize / 2 ** 30,
            )
        return self._encoder, self._currents

    def _register_arenas(self) -> None:
        '''Register the publish arenas once, outside any timed update.'''

        register = getattr(self._store, 'register_buffer', None)
        if not callable(register):
            return
        for arena in self._encoder.registered_arenas():
            status = register(arena.data_ptr(), arena.numel() * arena.element_size())
            if status not in (None, 0):
                raise RuntimeError(f'Mooncake register_buffer failed with status {status}')

    def _sparsity_ratio(self) -> float:
        ratio = float(getattr(self.worker_config, 'sparse_model_update_coo_ratio_threshold', 0.0) or 0.0)
        if ratio <= 0.0:
            return 0.002
        return ratio / 100.0 if ratio > 1.0 else ratio

    # ------------------------------------------------------------------ update

    def update(self, generation: int) -> dict:
        '''Publish this rank's delta for one generation. Strictly zero all-gather.'''

        began = time.perf_counter()
        self.generation = generation
        self._ensure_transfer()
        encoder, currents = self._inventory()
        frequency = int(getattr(self.worker_config, 'sparse_model_update_full_sync_frequency', 0) or 0)
        is_full = (
            self.force_full_sync
            or not self._baseline_ready
            or (frequency > 0 and generation % frequency == 0)
        )
        self.force_full_sync = False
        if is_full:
            profile = self._full_update(encoder, currents, generation)
        else:
            try:
                profile = self._sparse_update(encoder, currents, generation)
            except SparseCapacityError as error:
                # A generation that does not fit the publish arenas is republished
                # in full: bounded, correct, and never a silently truncated delta.
                logger.warning(
                    '[FSDPSparseWriter] rank %d generation %d exceeded a publish arena (%s);'
                    ' republishing in full', self.rank, generation, error,
                )
                profile = self._full_update(encoder, currents, generation)
        profile['update_seconds'] = time.perf_counter() - began
        self._last_profile = profile
        return profile

    def _full_update(self, encoder: GpuDeltaEncoder, currents: list, generation: int) -> dict:
        '''Publish the whole rank-local shard as packed dense members.'''

        began = time.perf_counter()
        encoder.store_baseline(currents)
        members = encoder.full_members()
        itemsize = encoder.dtype.itemsize
        payload_bytes = encoder.total_elements * itemsize
        metadata = self._metadata(
            encoder,
            generation,
            is_full_sync=True,
            counters={
                'record_count': encoder.count,
                'changed_elements': encoder.total_elements,
                'total_elements': encoder.global_elements,
                'payload_bytes': payload_bytes,
            },
            record_table=encoder.record_table(),
        )
        put_seconds = self._publish(members, metadata, generation)
        self._baseline_ready = True
        self._last_dense_records = ()
        self._last_changed_mask = ''
        return {
            'kind': 'full_fsdp_shards',
            'mode': 'full',
            'generation': generation,
            'gather_seconds': 0.0,
            'record_count': encoder.count,
            'tensor_count': encoder.count,
            'changed_elements': encoder.total_elements,
            'total_elements': encoder.global_elements,
            'payload_bytes': payload_bytes,
            'put_seconds': put_seconds,
            'strategy_seconds': time.perf_counter() - began,
        }

    def _sparse_update(self, encoder: GpuDeltaEncoder, currents: list, generation: int) -> dict:
        '''Delta, decide, publish. Every step is one fused pass over the shard.'''

        began = time.perf_counter()
        threshold = float(getattr(self.worker_config, 'sparse_model_update_threshold', 0.0) or 0.0)
        result = encoder.encode(
            currents, sparsity_ratio_threshold=self._sparsity_ratio(), threshold=threshold
        )
        # The store reads the publish arenas from another process, so the
        # encode must be complete before the payload is handed over.
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        counters = dict(result.counters)
        payload_bytes = sum(
            tensor.numel() * tensor.element_size() for tensor in result.members.values()
        )
        counters['payload_bytes'] = payload_bytes
        metadata = self._metadata(
            encoder,
            generation,
            is_full_sync=False,
            dense_records=result.dense_records,
            counters=counters,
            changed_mask=result.changed_mask,
        )
        put_seconds = self._publish(result.members, metadata, generation)
        # The baseline is rank-local, so it may advance once the immutable payload
        # is out.  A failed PUT raises instead of leaving a silently advanced
        # baseline.  The advance itself is deferred to advance_baseline() so the
        # caller can dispatch the readers first.
        self._pending_advance = (encoder, currents, result.dense_records)
        self._baseline_ready = True
        self._last_dense_records = result.dense_records
        self._last_changed_mask = result.changed_mask
        elapsed = time.perf_counter() - began
        self._last_sparse_seconds = elapsed
        return {
            'kind': 'sparse_fsdp_shards',
            'mode': 'sparse',
            'generation': generation,
            'gather_seconds': 0.0,
            'record_count': counters['record_count'],
            'tensor_count': counters['record_count'],
            'changed_elements': counters['changed_elements'],
            'total_elements': counters['total_elements'],
            'sparse_count': counters['sparse_count'],
            'dense_count': counters['dense_count'],
            'unchanged_count': counters['unchanged_count'],
            'coord_elements': counters['coord_elements'],
            'payload_bytes': payload_bytes,
            'encode_seconds': result.encode_seconds,
            'put_seconds': put_seconds,
            'baseline_seconds': 0.0,
            'strategy_seconds': elapsed,
        }

    def advance_baseline(self) -> None:
        '''Fold the last published delta into this rank's host baseline.

        Kept out of update() so the caller can dispatch the readers first: the
        advance only reads the immutable publish arenas and writes host memory,
        so it overlaps the reader round trip instead of serialising ahead of it.
        A full sync already packed the baseline before publishing, so there is
        nothing pending for it.
        '''

        pending, self._pending_advance = self._pending_advance, None
        if pending is None:
            return
        encoder, currents, dense_records = pending
        began = time.perf_counter()
        encoder.advance_baseline(currents, dense_records)
        self._last_profile['baseline_seconds'] = time.perf_counter() - began

    def _metadata(self, encoder: GpuDeltaEncoder, generation: int, **kwargs) -> SparseUpdateMetadata:
        return SparseUpdateMetadata(
            generation=generation,
            writer_rank=self.rank,
            writer_world_size=self.world_size,
            static_digest=encoder.digest,
            value_dtype=str(encoder.dtype),
            coord_dtype=str(COORD_DTYPE),
            **kwargs,
        )

    def _publish(self, members: dict, metadata: SparseUpdateMetadata, generation: int) -> float:
        '''One zero-copy batched PUT, then the deterministic manifest key.'''

        from mooncake.structured_object_store import StructuredObjectPayload

        partition, manifest_slot = sparse_object_keys(
            self.model_update_name, generation, self.rank
        )
        payload = StructuredObjectPayload(
            metadata=metadata.to_dict(), buffers=_zero_copy_members(members)
        )
        began = time.perf_counter()
        reference = self._transfer.put_structured_object(payload, partition=partition)
        manifest_key = getattr(reference, 'manifest_key', None)
        if not manifest_key:
            raise RuntimeError('Mooncake returned no manifest key for the published object')
        self._store.put(manifest_slot, manifest_key.encode('utf-8'))
        return time.perf_counter() - began

    # --------------------------------------------------------------- reporting

    def record_reader_results(self, reader_results: list) -> None:
        '''Attach reader-reported totals to this rank's profile. Writer leader only.'''

        reports = _flatten_reports(reader_results)
        self._last_profile['reader_payload_bytes_sum'] = sum(
            int(report.get('payload_bytes', 0)) for report in reports
        )
        self._last_profile['reader_commit_ack_count'] = len(reports)

    def benchmark_profile(self) -> dict:
        '''Leader profile carrying cluster-wide counters.

        Reporting only, and only for the leader: it folds in what every other
        rank already published for this generation, which is exactly what the
        benchmark compares against the mutation it materialized.  Memoized per
        generation because it is read after the timed update, never inside it.
        '''

        if self._profile_cache is not None and self._profile_cache[0] == self.generation:
            return dict(self._profile_cache[1])
        profile = dict(self._last_profile)
        if self.world_size > 1:
            peers = self._peer_metadata()
            payload_bytes = int(profile.get('payload_bytes', 0))
            changed_elements = int(profile.get('changed_elements', 0))
            for metadata in peers:
                payload_bytes += int(metadata.counters.get('payload_bytes', 0))
                changed_elements += int(metadata.counters.get('changed_elements', 0))
            profile['payload_bytes'] = payload_bytes
            profile['put_payload_bytes'] = payload_bytes
            profile['changed_elements'] = changed_elements
            if profile.get('mode') == 'sparse':
                encoder = self._encoder
                dense = set(self._last_dense_records)
                for metadata in peers:
                    dense.update(metadata.dense_records)
                changed_count = union_record_mask_count(
                    [self._last_changed_mask] + [metadata.changed_mask for metadata in peers],
                    encoder.count,
                )
                profile['tensor_count'] = encoder.count
                profile['total_elements'] = encoder.global_elements
                profile['sparse_tensor_count'] = changed_count - len(dense)
                profile['dense_tensor_count'] = len(dense)
                profile['unchanged_tensor_count'] = encoder.count - changed_count
        self._profile_cache = (self.generation, dict(profile))
        return profile

    def _peer_metadata(self) -> list:
        '''Read every other rank's handle in one batch, then describe them concurrently.'''

        slots = [
            sparse_object_keys(self.model_update_name, self.generation, rank)[1]
            for rank in range(self.world_size)
            if rank != self.rank
        ]
        if not slots:
            return []
        manifest_keys = read_manifest_slots(self._store, slots)
        with ThreadPoolExecutor(max_workers=len(slots)) as pool:
            return list(pool.map(self._describe_key, manifest_keys))

    def _describe_key(self, manifest_key: str) -> SparseUpdateMetadata:
        description = self._transfer.describe(
            self._transfer.read_spec({'manifest_key': manifest_key})
        )
        return SparseUpdateMetadata.from_dict(description.metadata)
