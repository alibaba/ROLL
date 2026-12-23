'''Rank-local FSDP sparse weight writer.

Each generation publishes exactly one Mooncake structured object per writer
rank, straight out of pre-registered GPU arenas, plus one deterministic
manifest key so readers can find it.  Nothing is gathered: the change set and
the payload are rank-local, and the payload is the post-update value of every
changed element rather than a difference.  Only scalar changed/total counters
are reduced so every writer takes the same sparse-or-dense route for a
generation, weighted by the number of elements each rank owns.
'''

from __future__ import annotations

import json
import logging
from dataclasses import replace
import os
import time
from typing import Any, Optional

import torch
import torch.distributed as dist

from .contracts import (
    SparseUpdateMetadata,
    iter_fsdp2_local_canonical_shards,
    sparse_object_keys,
    static_record_key,
)
from .gpu_delta_codec import COORD_DTYPE, GpuDeltaEncoder, SparseCapacityError

logger = logging.getLogger(__name__)

# Mooncake answers -600 when a caller-owned buffer is already registered.  The
# transfer layer registers the same arenas it is handed, so a re-registration
# here is the normal case, not an error.
_STATUS_ALREADY_REGISTERED = -600

# How many arena growths one generation may trigger before the writer gives up
# and republishes the rank in full.  Every attempt doubles the arena that
# overflowed, so four of them cover a delta sixteen times the current arena.
_CAPACITY_ATTEMPTS = 4

# Every rank answers with the same keys whatever branch it took.  The cluster
# metric reducer aggregates with the first rank's keys and indexes every other
# rank's dict through them, so a rank that published dense must still carry the
# sparse counters, as zeros, rather than omit them.
_PROFILE_FIELDS = (
    'gather_seconds',
    'record_count',
    'tensor_count',
    'changed_elements',
    'total_elements',
    'sparse_count',
    'dense_count',
    'unchanged_count',
    'coord_elements',
    'sparse_tensor_count',
    'dense_tensor_count',
    'unchanged_tensor_count',
    'payload_bytes',
    'encode_seconds',
    'put_seconds',
    'baseline_seconds',
    'strategy_seconds',
    'capacity_growths',
    'full_fallback',
    'baseline_pack_seconds',
)


def _profile(kind: str, mode: str, generation: int, **values) -> dict:
    '''Build one rank's update profile with the full, mode-independent key set.'''

    profile = {name: 0 for name in _PROFILE_FIELDS}
    profile.update(values)
    profile['kind'] = kind
    profile['mode'] = mode
    profile['generation'] = generation
    return profile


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
    '''Rank-local FSDP weight updater; only the route counters are reduced.'''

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
        self._te: Any = None
        self.te_source = None
        self._encoder: Optional[GpuDeltaEncoder] = None
        self._currents: Optional[list] = None
        self._model_id: Optional[int] = None
        self._shard_names: tuple = ()
        self._param_refs: tuple = ()
        self._baseline_ready = False
        self._pending_advance: Optional[tuple] = None
        self._pending_route: Optional[tuple] = None
        self._published_bundles: list = []
        self._arenas_registered = False
        self._prewarm_metrics: dict = {}

    # ------------------------------------------------------------------- setup

    def attach_model_update_name(self, model_update_name: str) -> None:
        self.model_update_name = model_update_name
        self.publish_static_record_table()

    def publish_static_record_table(self) -> None:
        '''Publish this rank's static record table under the final group name.

        Readers build both plans from the table. The writer does not build a
        read plan: target geometry exists only on the reader.
        '''

        if self._encoder is None:
            raise RuntimeError('cannot publish a static record table before prewarm')
        self._ensure_transfer()
        table = self._encoder.record_table()
        body = json.dumps(
            {
                'static_digest': self._encoder.digest,
                'record_table': table,
            },
            separators=(',', ':'),
            sort_keys=True,
        )
        slot = static_record_key(self.model_update_name, self.rank)
        self._replace_manifest_slot(slot, body)
        logger.info(
            '[FSDPSparseWriter] rank %d published static record table (%d bytes)',
            self.rank, len(body),
        )

    def begin_prewarm(self) -> dict:
        '''Capture static rank-local geometry before the first update.

        Runs while the training model still holds its shard shapes, without
        keeping tensor references alive across the offload.  Arena allocation
        and RDMA registration are deferred to finish_prewarm() so the GPU
        memory is free again by then.
        '''

        began = time.perf_counter()
        self._ensure_transfer()
        transfer_seconds = time.perf_counter() - began
        inventory_began = time.perf_counter()
        shards = iter_fsdp2_local_canonical_shards(self.model, self.is_lora)
        self._shard_names = tuple(spec.tensor_id for spec in shards)
        if self.is_lora:
            self._param_refs = ()
        else:
            params = dict(self.model.named_parameters())
            self._param_refs = tuple(params[name] for name in self._shard_names)
        self._encoder = GpuDeltaEncoder(shards, publish_dtype=self._publish_dtype())
        self._currents = []
        self._model_id = id(self.model)
        self._baseline_ready = False
        inventory_seconds = time.perf_counter() - inventory_began
        self._prewarm_metrics = {
            'transfer_init_seconds': transfer_seconds,
            'inventory_seconds': inventory_seconds,
            'arena_prepare_seconds': 0.0,
        }
        return dict(self._prewarm_metrics)

    def finish_prewarm(self) -> dict:
        '''Allocate and register the publish arenas on the now-free GPU.'''

        began = time.perf_counter()
        if self._encoder is not None and not self._arenas_registered:
            self._register_arenas()
            self._arenas_registered = True
        prepare_seconds = time.perf_counter() - began
        metrics = dict(self._prewarm_metrics)
        metrics['arena_prepare_seconds'] = prepare_seconds
        self._prewarm_metrics = metrics
        return metrics

    def _ensure_transfer(self) -> None:
        if self._transfer is not None:
            return
        from .te_direct import enabled, open_engine
        if enabled(self.worker_config):
            self._te = open_engine()
            self._transfer = self._te
            self.te_source = None
            return
        # Fail loudly: silently publishing nothing would make the reader apply a
        # stale baseline while the benchmark still reported success.
        from mooncake.structured_object_store import MooncakeBundleTransfer
        from roll.mooncake.store import get_mooncake_storage_client

        self._store = get_mooncake_storage_client()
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
            self._shard_names = tuple(spec.tensor_id for spec in shards)
            if self.is_lora:
                self._param_refs = ()
            else:
                params = dict(self.model.named_parameters())
                self._param_refs = tuple(params[name] for name in self._shard_names)
            self._encoder = GpuDeltaEncoder(shards, publish_dtype=self._publish_dtype())
            self._currents = [spec.tensor for spec in shards]
            self._model_id = id(self.model)
            self._baseline_ready = False
            if not self._arenas_registered:
                self._register_arenas()
                self._arenas_registered = True
            logger.info(
                '[FSDPSparseWriter] rank %d encoder ready: %d records, %.2f GiB baseline',
                self.rank, self._encoder.count,
                self._encoder.total_elements * self._encoder.dtype.itemsize / 2 ** 30,
            )
        else:
            # FSDP2 moves the model off the GPU between operations and back on
            # before an update, which replaces the parameter storage.  A handle
            # captured at inventory time would then read freed memory, so every
            # generation re-reads the live shards.  Placement and shapes are
            # unchanged, so the encoder and its registered arenas stay valid.
            fresh = self._current_tensors()
            moved = sum(
                1 for old, new in zip(self._currents, fresh)
                if old.data_ptr() != new.data_ptr()
            )
            if moved:
                logger.info(
                    '[FSDPSparseWriter] rank %d generation %d re-bound %d of %d shard handles',
                    self.rank, self.generation, moved, len(fresh),
                )
            self._currents = fresh
        return self._encoder, self._currents

    def _current_tensors(self) -> list:
        '''Refresh the live shard handles without recomputing static geometry.

        FSDP2 replaces parameter storage between offload and reload, so the
        tensor handles have to be refreshed every generation.  Names, boxes,
        and global offsets are fixed for the model, however, and walking the
        full ``compute_local_shape_and_global_offset`` path for ~19k records
        cost about a second per generation.  Resolve the same ordered names
        from one named-parameter table instead; fall back to the full static
        walk if the model layout changed.
        '''

        if self.is_lora or not self._shard_names:
            shards = iter_fsdp2_local_canonical_shards(self.model, self.is_lora)
            return [spec.tensor for spec in shards]
        from torch.distributed.tensor import DTensor

        # FSDP's offload/reload keeps the nn.Parameter objects stable and swaps
        # only their local storage, so a cached reference list avoids walking
        # and rebuilding the 18k-entry named_parameters table every generation.
        refs = self._param_refs
        if len(refs) != len(self._shard_names):
            parameters = dict(self.model.named_parameters())
            if any(name not in parameters for name in self._shard_names):
                shards = iter_fsdp2_local_canonical_shards(self.model, self.is_lora)
                self._param_refs = tuple(parameters[spec.tensor_id] for spec in shards)
                return [spec.tensor for spec in shards]
            refs = tuple(parameters[name] for name in self._shard_names)
            self._param_refs = refs
        tensors = []
        for parameter in refs:
            source = parameter.data if hasattr(parameter, 'data') else parameter
            local = source.to_local() if isinstance(source, DTensor) else source
            tensors.append(local)
        if self._currents:
            expected = [tuple(tensor.shape) for tensor in self._currents]
        elif self._encoder is not None:
            expected = [tuple(shape) for shape in self._encoder.source_shapes]
        else:
            expected = []
        actual = [tuple(tensor.shape) for tensor in tensors]
        if actual != expected:
            shards = iter_fsdp2_local_canonical_shards(self.model, self.is_lora)
            params = dict(self.model.named_parameters())
            self._param_refs = tuple(params[spec.tensor_id] for spec in shards)
            return [spec.tensor for spec in shards]
        return tensors

    def _publish_dtype(self) -> Optional[torch.dtype]:
        '''The dtype the inference engine holds, which is FSDP's param_dtype.

        Mixed precision keeps float32 master weights and computes in
        param_dtype, so the published value is one cast of the master weight.
        Publishing the storage dtype instead would double the payload and make
        every element look changed, because a float32 update of 1e-6 rounds
        away in bfloat16 but not in float32.
        '''

        from roll.utils.functionals import parse_dtype

        strategy = getattr(self.worker_config, 'strategy_args', None)
        config = getattr(strategy, 'strategy_config', None) or {}
        value = config.get('param_dtype')
        if value is not None:
            return parse_dtype(value)
        if config.get('enable_mix_precision', True):
            return torch.bfloat16
        return None

    def _register_arenas(self, arenas: Optional[tuple] = None) -> None:
        '''Register the publish arenas once, outside any timed update.'''

        targets = self._encoder.registered_arenas() if arenas is None else arenas
        if self._te is not None:
            for arena in targets:
                self._te.register(int(arena.data_ptr()), int(arena.numel() * arena.element_size()))
            return
        register = getattr(self._store, 'register_buffer', None)
        if not callable(register):
            return
        for arena in targets:
            status = register(arena.data_ptr(), arena.numel() * arena.element_size())
            if status not in (None, 0):
                # The store reports a buffer it could not map with the same code
                # it uses for a repeat registration, so log every non-zero answer
                # with the allocation it refers to.  A GPU arena taken from an
                # expandable segment lands here and only fails later, at PUT time,
                # with AddressNotRegistered.
                logger.warning(
                    '[FSDPSparseWriter] rank %d register_buffer(%s, %d B) answered %s',
                    self.rank, arena.device.type, arena.numel() * arena.element_size(), status,
                )
            if status not in (None, 0, _STATUS_ALREADY_REGISTERED):
                raise RuntimeError(f'Mooncake register_buffer failed with status {status}')

    def _retire_arenas(self, arenas: tuple) -> None:
        '''Drop the registrations of buffers that a capacity growth replaced.

        Only reached on the rare post-growth path, and only when the store
        exposes registrations at all.  The caller keeps the retired tensors
        alive until this returns, so their addresses are still meaningful.
        '''

        if self._te is not None:
            for arena in arenas:
                self._te.forget(int(arena.data_ptr()))
            return
        unregister = getattr(self._store, 'unregister_buffer', None)
        if not callable(unregister):
            return
        for arena in arenas:
            unregister(arena.data_ptr())

    def _sparsity_ratio(self) -> float:
        # Test-only override. Same unit as the config field: 0.2 means 0.2%.
        # Unset leaves the code default of 0.2 untouched.
        override = os.environ.get('ROLL_SPARSE_COO_RATIO_THRESHOLD')
        if override is not None and override.strip() != '':
            percentage = float(override)
        else:
            percentage = float(getattr(
                self.worker_config, 'sparse_model_update_coo_ratio_threshold', 0.2
            ))
        return percentage / 100.0

    # ------------------------------------------------------------------ update

    def change_stats(self, generation: int) -> tuple[int, int, bool]:
        '''Return this rank's (changed, total, force_dense) routing counters.'''

        self.generation = int(generation)
        self._pending_route = None
        if self._encoder is not None and self._model_id != id(self.model):
            self._baseline_ready = False
        frequency = int(getattr(self.worker_config, 'sparse_model_update_full_sync_frequency', 0) or 0)
        forced = (
            self.force_full_sync
            or not self._baseline_ready
            or (frequency > 0 and self.generation % frequency == 0)
        )
        self.force_full_sync = False
        if forced:
            return 0, 0, True
        self._ensure_transfer()
        encoder, currents = self._inventory()
        changed = encoder.changed_count(currents)
        # The sparse and dense writers consume the same immutable live handles
        # immediately after the route decision.  Keep this inventory so the
        # selected path does not walk 18k parameters and rebind every shard a
        # second time before its first copy/compare pass.
        self._pending_route = (self.generation, encoder, currents)
        return changed, int(encoder.total_elements), False

    def dense_update(self, generation: int) -> dict:
        began = time.perf_counter()
        self.generation = int(generation)
        self.force_full_sync = False
        self._ensure_transfer()
        pending, self._pending_route = self._pending_route, None
        if pending is not None and pending[0] == self.generation:
            encoder, currents = pending[1:]
        else:
            encoder, currents = self._inventory()
        profile = self._full_update(encoder, currents, self.generation)
        profile['update_seconds'] = time.perf_counter() - began
        return profile

    def update(self, generation: int) -> dict:
        '''Publish this rank's changed values. Strictly zero all-gather.'''

        began = time.perf_counter()
        self.generation = generation
        self._ensure_transfer()
        pending, self._pending_route = self._pending_route, None
        if pending is not None and pending[0] == generation:
            encoder, currents = pending[1:]
        else:
            encoder, currents = self._inventory()
        frequency = int(getattr(self.worker_config, 'sparse_model_update_full_sync_frequency', 0) or 0)
        is_full = (
            self.force_full_sync
            or not self._baseline_ready
            or (frequency > 0 and generation % frequency == 0)
        )
        self.force_full_sync = False
        if is_full:
            raise RuntimeError('sparse reshard requires a captured baseline; a full change must use dense reshard')
        profile = self._sparse_update_within_capacity(encoder, currents, generation)
        profile['update_seconds'] = time.perf_counter() - began
        return profile

    def _sparse_update_within_capacity(
        self, encoder: GpuDeltaEncoder, currents: list, generation: int
    ) -> dict:
        '''Publish this rank's delta, growing a publish arena if it does not fit.

        A capacity overflow is a sizing event, never a reason to republish the
        whole rank: the dense payload is orders of magnitude larger than the
        delta and would make this one rank the straggler every reader waits on.
        Growth happens before anything is published, is bounded, and is kept for
        later generations, so the steady state still costs exactly one encode
        pass and nothing else.

        The whole-rank publish survives only as the last resort, for the case
        where the arena already covers the shard and cannot grow: there the
        delta really is the shard.
        '''

        growths = 0
        while True:
            try:
                profile = self._sparse_update(encoder, currents, generation)
            except SparseCapacityError as error:
                if growths >= _CAPACITY_ATTEMPTS:
                    break
                retired = encoder.publish_arenas(error.kind)
                arenas = encoder.grow_publish_arena(error.kind, error.required)
                if not arenas:
                    break
                growths += 1
                self._register_arenas(arenas)
                self._retire_arenas(retired)
                logger.warning(
                    '[FSDPSparseWriter] rank %d generation %d outgrew the %s arena (%s);'
                    ' re-encoded at %d elements',
                    self.rank, generation, error.kind, error, arenas[0].numel(),
                )
            else:
                profile['capacity_growths'] = growths
                return profile
        logger.error(
            '[FSDPSparseWriter] rank %d generation %d does not fit any publish arena;'
            ' republishing the rank in full as a last resort',
            self.rank, generation,
        )
        profile = self._full_update(encoder, currents, generation)
        profile['capacity_growths'] = growths
        profile['full_fallback'] = 1
        return profile

    def _full_update(self, encoder: GpuDeltaEncoder, currents: list, generation: int) -> dict:
        '''Publish the whole rank-local shard as packed dense members.'''

        began = time.perf_counter()
        pack_began = time.perf_counter()
        encoder.store_baseline(currents)
        pack_seconds = time.perf_counter() - pack_began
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
                'total_elements': encoder.total_elements,
                'payload_bytes': payload_bytes,
            },
            record_table=encoder.record_table(),
        )
        put_seconds = self._publish(members, metadata, generation)
        encoder.mark_full_sync()
        self._baseline_ready = True
        return _profile(
            'full_fsdp_shards',
            'full',
            generation,
            record_count=encoder.count,
            tensor_count=encoder.count,
            changed_elements=encoder.total_elements,
            total_elements=encoder.total_elements,
            dense_tensor_count=encoder.count,
            payload_bytes=payload_bytes,
            put_seconds=put_seconds,
            baseline_pack_seconds=pack_seconds,
            strategy_seconds=time.perf_counter() - began,
        )

    def _sparse_update(self, encoder: GpuDeltaEncoder, currents: list, generation: int) -> dict:
        '''Delta, decide, publish. Every step is one fused pass over the shard.'''

        began = time.perf_counter()
        threshold = float(getattr(self.worker_config, 'sparse_model_update_threshold', 0.0) or 0.0)
        # The 0.2% figure is the cluster route, not a per-record cutoff.
        # Reusing it here sent a whole tensor once 0.2% of it changed.
        result = encoder.encode(
            currents,
            sparsity_ratio_threshold=encoder.dense_promotion_ratio(),
            threshold=threshold,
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
        )
        put_seconds = self._publish(result.members, metadata, generation)
        # The baseline is rank-local, so it may advance once the immutable payload
        # is out.  A failed PUT raises instead of leaving a silently advanced
        # baseline.  The advance itself is deferred to advance_baseline() so the
        # caller can dispatch the readers first.
        self._pending_advance = (encoder, currents, result.dense_records)
        self._baseline_ready = True
        elapsed = time.perf_counter() - began
        return _profile(
            'sparse_fsdp_shards',
            'sparse',
            generation,
            record_count=counters['record_count'],
            tensor_count=counters['record_count'],
            changed_elements=counters['changed_elements'],
            total_elements=counters['total_elements'],
            sparse_count=counters['sparse_count'],
            dense_count=counters['dense_count'],
            unchanged_count=counters['unchanged_count'],
            coord_elements=counters['coord_elements'],
            sparse_tensor_count=counters['sparse_count'],
            dense_tensor_count=counters['dense_count'],
            unchanged_tensor_count=counters['unchanged_count'],
            payload_bytes=payload_bytes,
            encode_seconds=result.encode_seconds,
            put_seconds=put_seconds,
            strategy_seconds=elapsed,
        )

    def advance_baseline(self) -> None:
        '''Fold the last published values into this rank's host baseline.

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
        encoder.advance_baseline(currents, dense_records)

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
        from .te_direct import publish_members

        metadata = self._column_group(members, metadata)
        if self._te is not None:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            began = time.perf_counter()
            self.te_source = publish_members(self._te, members, metadata, self.rank, generation)
            return time.perf_counter() - began
        partition, manifest_slot = sparse_object_keys(
            self.model_update_name, generation, self.rank
        )
        payload = StructuredObjectPayload(
            metadata=metadata.to_dict(), buffers=_zero_copy_members(members)
        )
        self._release_previous_bundle()
        began = time.perf_counter()
        reference = self._transfer.put_structured_object(payload, partition=partition)
        manifest_key = getattr(reference, 'manifest_key', None)
        if not manifest_key:
            raise RuntimeError('Mooncake returned no manifest key for the published object')
        self._replace_manifest_slot(manifest_slot, manifest_key)
        self._published_bundles.append(reference)
        return time.perf_counter() - began

    def _release_previous_bundle(self) -> None:
        previous = self._published_bundles
        self._published_bundles = []
        if not previous or self._transfer is None:
            return
        for bundle in previous:
            try:
                self._transfer.remove_bundle(bundle)
            except Exception as exc:
                logger.warning(
                    "[FSDPSparseWriter] rank %d could not remove a finished bundle: %s",
                    self.rank, exc,
                )

    def _column_group(self, members: dict, metadata):
        # Pack full-width row-parallel records by infer TP rank before the PUT.
        # Sparse COO members stay unchanged. No qualifying record keeps the
        # original buffer and does not advertise a grouped layout.
        from .column_group import infer_tensor_parallel
        from .gpu_delta_codec import DENSE_MEMBER

        dense = members.get(DENSE_MEMBER)
        if dense is None:
            return metadata
        tp = infer_tensor_parallel(self.pipeline_config)
        if tp <= 1:
            return metadata
        encoder = self._encoder
        if metadata.is_full_sync:
            record_ids = range(encoder.count)
        else:
            record_ids = metadata.dense_records
        member, ids = encoder.regroup_dense(dense, record_ids, tp)
        if not ids:
            return metadata
        members[DENSE_MEMBER] = member[DENSE_MEMBER]
        grouped_arena = getattr(encoder, "_grouped", None)
        if grouped_arena is not None:
            self._register_arenas((grouped_arena,))
        grouped_bytes = sum(encoder.numels[record] for record in ids) * dense.element_size()
        logger.info(
            '[FSDPSparseWriter] column-group tp=%d records=%d bytes=%.1fMiB',
            tp, len(ids), grouped_bytes / 2 ** 20,
        )
        return replace(
            metadata,
            column_group_tp=tp,
            column_grouped_records=tuple(int(record) for record in ids),
        )
    def _replace_manifest_slot(self, slot: str, manifest_key: str) -> None:
        payload = manifest_key.encode('utf-8')
        removed = self._store.remove(slot, True)
        if removed not in (0, -704, -706):
            raise RuntimeError(
                f'Mooncake refused to replace manifest slot {slot}: remove={removed}'
            )
        status = self._store.put(slot, payload)
        if status != 0:
            raise RuntimeError(
                f'Mooncake refused to publish manifest slot {slot}: put={status}'
            )
        confirmed = self._store.get(slot)
        if bytes(confirmed or b'') != payload:
            raise RuntimeError(
                f'manifest slot {slot} does not name the published manifest'
            )

