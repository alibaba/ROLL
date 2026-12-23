import numpy as np

import torch
from roll.utils.sparse_weight.column_group import can_regroup, regroup_flat, wire_element
from roll.utils.sparse_weight.contracts import SparseUpdateMetadata
from roll.utils.sparse_weight.dense_direct import direct_span

def main():
    torch.manual_seed(0)
    tp = 8
    tensor = torch.arange(256 * 1024, dtype=torch.float32).view(256, 1024)
    tail = torch.arange(17, dtype=torch.float32) + 3
    flat = torch.cat((tensor.reshape(-1), tail))
    records = [
        ("layers.0.mlp.experts.3.down_proj.weight", 256, 1024, 256 * 1024, True),
        ("layers.0.input_layernorm.weight", 17, 1, 17, False),
    ]
    out, positions = regroup_flat(flat, records, tp)
    assert positions == (0,)
    assert out.shape == flat.shape
    assert out.data_ptr() != flat.data_ptr()
    rank = 5
    block = tensor[:, 640:768].reshape(-1)
    start = rank * 256 * 128
    got = out[start:start + block.numel()]
    if not torch.equal(got, block):
        raise SystemExit("rank 5 block mismatch")
    if not torch.equal(out[-17:], tail):
        raise SystemExit("ungrouped tail changed")
    # A column slice must stay in the original order.
    assert can_regroup(
        "layers.0.self_attn.o_proj.weight", 256, 1024, 256 * 1024, tp, (256, 1024), (0, 0)
    )
    assert not can_regroup(
        "layers.0.self_attn.o_proj.weight", 256, 128, 256 * 128, tp, (256, 1024), (0, 640)
    )
    assert not can_regroup(
        "layers.0.mlp.gate_proj.weight", 256, 1024, 256 * 1024, tp, (256, 1024), (0, 0)
    )
    same, none = regroup_flat(flat, [records[0][:4] + (False,), records[1]], tp)
    assert same is flat and none == ()
    # Reader of TP rank 5 sees only its 128 columns. The source byte still names
    # the original row start; the published offset must be the regrouped block.
    class View:
        def __init__(self, weight):
            self.tensor = weight
            self.physical = weight
            self.element_offset = 0
    class Plan:
        record_names = ("layers.0.mlp.experts.3.down_proj.weight", "layers.0.input_layernorm.weight")
        record_shapes = ((256, 1024), (17, 1))
    class Meta:
        is_full_sync = True
        dense_records = ()
        column_group_tp = tp
        column_grouped_records = (0,)
    class Fetch:
        dtype = torch.float32
        plan = Plan()
        metadata = Meta()
        spec = object()
    reader = type("R", (), {})()
    reader._view_list = [View(torch.empty(256, 128))]
    fragment = (0, 256 * 1024 * 4, 256, 1024, 0, 0, 0, 640, 128)
    span = direct_span(reader, Fetch(), fragment, tp, [0, 1], [0, 256 * 1024, 256 * 1024 + 17], {0})
    assert span["mode"] == "direct"
    assert span["source_byte"] == start * 4
    assert span["nbytes"] == 256 * 128 * 4
    assert wire_element(0, 640, 256, 1024, tp) == start
    # A partial row range inside the same block stays contiguous.
    fragment = (10 * 1024 * 4, 4 * 1024 * 4, 4, 1024, 0, 10, 0, 640, 128)
    span = direct_span(reader, Fetch(), fragment, tp, [0, 1], [0, 256 * 1024, 256 * 1024 + 17], {0})
    partial = wire_element(10, 640, 256, 1024, tp)
    assert span["source_byte"] == partial * 4
    assert torch.equal(out[partial:partial + 4 * 128], tensor[10:14, 640:768].reshape(-1))
    try:
        direct_span(reader, Fetch(), (0, 256 * 1024 * 4, 256, 1024, 0, 0, 0, 640, 64), tp, [0, 1], [0, 256 * 1024, 256 * 1024 + 17], {0})
    except RuntimeError as error:
        assert "not a single contiguous TP block" in str(error)
    else:
        raise SystemExit("misaligned grouped fragment did not fail")
    # A contiguous 1-D vector is placed directly into its owner buffer.
    vector = torch.empty(17, dtype=torch.float32)

    class VectorPlan:
        record_names = ("layers.0.input_layernorm.weight",)
        record_shapes = ((17, 1),)

    class VectorMeta:
        is_full_sync = True
        dense_records = ()
        column_group_tp = tp
        column_grouped_records = ()

    class VectorFetch:
        dtype = torch.float32
        plan = VectorPlan()
        metadata = VectorMeta()
        spec = object()

    vector_reader = type("VectorReader", (), {})()
    vector_reader._view_list = [View(vector)]
    vector_fragment = (0, 17 * 4, 17, 1, 0, 0, 0, 0, 1)
    vector_span = direct_span(
        vector_reader, VectorFetch(), vector_fragment, tp, [0], [0, 17], set()
    )
    assert vector_span["mode"] == "direct"
    assert vector_span["dest_byte"] == 0
    assert vector_span["nbytes"] == 17 * 4
    assert vector_span["owner"] is vector
    vector_fragment = (0, 17 * 4, 17, 1, 0, 1, 0, 0, 1)
    assert (
        direct_span(
            vector_reader, VectorFetch(), vector_fragment, tp, [0], [0, 17], set()
        )
        is None
    )
    meta = SparseUpdateMetadata(
        generation=1, writer_rank=0, writer_world_size=8, static_digest="d",
        value_dtype="torch.bfloat16", coord_dtype="torch.int32", is_full_sync=True,
        column_group_tp=8, column_grouped_records=(0, 4),
    )
    restored = SparseUpdateMetadata.from_dict(meta.to_dict())
    assert restored.column_grouped_records == (0, 4)
    assert restored.column_group_tp == 8
    from roll.utils.sparse_weight.dense_direct import _place
    spec_a, spec_b = object(), object()
    owners = [torch.empty(32, dtype=torch.uint8) for _ in range(3)]
    batched = []
    batch_calls = []

    class BatchReader:
        def __init__(self):
            self._direct_owners = {}

        def _register(self, owner):
            return None

        def _materialize_groups(self, spec_arg, groups):
            batched.append((spec_arg, tuple(len(items) for _owner, _regions, items in groups)))
            return 1

        def _materialize_groups_batch(self, spec_groups):
            batch_calls.append(tuple(spec for spec, _groups in spec_groups))
            for spec_arg, groups in spec_groups:
                batched.append((spec_arg, tuple(len(items) for _owner, _regions, items in groups)))
            return 1

        def _materialize(self, *args):
            raise AssertionError("single-owner read on the success path")

        def _staging_buffer(self, *args):
            raise AssertionError("copy on the success path")

    spans = [
        dict(mode="direct", spec=spec_a, owner=owners[0], source_byte=0, nbytes=4, dest_byte=0),
        dict(mode="direct", spec=spec_a, owner=owners[0], source_byte=4, nbytes=4, dest_byte=4),
        dict(mode="direct", spec=spec_a, owner=owners[1], source_byte=0, nbytes=8, dest_byte=0),
        dict(mode="direct", spec=spec_b, owner=owners[2], source_byte=0, nbytes=4, dest_byte=0),
    ]
    placed, copied, ranges = _place(BatchReader(), spans)
    assert (placed, copied, ranges) == (20, 0, 3)
    assert {spec: groups for spec, groups in batched} == {spec_a: (1, 1), spec_b: (1,)}
    assert all(len(groups) > 1 or spec is spec_b for spec, groups in batched)
    assert any(len(groups) == 2 for _spec, groups in batched)
    assert len(batch_calls) == 1
    assert {id(spec) for spec in batch_calls[0]} == {id(spec_a), id(spec_b)}

    from roll.utils.sparse_weight.dense_direct import (
        _registered,
        direct_owner_candidates,
        owner_registration_key,
    )

    matrix_owner = torch.empty(4, 4)
    vector_owner = torch.empty(4)
    fused_owner = torch.empty(2, 4, 4)
    candidate_views = [
        View(matrix_owner),
        View(vector_owner),
        View(fused_owner[0]),
    ]
    candidate_views[2].physical = fused_owner
    assert direct_owner_candidates(candidate_views) == (
        matrix_owner,
        vector_owner,
        fused_owner,
    )

    class RegistrationReader:
        def __init__(self):
            self._direct_owners = {}
            self.registered = []

        def _register(self, owner):
            self.registered.append(owner.data_ptr())

    reg_reader = RegistrationReader()
    weight = torch.empty(8, dtype=torch.uint8)
    old_key = owner_registration_key(weight)
    assert _registered(reg_reader, weight)
    assert _registered(reg_reader, weight)
    assert len(reg_reader.registered) == 1
    weight.set_(torch.empty(16, dtype=torch.uint8))
    assert owner_registration_key(weight) != old_key
    assert _registered(reg_reader, weight)
    assert len(reg_reader.registered) == 2
    assert old_key not in reg_reader._direct_owners

    singles = []

    class FallbackReader(BatchReader):
        def _materialize_groups_batch(self, spec_groups):
            raise RuntimeError("batch down")

        def _materialize(self, spec_arg, owner, regions, items):
            singles.append((spec_arg, len(items)))

    placed, copied, ranges = _place(FallbackReader(), spans)
    assert (placed, copied, ranges) == (20, 0, 3)
    assert sorted(singles, key=lambda item: (id(item[0]), item[1])) == sorted(
        [(spec_a, 1), (spec_a, 1), (spec_b, 1)], key=lambda item: (id(item[0]), item[1])
    )
    # One destination with more ranges than the per-call budget must be split
    # without dropping or reordering any range.
    import sys
    import types
    from roll.utils.sparse_weight.vllm_reader import VllmSparseReader

    class FakeStore:
        def __init__(self):
            self.unregistered = []
            self.registered = []

        def register_buffer(self, pointer, size):
            self.registered.append((pointer, size))
            return 0 if pointer == 0x4000 else -600

        def unregister_buffer(self, pointer):
            self.unregistered.append(pointer)

    class FakeBuffer:
        def __init__(self, pointer):
            self._pointer = pointer

        def data_ptr(self):
            return self._pointer

        def numel(self):
            return 8

        def element_size(self):
            return 1

    sleep_reader = VllmSparseReader.__new__(VllmSparseReader)
    sleep_reader._preregistered = True
    sleep_reader._store = FakeStore()
    sleep_reader._owned_registrations = {0x1000, 0x2000, 0x3000}
    sleep_reader._direct_owners = {
        ('a', 0x1000, 8, 'cuda:0'): True,
        ('b', 0x1000, 8, 'cuda:0'): True,
        ('c', 0x2000, 8, 'cuda:0'): False,
    }
    sleep_reader._staging = {
        'dense:0': FakeBuffer(0x3000),
        'dense:1': FakeBuffer(0x1000),
    }
    sleep_reader._index_reads = {'dense': object()}
    sleep_reader._window_events = {0: object()}
    sleep_reader._skeletons = {('writer', 'digest'): object()}
    sleep_reader._record_tables = {('writer', 'digest'): object()}
    sleep_reader.views = {'old': object()}
    sleep_reader._view_list = [object()]
    sleep_reader._columns = {'physical': (object(),)}
    sleep_reader._sparse_plan_targets = ((), {})
    sleep_reader._view_rows = [1]
    sleep_reader._view_cols = [1]
    sleep_reader._primed = True
    sleep_reader._register(FakeBuffer(0x4000))
    sleep_reader._register(FakeBuffer(0x5000))
    assert sleep_reader._owned_registrations == {0x1000, 0x2000, 0x3000, 0x4000}
    sleep_reader.invalidate_registrations()
    assert set(sleep_reader._store.unregistered) == {0x1000, 0x2000, 0x3000, 0x4000}
    assert not sleep_reader._owned_registrations
    assert not sleep_reader._direct_owners
    assert not sleep_reader._staging
    assert not sleep_reader._index_reads
    assert not sleep_reader._window_events
    assert not sleep_reader._skeletons
    assert not sleep_reader._record_tables
    assert not sleep_reader.views
    assert not sleep_reader._view_list
    assert not sleep_reader._columns
    assert sleep_reader._sparse_plan_targets is None
    assert not sleep_reader._view_rows
    assert not sleep_reader._view_cols
    assert not sleep_reader._primed

    mooncake = sys.modules.get('mooncake')
    old_ranges = sys.modules.get('mooncake._structured_ranges')
    fake_ranges = types.ModuleType('mooncake._structured_ranges')
    bound_specs = []

    def fake_prepare(metadata, buffers, selected, rs, dest):
        assert metadata is buffers is selected is dest['m']
        bound_specs.append(metadata)
        return {'m': {'count': len(rs)}}

    fake_ranges.prepare_ranges = fake_prepare
    fake_ranges.bind_prepared = lambda metadata, buffers, selected, plan, dest: object()
    flushes = []
    fake_ranges.execute_ranges = lambda transport, prepared: flushes.append(
        [plan['count'] for _dest, _keys, plan in prepared]
    )
    sys.modules['mooncake._structured_ranges'] = fake_ranges
    try:
        class BoundaryReader:
            _transfer = type('T', (), {
                '_structured_store': type('S', (), {
                    '_resolve_structured_read': lambda self, spec: (spec, spec, spec),
                    '_bundle_store': type('B', (), {
                        '_transport': type('P', (), {'_get_into_ranges': object()})()
                    })(),
                })(),
            })()

            def _range_request(self, arena, regions, items):
                return tuple(range(len(items))), {'m': arena}

        boundary = BoundaryReader()
        marker = object()
        calls = VllmSparseReader._materialize_groups_batch(
            boundary, [(marker, [(marker, None, range(9000))])]
        )
        assert calls == 3
        assert flushes == [[4096], [4096], [808]]
        assert bound_specs == [marker, marker, marker]
        bound_specs.clear()
        calls = VllmSparseReader._materialize_groups_batch(
            boundary, [(marker, [(marker, None, range(1000))])]
        )
        assert calls == 1
        assert boundary._direct_range_count == 10000
        bound_specs.clear()
        flushes.clear()
        marker_a, marker_b = object(), object()
        calls = VllmSparseReader._materialize_groups_batch(
            boundary,
            [
                (marker_a, [(marker_a, None, range(1000))]),
                (marker_b, [(marker_b, None, range(1000))]),
            ],
        )
        assert calls == 1
        assert flushes == [[1000, 1000]]
        assert boundary._direct_range_count == 12000
        assert bound_specs == [marker_a, marker_b]
    finally:
        if old_ranges is None:
            sys.modules.pop('mooncake._structured_ranges', None)
        else:
            sys.modules['mooncake._structured_ranges'] = old_ranges
        if mooncake is None:
            sys.modules.pop('mooncake', None)

    class EarlyFetch:
        pass

    class EarlyFuture:
        def __init__(self, value=None, error=None):
            self.value = value
            self.error = error
            self.waited = False
            self.cancelled = False

        def result(self):
            self.waited = True
            if self.error is not None:
                raise self.error
            return self.value

        def cancel(self):
            self.cancelled = True
            return True

    early_reader = VllmSparseReader.__new__(VllmSparseReader)
    fetch_a, fetch_b = EarlyFetch(), EarlyFetch()
    future_a = EarlyFuture((10, 0, 2))
    future_b = EarlyFuture((20, 1, 3))
    early_reader._early_direct_futures = [(fetch_a, future_a), (fetch_b, future_b)]
    early_reader._wait_early_direct()
    assert fetch_a._early_direct_result == (10, 0, 2)
    assert fetch_b._early_direct_result == (20, 1, 3)
    assert future_a.waited and future_b.waited
    assert early_reader._early_direct_futures == []

    fetch_c, fetch_d = EarlyFetch(), EarlyFetch()
    future_c = EarlyFuture(error=RuntimeError('early failed'))
    future_d = EarlyFuture((5, 0, 1))
    early_reader._early_direct_futures = [(fetch_c, future_c), (fetch_d, future_d)]
    try:
        early_reader._wait_early_direct()
    except RuntimeError as error:
        assert 'early failed' in str(error)
    else:
        raise SystemExit('early failure was swallowed')
    assert future_c.waited and future_d.waited
    assert fetch_d._early_direct_result == (5, 0, 1)

    fetch_e = EarlyFetch()
    future_e = EarlyFuture((7, 0, 1))
    early_reader._early_direct_futures = [(fetch_e, future_e)]
    early_reader._drain_early_direct(cancel=True)
    assert future_e.cancelled and future_e.waited
    assert early_reader._early_direct_futures == []

    from types import SimpleNamespace
    import roll.utils.sparse_weight.dense_direct as dense_direct_module

    early_reader = VllmSparseReader.__new__(VllmSparseReader)
    submitted = []

    class ImmediatePool:
        def submit(self, fn, reader, spans):
            future = EarlyFuture(fn(reader, spans))
            submitted.append((fn, spans, future))
            return future

    early_reader._direct_pool = ImmediatePool()
    early_reader._early_direct_futures = []
    original_collect = dense_direct_module.collect_fetch_spans
    original_place = dense_direct_module._place
    collect_calls = []
    place_calls = []

    def fake_collect(reader, fetch):
        collect_calls.append(fetch)
        return [object()], 0, 0.01, 0.02

    def fake_place(reader, spans):
        place_calls.append(len(spans))
        return 7, 0, 1

    try:
        dense_direct_module.collect_fetch_spans = fake_collect
        dense_direct_module._place = fake_place
        sparse_generation = SimpleNamespace(
            metadata=SimpleNamespace(
                is_full_sync=False, dense_records=(2, 3), column_group_tp=8
            )
        )
        sparse_generation._plan_cached = True
        early_reader._maybe_early_direct(sparse_generation)
        assert len(submitted) == 1 and place_calls == [1]
        assert sparse_generation._early_direct_collected
        assert sparse_generation._early_direct_stats == (1, 0, 0.01, 0.02)
        assert len(early_reader._early_direct_futures) == 1

        empty_generation = SimpleNamespace(
            metadata=SimpleNamespace(
                is_full_sync=False, dense_records=(), column_group_tp=8
            )
        )
        early_reader._maybe_early_direct(empty_generation)
        assert len(submitted) == 1

        warmed_full = SimpleNamespace(
            metadata=SimpleNamespace(
                is_full_sync=True, dense_records=(), column_group_tp=8
            )
        )
        warmed_full._plan_cached = True
        early_reader._maybe_early_direct(warmed_full)
        assert len(submitted) == 1

        cold_full = SimpleNamespace(
            metadata=SimpleNamespace(
                is_full_sync=True, dense_records=(), column_group_tp=8
            )
        )
        cold_full._plan_cached = False
        early_reader._maybe_early_direct(cold_full)
        assert len(submitted) == 2
        early_reader._wait_early_direct()
        assert sparse_generation._early_direct_result == (7, 0, 1)
        assert cold_full._early_direct_result == (7, 0, 1)
        assert len(collect_calls) == 2
    finally:
        dense_direct_module.collect_fetch_spans = original_collect
        dense_direct_module._place = original_place

    from mooncake.reshard.weight import PlacementFragment, ParallelRank
    from mooncake.reshard.weight.tiled_coo import TiledCOOLayout, plan_tiled_coo_read
    from roll.utils.sparse_weight.gpu_delta_codec import _fast_dense_read_plan

    dense_layout = TiledCOOLayout.build(
        ["matrix", "vector", "unused"],
        [(8, 4), (4, 1), (2, 2)],
        [(0, 0), (0, 0), (100, 100)],
    )
    dense_targets = (
        PlacementFragment("matrix", (0, 0), (8, 4), 8 * 4 * 2, ParallelRank()),
        PlacementFragment("vector", (0, 0), (4, 1), 4 * 1 * 2, ParallelRank()),
        PlacementFragment("matrix", (2, 2), (3, 2), 3 * 2 * 2, ParallelRank()),
    )
    official_plan = plan_tiled_coo_read(dense_layout, dense_targets)
    fast_plan = _fast_dense_read_plan(dense_layout, dense_targets)
    assert fast_plan.tile_runs == ()
    assert fast_plan.offset_indices == ()
    assert fast_plan.offset_ranges == ()
    assert fast_plan.offset_gather_indices == ()
    assert fast_plan.record_numels == official_plan.record_numels
    assert fast_plan._dense_geometry == official_plan._dense_geometry
    assert fast_plan.bind_dense(None, 2) == official_plan.bind_dense(None, 2)
    assert fast_plan.bind_dense((0, 2, 1), 4) == official_plan.bind_dense((0, 2, 1), 4)
    from roll.utils.sparse_weight.gpu_delta_codec import SparseApplyPlan

    dummy = SparseApplyPlan.__new__(SparseApplyPlan)
    dummy.mooncake_plan = fast_plan
    dummy.target_indices = {
        target.placement_fragment_id: index
        for index, target in enumerate(dense_targets)
    }
    expected = [
        (
            fragment.source_byte_offset,
            fragment.source_byte_count,
            fragment.row_count,
            fragment.source_row_elements,
            dummy.target_indices[fragment.target_fragment_id],
            fragment.target_row_offset,
            fragment.target_column_offset,
            fragment.source_column_offset,
            fragment.column_count,
        )
        for fragment in fast_plan.bind_dense(None, 2)
    ]
    actual = dummy.fast_full_dense_fragments(2)

    def dense_coverage(fragments):
        intervals = sorted(
            (item[4], item[0], item[5], item[6], item[2], item[8], item[1])
            for item in fragments
        )
        merged = []
        for item in intervals:
            if (
                merged
                and merged[-1][0] == item[0]
                and merged[-1][1] + merged[-1][6] == item[1]
                and merged[-1][2] + merged[-1][4] == item[2]
                and merged[-1][3] == item[3]
                and merged[-1][5] == item[5]
            ):
                old = merged[-1]
                merged[-1] = (
                    old[0],
                    old[1],
                    old[2],
                    old[3],
                    old[4] + item[4],
                    old[5],
                    old[6] + item[6],
                )
            else:
                merged.append(item)
        return merged

    assert dense_coverage(actual) == dense_coverage(expected)

    from mooncake.reshard.weight.tiled_coo import TiledCOOReadPlan

    def offset_plan(positions, value_count):
        mooncake_plan = TiledCOOReadPlan(
            (),
            tuple(range(value_count)),
            (),
            (),
            0,
            (),
            (),
            tuple(positions),
        )
        plan = SparseApplyPlan.__new__(SparseApplyPlan)
        plan.mooncake_plan = mooncake_plan
        plan._cache_offset_positions()
        return plan

    offset_values = np.array([10, 15, 20, 30, 33, 35, 50, 52], dtype=np.int32)
    offset_positions = (
        (0, 1),
        (1, 1),
        (1, 2),
        (3, 4),
        (4, 5),
        (5, 6),
        (6, 6),
        (6, 7),
    )
    offset_apply = offset_plan(offset_positions, len(offset_values))
    offset_oracle = offset_apply.mooncake_plan.bind_offsets(offset_values.tolist())
    offset_bound = offset_apply.bind_offsets(offset_values)
    assert offset_bound == offset_oracle
    assert offset_bound.counts == (5, 0, 5, 3, 2, 15, 0, 2)
    assert offset_bound.compact_entries == (0, 0, 5, 10, 13, 15, 0, 30)
    assert [
        (item.source_entry, item.count, item.destination_entry)
        for item in offset_bound.payload_ranges
    ] == [(10, 10, 0), (30, 22, 10)]
    assert offset_bound.entry_count == 32
    assert all(type(value) is int for value in offset_bound.counts)
    assert all(type(value) is int for value in offset_bound.compact_entries)
    assert type(offset_bound.entry_count) is int
    assert all(
        type(value) is int
        for item in offset_bound.payload_ranges
        for value in (
            item.source_entry,
            item.count,
            item.destination_entry,
        )
    )
    assert np.array_equal(
        offset_apply._offset_first_positions,
        np.asarray([item[0] for item in offset_positions], dtype=np.intp),
    )
    assert np.array_equal(
        offset_apply._offset_last_positions,
        np.asarray([item[1] for item in offset_positions], dtype=np.intp),
    )
    assert not offset_apply._offset_first_positions.flags.writeable
    assert not offset_apply._offset_last_positions.flags.writeable
    assert offset_apply.bind_offsets(offset_values.tolist()) == offset_oracle

    offset_apply.record_count = len(offset_positions)
    offset_apply._upload_done = None
    offset_apply._dynamic_host = torch.zeros(
        (2, offset_apply.record_count), dtype=torch.int64
    )
    offset_apply._dynamic = offset_apply._dynamic_host
    offset_apply.bind(offset_bound)
    assert offset_apply.payload_ranges == offset_bound.payload_ranges
    assert offset_apply.entry_count == offset_bound.entry_count
    assert offset_apply._dynamic_host[0].tolist() == list(offset_bound.counts)
    assert offset_apply._dynamic_host[1].tolist() == list(
        offset_bound.compact_entries
    )

    empty_values = np.empty(0, dtype=np.int32)
    empty_apply = offset_plan((), 0)
    empty_bound = empty_apply.bind_offsets(empty_values)
    assert empty_bound == empty_apply.mooncake_plan.bind_offsets([])
    assert empty_bound.counts == ()
    assert empty_bound.compact_entries == ()
    assert empty_bound.payload_ranges == ()
    assert empty_bound.entry_count == 0

    zero_values = np.array([10, 20], dtype=np.int32)
    zero_apply = offset_plan(((0, 0), (1, 1), (0, 0)), len(zero_values))
    zero_bound = zero_apply.bind_offsets(zero_values)
    assert zero_bound == zero_apply.mooncake_plan.bind_offsets(
        zero_values.tolist()
    )
    assert zero_bound.counts == (0, 0, 0)
    assert zero_bound.compact_entries == (0, 0, 0)
    assert zero_bound.payload_ranges == ()
    assert zero_bound.entry_count == 0

    rng = np.random.default_rng(431)
    for _ in range(250):
        value_count = int(rng.integers(0, 40))
        if value_count:
            random_values = np.cumsum(
                rng.integers(1, 9, size=value_count), dtype=np.int32
            )
            run_count = int(rng.integers(0, 25))
            first = rng.integers(0, value_count, size=run_count)
            last = rng.integers(0, value_count, size=run_count)
            random_positions = tuple(
                zip(np.minimum(first, last).tolist(), np.maximum(first, last).tolist())
            )
        else:
            random_values = np.empty(0, dtype=np.int32)
            random_positions = ()
        random_apply = offset_plan(random_positions, value_count)
        random_bound = random_apply.bind_offsets(random_values)
        random_oracle = random_apply.mooncake_plan.bind_offsets(
            random_values.tolist()
        )
        assert random_bound == random_oracle
        assert all(type(value) is int for value in random_bound.counts)
        assert all(type(value) is int for value in random_bound.compact_entries)
        assert type(random_bound.entry_count) is int
        assert all(
            type(value) is int
            for item in random_bound.payload_ranges
            for value in (
                item.source_entry,
                item.count,
                item.destination_entry,
            )
        )

    def assert_matches_official_error(values, expected=ValueError, plan=offset_apply):
        errors = []
        for bind in (
            lambda: plan.bind_offsets(values),
            lambda: plan.mooncake_plan.bind_offsets(values.tolist()),
        ):
            try:
                bind()
            except Exception as error:
                assert type(error) is expected
                errors.append(str(error))
            else:
                raise AssertionError("invalid tile offsets were accepted")
        assert errors[0] == errors[1]

    assert_matches_official_error(offset_values[:-1])
    assert_matches_official_error(
        np.concatenate((offset_values, np.array([60], dtype=np.int32)))
    )
    negative_offsets = offset_values.copy()
    negative_offsets[0] = -1
    assert_matches_official_error(negative_offsets)
    unordered_offsets = offset_values.copy()
    unordered_offsets[2] = 14
    assert_matches_official_error(unordered_offsets)
    assert_matches_official_error(offset_values.astype(np.float64))

    class OffsetArray(np.ndarray):
        pass

    assert offset_apply.bind_offsets(offset_values.view(OffsetArray)) == offset_oracle

    malformed_apply = offset_plan(((0.5, 1.5),), 2)
    assert malformed_apply._offset_first_positions is None
    assert_matches_official_error(
        np.array([0, 2], dtype=np.int32), TypeError, malformed_apply
    )

    compact_method = getattr(offset_apply.mooncake_plan, "compact", None)
    if callable(compact_method):
        compact_mooncake_plan = compact_method()
        compact_apply = SparseApplyPlan.__new__(SparseApplyPlan)
        compact_apply.mooncake_plan = compact_mooncake_plan
        compact_apply._cache_offset_positions()
        assert compact_apply._offset_first_positions is not None
        assert compact_apply.bind_offsets(offset_values) == (
            compact_mooncake_plan.bind_offsets(offset_values.tolist())
        )

    large_values = np.array([0, 1 << 62, (1 << 63) - 1], dtype=np.int64)
    large_apply = offset_plan(((0, 2), (1, 2)), len(large_values))
    large_bound = large_apply.bind_offsets(large_values)
    assert large_bound == large_apply.mooncake_plan.bind_offsets(
        large_values.tolist()
    )
    assert type(large_bound.entry_count) is int
    assert large_bound.entry_count > np.iinfo(np.int64).max
    assert all(type(value) is int for value in large_bound.counts)
    assert all(type(value) is int for value in large_bound.compact_entries)


    import roll.utils.sparse_weight.vllm_reader as vllm_reader_module

    cache_reader = VllmSparseReader.__new__(VllmSparseReader)
    cache_reader.rank = 1
    cache_reader._skeletons = {}
    cache_reader._record_tables = {}
    cache_reader._columns = {}
    cache_reader._sparse_plan_targets = ((), {})
    cache_reader._view_list = [View(torch.empty(0))]
    original_builder = vllm_reader_module.build_sparse_apply_plan
    modes = []

    class CachedPlan:
        build_profile = {}

    def fake_builder(*args, dense_only=False, **kwargs):
        modes.append(dense_only)
        return CachedPlan()

    class FullMeta:
        static_digest = "same"
        record_table = {"ok": 1}
        is_full_sync = True

    class SparseMeta:
        static_digest = "same"
        record_table = None
        is_full_sync = False

    try:
        vllm_reader_module.build_sparse_apply_plan = fake_builder
        full_plan = cache_reader._skeleton(3, FullMeta())
        sparse_plan = cache_reader._skeleton(3, SparseMeta())
        assert full_plan is not sparse_plan
        assert modes == [True, False]
        assert cache_reader._skeleton(3, FullMeta()) is full_plan
        assert cache_reader._skeleton(3, SparseMeta()) is sparse_plan
        skeleton_before = dict(cache_reader._skeletons)
        cache_reader._skeleton(3, FullMeta())
        cache_reader._skeleton(3, SparseMeta())
        assert cache_reader._skeletons == skeleton_before
        try:
            cache_reader._skeleton(4, SparseMeta())
        except RuntimeError as error:
            assert 'no record table' in str(error)
        else:
            raise AssertionError('sparse plan without bootstrap must fail')
    finally:
        vllm_reader_module.build_sparse_apply_plan = original_builder
    print("COLUMN_GROUP_OK")

if __name__ == "__main__":
    main()
