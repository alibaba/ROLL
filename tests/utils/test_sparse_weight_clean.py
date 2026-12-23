'''CPU tests for the rank-local sparse weight path.

Everything here runs without a GPU, RDMA or a Mooncake server: the encoder,
the reader scatter and the writer profile are exercised directly on CPU
tensors.  What they pin down is the wire contract, not throughput.
'''

import json
import pytest
import torch
import numpy as np

from roll.utils.sparse_weight.contracts import (
    FSDPShardSpec,
    SparseUpdateMetadata,
    sparse_object_keys,
    static_digest,
    static_record_key,
)
from roll.utils.sparse_weight.gpu_delta_codec import (
    COORD_MEMBER,
    TILE_OFFSETS_MEMBER,
    VALUE_MEMBER,
    GpuDeltaEncoder,
    SparseCapacityError,
    apply_sparse_scatter_all,
    build_sparse_apply_plan,
)
from roll.utils.sparse_weight.fsdp_writer import _profile
from roll.utils.sparse_weight.vllm_reader import VllmSparseReader, _Fetch
from roll.utils.sparse_weight.gpu_delta_codec import DENSE_MEMBER
from roll.utils.sparse_weight.contracts import SparseUpdateMetadata
from types import SimpleNamespace


def _shard(name, rows, cols, dtype=torch.bfloat16, seed=0):
    generator = torch.Generator().manual_seed(seed)
    tensor = torch.randn(rows, cols, generator=generator).to(dtype)
    return FSDPShardSpec(
        tensor_id=name,
        tensor=tensor,
        global_shape=(rows, cols),
        global_offset=(0, 0),
    )


def _identity_columns(name, tensor):
    """A reader that owns the whole record, mapped one to one."""

    rows, cols = tensor.shape
    return {
        'index': {name: 0},
        'descriptors': ((name, (0, 0), (rows, cols), tensor.element_size()),),
        'physical_index': torch.tensor([0], dtype=torch.int64),
        'row_lo': torch.tensor([0], dtype=torch.int64),
        'row_hi': torch.tensor([rows], dtype=torch.int64),
        'col_lo': torch.tensor([0], dtype=torch.int64),
        'col_hi': torch.tensor([cols], dtype=torch.int64),
        'base': torch.tensor([0], dtype=torch.int64),
        'stride': torch.tensor([cols], dtype=torch.int64),
        'physical': (tensor,),
    }


def test_keys_and_metadata_round_trip():
    partition, slot = sparse_object_keys('model_update/train_2_infer', 7, 3)
    assert '/' not in partition and '/' not in slot
    assert partition.endswith('_7_rank_3') and slot.endswith('_7_rank_3')
    assert sparse_object_keys('model_update/train_2_infer', 7, 3) == (partition, slot)

    metadata = SparseUpdateMetadata(
        generation=7,
        writer_rank=3,
        writer_world_size=8,
        static_digest='deadbeef',
        value_dtype='torch.bfloat16',
        coord_dtype='torch.int32',
        is_full_sync=False,
        counters={'record_count': 2, 'payload_bytes': 64},
        dense_records=(1,),
    )
    restored = SparseUpdateMetadata.from_dict(metadata.to_dict())
    assert restored == metadata


def test_encode_publishes_current_values():
    shard = _shard('layer', 8, 8)
    encoder = GpuDeltaEncoder((shard,))
    encoder.store_baseline([shard.tensor])

    current = shard.tensor.clone()
    current.view(-1)[3] = torch.tensor(0.25, dtype=torch.bfloat16)
    current.view(-1)[40] = torch.tensor(-1.5, dtype=torch.bfloat16)
    result = encoder.encode([current], sparsity_ratio_threshold=0.5)

    assert result.dense_records == ()
    assert result.counters['coord_elements'] == 2
    coords = result.members[COORD_MEMBER].tolist()
    values = result.members[VALUE_MEMBER]
    assert coords == [3, 40]
    # The wire carries the new value, not the difference against the baseline.
    assert torch.equal(values, current.view(-1)[coords])

    encoder.advance_baseline([current], result.dense_records)
    assert torch.equal(encoder._baseline, current.reshape(-1))


def test_delta_that_bf16_cannot_represent_still_stays_sparse():
    """A delta that rounds in bf16 used to send the whole record down the dense path."""

    shard = _shard('layer', 4, 4)
    shard.tensor.fill_(1000.0)
    encoder = GpuDeltaEncoder((shard,))
    encoder.store_baseline([shard.tensor])

    current = shard.tensor.clone()
    current.view(-1)[5] = torch.tensor(0.5, dtype=torch.bfloat16)
    base_value = shard.tensor.view(-1)[5]
    delta = (current.view(-1)[5] - base_value).to(torch.bfloat16)
    # -999.5 rounds to -1000 in bf16, so baseline + delta lands back on zero
    # instead of on the value the trainer produced.
    assert (base_value + delta).to(torch.bfloat16) != current.view(-1)[5]

    result = encoder.encode([current], sparsity_ratio_threshold=0.5)
    assert result.dense_records == ()
    assert torch.equal(result.members[VALUE_MEMBER], current.view(-1)[[5]])

    encoder.advance_baseline([current], result.dense_records)
    assert torch.equal(encoder._baseline.view(-1)[5], current.view(-1)[5])


def test_reader_overwrites_instead_of_accumulating():
    shard = _shard('layer', 4, 4)
    encoder = GpuDeltaEncoder((shard,))
    encoder.store_baseline([shard.tensor])

    current = shard.tensor.clone()
    current.view(-1)[2] = torch.tensor(2.0, dtype=torch.bfloat16)
    current.view(-1)[11] = torch.tensor(-3.0, dtype=torch.bfloat16)
    result = encoder.encode([current], sparsity_ratio_threshold=0.5)

    target = shard.tensor.clone()
    plan = build_sparse_apply_plan(
        _identity_columns('layer', target), encoder.record_table(), encoder.digest, target.device
    )
    # Follow the wire contract the reader uses: project the published tile
    # directory onto the plan's endpoints and bind the resulting counts.
    np.take(
        result.members[TILE_OFFSETS_MEMBER].numpy(),
        plan.index_gather_indices,
        out=plan.index_offsets,
    )
    plan.bind(plan.bind_offsets(plan.index_offsets))

    assert apply_sparse_scatter_all([(plan, result.members)]) == 1
    assert torch.equal(target, current)
    # Applying the same generation twice must be a no-op: the reader writes the
    # trainer's value instead of adding a delta on top of what is already there.
    assert apply_sparse_scatter_all([(plan, result.members)]) == 1
    assert torch.equal(target, current)


def test_non_finite_value_sends_the_record_dense():
    shard = _shard('layer', 4, 4)
    encoder = GpuDeltaEncoder((shard,))
    encoder.store_baseline([shard.tensor])

    current = shard.tensor.clone()
    current.view(-1)[0] = float('nan')
    result = encoder.encode([current], sparsity_ratio_threshold=0.5)
    assert result.dense_records == (0,)
    assert result.counters['dense_count'] == 1


def test_capacity_overflow_grows_the_arena_instead_of_republishing_the_rank():
    shard = _shard('layer', 8, 8)
    encoder = GpuDeltaEncoder((shard,), coord_capacity=2)
    encoder.store_baseline([shard.tensor])

    current = shard.tensor.clone()
    current.view(-1)[:16] = torch.tensor(1.0, dtype=torch.bfloat16)
    with pytest.raises(SparseCapacityError) as raised:
        encoder.encode([current], sparsity_ratio_threshold=0.5)
    assert raised.value.kind == 'coord'
    assert raised.value.required == 16
    assert raised.value.capacity == 2

    arenas = encoder.grow_publish_arena(raised.value.kind, raised.value.required)
    assert arenas and arenas[0].numel() >= raised.value.required
    result = encoder.encode([current], sparsity_ratio_threshold=0.5)
    assert result.counters['coord_elements'] == 16


def test_dense_arena_overflow_reports_what_the_records_need():
    shard = _shard('layer', 8, 8)
    encoder = GpuDeltaEncoder((shard,), dense_capacity=8)
    encoder.store_baseline([shard.tensor])

    current = shard.tensor.clone()
    current[:] = torch.tensor(1.0, dtype=torch.bfloat16)
    with pytest.raises(SparseCapacityError) as raised:
        encoder.encode([current], sparsity_ratio_threshold=0.5)
    assert raised.value.kind == 'dense'
    assert raised.value.required == 64
    encoder.grow_publish_arena(raised.value.kind, raised.value.required)
    result = encoder.encode([current], sparsity_ratio_threshold=0.5)
    assert result.dense_records == (0,)


def test_multichunk_dense_overflow_reports_the_whole_generation():
    shards = tuple(_shard(f'layer{i}', 4, 4, seed=i) for i in range(3))
    encoder = GpuDeltaEncoder(shards, chunk_elements=16, dense_capacity=16)
    baseline = [shard.tensor.clone() for shard in shards]
    encoder.store_baseline(baseline)
    currents = [tensor.clone() for tensor in baseline]
    for tensor in currents:
        tensor.copy_(torch.tensor(1.0, dtype=torch.bfloat16))
    with pytest.raises(SparseCapacityError) as raised:
        encoder.encode(currents, sparsity_ratio_threshold=0.5)
    assert raised.value.kind == 'dense'
    assert raised.value.required == 48
    assert raised.value.capacity == 16
    encoder.grow_publish_arena(raised.value.kind, raised.value.required)
    result = encoder.encode(currents, sparsity_ratio_threshold=0.5)
    assert result.dense_records == (0, 1, 2)
    assert result.counters['dense_count'] == 3


def test_growth_stops_once_the_arena_covers_the_shard():
    shard = _shard('layer', 4, 4)
    encoder = GpuDeltaEncoder((shard,), coord_capacity=16)
    encoder.store_baseline([shard.tensor])
    assert encoder.grow_publish_arena('coord', 16) == ()


def test_profile_keys_do_not_depend_on_the_branch_a_rank_took():
    sparse = _profile(
        'sparse_fsdp_shards', 'sparse', 4,
        record_count=2, sparse_count=2, coord_elements=8, payload_bytes=96,
    )
    full = _profile(
        'full_fsdp_shards', 'full', 4,
        record_count=2, changed_elements=64, payload_bytes=128,
    )
    assert sparse.keys() == full.keys()
    assert sparse['kind'] != full['kind']
    # roll.utils.functionals.reduce_metrics_list aggregates with the first
    # rank's keys and indexes every other rank through them: a rank that took
    # the dense branch must still answer for the sparse counters.
    def numeric(profile):
        return {
            key: value for key, value in profile.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }

    sparse_metrics, full_metrics = numeric(sparse), numeric(full)
    assert sparse_metrics.keys() == full_metrics.keys()
    merged = {key: sum(rank[key] for rank in (sparse_metrics, full_metrics))
              for key in sparse_metrics.keys()}
    assert merged['coord_elements'] == 8
    assert merged['payload_bytes'] == 224


def test_fp32_master_publishes_bf16_bits():
    """float32 master weights publish once-cast bf16 bits, then compare in bf16."""

    shard = _shard('layer', 4, 4)
    master = shard.tensor.float() + 1.0
    encoder = GpuDeltaEncoder((shard,), publish_dtype=torch.bfloat16)
    assert encoder.dtype is torch.bfloat16
    encoder.store_baseline([master])

    # An update smaller than bf16 resolution is not a change on the wire.
    current = master.clone()
    current.view(-1)[0] += 1e-6
    result = encoder.encode([current], sparsity_ratio_threshold=0.5)
    assert result.counters['coord_elements'] == 0

    # A value bf16 can hold is published with exactly the cast bits.
    current.view(-1)[1] += 1.0
    result = encoder.encode([current], sparsity_ratio_threshold=0.5)
    assert result.counters['coord_elements'] == 1
    published = result.members[VALUE_MEMBER]
    assert published.dtype is torch.bfloat16
    assert torch.equal(published, current.view(-1)[1:2].to(torch.bfloat16))


def _column_window_columns(name, tensor, col_lo, col_hi):
    '''A reader that owns every row but only the column window [col_lo, col_hi).'''

    rows, cols = tensor.shape
    return {
        'index': {name: 0},
        'descriptors': ((name, (0, col_lo), (rows, col_hi - col_lo), tensor.element_size()),),
        'physical_index': torch.tensor([0], dtype=torch.int64),
        'row_lo': torch.tensor([0], dtype=torch.int64),
        'row_hi': torch.tensor([rows], dtype=torch.int64),
        'col_lo': torch.tensor([col_lo], dtype=torch.int64),
        'col_hi': torch.tensor([col_hi], dtype=torch.int64),
        'base': torch.tensor([0], dtype=torch.int64),
        'stride': torch.tensor([cols], dtype=torch.int64),
        'physical': (tensor,),
    }


def test_dense_fragments_carry_the_right_rows_of_a_column_window():
    '''A column-sliced reader must get exactly its window, row by row.'''

    shard = _shard('layer', 6, 8, seed=3)
    encoder = GpuDeltaEncoder((shard,))
    encoder.store_baseline([shard.tensor])
    dense = encoder.full_members()[DENSE_MEMBER].reshape(-1)
    raw = dense.view(torch.uint8).numpy().tobytes()

    target = torch.zeros(6, 3, dtype=torch.bfloat16)
    reader = VllmSparseReader()
    reader._view_list = [SimpleNamespace(tensor=target)]
    reader._view_rows = [6]
    reader._view_cols = [3]
    columns = _column_window_columns('layer', shard.tensor, 2, 5)
    plan = build_sparse_apply_plan(
        columns, encoder.record_table(), encoder.digest, torch.device('cpu'),
        dense_only=True,
    )
    metadata = SparseUpdateMetadata(
        generation=1, writer_rank=0, writer_world_size=1, static_digest=encoder.digest,
        value_dtype='bfloat16', coord_dtype='int32', is_full_sync=True,
    )
    fetch = _Fetch(0, None, metadata, plan, torch.bfloat16)

    fragments = reader._dense_fragments(fetch)
    assert fragments
    for (source, nbytes, rows, cols, view_id, dest_row, dest_col, src_col,
         src_cols) in fragments:
        assert view_id == 0
        staged = torch.frombuffer(bytearray(raw[source:source + nbytes]), dtype=torch.bfloat16)
        staged = staged.view(rows, cols)[:, src_col:src_col + src_cols]
        sink = target[dest_row:dest_row + rows, dest_col:dest_col + src_cols]
        sink.copy_(staged)
    assert torch.equal(target, shard.tensor[:, 2:5])


def test_static_record_key_has_no_generation():
    slot = static_record_key('model_update/train_2_infer', 3)
    assert '/' not in slot
    assert slot == 'sparse_static_model_update_train_2_infer_rank_3'
    assert static_record_key('model_update/train_2_infer', 3) == slot


def test_writer_publishes_static_table_when_the_group_name_is_attached():
    from roll.utils.sparse_weight.fsdp_writer import FSDPSparseWriter

    table = {
        'names': ['weight'],
        'offsets': [0, 0],
        'shapes': [2, 2],
        'tile_shape': [128, 64],
    }

    class Encoder:
        def record_table(self):
            return table

        @property
        def digest(self):
            return static_digest(table)

    writer = FSDPSparseWriter.__new__(FSDPSparseWriter)
    writer._encoder = Encoder()
    writer._transfer = object()
    writer.rank = 3
    writer.model_update_name = 'model'
    stored = {}

    class Store:
        def remove(self, key, flag):
            stored.pop(key, None)
            return 0

        def put(self, key, value):
            stored[key] = value
            return 0

        def get(self, key):
            return stored.get(key)

    writer._store = Store()
    writer.attach_model_update_name('model_update/train_2_infer')
    slot = static_record_key('model_update/train_2_infer', 3)
    body = json.loads(stored[slot])
    assert body['static_digest'] == static_digest(table)
    assert body['record_table'] == table


def test_reader_prebuilds_dense_and_sparse_plans_from_static_tables():
    table = {'names': ['weight'], 'shapes': [2, 2], 'offsets': [0, 0], 'tile_shape': [128, 64]}
    digest = static_digest(table)
    reader = VllmSparseReader(model_update_name='model_update/train_2_infer', rank=1)
    payload = json.dumps(
        {'static_digest': digest, 'record_table': table},
        separators=(',', ':'),
    ).encode('utf-8')

    class Store:
        def get(self, key):
            return payload

    reader._store = Store()
    seen = []

    def skeleton(writer_rank, metadata):
        seen.append((writer_rank, metadata.is_full_sync, metadata.static_digest))
        key = (writer_rank, metadata.static_digest, metadata.is_full_sync)
        reader._skeletons[key] = object()
        return reader._skeletons[key]

    reader._skeleton = skeleton
    assert reader._prebuild_read_plans(2) == 4
    assert seen == [
        (0, True, digest),
        (0, False, digest),
        (1, True, digest),
        (1, False, digest),
    ]


def test_reader_rejects_a_static_table_whose_digest_does_not_match():
    table = {'names': ['weight']}
    reader = VllmSparseReader(model_update_name='group', rank=0)
    payload = json.dumps(
        {'static_digest': 'not-the-table', 'record_table': table}
    ).encode('utf-8')

    class Store:
        def get(self, key):
            return payload

    reader._store = Store()
    with pytest.raises(RuntimeError, match='digest mismatch'):
        reader._prebuild_read_plans(1)
