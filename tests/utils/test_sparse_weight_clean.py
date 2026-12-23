"""Clean unit tests for minimal sparse weight transfer."""

import pytest
import torch
import torch.nn as nn

from roll.utils.sparse_weight.contracts import (
    SparseShardPayload,
    SparseUpdateBatch,
    TensorShardInfo,
    ReaderApplyReceipt,
)
from roll.utils.sparse_weight.gpu_delta_codec import GPUDeltaCodec
from roll.utils.sparse_weight.fsdp_writer import FSDPSparseWriter
from roll.utils.sparse_weight.vllm_reader import VLLMSparseReader


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(1000, 1000, bias=False)
        self.fc2 = nn.Linear(1000, 500, bias=False)


def test_contracts_structure():
    shard = SparseShardPayload(
        tensor_name="fc1.weight",
        shape=(1000, 1000),
        dtype=torch.float32,
        is_sparse=True,
        nnz=10,
        coords=torch.arange(10, dtype=torch.int64),
        values=torch.ones(10, dtype=torch.float32),
    )
    assert shard.payload_bytes == 10 * 8 + 10 * 4

    batch = SparseUpdateBatch(
        run_epoch=1,
        attempt_id="att1",
        generation=1,
        is_full_update=False,
        source_rank=0,
        shards=[shard],
    )
    assert batch.total_nnz == 10
    assert batch.total_bytes == shard.payload_bytes


def test_gpu_delta_codec_full_and_sparse():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Full update (no baseline) -> Dense
    w_curr = torch.randn(1000, 1000, device=device)
    payload_full = GPUDeltaCodec.compute_and_encode("w", w_curr, baseline_tensor=None)
    assert not payload_full.is_sparse
    assert payload_full.dense_tensor is not None
    assert torch.equal(payload_full.dense_tensor, w_curr)

    # 2. Sparse delta: modify 50 elements out of 1,000,000 (0.005% << 0.2%)
    w_base = w_curr.clone()
    w_new = w_base.clone()
    indices = torch.tensor([10, 200, 5000, 99999], device=device)
    w_new.view(-1)[indices] += 0.5

    payload_sparse = GPUDeltaCodec.compute_and_encode("w", w_new, baseline_tensor=w_base)
    assert payload_sparse.is_sparse
    assert payload_sparse.nnz == 4
    assert torch.equal(payload_sparse.coords, indices)

    # 3. Dense fallback: modify 5,000 elements (0.5% > 0.2%)
    w_dense = w_base.clone()
    dense_indices = torch.arange(5000, device=device)
    w_dense.view(-1)[dense_indices] += 1.0
    payload_dense = GPUDeltaCodec.compute_and_encode("w", w_dense, baseline_tensor=w_base)
    assert not payload_dense.is_sparse

    # 4. Dense fallback on NaN
    w_nan = w_base.clone()
    w_nan.view(-1)[0] = float("nan")
    payload_nan = GPUDeltaCodec.compute_and_encode("w", w_nan, baseline_tensor=w_base)
    assert not payload_nan.is_sparse


def test_gpu_apply_numerical_correctness():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target = torch.randn(500, 500, device=device)
    base = target.clone()

    # Modify 20 elements
    modified = base.clone()
    idx = torch.tensor([5, 15, 25, 100, 200], device=device)
    deltas = torch.tensor([0.1, -0.2, 0.3, -0.4, 0.5], device=device)
    modified.view(-1)[idx] += deltas

    payload = GPUDeltaCodec.compute_and_encode("layer", modified, baseline_tensor=base)
    assert payload.is_sparse

    # Apply onto target (which equals base)
    target_dict = {"layer": target}
    applied = GPUDeltaCodec.apply_batch(target_dict, [payload])
    assert applied == 1
    assert torch.allclose(target, modified, atol=1e-6)


def test_fsdp_writer_and_vllm_reader_e2e_cycle():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    writer_model = SimpleModel().to(device)
    reader_model = SimpleModel().to(device)

    # Initialize writer and reader
    writer = FSDPSparseWriter(rank=0, world_size=1)
    reader = VLLMSparseReader(rank=0, tp_size=1, model=reader_model)

    # Generation 1: First update is FULL
    params = list(writer_model.named_parameters())
    batch1 = writer.prepare_update_batch(params)
    assert batch1.is_full_update
    assert batch1.generation == 1

    # Reader applies generation 1
    receipt1 = reader.apply_batch(batch1)
    assert receipt1.success
    assert receipt1.applied_count == len(params)

    # Writer commits baseline
    committed1 = writer.commit_baseline(params, receipt1)
    assert committed1
    assert writer.baseline_generation == 1
    assert not writer.force_full_next

    # Verify reader weights now match writer
    for (n1, p1), (n2, p2) in zip(writer_model.named_parameters(), reader_model.named_parameters()):
        assert torch.allclose(p1, p2, atol=1e-6)

    # Generation 2: Sparse update (modify 10 weights)
    with torch.no_grad():
        writer_model.fc1.weight.view(-1)[:10] += 0.25

    batch2 = writer.prepare_update_batch(params)
    assert not batch2.is_full_update
    assert batch2.generation == 2

    # Reader applies generation 2
    receipt2 = reader.apply_batch(batch2)
    assert receipt2.success

    # Writer commits baseline
    committed2 = writer.commit_baseline(params, receipt2)
    assert committed2
    assert writer.baseline_generation == 2

    # Verify numerical match after sparse apply
    assert torch.allclose(writer_model.fc1.weight, reader_model.fc1.weight, atol=1e-6)


def test_fence_isolation_on_failure():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    writer_model = SimpleModel().to(device)
    writer = FSDPSparseWriter(rank=0, world_size=1)
    params = list(writer_model.named_parameters())

    # Simulated reader failure
    failed_receipt = ReaderApplyReceipt(
        run_epoch=1,
        attempt_id="err",
        generation=1,
        target_rank=0,
        success=False,
        error_msg="RDMA network timeout",
    )
    ok = writer.commit_baseline(params, failed_receipt)
    assert not ok
    assert writer.baseline_generation == 0
    assert writer.force_full_next
