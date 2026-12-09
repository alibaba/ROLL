import multiprocessing as mp
import os
from typing import Dict, Tuple

import pytest
import torch

from roll.utils.cuda_ipc_utils import MultiprocessingSerializer
from roll.utils.send_recv_utils import (
    IPC_OP_INIT,
    IPC_OP_KEY,
    IPC_OP_RELEASE,
    IPC_OP_REUSE,
    CudaIPCBucketPool,
    monkey_patch_torch_reductions,
    named_tensors_from_bucket,
)


def _receiver_loop(req_q: mp.Queue, resp_q: mp.Queue) -> None:
    """Receive serialized IPC bucket payloads in a spawned CUDA process and verify contents."""
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    torch.cuda.set_device(0)
    monkey_patch_torch_reductions()
    cache: Dict[Tuple[str, int], torch.Tensor] = {}
    while True:
        msg = req_q.get()
        if msg is None:
            break
        payload = MultiprocessingSerializer.deserialize(msg)
        op = payload.get(IPC_OP_KEY)
        if op == IPC_OP_RELEASE:
            sid = payload["session_id"]
            for key in [k for k in cache if k[0] == sid]:
                del cache[key]
            torch.cuda.synchronize()
            resp_q.put({"op": op, "cache_len": len(cache)})
            continue

        if op == IPC_OP_INIT:
            bucket = payload["bucket"]
            cache[(payload["session_id"], payload["slot"])] = bucket
            named = named_tensors_from_bucket(bucket=bucket, tensors_meta=payload["tensors_meta"])
        elif op == IPC_OP_REUSE:
            bucket = cache[(payload["session_id"], payload["slot"])]
            named = named_tensors_from_bucket(bucket=bucket, tensors_meta=payload["tensors_meta"])
        else:
            named = named_tensors_from_bucket(**payload)

        # Copy to receiver-owned storage and synchronize before acknowledging.
        checksums = {name: float(t.detach().clone().float().sum().item()) for name, t in named}
        shapes = {name: list(t.shape) for name, t in named}
        dtypes = {name: str(t.dtype) for name, t in named}
        torch.cuda.synchronize()
        resp_q.put({"op": op, "checksums": checksums, "shapes": shapes, "dtypes": dtypes, "cache_len": len(cache)})


def test_cuda_ipc_bucket_pool_validation_and_release_payload() -> None:
    """Validate constructor guards, release payload format, and clear() reset behavior."""
    with pytest.raises(ValueError, match="slot_capacity"):
        CudaIPCBucketPool(slot_capacity=0)
    with pytest.raises(ValueError, match="num_slots"):
        CudaIPCBucketPool(slot_capacity=1024, num_slots=0)

    pool = CudaIPCBucketPool(slot_capacity=1024, num_slots=2, session_id="unit_session")
    with pytest.raises(ValueError, match="empty"):
        pool.serialize_named_weights([], infer_strategy="vllm")

    release_payload = MultiprocessingSerializer.deserialize(pool.build_release_payload())
    assert release_payload == {IPC_OP_KEY: IPC_OP_RELEASE, "session_id": "unit_session"}

    pool.clear()
    assert len(pool._slots) == 0
    assert len(pool._initialized_slots) == 0
    assert pool._next_slot == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_ipc_bucket_pool_cross_process_reuse() -> None:
    """Verify double-buffered CUDA IPC slot reuse, oversized fallback, and release across processes."""
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    torch.cuda.set_device(0)
    ctx = mp.get_context("spawn")
    req_q = ctx.Queue()
    resp_q = ctx.Queue()
    proc = ctx.Process(target=_receiver_loop, args=(req_q, resp_q))
    proc.start()

    try:
        pool = CudaIPCBucketPool(slot_capacity=4 * 1024 * 1024, num_slots=2)
        for step in range(6):
            w0 = torch.full((256, 128), float(step + 1), dtype=torch.bfloat16, device="cuda:0")
            w1 = torch.arange(1024, dtype=torch.float32, device="cuda:0").reshape(32, 32) + step
            named_weights = [(f"layer.{step}.w0", w0), (f"layer.{step}.w1", w1)]
            expected = {n: float(t.float().sum().item()) for n, t in named_weights}

            serialized = pool.serialize_named_weights(named_weights, infer_strategy="vllm")
            req_q.put(serialized)
            reply = resp_q.get(timeout=30)

            expected_op = IPC_OP_INIT if step < 2 else IPC_OP_REUSE
            assert reply["op"] == expected_op
            if step >= 2:
                # Reuse payload must stay tiny (metadata only, no serialized CUDA handle).
                assert len(serialized) < 2048
            assert reply["checksums"] == expected
            assert reply["shapes"] == {f"layer.{step}.w0": [256, 128], f"layer.{step}.w1": [32, 32]}
            assert reply["dtypes"] == {f"layer.{step}.w0": "torch.bfloat16", f"layer.{step}.w1": "torch.float32"}

        # Oversized bucket (> 4 MiB) falls back cleanly to legacy serialization.
        big = torch.ones((1024, 1536), dtype=torch.float32, device="cuda:0")  # 6 MiB > 4 MiB
        serialized_big = pool.serialize_named_weights([("big.weight", big)], infer_strategy="vllm")
        req_q.put(serialized_big)
        reply_big = resp_q.get(timeout=30)
        assert reply_big["op"] is None
        assert reply_big["checksums"] == {"big.weight": float(big.sum().item())}

        # Release cleans up receiver cache before sender drops buffers.
        req_q.put(pool.build_release_payload())
        reply_rel = resp_q.get(timeout=30)
        assert reply_rel["op"] == IPC_OP_RELEASE
        assert reply_rel["cache_len"] == 0
        pool.clear()
        assert len(pool._slots) == 0
    finally:
        req_q.put(None)
        proc.join(timeout=15)
        assert proc.exitcode == 0
