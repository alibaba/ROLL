import os
import uuid
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import torch
from torch.multiprocessing import reductions

from roll.platforms import current_platform
from roll.utils.cuda_ipc_utils import MultiprocessingSerializer


IPC_OP_KEY = "_ipc_op"
IPC_OP_INIT = "init"
IPC_OP_REUSE = "reuse"
IPC_OP_RELEASE = "release"
DEFAULT_IPC_NUM_SLOTS = 2

MAX_SHARD_SIZE = 5_000_000_000  # 5GB

# below is copy from huggingface-hub
SIZE_UNITS = {
    "TB": 10**12,
    "GB": 10**9,
    "MB": 10**6,
    "KB": 10**3,
}


def parse_size_to_int(size_as_str: str) -> int:
    """
    Parse a size expressed as a string with digits and unit (like `"5MB"`) to an integer (in bytes).

    Supported units are "TB", "GB", "MB", "KB".

    Args:
        size_as_str (`str`): The size to convert. Will be directly returned if an `int`.

    Example:

    ```py
    >>> parse_size_to_int("5MB")
    5000000
    ```
    """
    size_as_str = size_as_str.strip()

    # Parse unit
    unit = size_as_str[-2:].upper()
    if unit not in SIZE_UNITS:
        raise ValueError(f"Unit '{unit}' not supported. Supported units are TB, GB, MB, KB. Got '{size_as_str}'.")
    multiplier = SIZE_UNITS[unit]

    # Parse value
    try:
        value = float(size_as_str[:-2].strip())
    except ValueError as e:
        raise ValueError(f"Could not parse the size value from '{size_as_str}': {e}") from e

    return int(value * multiplier)


def get_tensor_size(tensor: "torch.Tensor") -> int:
    return tensor.numel() * tensor.element_size()


class TensorBucket:
    def __init__(self, bucket_size, device="cuda"):
        self.buffer = torch.empty(bucket_size, dtype=torch.int8, device=device)
        self.device = device
        self.bucket_size = bucket_size
        self.write_index = 0
        self.tensors_meta = []

    def push_tensor(self, tensor: "torch.Tensor", tensor_start: int, name: str):
        required_bytes = get_tensor_size(tensor) - tensor_start
        bucket_start = self.write_index
        save_bytes = min(required_bytes, self.bucket_size - bucket_start)
        tensor_bytes = tensor.view(-1).view(torch.int8)
        self.buffer[bucket_start : bucket_start + save_bytes].copy_(
            tensor_bytes[tensor_start : tensor_start + save_bytes]
        )
        self.tensors_meta.append(
            {
                "name": name,
                "bucket_start": bucket_start,
                "tensor_start": tensor_start,
                "save_bytes": save_bytes,
                "shape": list(tensor.shape),
                "dtype": tensor.dtype,
            }
        )
        self.write_index += save_bytes
        return save_bytes

    def pop_tensor(self, named_tensors: Dict[str, "torch.Tensor"]):
        named_tensors = self.pop_tensor_in_buffer(named_tensors, self.tensors_meta, self.buffer)
        self.drop()
        return named_tensors

    @staticmethod
    def pop_tensor_in_buffer(named_tensors: Dict[str, "torch.Tensor"], tensors_meta, buffer: "torch.Tensor"):
        for meta in tensors_meta:
            name = meta["name"]
            bucket_start, tensor_start, save_bytes = meta["bucket_start"], meta["tensor_start"], meta["save_bytes"]
            tensor = named_tensors.get(name, None)
            if tensor is None:
                tensor = torch.empty(
                    torch.Size(meta["shape"]),
                    dtype=meta["dtype"],
                    device=buffer.device,
                )
                named_tensors[name] = tensor
            tensor.view(-1).view(torch.int8)[tensor_start : tensor_start + save_bytes].copy_(
                buffer[bucket_start : bucket_start + save_bytes]
            )
        return named_tensors

    def drop(self):
        self.tensors_meta = []
        self.write_index = 0

    def is_full(self):
        return self.write_index == self.bucket_size


class SendBucketManager:
    def __init__(self, bucket_size):
        self.bucket_size = bucket_size
        self.bucket = TensorBucket(bucket_size, current_platform.device_type)

    def push_tensor(self, tensor: "torch.Tensor", name: str):
        tensor_start = 0
        required_bytes = get_tensor_size(tensor)
        while tensor_start < required_bytes:
            save_bytes = self.bucket.push_tensor(tensor, tensor_start, name)
            tensor_start += save_bytes
            if self.bucket.is_full():
                yield self.bucket.tensors_meta, self.bucket.buffer
                self.bucket.drop()

    def pop_last_bucket(self):
        if self.bucket.write_index > 0:
            return self.bucket.tensors_meta, self.bucket.buffer
        return None, None


class RecvBucketManager:
    def __init__(self):
        self.waiting_tensors = {}

    def process_bucket(self, tensors_meta, buffer):
        self.waiting_tensors = TensorBucket.pop_tensor_in_buffer(self.waiting_tensors, tensors_meta, buffer)
        finished_tensors = {}
        for meta in tensors_meta:
            name = meta["name"]
            tensor_start, save_bytes = meta["tensor_start"], meta["save_bytes"]
            if tensor_start + save_bytes == get_tensor_size(self.waiting_tensors[name]):
                finished_tensors[name] = self.waiting_tensors.pop(name)
        return finished_tensors

    def clear(self):
        assert len(self.waiting_tensors) == 0


if current_platform.is_npu():
    import torch_npu.multiprocessing.reductions as npu_reductions

    def _rebuild_npu_tensor_modified(*args):
        # Sender and receiver can assign different local indices to the same NPU.
        args = _modify_tuple(args, _REDUCE_TENSOR_ARG_DEVICE_INDEX, lambda _: torch.npu.current_device())
        return npu_reductions._roll_original_rebuild_npu_tensor(*args)


# ref: https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/utils/patch_torch.py
def monkey_patch_torch_reductions():
    """Monkey patching before Torch https://github.com/pytorch/pytorch/pull/149248 is fixed"""

    if current_platform.is_npu():
        import os

        if os.environ.get("ROLL_ASCEND_COLOCATED_IPC") == "1":
            if not hasattr(npu_reductions, "_roll_original_rebuild_npu_tensor"):
                npu_reductions._roll_original_rebuild_npu_tensor = npu_reductions.rebuild_npu_tensor
                npu_reductions.rebuild_npu_tensor = _rebuild_npu_tensor_modified
        return

    if hasattr(reductions, "_reduce_tensor_original"):
        return

    reductions._reduce_tensor_original = reductions.reduce_tensor
    reductions._rebuild_cuda_tensor_original = reductions.rebuild_cuda_tensor

    reductions.reduce_tensor = _reduce_tensor_modified
    reductions.rebuild_cuda_tensor = _rebuild_cuda_tensor_modified

    reductions.init_reductions()


_REDUCE_TENSOR_ARG_DEVICE_INDEX = 6


def _reduce_tensor_modified(*args, **kwargs):
    output_fn, output_args = reductions._reduce_tensor_original(*args, **kwargs)
    output_args = _modify_tuple(output_args, _REDUCE_TENSOR_ARG_DEVICE_INDEX, _device_to_uuid)
    return output_fn, output_args


def _rebuild_cuda_tensor_modified(*args):
    args = _modify_tuple(args, _REDUCE_TENSOR_ARG_DEVICE_INDEX, _device_from_maybe_uuid)
    return reductions._rebuild_cuda_tensor_original(*args)


def _device_to_uuid(device: int) -> str:
    return str(torch.cuda.get_device_properties(device).uuid)


def _device_from_maybe_uuid(device_maybe_uuid) -> int:
    if isinstance(device_maybe_uuid, int):
        return device_maybe_uuid

    if isinstance(device_maybe_uuid, str):
        for device in range(torch.cuda.device_count()):
            if str(torch.cuda.get_device_properties(device).uuid) == device_maybe_uuid:
                return device
        raise Exception("Invalid device_uuid=" + device_maybe_uuid)

    raise Exception(f"Unknown type: {device_maybe_uuid=}")


def _modify_tuple(t, index: int, modifier):
    return *t[:index], modifier(t[index]), *t[index + 1 :]


_BUCKET_CACHE = {}
_BUFFER_INDEX = 0


def _bucket_named_tensors(named_tensors: list[tuple[str, torch.Tensor]]) -> tuple[torch.Tensor, list[dict]]:
    if current_platform.is_rocm():
        global _BUFFER_INDEX
        if not named_tensors:
            raise ValueError("Cannot create empty tensor bucket")

        tensors_meta = []
        
        current_idx = 0
        total_numel = sum(tensor.numel() * tensor.element_size() for _, tensor in named_tensors)
        device = named_tensors[0][1].device
        
        # Double buffering to prevent overwriting the buffer before receiver finishes processing
        _BUFFER_INDEX = (_BUFFER_INDEX + 1) % 2
        cache_key = (device, _BUFFER_INDEX)
        
        if cache_key not in _BUCKET_CACHE or _BUCKET_CACHE[cache_key].numel() < total_numel:
            _BUCKET_CACHE[cache_key] = torch.empty(total_numel, dtype=torch.int8, device=device)
            
        flattened_tensor = _BUCKET_CACHE[cache_key][:total_numel]

        for name, tensor in named_tensors:
            flattened = tensor.flatten().view(torch.int8)
            numel = flattened.numel()
            metadata = {
                "name": name,
                "shape": list(tensor.shape),
                "dtype": tensor.dtype,
                "start_idx": current_idx,
                "end_idx": current_idx + numel,
                "numel": numel,
            }
            tensors_meta.append(metadata)
            flattened_tensor[current_idx:current_idx + numel].copy_(flattened)
            current_idx += numel

        torch.cuda.synchronize(device)

        return flattened_tensor, tensors_meta
    else:
        if not named_tensors:
            raise ValueError("Cannot create empty tensor bucket")

        tensors_meta = []
        flattened_tensors = []

        current_idx = 0
        # CPU-offloaded experts and gathered accelerator weights can share a bucket.
        bucket_device = next(
            (tensor.device for _, tensor in named_tensors if tensor.device.type != "cpu"),
            named_tensors[0][1].device,
        )
        named_tensors = [(name, tensor.to(bucket_device)) for name, tensor in named_tensors]

        for i, (name, tensor) in enumerate(named_tensors):
            flattened = tensor.flatten().view(torch.int8)

            numel = flattened.numel()
            metadata = {
                "name": name,
                "shape": list(tensor.shape),  # Convert to list for serialization
                "dtype": tensor.dtype,
                "start_idx": current_idx,
                "end_idx": current_idx + numel,
                "numel": numel,
            }
            tensors_meta.append(metadata)
            flattened_tensors.append(flattened)
            current_idx += numel

        flattened_tensor = torch.cat(flattened_tensors, dim=0)
        return flattened_tensor, tensors_meta


def named_tensors_from_bucket(bucket: "torch.Tensor", tensors_meta: list[dict]) -> list[tuple[str, torch.Tensor]]:
    reconstructed = []
    for i, meta in enumerate(tensors_meta):
        tensor = bucket[meta["start_idx"] : meta["end_idx"]].view(meta["dtype"]).reshape(torch.Size(meta["shape"]))
        reconstructed.append((meta["name"], tensor))
    return reconstructed


def serialize_named_weights(named_weights: list[tuple[str, torch.Tensor]], infer_strategy: str):
    if infer_strategy == "sglang":
        from sglang.srt.weight_sync.tensor_bucket import FlattenedTensorBucket

        try:
            from sglang.srt.utils.patch_torch import (
                monkey_patch_torch_reductions as sglang_monkey_patch_torch_reductions,
            )  # type: ignore
        except ImportError:
            from sglang.srt.patch_torch import (
                monkey_patch_torch_reductions as sglang_monkey_patch_torch_reductions,
            )  # type: ignore

        sglang_monkey_patch_torch_reductions()
        bucket = FlattenedTensorBucket(named_weights)
        flattened_tensor_data = {
            "flattened_tensor": bucket.get_flattened_tensor(),
            "metadata": bucket.get_metadata(),
        }
        serialized_tensors = MultiprocessingSerializer.serialize(flattened_tensor_data, output_str=True)
        return serialized_tensors

    bucket, tensors_meta = _bucket_named_tensors(named_weights)

    # PumpkinComment:
    # FSDP2 will fail if using CPUOffload Policy without this check
    if not getattr(bucket, "is_cuda", False):
        bucket = bucket.to(current_platform.device_type).contiguous()

    monkey_patch_torch_reductions()

    serialized_tensors = MultiprocessingSerializer.serialize({"bucket": bucket, "tensors_meta": tensors_meta})
    return serialized_tensors


class CudaIPCBucketPool:
    """Fixed double-buffered CUDA IPC pool for colocated weight updates.

    Allocates at most ``num_slots`` contiguous ``int8`` CUDA buffers (default 2)
    and exports each slot's CUDA IPC handle only once per update session. All
    subsequent buckets overwrite the next available slot in-place via
    ``torch.cat(..., out=...)`` and send only lightweight tensor metadata,
    avoiding per-bucket ``cuMemExport``/``cuMemImport``/``cuMemMap`` contention.
    """

    def __init__(
        self,
        slot_capacity: int,
        num_slots: int = DEFAULT_IPC_NUM_SLOTS,
        session_id: Optional[str] = None,
    ) -> None:
        """Initialize the reusable CUDA IPC bucket pool."""
        if slot_capacity <= 0:
            raise ValueError(f"slot_capacity must be positive, got {slot_capacity}")
        if num_slots < 1:
            raise ValueError(f"num_slots must be >= 1, got {num_slots}")
        self.slot_capacity: int = int(slot_capacity)
        self.num_slots: int = int(num_slots)
        self.session_id: str = session_id or f"{os.getpid()}_{uuid.uuid4().hex[:8]}"
        self._slots: Dict[int, torch.Tensor] = {}
        self._initialized_slots: Set[int] = set()
        self._next_slot: int = 0

    def serialize_named_weights(
        self,
        named_weights: List[Tuple[str, torch.Tensor]],
        infer_strategy: str,
    ) -> Union[bytes, str]:
        """Pack named weights into the next reusable CUDA IPC slot and serialize the payload."""
        if not named_weights:
            raise ValueError("Cannot create empty tensor bucket")
        if infer_strategy != "vllm" or not current_platform.is_cuda() or current_platform.is_rocm():
            return serialize_named_weights(named_weights, infer_strategy=infer_strategy)

        bucket_device = next(
            (tensor.device for _, tensor in named_weights if tensor.device.type != "cpu"),
            named_weights[0][1].device,
        )
        if bucket_device.type != "cuda":
            return serialize_named_weights(named_weights, infer_strategy=infer_strategy)

        flattened_tensors, tensors_meta, total_bytes = self._collect_flattened_tensors(named_weights, bucket_device)
        if total_bytes == 0 or total_bytes > self.slot_capacity:
            return serialize_named_weights(named_weights, infer_strategy=infer_strategy)

        slot = self._next_slot
        self._next_slot = (self._next_slot + 1) % self.num_slots
        slot_buf = self._get_or_allocate_slot(slot, bucket_device)

        out_view = slot_buf[:total_bytes]
        if len(flattened_tensors) == 1:
            out_view.copy_(flattened_tensors[0])
        else:
            torch.cat(flattened_tensors, dim=0, out=out_view)
        # Ensure writes into the shared IPC buffer are visible before the receiver copies.
        torch.cuda.current_stream(bucket_device).synchronize()

        if slot not in self._initialized_slots:
            monkey_patch_torch_reductions()
            self._initialized_slots.add(slot)
            return MultiprocessingSerializer.serialize(
                {
                    IPC_OP_KEY: IPC_OP_INIT,
                    "session_id": self.session_id,
                    "slot": slot,
                    "bucket": slot_buf,
                    "tensors_meta": tensors_meta,
                }
            )

        return MultiprocessingSerializer.serialize(
            {
                IPC_OP_KEY: IPC_OP_REUSE,
                "session_id": self.session_id,
                "slot": slot,
                "tensors_meta": tensors_meta,
            }
        )

    def build_release_payload(self) -> bytes:
        """Build a serialized control payload instructing the receiver to drop cached IPC slots."""
        return MultiprocessingSerializer.serialize(
            {
                IPC_OP_KEY: IPC_OP_RELEASE,
                "session_id": self.session_id,
            }
        )

    def clear(self) -> None:
        """Release all local CUDA slot buffers and reset session slot state."""
        self._slots.clear()
        self._initialized_slots.clear()
        self._next_slot = 0

    def _collect_flattened_tensors(
        self,
        named_weights: List[Tuple[str, torch.Tensor]],
        bucket_device: torch.device,
    ) -> Tuple[List[torch.Tensor], List[Dict[str, Any]], int]:
        """Move weights onto ``bucket_device``, flatten as ``int8`` views, and build slice metadata."""
        tensors_meta: List[Dict[str, Any]] = []
        flattened_tensors: List[torch.Tensor] = []
        current_idx = 0
        for name, tensor in named_weights:
            if tensor.device != bucket_device:
                tensor = tensor.to(bucket_device)
            flattened = tensor.contiguous().flatten().view(torch.int8)
            numel = flattened.numel()
            tensors_meta.append(
                {
                    "name": name,
                    "shape": list(tensor.shape),
                    "dtype": tensor.dtype,
                    "start_idx": current_idx,
                    "end_idx": current_idx + numel,
                    "numel": numel,
                }
            )
            flattened_tensors.append(flattened)
            current_idx += numel
        return flattened_tensors, tensors_meta, current_idx

    def _get_or_allocate_slot(self, slot: int, bucket_device: torch.device) -> torch.Tensor:
        """Return an existing slot buffer on ``bucket_device`` or allocate a fresh one."""
        slot_buf = self._slots.get(slot)
        if slot_buf is None or slot_buf.device != bucket_device:
            slot_buf = torch.empty(self.slot_capacity, dtype=torch.int8, device=bucket_device)
            self._slots[slot] = slot_buf
            self._initialized_slots.discard(slot)
        return slot_buf
