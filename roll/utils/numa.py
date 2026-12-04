import ctypes
import os
from pathlib import Path

from roll.utils.logging import get_logger

_MAX_THREAD_SCAN_PASSES = 3


def bind_worker_to_gpu(device_index: int, worker_name: str | None) -> None:
    """Narrow each live thread's CPU mask to the GPU-local CPUs it may use, where possible."""
    logger = get_logger()
    try:
        uuid, nearby = _gpu_local_cpus(device_index)
        bound, skipped, errors = _bind_threads(nearby)
    except Exception as exc:
        # Topology and affinity APIs are optional on restricted hosts.
        logger.warning(f"Could not finish GPU-local NUMA affinity for {worker_name}: {exc}")
        return

    context = f"NUMA affinity worker={worker_name} gpu_uuid={uuid}"
    logger.info(f"{context} local_cpus={sorted(nearby)} bound_threads={bound}")
    if skipped:
        logger.warning(f"{context}: {skipped} threads have no allowed GPU-local CPU")
    if errors:
        logger.warning(f"NUMA affinity worker={worker_name} failed to bind threads: {errors}")


def _gpu_local_cpus(device_index: int) -> tuple[str, set[int]]:
    """Resolve a CUDA ordinal to its GPU UUID and node-scoped NVML CPU mask."""
    import pynvml
    import torch

    # CUDA ordinals are relative to the actor's CUDA_VISIBLE_DEVICES.
    uuid = str(torch.cuda.get_device_properties(device_index).uuid)
    word_bits = 8 * ctypes.sizeof(ctypes.c_ulong)
    possible = Path("/sys/devices/system/cpu/possible").read_text().strip()
    max_cpu = int(possible.split(",")[-1].split("-")[-1])
    pynvml.nvmlInit()
    try:
        try:
            handle = pynvml.nvmlDeviceGetHandleByUUID(f"GPU-{uuid}")
        except pynvml.NVMLError_NotFound:
            mig_handle = pynvml.nvmlDeviceGetHandleByUUID(f"MIG-{uuid}")
            handle = pynvml.nvmlDeviceGetDeviceHandleFromMigDeviceHandle(mig_handle)
        # nvmlDeviceGetCpuAffinity queries node-scoped CPU affinity.
        words = pynvml.nvmlDeviceGetCpuAffinity(handle, max_cpu // word_bits + 1)
        return uuid, {cpu for cpu in range(max_cpu + 1) if words[cpu // word_bits] & (1 << (cpu % word_bits))}
    finally:
        pynvml.nvmlShutdown()


def _bind_threads(nearby: set[int]) -> tuple[int, int, dict[str, int]]:
    """Bind existing threads and return bound, skipped, and per-error counts."""
    tasks = Path("/proc/self/task")
    seen: set[int] = set()
    errors: dict[str, int] = {}
    bound = skipped = 0
    # New threads inherit affinity. Rescan for threads born before their creator was bound.
    for _ in range(_MAX_THREAD_SCAN_PASSES):
        new_tids = {int(entry.name) for entry in tasks.iterdir()} - seen
        if not new_tids:
            break
        seen.update(new_tids)
        for tid in new_tids:
            try:
                allowed = os.sched_getaffinity(tid)
                target = allowed & nearby
                if not target:
                    skipped += 1
                    continue
                if target != allowed:
                    os.sched_setaffinity(tid, target)
                bound += 1
            except ProcessLookupError:
                continue  # The thread exited after enumeration.
            except OSError as exc:
                reason = exc.strerror or str(exc)
                errors[reason] = errors.get(reason, 0) + 1
    return bound, skipped, errors
