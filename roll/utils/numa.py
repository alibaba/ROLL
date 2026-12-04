import ctypes
import os
from pathlib import Path

from roll.utils.logging import get_logger


def _gpu_local_cpus(device_index: int) -> tuple[str, set[int]]:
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


def bind_worker_to_gpu(device_index: int, worker_name: str) -> None:
    """Narrow each live thread's allowed CPUs. New threads inherit their creator's mask."""
    logger = get_logger()
    try:
        uuid, nearby = _gpu_local_cpus(device_index)
        tasks = Path("/proc/self/task")
        seen = set()
        skipped = 0
        bound = 0
        errors = {}
        # Ray has already started some threads. Include threads born during the first pass.
        for _ in range(3):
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
                    continue  # The thread exited between enumeration and binding.
                except OSError as exc:
                    errors[exc.strerror] = errors.get(exc.strerror, 0) + 1
        logger.info(
            "NUMA affinity worker=%s gpu_uuid=%s local_cpus=%s bound_threads=%d",
            worker_name, uuid, sorted(nearby), bound,
        )
        if skipped:
            logger.warning(
                "NUMA affinity worker=%s gpu_uuid=%s: %d threads have no allowed GPU-local CPU",
                worker_name, uuid, skipped,
            )
        if errors:
            logger.warning("NUMA affinity worker=%s failed to bind threads: %s", worker_name, errors)
    except Exception as exc:
        # Best effort on systems with unavailable NVML topology or restricted procfs/affinity.
        logger.warning("Could not finish GPU-local NUMA affinity for %s: %s", worker_name, exc)
