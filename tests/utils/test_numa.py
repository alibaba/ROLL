import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from roll.configs.worker_config import StrategyArguments, WorkerConfig
from roll.utils import numa


def test_topology_uses_visible_device_uuid_and_reads_high_cpu_ids(monkeypatch):
    import torch

    nvml = Mock()
    nvml.nvmlDeviceGetCpuAffinity.return_value = [1, 2, 4]
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    properties = Mock(return_value=Mock(uuid="assigned-gpu"))
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    monkeypatch.setattr(Path, "read_text", lambda self: "0-31,64-159\n")
    uuid, cpus = numa._gpu_local_cpus(0)
    assert uuid == "assigned-gpu"
    assert cpus == {0, 65, 130}
    properties.assert_called_once_with(0)
    nvml.nvmlDeviceGetHandleByUUID.assert_called_once_with("GPU-assigned-gpu")
    nvml.nvmlShutdown.assert_called_once()


def test_gpu_local_preserves_each_threads_mask(monkeypatch):
    logger = Mock()
    monkeypatch.setattr(numa, "get_logger", lambda: logger)
    monkeypatch.setattr(numa, "_gpu_local_cpus", lambda device_index: ("gpu-uuid", {32, 33, 96}))
    snapshots = iter(((1, 2, 3, 4), (1, 2, 3, 5), (1, 2, 3, 5)))
    monkeypatch.setattr(Path, "iterdir", lambda self: (Path(str(tid)) for tid in next(snapshots)))
    masks = {1: {0, 32, 96}, 2: {33}, 3: {0}, 5: {1, 33}}

    def allowed(tid):
        if tid == 4:
            raise ProcessLookupError
        return masks[tid]

    monkeypatch.setattr(numa.os, "sched_getaffinity", allowed)
    changed = {}
    monkeypatch.setattr(numa.os, "sched_setaffinity", changed.__setitem__)
    numa.bind_worker_to_gpu(0, "train")
    assert changed == {1: {32, 96}, 5: {33}}
    logger.warning.assert_called_once()


def test_unavailable_topology_skips_binding(monkeypatch):
    def unavailable(device_index):
        raise RuntimeError("no CPU topology")

    monkeypatch.setattr(numa, "_gpu_local_cpus", unavailable)
    logger = Mock()
    monkeypatch.setattr(numa, "get_logger", lambda: logger)
    bind = Mock()
    monkeypatch.setattr(numa.os, "sched_setaffinity", bind)
    numa.bind_worker_to_gpu(0, "train")
    bind.assert_not_called()
    logger.warning.assert_called_once()


def test_numa_affinity_is_opt_in_for_training_roles():
    from roll.distributed.executor.worker import Worker

    assert WorkerConfig().numa_affinity == "none"
    with pytest.raises(ValueError, match="numa_affinity"):
        WorkerConfig(numa_affinity="unknown")
    with pytest.raises(ValueError, match="training strategy"):
        Worker(WorkerConfig(numa_affinity="gpu_local", strategy_args=StrategyArguments(strategy_name="fsdp2_infer")))
