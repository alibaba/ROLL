"""CPU tests for RewardScheduler failure cleanup.

The scheduler module is loaded with stubbed dependencies (ray, DataProto,
Cluster, logger) so these tests need no Ray cluster or GPU. Fake reward
refs are asyncio futures; the fake ray.cancel records calls and cancels
the future, mirroring how a cancelled Ray task resolves.
"""

import asyncio
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch


class _FakeBatch(dict):
    def __init__(self, values):
        super().__init__(values)
        first = next(iter(values.values()))
        self.batch_size = (len(first),)
        self.device = "cpu"


class _FakeDataProto:
    def __init__(self, batch, non_tensor=None):
        self.batch = _FakeBatch(batch)
        self.non_tensor_batch = non_tensor or {}

    def group_by(self, key):
        groups = {}
        for idx, domain in enumerate(self.non_tensor_batch[key]):
            group = groups.setdefault(domain, {"batch": {}, "non_tensor": {}})
            for name, tensor in self.batch.items():
                group["batch"].setdefault(name, []).append(tensor[idx])
            for name, values in self.non_tensor_batch.items():
                group["non_tensor"].setdefault(name, []).append(values[idx])
        return {
            domain: _FakeDataProto(
                {name: torch.stack(rows) for name, rows in group["batch"].items()},
                group["non_tensor"],
            )
            for domain, group in groups.items()
        }

    @classmethod
    def concat(cls, data_list):
        batch = {
            name: torch.cat([data.batch[name] for data in data_list]) for name in data_list[0].batch
        }
        non_tensor = {
            name: [value for data in data_list for value in data.non_tensor_batch.get(name, [])]
            for name in data_list[0].non_tensor_batch
        }
        return cls(batch, non_tensor)

    def reorder(self, indices):
        for name, tensor in self.batch.items():
            self.batch[name] = tensor[indices]

    def pop(self, key):
        self.batch.pop(key)


class _FakeLogger:
    def __init__(self):
        self.errors = []
        self.warnings = []

    def error(self, message):
        self.errors.append(str(message))

    def warning(self, message):
        self.warnings.append(str(message))


def _load_scheduler_module():
    fake_ray = types.ModuleType("ray")
    fake_ray.ObjectRef = object
    fake_ray.cancelled = []

    def _cancel(ref, force=False):
        fake_ray.cancelled.append(ref)
        if isinstance(ref, asyncio.Future) and not ref.done():
            ref.cancel()

    fake_ray.cancel = _cancel
    fake_ray.wait = lambda refs, num_returns=1, timeout=None: (
        [ref for ref in refs if ref.done()],
        [ref for ref in refs if not ref.done()],
    )
    logger = _FakeLogger()

    stubs = {"ray": fake_ray}
    for name in ("roll", "roll.distributed", "roll.distributed.executor", "roll.distributed.scheduler", "roll.utils"):
        package = types.ModuleType(name)
        package.__path__ = []
        stubs[name] = package
    cluster = types.ModuleType("roll.distributed.executor.cluster")
    cluster.Cluster = object
    stubs[cluster.__name__] = cluster
    protocol = types.ModuleType("roll.distributed.scheduler.protocol")
    protocol.DataProto = _FakeDataProto
    stubs[protocol.__name__] = protocol
    logging_module = types.ModuleType("roll.utils.logging")
    logging_module.get_logger = lambda: logger
    stubs[logging_module.__name__] = logging_module

    saved = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)
    try:
        path = Path(__file__).resolve().parents[3] / "roll" / "distributed" / "scheduler" / "reward_scheduler.py"
        spec = importlib.util.spec_from_file_location("reward_scheduler_under_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
    return module, fake_ray, logger


def _done_future(value):
    future = asyncio.get_event_loop().create_future()
    future.set_result(value)
    return future


def _failed_future(exc):
    future = asyncio.get_event_loop().create_future()
    future.set_exception(exc)
    return future


def _reward_data(scores):
    return _FakeDataProto({"scores": torch.tensor(scores, dtype=torch.float32)})


class _FakeCluster:
    def __init__(self, refs=None, dispatch_error=None):
        self.refs = refs or []
        self.dispatch_error = dispatch_error

    def compute_rewards(self, data, blocking=False):
        if self.dispatch_error is not None:
            raise self.dispatch_error
        return [SimpleNamespace(obj_ref=ref) for ref in self.refs]


def _batch(domains):
    return _FakeDataProto(
        {"scores": torch.arange(len(domains), dtype=torch.float32)},
        {"domain": list(domains)},
    )


def test_compute_rewards_success_keeps_order_and_cancels_nothing():
    module, fake_ray, _ = _load_scheduler_module()

    async def run():
        clusters = {
            "domain_a": _FakeCluster([_done_future(_reward_data([10.0]))]),
            "domain_b": _FakeCluster([_done_future(_reward_data([20.0]))]),
        }
        return await module.RewardScheduler().compute_rewards(_batch(["domain_b", "domain_a"]), clusters, None)

    rewards = asyncio.run(run())
    assert rewards.batch["scores"].tolist() == [20.0, 10.0]
    assert "prompt_id" not in rewards.batch
    assert fake_ray.cancelled == []


def test_failed_domain_cancels_pending_sibling_and_logs_domain():
    module, fake_ray, logger = _load_scheduler_module()

    async def run():
        pending = asyncio.get_event_loop().create_future()
        clusters = {
            "domain_a": _FakeCluster([_failed_future(RuntimeError("judge failed"))]),
            "domain_b": _FakeCluster([pending]),
        }
        try:
            await module.RewardScheduler().compute_rewards(_batch(["domain_a", "domain_b"]), clusters, None)
        except RuntimeError as exc:
            assert "judge failed" in str(exc)
        else:
            raise AssertionError("expected the worker error to propagate")
        return pending

    pending = asyncio.run(run())
    assert fake_ray.cancelled == [pending]
    assert pending.cancelled()
    assert any("domain_a" in message for message in logger.errors)


def test_completed_domains_are_logged_and_not_cancelled():
    module, fake_ray, logger = _load_scheduler_module()

    async def run():
        completed = _done_future(_reward_data([20.0]))
        pending = asyncio.get_event_loop().create_future()
        clusters = {
            "domain_b": _FakeCluster([completed]),
            "domain_a": _FakeCluster([_failed_future(RuntimeError("judge failed"))]),
            "domain_c": _FakeCluster([pending]),
        }
        try:
            await module.RewardScheduler().compute_rewards(
                _batch(["domain_a", "domain_b", "domain_c"]), clusters, None
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError("expected the worker error to propagate")
        return completed, pending

    completed, pending = asyncio.run(run())
    assert fake_ray.cancelled == [pending]
    assert completed.done() and not completed.cancelled()
    assert any("domain_a" in message and "domain_b" in message for message in logger.errors)


def test_dispatch_failure_cancels_already_dispatched_domains():
    module, fake_ray, logger = _load_scheduler_module()

    async def run():
        pending = asyncio.get_event_loop().create_future()
        clusters = {
            "domain_a": _FakeCluster([pending]),
            "domain_b": _FakeCluster(dispatch_error=RuntimeError("dispatch failed")),
        }
        try:
            await module.RewardScheduler().compute_rewards(_batch(["domain_a", "domain_b"]), clusters, None)
        except RuntimeError as exc:
            assert "dispatch failed" in str(exc)
        else:
            raise AssertionError("expected the dispatch error to propagate")
        return pending

    pending = asyncio.run(run())
    assert fake_ray.cancelled == [pending]
    assert any("domain_b" in message for message in logger.errors)


def test_failed_shard_cancels_pending_shard_in_same_domain():
    module, fake_ray, logger = _load_scheduler_module()

    async def run():
        pending = asyncio.get_event_loop().create_future()
        clusters = {
            "domain_a": _FakeCluster([_failed_future(RuntimeError("shard failed")), pending]),
        }
        try:
            await module.RewardScheduler().compute_rewards(_batch(["domain_a"]), clusters, None)
        except RuntimeError:
            pass
        else:
            raise AssertionError("expected the worker error to propagate")
        return pending

    pending = asyncio.run(run())
    assert fake_ray.cancelled == [pending]
    assert any("domain_a" in message for message in logger.errors)
