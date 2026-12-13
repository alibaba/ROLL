"""Regression tests for autocast scope and backward precision in FSDP2TrainStrategy."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

import roll.distributed.strategy.fsdp2_strategy as fsdp2_strategy
from roll.distributed.scheduler.protocol import DataProto
from roll.distributed.strategy.fsdp2_strategy import FSDP2TrainStrategy


def test_train_step_exits_autocast_before_backward(monkeypatch: pytest.MonkeyPatch) -> None:
    """FSDP2TrainStrategy.train_step must exit autocast before loss.backward() while keeping sync/bwd contexts."""
    monkeypatch.setattr(fsdp2_strategy, "current_platform", SimpleNamespace(device_type="cpu"))
    monkeypatch.setattr(fsdp2_strategy.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.cuda.memory, "max_memory_allocated", lambda *args, **kwargs: 0)
    monkeypatch.setattr(torch.cuda.memory, "max_memory_reserved", lambda *args, **kwargs: 0)

    state = FSDP2TrainStrategy.__new__(FSDP2TrainStrategy)
    state.model = SimpleNamespace(train=lambda: None)
    state.worker = SimpleNamespace(
        rank_info=SimpleNamespace(cp_size=1, dp_size=1),
        pipeline_config=SimpleNamespace(max_grad_norm=1.0),
    )
    state.worker_config = SimpleNamespace(
        training_args=SimpleNamespace(gradient_accumulation_steps=2, per_device_train_batch_size=1),
        name="actor",
        apply_loss_scale=False,
    )
    state.param_dtype = torch.bfloat16
    state.scaler = None
    state.reduce_scatter_during_grad_accumulation = False
    state.cpu_offload_enabled = True
    state._offload_keys = []
    state.optimizer = SimpleNamespace(step=lambda: None, zero_grad=lambda set_to_none=True: None)
    state.scheduler = SimpleNamespace(step=lambda: None)
    state._get_batch_num_tokens = lambda batch: {}
    state._get_global_valid_samples = lambda batch: {}
    state.clip_grad_norm = lambda max_norm: torch.tensor(0.0)
    state._cleanup_offloaded_model_params = lambda: None

    active = {"sync": False, "fwd": False, "bwd": False}
    events = []

    class _TrackContext:
        def __init__(self, name: str):
            self._name = name

        def __enter__(self):
            active[self._name] = True
            return self

        def __exit__(self, exc_type, exc, tb):
            active[self._name] = False
            return False

    state._grad_accumulation_context = lambda: _TrackContext("sync")
    state.model_fwd_context = _TrackContext("fwd")
    state.model_bwd_context = _TrackContext("bwd")

    def fake_forward(**kwargs):
        events.append(("forward", torch.is_autocast_enabled("cpu"), dict(active)))
        return torch.zeros((1, 2, 2), dtype=torch.float32)

    state._fsdp2_forward = fake_forward

    class _SpyLoss:
        def __truediv__(self, other):
            return self

        def backward(self):
            events.append(("backward", torch.is_autocast_enabled("cpu"), dict(active)))

    def fake_loss_func(data, logits):
        events.append(("loss_func", torch.is_autocast_enabled("cpu"), dict(active)))
        return _SpyLoss(), {}

    seq = torch.ones((2, 2), dtype=torch.long)
    batch = DataProto.from_dict(
        tensors={"input_ids": seq, "attention_mask": seq, "position_ids": seq},
        meta_info={"is_offload_optimizer_states_in_train_step": False},
    )

    state.train_step(batch, fake_loss_func)

    assert len(events) == 6
    # Step 0 (non-sync accumulation step): sync_context stays active through backward, autocast exits before backward.
    assert events[0] == ("forward", True, {"sync": True, "fwd": True, "bwd": False})
    assert events[1] == ("loss_func", True, {"sync": True, "fwd": False, "bwd": False})
    assert events[2] == ("backward", False, {"sync": True, "fwd": False, "bwd": True})
    # Step 1 (sync boundary step): autocast still exits before backward.
    assert events[3] == ("forward", True, {"sync": False, "fwd": True, "bwd": False})
    assert events[4] == ("loss_func", True, {"sync": False, "fwd": False, "bwd": False})
    assert events[5] == ("backward", False, {"sync": False, "fwd": False, "bwd": True})


def test_fp32_projection_backward_keeps_forward_precision(tmp_path) -> None:
    """Single-GPU numerical regression: FP32 forward under BF16 FSDP2 train_step keeps FP32 gradients."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA autocast required")

    rendezvous = (tmp_path / "rendezvous").as_uri()
    dist.init_process_group("nccl", init_method=rendezvous, rank=0, world_size=1)
    try:
        generator = torch.Generator().manual_seed(17)
        inputs = torch.randn((4, 48, 2048), generator=generator)
        cotangent = torch.randn((4, 48, 2048), generator=generator)
        projection = torch.nn.Linear(2048, 2048, bias=False, device="cuda")

        state = FSDP2TrainStrategy.__new__(FSDP2TrainStrategy)
        state.model = projection
        state.worker = SimpleNamespace(
            rank_info=SimpleNamespace(cp_size=1, dp_size=1),
            pipeline_config=SimpleNamespace(max_grad_norm=1.0),
        )
        state.worker_config = SimpleNamespace(
            training_args=SimpleNamespace(gradient_accumulation_steps=1, per_device_train_batch_size=4),
            name="actor",
            apply_loss_scale=True,
        )
        state.param_dtype = torch.bfloat16
        state.model_fwd_context = torch.autocast("cuda", enabled=False)
        state.scaler = None
        state.reduce_scatter_during_grad_accumulation = False
        state.cpu_offload_enabled = False
        state._offload_keys = []
        state.optimizer = torch.optim.SGD(projection.parameters(), lr=0)
        state.scheduler = torch.optim.lr_scheduler.LambdaLR(state.optimizer, lambda _: 1)
        state._fsdp2_forward = lambda input_ids, **kwargs: projection(input_ids)
        observed = []

        def record_grad(max_norm):
            gradient = projection.weight.grad
            observed.append(gradient.detach().cpu())
            return gradient.norm()

        state.clip_grad_norm = record_grad
        mask = torch.ones(inputs.shape[:2], device="cuda", dtype=torch.long)
        batch = DataProto.from_dict(
            tensors={
                "input_ids": inputs.cuda(),
                "attention_mask": mask,
                "position_ids": mask.cumsum(dim=1) - 1,
                "cotangent": cotangent.cuda(),
            },
            meta_info={"loss_mask_keys": [], "is_offload_optimizer_states_in_train_step": False},
        )
        state.train_step(batch, lambda data, logits: ((logits * data.batch["cotangent"]).sum(), {}))

        reference = cotangent.flatten(end_dim=1).double().T @ inputs.flatten(end_dim=1).double()
        relative_error = ((observed[0].double() - reference).norm() / reference.norm()).item()
        bound = (2**-24) * (inputs.shape[0] * inputs.shape[1]) ** 0.5
        assert relative_error <= bound
    finally:
        dist.destroy_process_group()
