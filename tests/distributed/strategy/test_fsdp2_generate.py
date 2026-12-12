"""Unit tests for FSDP2 root hook registration on model.generate."""

from types import SimpleNamespace
from unittest.mock import patch

from torch import nn
from torch.distributed.fsdp import FSDPModule

from roll.distributed.strategy import fsdp2_strategy


class _DelegatingGenerateModel(nn.Module):
    """Simulates a model (e.g. PeftModel) whose generate delegates past root forward."""

    def __init__(self):
        super().__init__()
        self.calls = []
        self.base_model = nn.Identity()

    def generate(self, input_ids, **kwargs):
        self.calls.append("generate")
        return self.base_model(input_ids)

    def _get_fsdp_state(self):
        def pre_forward(module, args, kwargs):
            self.calls.append("root pre-forward")
            return args, kwargs

        def post_forward(module, args, output):
            self.calls.append("root post-forward")
            return output

        return SimpleNamespace(_pre_forward=pre_forward, _post_forward=post_forward)


class _ForwardOnlyModel(nn.Module):
    """Simulates a critic/reward model that does not expose a generate method."""

    def forward(self, x):
        return x


def _init_strategy(model, *, is_lora=False):
    strategy = fsdp2_strategy.FSDP2InferStrategy.__new__(fsdp2_strategy.FSDP2InferStrategy)
    strategy.fsdp_config = {"offload_policy": None}
    strategy.moe_fsdp_config = {}
    strategy.worker_config = SimpleNamespace(strategy_args=SimpleNamespace(strategy_config={}))
    strategy.device_mesh = None
    strategy.ep_enabled = False
    strategy.is_lora = is_lora

    with (
        patch.object(fsdp2_strategy, "apply_fsdp2"),
        patch.object(fsdp2_strategy, "fsdp2_load_full_state_dict"),
        patch.object(fsdp2_strategy.current_platform, "is_npu", return_value=False),
    ):
        strategy.initialize_fsdp2_model(model)
    return strategy


def _make_fsdp_model(base_cls):
    namespace = {}
    if "_get_fsdp_state" in base_cls.__dict__:
        namespace["_get_fsdp_state"] = base_cls._get_fsdp_state
    fsdp_type = type(f"FSDP{base_cls.__name__}", (FSDPModule, base_cls), namespace)
    model = object.__new__(fsdp_type)
    model.__init__()
    return model


def test_fsdp2_generate_runs_root_hooks_for_standard_and_lora_models():
    for is_lora in (False, True):
        model = _make_fsdp_model(_DelegatingGenerateModel)
        strategy = _init_strategy(model, is_lora=is_lora)

        sentinel = object()
        assert strategy.model.generate(sentinel) is sentinel
        assert model.calls == ["root pre-forward", "generate", "root post-forward"], model.calls


def test_fsdp2_initialize_skips_models_without_generate():
    model = _make_fsdp_model(_ForwardOnlyModel)
    strategy = _init_strategy(model, is_lora=False)
    assert strategy.model is model
    assert not hasattr(strategy.model, "generate")
