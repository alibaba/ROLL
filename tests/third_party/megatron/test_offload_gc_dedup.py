import types
from typing import List, Optional, Set
from unittest.mock import MagicMock, patch

from roll.third_party.megatron import offload_states_patch as patch_mod
from roll.third_party.megatron.offload_states_patch import (
    MegatronOffloadStateType,
    chained_optimizers_offload_states,
    distributed_optimizer_offload_states,
    float16_optimizer_with_float16_params_offload_states,
    fp32_optimizer_offload_states,
    merge_offload_flags,
    offload_megatron_no_grad_module,
)


def _make_mock_dist_opt(offloaded: Optional[Set[MegatronOffloadStateType]] = None) -> MagicMock:
    """Build a minimal mock DistributedOptimizer with bound offload_states."""
    opt = MagicMock()
    opt.offloaded_states = set(offloaded or ())
    opt.buffers = []
    opt.model_chunks = []
    opt.shard_fp32_from_float16_groups = []
    opt.optimizer = MagicMock(state={})
    opt._offload_backend = MagicMock()
    opt._offload_backend.has_key.return_value = False
    opt._offload_backend.get_stats.return_value = {}
    opt._offload_key_prefix = "test"
    opt.offload_states = types.MethodType(distributed_optimizer_offload_states, opt)
    return opt


def _make_mock_chained_opt(sub_opts: List[MagicMock]) -> MagicMock:
    """Build a minimal mock ChainedOptimizer wrapping the given sub-optimizers."""
    chained = MagicMock()
    chained.chained_optimizers = sub_opts
    chained._offload_backend = MagicMock()
    chained._offload_backend.has_key.return_value = False
    chained._offload_backend.get_stats.return_value = {}
    chained._offload_key_prefix = "test"
    chained.offload_states = types.MethodType(chained_optimizers_offload_states, chained)
    return chained


def test_merge_offload_flags_handles_tuple_and_legacy_returns() -> None:
    """Verify merge_offload_flags combines tuple flags and treats legacy None returns conservatively."""
    assert merge_offload_flags(False, False, (False, False)) == (False, False)
    assert merge_offload_flags(False, False, (True, False)) == (True, False)
    assert merge_offload_flags(True, False, (True, True)) == (True, True)
    assert merge_offload_flags(False, False, None) == (True, True)


def test_noop_offload_skips_gc_and_sync() -> None:
    """Verify already-offloaded states skip synchronize, gc.collect, and empty_cache."""
    sub0 = _make_mock_dist_opt({MegatronOffloadStateType.optimizer_states, MegatronOffloadStateType.other_params})
    sub1 = _make_mock_dist_opt({MegatronOffloadStateType.optimizer_states, MegatronOffloadStateType.other_params})
    chained = _make_mock_chained_opt([sub0, sub1])

    with (
        patch.object(patch_mod.gc, "collect") as mock_gc,
        patch.object(patch_mod.current_platform, "synchronize") as mock_sync,
        patch.object(patch_mod.current_platform, "empty_cache") as mock_empty,
    ):
        did_offload, did_phase = chained.offload_states(
            include=[MegatronOffloadStateType.optimizer_states, MegatronOffloadStateType.other_params]
        )

    assert (did_offload, did_phase) == (False, False)
    assert mock_gc.call_count == 0
    assert mock_sync.call_count == 0
    assert mock_empty.call_count == 0


def test_chained_model_params_offload_flushes_once() -> None:
    """Verify ChainedOptimizer offloads both sub-optimizers but flushes only once."""
    sub0 = _make_mock_dist_opt({MegatronOffloadStateType.optimizer_states, MegatronOffloadStateType.other_params})
    sub1 = _make_mock_dist_opt({MegatronOffloadStateType.optimizer_states, MegatronOffloadStateType.other_params})
    chained = _make_mock_chained_opt([sub0, sub1])

    with (
        patch.object(patch_mod, "_offload_ddp_buffers") as mock_ddp,
        patch.object(patch_mod.gc, "collect") as mock_gc,
        patch.object(patch_mod.current_platform, "synchronize") as mock_sync,
        patch.object(patch_mod.current_platform, "empty_cache") as mock_empty,
    ):
        did_offload, did_phase = chained.offload_states(include=None)

    assert mock_ddp.call_count == 2
    assert (did_offload, did_phase) == (True, True)
    assert mock_sync.call_count == 1
    assert mock_gc.call_count == 1
    assert mock_empty.call_count == 1


def test_optimizer_states_only_offload_skips_gc_and_empty_cache() -> None:
    """Verify optimizer_states-only offload synchronizes once without calling gc.collect or empty_cache."""
    sub0 = _make_mock_dist_opt()
    sub1 = _make_mock_dist_opt()
    chained = _make_mock_chained_opt([sub0, sub1])

    with (
        patch.object(patch_mod, "offload_adam_states") as mock_adam,
        patch.object(patch_mod.gc, "collect") as mock_gc,
        patch.object(patch_mod.current_platform, "synchronize") as mock_sync,
        patch.object(patch_mod.current_platform, "empty_cache") as mock_empty,
    ):
        did_offload, did_phase = chained.offload_states(include=[MegatronOffloadStateType.optimizer_states])

    assert mock_adam.call_count == 2
    assert (did_offload, did_phase) == (True, False)
    assert mock_sync.call_count == 1
    assert mock_gc.call_count == 0
    assert mock_empty.call_count == 0


def test_deferred_flush_flag_delegates_to_strategy() -> None:
    """Verify _flush=False defers synchronize, gc.collect, and empty_cache to the caller."""
    sub0 = _make_mock_dist_opt()
    sub1 = _make_mock_dist_opt()
    chained = _make_mock_chained_opt([sub0, sub1])

    with (
        patch.object(patch_mod, "_offload_ddp_buffers"),
        patch.object(patch_mod.gc, "collect") as mock_gc,
        patch.object(patch_mod.current_platform, "synchronize") as mock_sync,
        patch.object(patch_mod.current_platform, "empty_cache") as mock_empty,
    ):
        did_offload, did_phase = chained.offload_states(
            include=[MegatronOffloadStateType.model_params], _flush=False
        )

    assert (did_offload, did_phase) == (True, True)
    assert mock_sync.call_count == 0
    assert mock_gc.call_count == 0
    assert mock_empty.call_count == 0


def test_float16_optimizer_states_only_skips_gc_and_empty_cache() -> None:
    """Verify Float16OptimizerWithFloat16Params treats optimizer_states-only offload as non-phase-boundary."""
    opt = MagicMock()
    opt.offloaded_states = set()
    opt.optimizer = MagicMock(param_groups=[], state={})
    opt._offload_backend = MagicMock()
    opt._offload_key_prefix = "fp16"
    opt.offload_states = types.MethodType(float16_optimizer_with_float16_params_offload_states, opt)

    with (
        patch.object(patch_mod, "_optimizer_replication_group", return_value=None),
        patch.object(patch_mod, "offload_adam_states") as mock_adam,
        patch.object(patch_mod.gc, "collect") as mock_gc,
        patch.object(patch_mod.current_platform, "synchronize") as mock_sync,
        patch.object(patch_mod.current_platform, "empty_cache") as mock_empty,
    ):
        res = opt.offload_states(include=[MegatronOffloadStateType.optimizer_states])

    assert mock_adam.call_count == 1
    assert res == (True, False)
    assert mock_sync.call_count == 1
    assert mock_gc.call_count == 0
    assert mock_empty.call_count == 0


def test_fp32_optimizer_noop_skips_flush() -> None:
    """Verify FP32Optimizer no-op offload skips synchronize, gc.collect, and empty_cache."""
    opt = MagicMock()
    opt.offloaded_states = {MegatronOffloadStateType.other_params}
    opt._offload_backend = MagicMock()
    opt._offload_key_prefix = "fp32"
    opt.offload_states = types.MethodType(fp32_optimizer_offload_states, opt)

    with (
        patch.object(patch_mod.gc, "collect") as mock_gc,
        patch.object(patch_mod.current_platform, "synchronize") as mock_sync,
        patch.object(patch_mod.current_platform, "empty_cache") as mock_empty,
    ):
        res = opt.offload_states(include=[MegatronOffloadStateType.other_params])

    assert res == (False, False)
    assert mock_gc.call_count == 0
    assert mock_sync.call_count == 0
    assert mock_empty.call_count == 0


def test_no_grad_module_returns_did_offload() -> None:
    """Verify offload_megatron_no_grad_module returns True on first offload and False on no-op repeat."""
    chunk = MagicMock()
    chunk.offloaded_states = set()
    chunk.parameters.return_value = []
    chunk.decoder = MagicMock(layers=[])
    backend = MagicMock()
    backend.get_stats.return_value = {}

    assert offload_megatron_no_grad_module([chunk], backend=backend, key_prefix="k") is True
    assert offload_megatron_no_grad_module([chunk], backend=backend, key_prefix="k") is False
