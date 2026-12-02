"""CPU regression tests for correction mask propagation in RLVRVLMPipeline."""

from __future__ import annotations

import ast
import inspect
import textwrap
from types import SimpleNamespace
from typing import Tuple

import torch
from tensordict import TensorDict

from roll.distributed.scheduler.protocol import DataProto
from roll.distributed.strategy.fsdp2_strategy import FSDP2InferStrategy
from roll.pipeline.rlvr.actor_worker import ActorWorker
from roll.pipeline.rlvr.rlvr_pipeline import RLVRPipeline
from roll.pipeline.rlvr.rlvr_vlm_pipeline import RLVRVLMPipeline
from roll.utils.train_infer_corrections import apply_train_infer_correction_to_batch


def _make_cfg(enabled: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        enable_old_logprobs_recompute=True,
        importance_sampling="seq",
        pg_clip=0.2,
        use_pg_clip_range=False,
        dual_clip_loss=False,
        difficulty_loss_weight=False,
        length_loss_weight=False,
        use_kl_loss=False,
        entropy_loss_coef=0.0,
        rl_loss_coef=1.0,
        loss_agg_mode="seq-mean-token-mean",
        train_infer_correction=SimpleNamespace(
            is_weight=SimpleNamespace(enabled=False),
            filters=[
                SimpleNamespace(
                    enabled=enabled,
                    agg_type="token",
                    ratio_enabled=True,
                    ratio_low=0.8,
                    ratio_high=1.2,
                    diff_enabled=False,
                )
            ],
        ),
    )


def _make_batch() -> DataProto:
    mask = torch.tensor([[0, 1, 1]], dtype=torch.long)
    old = torch.tensor([[0.5, 0.5]]).log()
    infer = torch.tensor([[0.5, 0.25]]).log()
    td = TensorDict(
        {
            "input_ids": torch.tensor([[0, 1, 1]], dtype=torch.long),
            "response_mask": mask.clone(),
            "final_response_mask": mask[:, 1:].clone().float(),
            "advantages": torch.ones_like(old),
            "old_log_probs": old,
            "ref_log_probs": old,
            "infer_logprobs": infer,
        },
        batch_size=[1],
    )
    return DataProto(
        batch=td,
        meta_info={"loss_mask_keys": ["response_mask", "final_response_mask"]},
    )


def _find_correction_call(pipeline_cls: type) -> ast.Call:
    src = textwrap.dedent(inspect.getsource(pipeline_cls.run))
    tree = ast.parse(src)
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "apply_train_infer_correction_to_batch"
    ]
    assert len(calls) == 1, f"Expected 1 correction call in {pipeline_cls.__name__}.run, found {len(calls)}"
    return calls[0]


def _run_loss_from_pipeline_call(
    pipeline_cls: type, enabled: bool = True
) -> Tuple[list[list[int]], float, float, float]:
    cfg = _make_cfg(enabled=enabled)
    batch = _make_batch()
    call_expr = ast.Expression(_find_correction_call(pipeline_cls))
    batch, _ = eval(
        compile(call_expr, f"<{pipeline_cls.__name__}.run>", "eval"),
        {"apply_train_infer_correction_to_batch": apply_train_infer_correction_to_batch},
        {"self": SimpleNamespace(pipeline_config=cfg), "batch": batch},
    )

    resp_mask = batch.batch["response_mask"][:, 1:]
    final_mask = batch.batch["final_response_mask"]
    batch.meta_info.update(
        {
            "batch_num_tokens": {
                "response_mask": max(1, int(resp_mask.sum().item())),
                "final_response_mask": max(1, int(final_mask.sum().item())),
            },
            "global_valid_samples": {
                "response_mask": max(1, int(resp_mask.any(dim=-1).sum().item())),
                "final_response_mask": max(1, int(final_mask.any(dim=-1).sum().item())),
            },
        }
    )

    strategy = FSDP2InferStrategy.__new__(FSDP2InferStrategy)
    strategy.worker = SimpleNamespace(rank_info=SimpleNamespace(cp_size=1))
    strategy.worker_config = SimpleNamespace(use_logits_chunking=False)

    worker = ActorWorker.__new__(ActorWorker)
    worker.pipeline_config = cfg
    worker.strategy = strategy
    worker.get_old_log_probs_with_cache = lambda data, lp: data.batch["old_log_probs"]

    logits = torch.zeros(1, 3, 2, requires_grad=True)
    loss, stats = ActorWorker.loss_func(worker, batch, logits)
    loss.backward()
    return (
        [resp_mask.int()[0].tolist(), final_mask.int()[0].tolist()],
        float(stats["actor/ratio_mean@sum"]),
        float(loss.item()),
        float(logits.grad[0, 0, 1].item()),
    )


def test_apply_train_infer_correction_updates_both_loss_mask_keys() -> None:
    """Passing loss_mask_keys updates final_response_mask alongside response_mask."""
    cfg = _make_cfg(enabled=True)

    stale_batch = _make_batch()
    apply_train_infer_correction_to_batch(cfg, stale_batch)
    assert stale_batch.batch["response_mask"][:, 1:].int()[0].tolist() == [1, 0]
    assert stale_batch.batch["final_response_mask"].int()[0].tolist() == [1, 1]

    synced_batch = _make_batch()
    apply_train_infer_correction_to_batch(
        cfg, synced_batch, update_mask_keys=synced_batch.meta_info["loss_mask_keys"]
    )
    assert synced_batch.batch["response_mask"][:, 1:].int()[0].tolist() == [1, 0]
    assert synced_batch.batch["final_response_mask"].int()[0].tolist() == [1, 0]


def test_rlvr_vlm_pipeline_syncs_final_response_mask_and_gradient() -> None:
    """RLVRVLMPipeline.run must filter final_response_mask just like RLVRPipeline.run."""
    text_res = _run_loss_from_pipeline_call(RLVRPipeline, enabled=True)
    vlm_res = _run_loss_from_pipeline_call(RLVRVLMPipeline, enabled=True)
    vlm_off = _run_loss_from_pipeline_call(RLVRVLMPipeline, enabled=False)

    assert vlm_off[0] == [[1, 1], [1, 1]]
    assert text_res[0] == [[1, 0], [1, 0]]
    assert vlm_res[0] == text_res[0]
    assert abs(vlm_res[1] - 1.0) < 1e-6
    assert abs(vlm_res[2] - (-1.0)) < 1e-6
    assert abs(vlm_res[3] - (-0.5)) < 1e-6
