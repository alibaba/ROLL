"""CPU regression tests for preserving sampled EOS in routed rollout postprocessing."""

from __future__ import annotations

from typing import List, Optional

import torch
from tensordict import TensorDict

from roll.distributed.scheduler.protocol import DataProto
from roll.distributed.scheduler.router import RouterClient
from roll.distributed.scheduler.user_defined_rollout_loop import UserDefinedRolloutLoop
from roll.utils.functionals import postprocess_generate


def _make_prompt_request(pad_token_id: int = 2) -> DataProto:
    td = TensorDict(
        {
            "input_ids": torch.tensor([[pad_token_id, 6, 7]], dtype=torch.long),
            "attention_mask": torch.tensor([[0, 1, 1]], dtype=torch.long),
            "position_ids": torch.tensor([[0, 0, 1]], dtype=torch.long),
        },
        batch_size=[1],
    )
    return DataProto(batch=td)


def _run_routed_postprocess(
    eos_token_id: int,
    pad_token_id: int,
    output_token_ids: List[List[int]],
    output_logprobs: List[List[float]],
    finish_reasons: List[str],
    pre_output_token_ids: Optional[List[List[int]]] = None,
    pre_output_logprobs: Optional[List[List[float]]] = None,
) -> DataProto:
    req = _make_prompt_request(pad_token_id=pad_token_id)
    if pre_output_token_ids is not None:
        req.meta_info["pre_output_token_ids"] = pre_output_token_ids
    if pre_output_logprobs is not None:
        req.meta_info["pre_output_logprobs"] = pre_output_logprobs

    client = RouterClient.__new__(RouterClient)
    client.strategy_name = "vllm"
    client.eos_token_id = eos_token_id
    client.pad_token_id = pad_token_id

    response = {
        "output_token_ids": output_token_ids,
        "output_logprobs": output_logprobs,
        "finish_reasons": finish_reasons,
    }
    data = RouterClient._postprocess_generate(client, req, response)

    loop = UserDefinedRolloutLoop.__new__(UserDefinedRolloutLoop)
    return UserDefinedRolloutLoop._default_token_postprocess(loop, req, data, sequence_length=6)


def test_default_token_postprocess_preserves_sampled_eos_when_pad_equals_eos() -> None:
    """When eos_token_id == pad_token_id, sampled EOS tokens and logprobs must survive padding."""
    raw_ids = [[9, 2], [9], [2], []]
    raw_lps = [[-0.25, -0.75], [-0.25], [-0.75], []]
    out = _run_routed_postprocess(
        eos_token_id=2,
        pad_token_id=2,
        output_token_ids=raw_ids,
        output_logprobs=raw_lps,
        finish_reasons=["stop", "stop", "stop", "stop"],
    )

    for i, (expected_ids, expected_lps) in enumerate(zip(raw_ids, raw_lps)):
        mask = out.batch["response_mask"][i].bool()
        kept_ids = [int(v) for v in out.batch["input_ids"][i, mask].tolist()]
        kept_lps = out.batch["infer_logprobs"][i, mask[1:]].tolist()
        assert kept_ids == expected_ids
        assert kept_lps == expected_lps


def test_default_token_postprocess_distinct_eos_and_resumed_partial() -> None:
    """Distinct EOS/PAD controls and resumed partial rollouts preserve exact token masks."""
    distinct = _run_routed_postprocess(
        eos_token_id=3,
        pad_token_id=2,
        output_token_ids=[[9, 3]],
        output_logprobs=[[-0.25, -0.75]],
        finish_reasons=["stop"],
    )
    mask_d = distinct.batch["response_mask"][0].bool()
    assert [int(v) for v in distinct.batch["input_ids"][0, mask_d].tolist()] == [9, 3]
    assert distinct.batch["infer_logprobs"][0, mask_d[1:]].tolist() == [-0.25, -0.75]

    resumed = _run_routed_postprocess(
        eos_token_id=2,
        pad_token_id=2,
        output_token_ids=[[2]],
        output_logprobs=[[-0.75]],
        finish_reasons=["stop"],
        pre_output_token_ids=[[9]],
        pre_output_logprobs=[[-0.25]],
    )
    mask_r = resumed.batch["response_mask"][0].bool()
    assert [int(v) for v in resumed.batch["input_ids"][0, mask_r].tolist()] == [9, 2]
    assert resumed.batch["infer_logprobs"][0, mask_r[1:]].tolist() == [-0.25, -0.75]


def test_postprocess_generate_without_response_lengths_keeps_fallback() -> None:
    """Omitting response_lengths retains existing get_pad_mask behavior."""
    req = _make_prompt_request(pad_token_id=2)
    output = torch.tensor([[2, 6, 7, 9, 3, 2]], dtype=torch.long)
    out = postprocess_generate(
        prompts=req,
        output=output,
        num_return_sequences=1,
        sequence_length=6,
        eos_token_id=3,
        pad_token_id=2,
    )
    mask = out.batch["response_mask"][0].bool()
    assert out.batch["input_ids"][0, mask].tolist() == [9, 3]
