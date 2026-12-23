from __future__ import annotations

import pytest

from roll.pipeline.rlvr.rewards.crossthinkqa_rule_reward_worker import crossthinkqa_reward_fn
from roll.pipeline.rlvr.rewards.multiple_choice_boxed_rule_reward_worker import multiple_choice_boxed_reward_fn


@pytest.mark.parametrize(
    ("response", "ground_truth", "reward"),
    [
        (r"\boxed{C}", "C", 1.0),
        (r"\boxed{\text{C}}", "C: Water", 1.0),
        (r"\boxed{C: Water}", "C: Water", 1.0),
        (r"\boxed{Option C}", "C", 1.0),
        (r"\boxed{Option C}", "O", -0.5),
        (r"First \boxed{A}, finally \boxed{C}.", "C", 1.0),
        ("The answer is C.", "C", 0.5),
        ("The answer is: Option C", "C", 0.5),
        ("**Answer:** C", "C", 0.5),
        ("**Answer**:\nC", "C", 0.5),
        ("Answer: H", "A", -1.0),
        ("The answer is A. No, the answer is C.", "A", -1.0),
        ("The answer is unclear. I don't know.", "I", -1.0),
        ("I don't know.", "I", -1.0),
        ("First, let me think about it.", "F", -1.0),
        ("", "A", -1.0),
    ],
)
def test_crossthinkqa_reward_fn_soft(response: str, ground_truth: str, reward: float) -> None:
    assert crossthinkqa_reward_fn(response, ground_truth, "soft")[1] == reward


@pytest.mark.parametrize(
    ("response", "ground_truth", "reward"),
    [
        (r"\boxed{C}", "C", 1.0),
        (r"\boxed{Option C}", "C", 1.0),
        (r"\boxed{Option C}", "O", 0),
        ("The answer is C.", "C", 0),
    ],
)
def test_multiple_choice_boxed_reward_fn(response: str, ground_truth: str, reward: float) -> None:
    assert multiple_choice_boxed_reward_fn(response, ground_truth)[1] == reward
