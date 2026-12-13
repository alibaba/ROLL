from typing import Tuple

import numpy as np
import pytest
import torch

from roll.utils.functionals import (
    compute_approx_kl,
    divide_by_chunk_size,
    expand_to_token_level,
    pad_to_length,
    traverse_obj,
)


def visitor(obj: object, path: Tuple):
    if torch.is_tensor(obj):
        print(f"Tensor found: {obj}, shape: {obj.shape}, dtype: {obj.dtype}")
        return True
    return False


def test_traverse_obj():
    class CustomObject2:
        def __init__(self):
            self.attr1 = torch.tensor([1, 2, 3])
            self.attr2 = {
                "nested_key1": torch.tensor([[1, 2], [3, 4]]),
                "nested_key2": [torch.tensor(5), np.array([6, 7])],
            }
    class CustomObject:
        def __init__(self):
            self.attr1 = torch.tensor([1, 2, 3])
            self.attr2 = {
                "nested_key1": torch.tensor([[1, 2], [3, 4]]),
                "nested_key2": [torch.tensor(5), np.array([6, 7])],
            }
            self.attr3 = CustomObject2()

    custom_obj = CustomObject()

    traverse_obj(custom_obj, visitor, path=(str(custom_obj),))


def test_divide_by_chunk_size_valid():
    array = np.arange(51)
    chunk_sizes = [7, 7, 7, 7, 7, 7, 7, 2]
    result = divide_by_chunk_size(array, chunk_sizes)

    assert len(result) == len(chunk_sizes)
    assert all(isinstance(chunk, np.ndarray) for chunk in result)
    assert [len(chunk) for chunk in result] == chunk_sizes


def test_pad_to_length():
    tensor = torch.tensor([[1, 2, 3, 4, 5, 6, 7], [4, 5, 6, 1, 2, 3, 7]])
    length = 5
    pad_value = 0

    padded_tensor = pad_to_length(tensor, length, pad_value, dim=-1)
    print(padded_tensor)


def test_compute_approx_kl_k3_clamps_before_exp():
    log_probs = torch.tensor([-1000.0, 1000.0, 0.0])
    log_probs_base = torch.tensor([1000.0, -1000.0, 1.0])

    result = compute_approx_kl(
        log_probs=log_probs,
        log_probs_base=log_probs_base,
        kl_penalty="k3",
    )

    clamped_kl = torch.clamp(log_probs_base - log_probs, min=-20, max=20)
    expected = torch.clamp(torch.exp(clamped_kl) - clamped_kl - 1, min=-10, max=10)
    torch.testing.assert_close(result, expected)
    assert torch.isfinite(result).all()


def _expand_data(response_masks, rewards, attention_masks=None):
    from tensordict import TensorDict

    response_mask = torch.tensor(response_masks, dtype=torch.long)
    batch_size, seqlen = response_mask.shape
    if attention_masks is None:
        attention_mask = torch.ones(batch_size, seqlen, dtype=torch.long)
    else:
        attention_mask = torch.tensor(attention_masks, dtype=torch.long)

    class _Data:
        pass

    data = _Data()
    data.batch = TensorDict(
        {
            "response_level_rewards": torch.tensor(rewards, dtype=torch.float32),
            "attention_mask": attention_mask,
            "position_ids": torch.arange(seqlen).unsqueeze(0).expand(batch_size, seqlen),
            "response_mask": response_mask,
        },
        batch_size=[batch_size],
    )
    return data


def test_expand_to_token_level_trailing_observation_keeps_reward():
    # prompt(2) + assistant(3) + terminal observation(2, response_mask=0):
    # the reward must land on the last assistant token, not the observation.
    data = _expand_data([[0, 0, 1, 1, 1, 0, 0]], [2.5])
    result = expand_to_token_level(data)
    expected = torch.tensor([[0.0, 0.0, 0.0, 2.5, 0.0, 0.0]])
    torch.testing.assert_close(result, expected)
    # And it survives the response_mask multiplication in advantage computation.
    assert (result * data.batch["response_mask"][:, 1:]).sum().item() == 2.5


def test_expand_to_token_level_ends_on_assistant_token():
    data = _expand_data([[0, 0, 1, 1, 1]], [2.5])
    result = expand_to_token_level(data)
    torch.testing.assert_close(result, torch.tensor([[0.0, 0.0, 0.0, 2.5]]))


def test_expand_to_token_level_no_valid_response_token_stays_zero():
    data = _expand_data([[0, 0, 0, 0]], [2.5])
    result = expand_to_token_level(data)
    torch.testing.assert_close(result, torch.zeros(1, 3))


def test_expand_to_token_level_mixed_batch():
    data = _expand_data(
        [
            [0, 1, 1, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ],
        [1.0, -1.0, 3.0],
        attention_masks=[
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 0],
            [1, 1, 1, 0, 0],
        ],
    )
    result = expand_to_token_level(data)
    expected = torch.tensor(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    torch.testing.assert_close(result, expected)


if __name__ == "__main__":
    pytest.main()
