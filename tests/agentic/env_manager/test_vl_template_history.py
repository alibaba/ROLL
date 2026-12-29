import unittest
from unittest.mock import Mock

import torch

from roll.pipeline.agentic.env_manager.token_mask_utils import custom_vl_apply_chat_template


class VisionTemplateTest(unittest.TestCase):
    def test_same_history_can_be_rendered_twice(self):
        image = object()
        content = [{"type": "image", "image_PIL": image}, {"type": "text", "text": "describe"}]
        messages = [{"role": "user", "content": content}]
        collator = Mock(prompt_key="prompt", image_key="images", image_flag_key="has_image")
        collator.processor.apply_chat_template.side_effect = [[0], "prompt"] * 2
        collator.side_effect = lambda features: {
            "input_ids": torch.tensor([[0, 1]]),
            "attention_mask": torch.ones(1, 2),
        }
        for _ in range(2):
            custom_vl_apply_chat_template(messages, collator)
            rendered = collator.processor.apply_chat_template.call_args.args[0]
            self.assertEqual(rendered[-1]["content"][0], {"type": "image"})
            self.assertIs(collator.call_args.args[0][0]["images"][0], image)
            self.assertIs(messages[0]["content"][0]["image_PIL"], image)
