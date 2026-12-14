import unittest
from types import SimpleNamespace

from roll.distributed.strategy.fsdp2_strategy import FSDP2StrategyBase


class TestUlyssesValidation(unittest.TestCase):
    def test_disabled_does_not_read_heterogeneous_head_counts(self):
        class HeterogeneousTextConfig:
            num_attention_heads = 8

            @property
            def num_key_value_heads(self):
                raise RuntimeError("KV head count is per-layer")

        config = SimpleNamespace(text_config=HeterogeneousTextConfig())
        FSDP2StrategyBase._validate_ulysses_compat(config, cp_size=1)

    def test_enabled_retains_divisibility_check(self):
        config = SimpleNamespace(num_attention_heads=8, num_key_value_heads=2)
        FSDP2StrategyBase._validate_ulysses_compat(config, cp_size=2)
        with self.assertRaisesRegex(AssertionError, "num_attention_heads"):
            FSDP2StrategyBase._validate_ulysses_compat(config, cp_size=3)


if __name__ == "__main__":
    unittest.main()
