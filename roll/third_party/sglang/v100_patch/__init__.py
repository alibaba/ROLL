import sys

import torch

from . import engine

# Ray routers import io_struct without a visible NPU. SGLang 1.0 raises
# during device detection instead of returning False on these workers.
if hasattr(torch, "npu") and not torch.npu.is_available():
    from sglang.srt import utils

    utils.is_npu = utils.device.is_npu = utils.custom_op.is_npu = torch.npu.is_available

# The shared strategy imports get_tokenizer from the pre-1.0 module path.
sys.modules.setdefault("sglang.srt.hf_transformers_utils", engine)
