from . import engine_module


def get_tokenizer(*args, **kwargs):
    from sglang.srt.hf_transformers.tokenizer import get_tokenizer

    return get_tokenizer(*args, **kwargs)
