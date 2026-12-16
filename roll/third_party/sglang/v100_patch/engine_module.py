def Engine(**config):
    # Ray routers import the strategy without a visible accelerator.
    from sglang.srt.entrypoints.engine import Engine as SGLangEngine

    from .weight_manager import WeightManager

    engine = SGLangEngine(**config)
    engine.tokenizer_manager = WeightManager(engine.tokenizer_manager)
    return engine
