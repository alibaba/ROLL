from vllm.engine.async_llm_engine import AsyncLLMEngine

class CustomAsyncLLMEngine(AsyncLLMEngine):
    async def custom_init_worker(self):
        self.engine.model_executor.collective_rpc(method="custom_init_worker")

    async def load_states(self):
        self.engine.model_executor.collective_rpc(method="load_states")

    async def offload_states(self, level):
        await self.reset_prefix_cache()
        self.engine.model_executor.collective_rpc(method="offload_states", args=(level,))

    async def setup_collective_group(self, *args, **kwargs):
        self.engine.model_executor.collective_rpc(method="setup_collective_group", args=args, kwargs=kwargs)

    async def broadcast_parameter(self, *args, **kwargs):
        self.engine.model_executor.collective_rpc(method="broadcast_parameter", args=args, kwargs=kwargs)

    async def update_parameter_in_bucket(self, *args, **kwargs):
        self.engine.model_executor.collective_rpc(method="update_parameter_in_bucket", args=args, kwargs=kwargs)

    async def apply_sparse_weight_update(self, *args, **kwargs):
        return self.engine.model_executor.collective_rpc(method="apply_sparse_weight_update", args=args, kwargs=kwargs)

    async def prime_sparse_weight_layout(self, *args, **kwargs):
        return self.engine.model_executor.collective_rpc(method="prime_sparse_weight_layout", args=args, kwargs=kwargs)

    async def read_sparse_weight_probe_values(self, *args, **kwargs):
        return self.engine.model_executor.collective_rpc(method="read_sparse_weight_probe_values", args=args, kwargs=kwargs)

    async def add_lora(self, *args, **kwargs):
        self.engine.model_executor.collective_rpc(method="custom_add_lora", args=args, kwargs=kwargs)

    async def process_weights_after_loading(self):
        self.engine.model_executor.collective_rpc(method="process_weights_after_loading")
