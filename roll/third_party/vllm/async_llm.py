from vllm.v1.engine.async_llm import AsyncLLM


class CustomAsyncLLM(AsyncLLM):
    async def custom_init_worker(self):
        await self.engine_core.collective_rpc_async(method="custom_init_worker")

    async def load_states(self):
        await self.engine_core.collective_rpc_async(method="load_states")

    async def offload_states(self, level):
        await self.reset_prefix_cache()
        await self.engine_core.collective_rpc_async(method="offload_states", args=(level,))

    async def setup_collective_group(self, *args, **kwargs):
        await self.engine_core.collective_rpc_async(method="setup_collective_group", args=args, kwargs=kwargs)

    async def broadcast_parameter(self, *args, **kwargs):
        await self.engine_core.collective_rpc_async(method="broadcast_parameter", args=args, kwargs=kwargs)

    async def update_parameter_in_bucket(self, serialized_named_tensors, is_lora=False):
        await self.engine_core.collective_rpc_async(method="update_parameter_in_bucket", args=(serialized_named_tensors, is_lora))

    async def apply_sparse_weight_update(self, *args, **kwargs):
        return await self.engine_core.collective_rpc_async(method="apply_sparse_weight_update", args=args, kwargs=kwargs)

    async def prime_sparse_weight_layout(self, *args, **kwargs):
        return await self.engine_core.collective_rpc_async(method="prime_sparse_weight_layout", args=args, kwargs=kwargs)

    async def read_sparse_weight_probe_values(self, *args, **kwargs):
        return await self.engine_core.collective_rpc_async(method="read_sparse_weight_probe_values", args=args, kwargs=kwargs)

    async def add_lora(self, *args, **kwargs):
        await self.engine_core.collective_rpc_async(method="custom_add_lora", args=args, kwargs=kwargs)

    async def process_weights_after_loading(self):
        await self.engine_core.collective_rpc_async(method="process_weights_after_loading")
