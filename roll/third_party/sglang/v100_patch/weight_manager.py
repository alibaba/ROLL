from sglang.srt.managers.io_struct import BeginWeightUpdateReqInput, EndWeightUpdateReqInput


class WeightManager:
    """Keep one SGLang 1.0 update session across all buckets until ROLL flushes the cache."""

    def __init__(self, manager):
        self.manager = manager
        self.updating = False

    def __getattr__(self, name):
        return getattr(self.manager, name)

    async def _update(self, update, request):
        if not self.updating:
            ok, message = await self.manager.begin_weight_update(BeginWeightUpdateReqInput())
            if not ok:
                raise RuntimeError(message)
            self.updating = True
        ok, message = await update(request)
        if not ok:
            raise RuntimeError(message)
        return ok, message

    async def update_weights_from_distributed(self, request):
        return await self._update(self.manager.update_weights_from_distributed, request)

    async def update_weights_from_tensor(self, request):
        return await self._update(self.manager.update_weights_from_tensor, request)

    async def flush_cache(self):
        if self.updating:
            ok, message = await self.manager.end_weight_update(EndWeightUpdateReqInput())
            if not ok:
                raise RuntimeError(message)
            self.updating = False
        await self.manager.flush_cache()
