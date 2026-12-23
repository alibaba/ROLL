import os
import gc
import hashlib
import json
import time
from collections import OrderedDict
from typing import Iterable, Tuple

import torch
import vllm
from packaging.version import Version

from roll.platforms import current_platform
from roll.third_party.vllm.vllm_utils import TensorLoRARequest, patch_vllm_lora_manager
from roll.utils.collective import collective
from roll.utils.cuda_ipc_utils import MultiprocessingSerializer
from roll.utils.logging import get_logger
from roll.utils.offload_states import clear_memory
from roll.utils.send_recv_utils import monkey_patch_torch_reductions, named_tensors_from_bucket

# Apply GDN attention patch at module import time.
# This ensures the patch is applied in EngineCore subprocesses as well,
# since this module is imported when worker_extension_cls is loaded.
from roll.third_party.vllm.gdn_patcher import patch_gdn_attention
patch_gdn_attention()

logger = get_logger()


class TensorLoraManager:
    def __init__(self):
        self.lora_params = OrderedDict()
        self.add_lora_count = 0

    def add_weight(self, name: str, weight: torch.Tensor):
        self.lora_params[name] = weight

    def build_request(self, peft_config: dict) -> TensorLoRARequest:
        """
        Generate a unique LoRA ID based on the PEFT configuration rather than
        using a timestamp to assert all tp-ranks get the same LoRA ID.
        """
        self.add_lora_count += 1
        peft_config["add_lora_count"] = self.add_lora_count
        peft_config_str = json.dumps(peft_config, sort_keys=True)
        hash_obj = hashlib.sha256(peft_config_str.encode("utf-8"))
        hex_dig = hash_obj.hexdigest()
        lora_int_id = int(hex_dig, 16) % 0x7FFFFFFF

        lora_request = TensorLoRARequest(
            lora_name=f"{lora_int_id}",
            lora_int_id=lora_int_id,
            lora_path="dummy_lora_path",
            peft_config=peft_config,
            lora_tensors=self.lora_params,
        )
        del self.lora_params
        self.lora_params = OrderedDict()
        return lora_request


class WorkerBase:
    def custom_init_worker(self, *args, **kwargs):
        self.weight_loaded: bool = True
        self.kv_cache_loaded: bool = True
        self.buffer_cache = None
        self.tensor_lora_manager = TensorLoraManager()
        if os.environ.get("ROLL_SPARSE_BUILD_PLANS_AT_START") == "1":
            name = os.environ.get("ROLL_SPARSE_MODEL_UPDATE_NAME", "model")
            world = int(os.environ.get("ROLL_SPARSE_WRITER_WORLD_SIZE", "0") or 0)
            logger.info(
                "building sparse read plans during reader startup name=%s writers=%s",
                name, world,
            )
            self.prime_sparse_weight_layout(
                model_update_name=name,
                writer_world_size=world,
                at_startup=True,
            )
        # Weight reload uses the LoRA rename mapper available since vLLM 0.29.
        self._use_layerwise_reload = Version(vllm.__version__) >= Version("0.29.0")
        self._layerwise_reload_active = False

    def reload_model(self):
        if not self.weight_loaded:
            self.wake_up(["weights"])
            self.weight_loaded = True

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        # before updating the parameters, we need to reinitialize the previously released model
        self.reload_model()

        if self._use_layerwise_reload:
            # Restore checkpoint layouts before loading the new weight chunks.
            if not self._layerwise_reload_active:
                from vllm.model_executor.model_loader.reload import initialize_layerwise_reload

                # Clear stale adapters before FSDP2 registers the new adapter.
                self.model_runner.reset_lora_state()
                initialize_layerwise_reload(self.model_runner.model)
                if hasattr(self.model_runner, "drafter") and hasattr(self.model_runner.drafter, "model"):
                    initialize_layerwise_reload(self.model_runner.drafter.model)
                self._layerwise_reload_active = True

            # vLLM loads LoRA base weights into the unwrapped layer.
            # ROCm reuses IPC buckets, so retained layer weights need independent storage.
            weights_list = [
                (
                    name.replace(".base_layer.", "."),
                    weight.detach().clone() if current_platform.is_rocm() else weight.detach(),
                )
                for name, weight in weights
            ]
        else:
            # Convert to list for multiple iterations (draft model also needs the same weights)
            weights_list = list(weights)

        # Update target model (skips mtp.* prefixed weights via skip_prefixes)
        self.model_runner.model.load_weights(weights=weights_list)

        # Update drafter model (MTP/EAGLE) if exists
        # Drafter models like EagleProposer and DraftModelProposer have a model attribute
        # that needs to be updated separately with the same weights
        if hasattr(self.model_runner, "drafter") and hasattr(self.model_runner.drafter, "model"):
            logger.info("Updating drafter (MTP/EAGLE) model weights...")
            self.model_runner.drafter.model.load_weights(weights=weights_list)
        if self._use_layerwise_reload:
            # Complete local copies before acknowledging a reusable IPC bucket.
            current_platform.synchronize()

    def load_states(self):
        self.reload_model()
        if not self.kv_cache_loaded:
            self.wake_up(["kv_cache"])
            self.kv_cache_loaded = True

    def offload_states(self, level):
        assert (self.weight_loaded and self.kv_cache_loaded) or (not self.weight_loaded and not self.kv_cache_loaded)
        if not self.weight_loaded:
            return
        self.sleep(level)
        self.weight_loaded = False
        self.kv_cache_loaded = False
        if hasattr(self, "recv_manager"):
            self.recv_manager.clear()
        clear_memory()

    def setup_collective_group(self, master_address, master_port, rank_offset, world_size, group_name, backend):
        assert torch.distributed.is_initialized()
        group_rank = self.rank + rank_offset
        collective.init_collective_group(
            world_size,
            rank=group_rank,
            backend=backend,
            group_name=group_name,
            master_addr=master_address,
            master_port=master_port,
        )
        logger.info(f"setup_collective_group: {group_name} rank: {group_rank} world_size: {world_size}")

    def broadcast_parameter(self, names, dtypes, shapes, group_name, is_lora=False):
        weights_and_handles = []
        for name, dtype, shape in zip(names, dtypes, shapes):
            target_dtype = dtype if isinstance(dtype, torch.dtype) else getattr(torch, dtype)
            weight = torch.empty(shape, dtype=target_dtype, device=self.device)
            handle = collective.broadcast(tensor=weight, src_rank=0, group_name=group_name, async_op=True)
            weights_and_handles.append((name, weight, handle))

        def weights_iter():
            for name, weight, handle in weights_and_handles:
                handle.wait()
                yield name, weight

        if is_lora:
            for name, weight in weights_iter():
                self.tensor_lora_manager.add_weight(name, weight)
            return
        self.load_weights(weights=weights_iter())

    def update_parameter_in_bucket(self, serialized_named_tensors, is_lora=False):
        monkey_patch_torch_reductions()
        assert torch.distributed.is_initialized()
        bucket_with_meta = MultiprocessingSerializer.deserialize(
            serialized_named_tensors[self.rank]
        )
        named_params = named_tensors_from_bucket(**bucket_with_meta)
        if is_lora:
            for name, weight in named_params:
                self.tensor_lora_manager.add_weight(name, weight)
            return
        self.load_weights([(name, weight) for name, weight in named_params])

    def _sparse_reader(self, model_update_name=None):
        """Rank-local sparse reader, rebuilt only when the source group changes."""
        reader = getattr(self, "_sparse_reader_obj", None)
        if reader is not None and (model_update_name is None or reader.model_update_name == model_update_name):
            return reader
        from roll.utils.sparse_weight.vllm_reader import VllmSparseReader
        self._sparse_reader_obj = VllmSparseReader(
            model=self.model_runner.model,
            model_update_name=model_update_name or "model",
            rank=getattr(self, "rank", 0),
        )
        return self._sparse_reader_obj

    def apply_sparse_weight_update(
        self, generation: int = 1, writer_world_size: int = 1, model_update_name: str = "model",
        sources=None,
    ):
        self.reload_model()
        metrics = self._sparse_reader(model_update_name).update(
            generation=generation, writer_world_size=writer_world_size, sources=sources,
        )
        self.process_weights_after_loading()
        return metrics

    def prime_sparse_weight_layout(
        self,
        model_update_name: str = "model",
        writer_world_size: int = 0,
        at_startup: bool = False,
    ):
        """Prewarm reader geometry, transport client, registration and read plans."""

        self.reload_model()
        metrics = self._sparse_reader(model_update_name).prime(
            writer_world_size=writer_world_size,
            at_startup=at_startup,
        )
        return {"rank": getattr(self, "rank", 0), **metrics}

    def process_weights_after_loading(self):
        if self._use_layerwise_reload:
            if self._layerwise_reload_active:
                from vllm.model_executor.model_loader.reload import finalize_layerwise_reload

                finalize_layerwise_reload(self.model_runner.model, self.model_config)
                if hasattr(self.model_runner, "drafter") and hasattr(self.model_runner.drafter, "model"):
                    finalize_layerwise_reload(self.model_runner.drafter.model, self.model_config)
                self._layerwise_reload_active = False
                logger.info("ROLL layerwise weight reload completed")
            return
        if Version(vllm.__version__) >= Version("0.11.1"):
            from vllm.model_executor.model_loader.utils import process_weights_after_loading
            from vllm.utils.torch_utils import set_default_torch_dtype
            device_config = self.device_config
            load_config = self.vllm_config.load_config
            load_device = (device_config.device if load_config.device is None else load_config.device)
            target_device = torch.device(load_device)
            with set_default_torch_dtype(self.model_config.dtype):
                process_weights_after_loading(self.model_runner.model,self.model_config,target_device)
        if (Version("0.11.0") == Version(vllm.__version__) or
                Version("0.11.1rc1") == Version(vllm.__version__) or
                Version("0.11.1rc2.dev0+gc3a722fcb.d20251021") == Version(vllm.__version__)):
            from vllm.model_executor.model_loader.utils import process_weights_after_loading,set_default_torch_dtype
            device_config = self.device_config
            load_config = self.vllm_config.load_config
            load_device = (device_config.device if load_config.device is None else load_config.device)
            target_device = torch.device(load_device)
            with set_default_torch_dtype(self.model_config.dtype):
                process_weights_after_loading(self.model_runner.model,self.model_config,target_device)


class WorkerV1(WorkerBase):
    def custom_init_worker(self, *args, **kwargs):
        super().custom_init_worker(*args, **kwargs)
        patch_vllm_lora_manager()

    # Use custom prefix because worker_extension_cls can not has
    # conflicting method name with vllm worker.
    def custom_add_lora(self, peft_config) -> bool:
        lora_request = self.tensor_lora_manager.build_request(peft_config)
        super().reload_model()
        return self.model_runner.add_lora(lora_request)
