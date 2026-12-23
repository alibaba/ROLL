"""
Mooncake Store for distributed model parameter offloading.

Mooncake is a distributed key-value store optimized for GPU data transfers.
Note: put_tensor() requires CPU tensors — callers must stage GPU tensors
to CPU before calling. get_tensor() returns CPU tensors.

CPU and Mooncake Store are equal-level offload backends, not sequential layers.
"""
import os
import subprocess
import time
from typing import Dict, List, Optional, Tuple, Union

import torch
from torch import Tensor

from roll.utils.logging import get_logger
from roll.platforms import current_platform

UNIFIED_PARALLEL_TENSOR_IO_ENABLED = False
if os.environ.get("MOONCAKE_DISABLE_PARALLEL_IO", "1") != "1":
    try:
        from .parallel import tp, read_target, dp_tp
        UNIFIED_PARALLEL_TENSOR_IO_ENABLED = True
    except Exception:
        UNIFIED_PARALLEL_TENSOR_IO_ENABLED = False


logger = get_logger()


def get_hostname_ip() -> str:
    """Get hostname IP address using subprocess."""
    try:
        process = subprocess.run(
            ["hostname", "-i"],
            capture_output=True,
            text=True,
            check=True
        )
        return process.stdout.strip()
    except Exception as e:
        logger.warning(f"Error getting hostname: {e}, falling back to 'localhost'")
        return "localhost"


class MooncakeStore:
    """
    Distributed store for GPU tensor offloading.

    put_tensor() requires CPU tensors — callers must stage GPU tensors to CPU first.
    get_tensor() returns CPU tensors which callers move to the target device.
    """

    def __init__(
        self,
        storage_host: Optional[str] = None,
        storage_port: Optional[int] = None,
        master_host: Optional[str] = None,
        master_port: Optional[int] = None,
        protocol: str = "tcp",
        node_addr: Optional[str] = None,
        interface: Optional[str] = None,
        segment_size: int = 0,
        local_buffer_size: int = 17179869184 * 2,  # 32GB default
        replica_num: int = 1,
    ):
        self.storage_host = storage_host or os.environ.get("MOONCAKE_STORAGE_HOST", get_hostname_ip())
        self.storage_port = storage_port or int(os.environ.get("MOONCAKE_STORAGE_PORT", "8083"))
        self.master_host = master_host or os.environ.get("MOONCAKE_MASTER_HOST", self.storage_host)
        self.master_port = master_port or int(os.environ.get("MOONCAKE_MASTER_PORT", "50051"))
        self.protocol = protocol or os.environ.get("MOONCAKE_PROTOCOL", "tcp")
        self.node_addr = node_addr or os.environ.get("MOONCAKE_NODE_ADDR", get_hostname_ip())
        self.interface = interface or os.environ.get("MOONCAKE_INTERFACE", "")
        self.segment_size = segment_size
        self.local_buffer_size = local_buffer_size
        self.replica_num = int(os.environ.get("MOONCAKE_REPLICA_NUM", str(replica_num)))

        self.initialized = False
        self.storage_client = None
        self._cached_keys: Dict[str, Tuple[tuple, torch.dtype]] = {}

    def initialize(self, max_retries: int = 10, retry_delay: float = 2.0) -> None:
        """Initialize Mooncake distributed store client with retries."""
        if self.initialized:
            return

        from mooncake.store import MooncakeDistributedStore

        logger.info(
            f"Initializing MooncakeStore: "
            f"storage={self.storage_host}:{self.storage_port}, "
            f"master={self.master_host}:{self.master_port}, "
            f"protocol={self.protocol}, node={self.node_addr}, "
            f"segment_size={self.segment_size}, local_buffer_size={self.local_buffer_size}"
        )

        self.storage_client = MooncakeDistributedStore()

        for attempt in range(1, max_retries + 1):
            status = self.storage_client.setup(
                self.node_addr,
                f"http://{self.storage_host}:{self.storage_port}/metadata",
                self.segment_size,
                self.local_buffer_size,
                self.protocol,
                self.interface,
                f"{self.master_host}:{self.master_port}",
            )
            if status == 0:
                self.initialized = True
                self._cached_keys.clear()
                logger.info("MooncakeStore initialized successfully")
                return

            logger.warning(f"Mooncake connection attempt {attempt}/{max_retries} failed (status={status})")
            if attempt < max_retries:
                time.sleep(retry_delay)

        raise RuntimeError(
            f"Failed to connect to Mooncake server after {max_retries} attempts."
        )

    def put(
        self,
        key: str,
        tensor: Tensor,
        dp_rank: int = 0,
        dp_size: int = 1,
    ) -> int:
        """
        Store a tensor in Mooncake store.

        Requires a CPU tensor — GPU tensors will segfault in put_tensor().
        Callers must stage to CPU before calling (e.g. tensor.to("cpu")).

        Args:
            key: Unique identifier for the tensor
            tensor: PyTorch tensor (must be on CPU)
            dp_rank: Data parallel rank for sharded write
            dp_size: Data parallel world size

        Returns:
            0 on success, non-zero on failure
        """
        if not self.initialized:
            raise RuntimeError("MooncakeStore not initialized. Call initialize() first.")

        if key in self._cached_keys:
            raise RuntimeError(f"Key '{key}' already exists in MooncakeStore")

        # Pass tensor directly — Mooncake handles D2H staging internally
        if dp_size > 1 and UNIFIED_PARALLEL_TENSOR_IO_ENABLED:
            result = self.storage_client.put_tensor_with_parallelism(
                key, tensor, tp(rank=dp_rank, size=dp_size, split_dim=0)
            )
        else:
            result = self.storage_client.put_tensor(key, tensor)

        if result == 0:
            self._cached_keys[key] = (tuple(tensor.shape), tensor.dtype)
        else:
            raise RuntimeError(f"Failed to store tensor '{key}', error code: {result}")

        return result

    def register_remote_key(self, key: str, shape: tuple = (), dtype: torch.dtype = torch.float32) -> None:
        """Register a key written by another rank, enabling later get() calls."""
        if not self.initialized:
            raise RuntimeError("MooncakeStore not initialized. Call initialize() first.")
        self._cached_keys[key] = (shape, dtype)

    def unregister_key(self, key: str) -> None:
        """Remove a key from local cache without deleting from remote store."""
        self._cached_keys.pop(key, None)

    def get(
        self,
        key: str,
        device: Optional[Union[str, torch.device]] = None,
        non_blocking: bool = False,
        dp_rank: int = 0,
        dp_size: int = 1,
    ) -> Optional[Tensor]:
        """
        Retrieve a tensor from Mooncake store and place on target device.

        Args:
            key: Unique identifier for the tensor
            device: Target device (default: current GPU)
            non_blocking: Enable non-blocking transfer
            dp_rank: Data parallel rank for sharded read
            dp_size: Data parallel world size

        Returns:
            Retrieved tensor on target device, or None if not found
        """
        if not self.initialized:
            raise RuntimeError("MooncakeStore not initialized. Call initialize() first.")

        if key not in self._cached_keys:
            raise KeyError(f"Key '{key}' not found in MooncakeStore")

        # Retrieve tensor from Mooncake
        if dp_size > 1 and UNIFIED_PARALLEL_TENSOR_IO_ENABLED:
            target = read_target("full", tp(rank=0, size=dp_size, split_dim=0))
            tensor = self.storage_client.get_tensor_with_parallelism(key, target)
        else:
            tensor = self.storage_client.get_tensor(key)

        if tensor is None:
            logger.warning(f"Key '{key}' not found in Mooncake store")
            return None

        # Move to target device
        if device is None:
            device = current_platform.device_type
        if isinstance(device, str):
            device = torch.device(device)

        if tensor.device == device:
            return tensor
        return tensor.to(device, non_blocking=non_blocking)

    def delete(self, key: str) -> int:
        """Delete a tensor from Mooncake store."""
        if not self.initialized:
            raise RuntimeError("MooncakeStore not initialized. Call initialize() first.")

        if key not in self._cached_keys:
            return 0

        result = self.storage_client.remove(key, True)
        # -706 means key not found, treat as success (idempotent)
        if result == 0 or result == -706:
            del self._cached_keys[key]
            return 0

        logger.error(f"Failed to delete key '{key}', error_code={result}")
        return result

    def has_key(self, key: str) -> bool:
        """Check if a key exists in the store."""
        if not self.initialized:
            return False
        return self.storage_client.is_exist(key) == 1

    def clear(self) -> None:
        """Clear all stored tensors."""
        if not self.initialized:
            return
        for key in list(self._cached_keys.keys()):
            self.storage_client.remove(key, True)
        self._cached_keys.clear()

    def remove_all(self) -> None:
        """Remove all keys from the store."""
        if not self.initialized:
            return
        count = self.storage_client.remove_all(True)
        logger.info(f"Removed {count} keys from MooncakeStore")
        self._cached_keys.clear()

    def get_stats(self) -> Dict[str, float]:
        """Get storage statistics."""
        if not self.initialized:
            return {}
        total_bytes = sum(
            torch.Size(shape).numel() * dtype.itemsize
            for shape, dtype in self._cached_keys.values()
        )
        return {
            "num_keys": len(self._cached_keys),
            "total_size_mb": total_bytes / (1024 * 1024),
            "total_size_gb": total_bytes / (1024 * 1024 * 1024),
        }

    def shutdown(self) -> None:
        """Shutdown store and release resources."""
        if not self.initialized:
            return
        try:
            self.clear()
        except Exception:
            pass
        if self.storage_client is not None:
            try:
                self.storage_client.close()
            except Exception:
                pass
            self.storage_client = None
        self.initialized = False

    def __del__(self):
        self.shutdown()


# Global singleton
_global_mooncake_store: Optional[MooncakeStore] = None


def get_mooncake_store(
    config=None,
    *,
    storage_host: Optional[str] = None,
    storage_port: Optional[int] = None,
    master_host: Optional[str] = None,
    master_port: Optional[int] = None,
    protocol: str = "tcp",
    node_addr: Optional[str] = None,
    local_buffer_size: int = 17179869184 * 2,
    replica_num: int = 1,
    force_reinit: bool = False,
) -> MooncakeStore:
    """Get or create the global MooncakeStore singleton.

    Args:
        config: Optional MooncakeConfig dataclass. If provided, its fields are used
                and individual keyword args are ignored.
        **kwargs: Individual parameters (legacy interface, used when config is None).
    """
    global _global_mooncake_store

    if _global_mooncake_store is None or force_reinit:
        if _global_mooncake_store is not None:
            _global_mooncake_store.shutdown()

        if config is not None:
            _global_mooncake_store = MooncakeStore(
                storage_host=config.storage_host,
                storage_port=config.storage_port,
                master_host=config.master_host,
                master_port=config.master_port,
                protocol=config.protocol,
                node_addr=config.node_addr,
                interface=config.interface,
                segment_size=config.segment_size,
                local_buffer_size=config.local_buffer_size,
                replica_num=config.replica_num,
            )
        else:
            _global_mooncake_store = MooncakeStore(
                storage_host=storage_host,
                storage_port=storage_port,
                master_host=master_host,
                master_port=master_port,
                protocol=protocol,
                node_addr=node_addr,
                local_buffer_size=local_buffer_size,
                replica_num=replica_num,
            )
        _global_mooncake_store.initialize()

    return _global_mooncake_store


def get_mooncake_storage_client(config=None):
    """Return the underlying MooncakeDistributedStore SDK object.

    Callers that drive the Mooncake transfer API directly (sparse weight
    reshard) need the raw client rather than the tensor-oriented wrapper.
    Shares the same global singleton as get_mooncake_store().
    """

    return get_mooncake_store(config=config).storage_client
