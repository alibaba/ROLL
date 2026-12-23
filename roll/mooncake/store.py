"""
Mooncake Store client for the sparse weight reshard path.

The reshard writer and reader drive the Mooncake transfer API directly on the
raw MooncakeDistributedStore client. This module only owns connection setup
and teardown for that client; it does not wrap tensor put/get.
"""
import os
import subprocess
import time
from typing import Optional

from roll.utils.logging import get_logger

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
        return process.stdout.split()[0]
    except Exception as e:
        logger.warning(f"Error getting hostname: {e}, falling back to 'localhost'")
        return "localhost"


class MooncakeStore:
    """Env-configured setup wrapper around MooncakeDistributedStore.

    Connection parameters come from the MOONCAKE_* environment variables. The
    sparse weight reshard path uses storage_client directly.
    """

    def __init__(self):
        self.storage_host = os.environ.get("MOONCAKE_STORAGE_HOST", get_hostname_ip())
        self.storage_port = int(os.environ.get("MOONCAKE_STORAGE_PORT", "8083"))
        self.master_host = os.environ.get("MOONCAKE_MASTER_HOST", self.storage_host)
        self.master_port = int(os.environ.get("MOONCAKE_MASTER_PORT", "50051"))
        self.protocol = os.environ.get("MOONCAKE_PROTOCOL", "tcp")
        self.node_addr = os.environ.get("MOONCAKE_NODE_ADDR", get_hostname_ip())
        self.interface = os.environ.get("MOONCAKE_INTERFACE", "")
        # A zero segment mounts nothing, so even a tiny manifest PUT fails with
        # NO_AVAILABLE_HANDLE. The reshard path still needs a segment to publish
        # into, so default to a non-zero global segment.
        self.segment_size = int(os.environ.get("MOONCAKE_GLOBAL_SEGMENT_SIZE", str(20 * 1024 ** 3)))
        self.local_buffer_size = int(os.environ.get("MOONCAKE_LOCAL_BUFFER_SIZE", str(256 * 1024 ** 2)))

        self.initialized = False
        self.storage_client = None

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
                logger.info("MooncakeStore initialized successfully")
                return

            logger.warning(f"Mooncake connection attempt {attempt}/{max_retries} failed (status={status})")
            if attempt < max_retries:
                time.sleep(retry_delay)

        raise RuntimeError(
            f"Failed to connect to Mooncake server after {max_retries} attempts."
        )

    def shutdown(self) -> None:
        """Shutdown store and release resources."""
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


def get_mooncake_store() -> MooncakeStore:
    """Get or create the global MooncakeStore singleton (env-configured)."""
    global _global_mooncake_store
    if _global_mooncake_store is None:
        _global_mooncake_store = MooncakeStore()
        _global_mooncake_store.initialize()
    return _global_mooncake_store


def get_mooncake_storage_client():
    """Return the underlying MooncakeDistributedStore SDK object.

    The sparse weight reshard path drives the Mooncake transfer API directly,
    so it needs the raw client rather than a tensor-oriented wrapper.
    """
    return get_mooncake_store().storage_client
