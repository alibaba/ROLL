'''Sparse weight transfer package for ROLL.

Rank-local publication on the writer, rank-local resharding on the reader, and
Mooncake in between.  A writer publishes one structured object per generation
plus a deterministic handle; readers resolve that handle and range-read only
what their own shard needs.  Object layout, chunking, handles and lifetime stay
inside Mooncake, so no manifest, tiling, batching or fragment protocol lives
here.
'''

from .contracts import (
    FSDPShardSpec,
    SparseUpdateMetadata,
    iter_fsdp2_local_canonical_shards,
    sparse_object_keys,
)
from .fsdp_writer import FSDPSparseWriter
from .gpu_delta_codec import (
    GpuDeltaEncoder,
    ScatterPlan,
    apply_sparse_scatter_all,
    build_scatter_plan,
)
from .vllm_geometry import TargetView, build_target_views
from .vllm_reader import VllmSparseReader

__all__ = [
    'FSDPShardSpec',
    'SparseUpdateMetadata',
    'iter_fsdp2_local_canonical_shards',
    'sparse_object_keys',
    'GpuDeltaEncoder',
    'ScatterPlan',
    'build_scatter_plan',
    'apply_sparse_scatter_all',
    'TargetView',
    'build_target_views',
    'FSDPSparseWriter',
    'VllmSparseReader',
]
