'''Sparse weight transfer package for ROLL.

Rank-local publication on the writer, rank-local resharding on the reader, and
Mooncake in between.  A writer publishes one structured object per generation
plus a deterministic manifest slot; readers resolve that slot and range-read
only what their own shard needs.  Static tiled-COO geometry is published once
per digest and cached by readers across generations.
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
    SparseApplyPlan,
    apply_sparse_scatter_all,
    build_sparse_apply_plan,
)
from .vllm_geometry import TargetView, build_target_views
from .vllm_reader import VllmSparseReader

__all__ = [
    'FSDPShardSpec',
    'SparseUpdateMetadata',
    'iter_fsdp2_local_canonical_shards',
    'sparse_object_keys',
    'GpuDeltaEncoder',
    'SparseApplyPlan',
    'build_sparse_apply_plan',
    'apply_sparse_scatter_all',
    'TargetView',
    'build_target_views',
    'FSDPSparseWriter',
    'VllmSparseReader',
]
