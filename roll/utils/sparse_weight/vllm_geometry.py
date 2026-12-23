'''Derive vLLM target placement geometry from live modules.

The reader must know, for every canonical HF parameter name, which slice of the
global tensor its local vLLM parameter holds.  Those facts are read from the
vLLM layer objects themselves (tp_rank/tp_size, vocab shard indices, fused-MoE
expert mapping) instead of being re-derived from name heuristics, so the
geometry always agrees with what vLLM's own weight loaders would write.
'''

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass(frozen=True)
class TargetView:
    '''One local vLLM parameter view with its global placement.

    owner is the physical vLLM parameter backing the view.  Views that are row
    slices of a fused parameter (qkv, gate_up, fused-MoE experts) share one
    owner, which lets the reader accumulate many published records with a
    single scatter per physical tensor.
    '''

    tensor: torch.Tensor
    global_offset: tuple[int, ...]
    global_shape: tuple[int, ...]
    owner: Optional[torch.Tensor] = None

    def __post_init__(self) -> None:
        if not self.tensor.is_contiguous():
            raise ValueError('sparse reader target view must be contiguous')
        if len(self.global_offset) != self.tensor.dim():
            raise ValueError('target view global_offset rank differs from tensor rank')
        if len(self.global_shape) != self.tensor.dim():
            raise ValueError('target view global_shape rank differs from tensor rank')
        for axis in range(self.tensor.dim()):
            if self.global_offset[axis] < 0:
                raise ValueError('target view global_offset must be non-negative')
            if self.global_shape[axis] < self.tensor.shape[axis]:
                raise ValueError('target view global_shape is smaller than the local shard')

    @property
    def physical(self) -> torch.Tensor:
        '''The live vLLM parameter that receives this view's updates.'''

        return self.tensor if self.owner is None else self.owner

    @property
    def element_offset(self) -> int:
        '''Element distance from the owner storage start to this view.'''

        owner = self.physical
        if owner.data_ptr() == self.tensor.data_ptr():
            return 0
        itemsize = self.tensor.element_size()
        offset = self.tensor.data_ptr() - owner.data_ptr()
        if offset < 0 or offset % itemsize:
            raise ValueError('target view is not element aligned inside its owner')
        return offset // itemsize


def _tp(module) -> tuple[int, int]:
    return int(getattr(module, 'tp_rank', 0) or 0), int(getattr(module, 'tp_size', 1) or 1)


def _shard_axis(parameter, module) -> Optional[int]:
    '''The axis vLLM shards this parameter on, or None when it is replicated.

    Unquantized linear layers tag every weight with both input_dim and
    output_dim, so the tag alone cannot say which axis is sharded.  The owning
    module can: a row-parallel layer keeps input_size_per_partition and slices
    the input axis, a column-parallel layer keeps output_size_per_partition and
    slices the output axis, and a replicated layer keeps neither.
    '''

    if module is None:
        return None
    if hasattr(module, 'input_size_per_partition'):
        return getattr(parameter, 'input_dim', None)
    if hasattr(module, 'output_size_per_partition'):
        return getattr(parameter, 'output_dim', None)
    return None


def _add_vocab(views, claimed, module_name, module) -> None:
    weight = getattr(module, 'weight', None)
    if not isinstance(weight, torch.Tensor):
        return
    claimed.add(id(weight))
    axis = getattr(weight, 'output_dim', None)
    indices = getattr(module, 'shard_indices', None)
    if axis is None or indices is None:
        views[f'{module_name}.weight'] = TargetView(
            weight, (0,) * weight.dim(), tuple(weight.shape), owner=weight
        )
        return
    start = int(indices.org_vocab_start_index)
    size = int(indices.org_vocab_end_index) - start
    if size <= 0:
        return
    view = weight if size == weight.shape[axis] else weight.narrow(axis, 0, size)
    offset = [0] * weight.dim()
    shape = list(weight.shape)
    offset[axis] = start
    shape[axis] = int(module.org_vocab_size)
    views[f'{module_name}.weight'] = TargetView(view, tuple(offset), tuple(shape), owner=weight)


def _add_fused(views, claimed, base: str, module, packed, hidden: int) -> None:
    '''Publish the per-source views of a fused column-parallel parameter.

    'packed' holds (source_suffix, row_start, local_rows, global_rows, shard)
    for every tensor vLLM concatenated into the fused parameter.  The bias is
    concatenated exactly like the weight -- Qwen2 style attention ships one --
    so both parts get the same row window; a source tensor with no view here is
    a record the reader can never apply.
    '''

    for attribute in ('weight', 'bias'):
        parameter = getattr(module, attribute, None)
        if not isinstance(parameter, torch.Tensor):
            continue
        claimed.add(id(parameter))
        # vLLM builds linear weights with requires_grad=False but leaves the
        # bias a grad leaf, and the reader accumulates in place, so views are
        # taken from the detached storage like the generic path below does.
        storage = parameter.data
        flat = storage.dim() == 1
        for suffix, start, size, global_size, shard in packed:
            source = f'{suffix[: -len(".weight")]}.{attribute}'
            view = storage.narrow(0, start, size)
            if flat:
                views[f'{base}.{source}'] = TargetView(
                    view, (shard * size,), (global_size,), owner=storage
                )
            else:
                views[f'{base}.{source}'] = TargetView(
                    view, (shard * size, 0), (global_size, hidden), owner=storage
                )


def _add_qkv(views, claimed, module_name, module) -> None:
    weight = getattr(module, 'weight', None)
    if not isinstance(weight, torch.Tensor) or not module_name.endswith('.qkv_proj'):
        return
    tp_rank, tp_size = _tp(module)
    head = int(module.head_size)
    q_local = int(module.num_heads) * head
    kv_local = int(module.num_kv_heads) * head
    kv_global = int(module.total_num_kv_heads) * head
    kv_replicas = max(1, tp_size // max(1, int(module.total_num_kv_heads)))
    kv_shard = tp_rank // kv_replicas
    packed = (
        ('q_proj.weight', 0, q_local, int(module.total_num_heads) * head, tp_rank),
        ('k_proj.weight', q_local, kv_local, kv_global, kv_shard),
        ('v_proj.weight', q_local + kv_local, kv_local, kv_global, kv_shard),
    )
    _add_fused(
        views, claimed, module_name[: -len('.qkv_proj')], module, packed,
        int(weight.shape[1]),
    )


def _add_merged(views, claimed, module_name, module) -> None:
    weight = getattr(module, 'weight', None)
    output_sizes = getattr(module, 'output_sizes', None)
    if (
        not isinstance(weight, torch.Tensor)
        or not module_name.endswith('.gate_up_proj')
        or not output_sizes
        or len(output_sizes) != 2
    ):
        return
    tp_rank, tp_size = _tp(module)
    packed, start = [], 0
    for suffix, global_size in zip(('gate_proj.weight', 'up_proj.weight'), output_sizes):
        size = int(global_size) // tp_size
        packed.append((suffix, start, size, int(global_size), tp_rank))
        start += size
    _add_fused(
        views, claimed, module_name[: -len('.gate_up_proj')], module, packed,
        int(weight.shape[1]),
    )


def _expert_inverse(module) -> dict[int, int]:
    '''Map local fused-MoE expert slots back to global expert ids.'''

    mapper = getattr(module, '_map_global_expert_id_to_local_expert_id', None)
    total = int(getattr(module, 'global_num_experts', 0) or 0)
    inverse: dict[int, int] = {}
    if not callable(mapper) or total <= 0:
        return inverse
    for global_id in range(total):
        local_id = mapper(global_id)
        item = getattr(local_id, 'item', None)
        if callable(item):
            local_id = item()
        if isinstance(local_id, int) and local_id >= 0:
            inverse.setdefault(local_id, global_id)
    return inverse


def _add_moe(views, claimed, module_name, module) -> None:
    w13 = getattr(module, 'w13_weight', None)
    w2 = getattr(module, 'w2_weight', None)
    if not isinstance(w13, torch.Tensor) or not isinstance(w2, torch.Tensor):
        return
    if w13.dim() != 3 or w2.dim() != 3:
        return
    claimed.add(id(w13))
    claimed.add(id(w2))
    tp_rank, tp_size = _tp(module)
    local_experts, gate_up_rows, hidden = (int(v) for v in w13.shape)
    inter_local = gate_up_rows // 2
    inter_global = inter_local * tp_size
    _, w2_hidden, w2_inter_local = (int(v) for v in w2.shape)
    inverse = _expert_inverse(module)
    for local_id in range(local_experts):
        global_id = inverse.get(local_id)
        if global_id is None:
            continue
        prefix = f'{module_name}.{global_id}'
        gate = w13[local_id].narrow(0, 0, inter_local)
        up = w13[local_id].narrow(0, inter_local, inter_local)
        row_offset = (tp_rank * inter_local, 0)
        views[f'{prefix}.gate_proj.weight'] = TargetView(
            gate, row_offset, (inter_global, hidden), owner=w13
        )
        views[f'{prefix}.up_proj.weight'] = TargetView(
            up, row_offset, (inter_global, hidden), owner=w13
        )
        views[f'{prefix}.down_proj.weight'] = TargetView(
            w2[local_id],
            (0, tp_rank * w2_inter_local),
            (w2_hidden, w2_inter_local * tp_size),
            owner=w2,
        )


_SPECIALIZED = {
    'VocabParallelEmbedding': _add_vocab,
    'ParallelLMHead': _add_vocab,
    'QKVParallelLinear': _add_qkv,
    'MergedColumnParallelLinear': _add_merged,
    'FusedMoE': _add_moe,
}


def _specialized_handler(module):
    '''Return the placement handler for this module or one of its bases.

    vLLM specializes layers by subclassing the module a handler was written
    against.  Qwen3 MoE keeps expert weights on SharedFusedMoE, a FusedMoE
    subclass, so matching only the leaf class would leave that rank-3 expert
    weight on the generic path.
    '''

    for cls in type(module).__mro__:
        handler = _SPECIALIZED.get(cls.__name__)
        if handler is not None:
            return handler
    return None


def build_target_views(model: torch.nn.Module) -> dict[str, TargetView]:
    '''Map canonical HF parameter names to local vLLM views and global offsets.'''

    views: dict[str, TargetView] = {}
    claimed: set[int] = set()
    owner_of: dict[int, object] = {}
    for module_name, module in model.named_modules():
        for parameter in module._parameters.values():
            if parameter is not None:
                owner_of.setdefault(id(parameter), module)
        handler = _specialized_handler(module)
        if handler is not None:
            handler(views, claimed, module_name, module)

    for name, parameter in model.named_parameters():
        if id(parameter) in claimed:
            continue
        tensor = parameter.data if hasattr(parameter, 'data') else parameter
        if not isinstance(tensor, torch.Tensor):
            continue
        axis = _shard_axis(parameter, owner_of.get(id(parameter)))
        if axis is None:
            views[name] = TargetView(tensor, (0,) * tensor.dim(), tuple(tensor.shape), owner=tensor)
            continue
        tp_rank, tp_size = _tp(owner_of.get(id(parameter)))
        shape = list(tensor.shape)
        offset = [0] * tensor.dim()
        offset[axis] = tp_rank * int(shape[axis])
        shape[axis] = int(shape[axis]) * tp_size
        views[name] = TargetView(tensor, tuple(offset), tuple(shape), owner=tensor)
    return views
