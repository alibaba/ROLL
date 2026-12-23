
import torch
from roll.utils.sparse_weight.contracts import FSDPShardSpec
from roll.utils.sparse_weight.gpu_delta_codec import GpuDeltaEncoder

def spec(name, tensor):
    return FSDPShardSpec(
        tensor_id=name,
        tensor=tensor,
        global_shape=tuple(tensor.shape),
        global_offset=tuple(0 for _ in tensor.shape),
    )

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    width = 300
    base = [
        torch.zeros(width, dtype=torch.bfloat16, device=device),
        torch.zeros(width, dtype=torch.bfloat16, device=device),
        torch.zeros(width, dtype=torch.bfloat16, device=device),
    ]
    encoder = GpuDeltaEncoder([spec(f"w{i}", tensor) for i, tensor in enumerate(base)])
    ratio = encoder.dense_promotion_ratio()
    assert abs(ratio - (2 / 6)) < 1e-12, ratio
    encoder.store_baseline(base)
    currents = [tensor.clone() for tensor in base]
    currents[0][:3] = 1
    currents[1].fill_(1)
    currents[2][0] = float("nan")
    kept = encoder.encode(currents, sparsity_ratio_threshold=ratio)
    assert kept.dense_records == (1, 2), kept.dense_records
    assert kept.counters["coord_elements"] == 3, kept.counters
    assert kept.counters["dense_count"] == 2
    old = encoder.encode(currents, sparsity_ratio_threshold=0.002)
    assert old.dense_records == (0, 1, 2), old.dense_records
    print("DENSE_PROMOTION_OK", ratio)

if __name__ == "__main__":
    main()
