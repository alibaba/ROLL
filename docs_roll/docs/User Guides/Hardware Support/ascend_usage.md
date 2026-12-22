# ROLL x Ascend

Last updated: 12/15/2026.

We have added support for Huawei Ascend devices in ROLL.

## Hardware Compatibility and Supported Operating Systems

The table below lists ROLL support by Ascend product series.

| Product | Support status | Notes |
| ------- | :------------: | ----- |
| Ascend 950RT & 950DT series | √ | `docker/Dockerfile.A5` |
| Atlas A3 training series | √ | `docker/Dockerfile.A3` |
| Atlas A3 inference series | x | The current ROLL NPU setup does not support these products. |
| Atlas A2 training series | √ | `docker/Dockerfile.A2` |
| Atlas A2 inference series | x | The current ROLL NPU setup does not support these products. |
| Atlas 200I/500 A2 inference products | x | The current ROLL NPU setup does not support these products. |
| Atlas inference series | x | The current ROLL NPU setup does not support these products. |
| Atlas training series | x | The current ROLL NPU setup does not support these products. |

Supported operating systems:

| Deployment scenario | Supported OS | Notes |
| ------------------- | ------------ | ----- |
| Physical host | Ubuntu 22.04 | Recommended and validated by the current ROLL Ascend guides. |
| ROLL Docker | Ubuntu 22.04 (A2, A5), openEuler 24.03 (A3) | CANN 9.2.0, Python 3.12 |
| VM/container deployments on other host OS versions | Follow Ascend/CANN compatibility guidance | Check the Ascend compatibility query assistant and the CANN Software Installation OS compatibility notes for the target hardware. |

## Installation

### Basic Environment Setup

| Software | Version |
| -------- |---------|
| Python   | 3.12    |
| CANN     | 9.2.0   |

### A2, A3 and A5 offline text inference

For training, build the [ROLL Docker image](ascend_docker_usage.md). For inference only, run these commands from the repository root on Linux aarch64 or x86_64.

```bash
source /usr/local/Ascend/cann-9.2.0/set_env.sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://repo.huaweicloud.com/repository/pypi/simple pip==25.0.1
python -m pip install --no-deps --use-deprecated=legacy-resolver -r <(sed '/^# Megatron training/,$d' requirements_torch2100_vllm_npu.txt)
chip=a2
case "$chip" in
    a2) variant=910b; glibc=34 ;;
    a3) variant=a3;   glibc=38 ;;
    a5) variant=950;  glibc=34 ;;
esac
wheel="vllm_ascend-0.30.0.post2-cp312-cp312-manylinux_2_${glibc}_$(uname -m)"
curl -fsSL --retry 3 "https://repo.huaweicloud.com/ascend/repos/pypi/variant/vllm-ascend/$wheel-$variant.whl" -o "$wheel.whl" &&
python -m pip install --no-deps --no-index --force-reinstall \
    --find-links "https://mirrors.huaweicloud.com/ascend/repos/pypi/flash-linear-attention-npu-$chip/" \
    "$wheel.whl" "flash-linear-attention-npu-$chip==26.11.0" &&
rm "$wheel.whl"
```

Set `chip` to `a2`, `a3` or `a5`. Keep both pip flags to skip CUDA dependencies and install Triton before Triton Ascend. A3 requires glibc 2.38 or later.

After loading the matching CANN environment, set the custom operator paths **before starting Python/Ray**:

```bash
vllm_ascend_dir="$(python -c 'import importlib.util; print(importlib.util.find_spec("vllm_ascend").submodule_search_locations[0])')"
fla_npu_dir="$(python -c 'import importlib.util; print(importlib.util.find_spec("fla_npu").submodule_search_locations[0])')"
export ASCEND_CUSTOM_OPP_PATH="$vllm_ascend_dir/_cann_ops_custom/vendors/custom_transformer:$fla_npu_dir/opp/vendors/fla_npu_transformer:$fla_npu_dir/opp"
export LD_LIBRARY_PATH="$vllm_ascend_dir/_cann_ops_custom/vendors/custom_transformer/op_impl/ai_core/tbe/op_tiling:${LD_LIBRARY_PATH}"
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export VLLM_ASCEND_ENABLE_NZ=0
```

The Dockerfiles set the operator paths. For manual installations, set them before starting Ray so the loader can find `liboptiling.so`.

## Quick Start: Single-Node Deployment

Before full usage, we recommend testing the single-node pipeline to verify your environment and installation.
This example uses FSDP2. The A2, A3 and A5 Dockerfiles also install Megatron Core, Megatron Adaptor, MindSpeed and TransformerEngineNPU from `requirements_torch2100_vllm_npu.txt`.


1. Run the single-node pipeline via shell:

```
bash examples/agentic_demo/run_agentic_pipeline_frozen_lake_single_node_demo.sh  
```

2. Run the agentic pipeline using a config file:

```
# Make sure you are in the root directory of the ROLL project

python examples/start_agentic_pipeline.py \
        --config_path qwen2.5-0.5B-agentic \
        --config_name agentic_val_sokoban
```

- `--config_path` – Directory containing your YAML configuration files.
- `--config_name` – Filename (without the `.yaml` extension).

## Current Support Status

| Feature         | Example                                                      | Training Backend | Inference Backend | Hardware          |
| --------------- | ------------------------------------------------------------ | ---------------- | ----------------- | ----------------- |
| Agentic         | examples/qwen2.5-0.5B-agentic/run_agentic_pipeline_sokoban.sh | FSDP2            | vLLM              | Atlas 900 A2/A3 PODc |
| Agentic-Rollout | examples/qwen2.5-0.5B-agentic/run_agentic_rollout_sokoban.sh | FSDP2            | vLLM              | Atlas 900 A2/A3 PODc |
| RLVR            | examples/ascend_examples/run_rlvr_pipeline.sh                | FSDP2            | vLLM              | Atlas 900 A2/A3/Ascend 950 training series |

## Disclaimer

The Ascend support provided in ROLL is intended as a reference example. For production use, please consult official channels.
