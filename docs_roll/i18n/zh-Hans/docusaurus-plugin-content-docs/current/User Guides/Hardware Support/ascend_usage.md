# ROLL x Ascend

最后更新：2026/12/15。

我们在 ROLL 上增加对华为昇腾设备的支持。

## 硬件配套和支持的操作系统

下表列出 ROLL 对各昇腾产品系列的支持情况。

| 产品 | 是否支持 | 说明 |
| ---- | :------: | ---- |
| Ascend 950RT&950DT系列产品 | √ | `docker/Dockerfile.A5` |
| Atlas A3训练系列产品 | √ | `docker/Dockerfile.A3` |
| Atlas A3推理系列产品 | x | 当前 ROLL NPU 配套不支持。 |
| Atlas A2训练系列产品 | √ | `docker/Dockerfile.A2` |
| Atlas A2推理系列产品 | x | 当前 ROLL NPU 配套不支持。 |
| Atlas 200I/500 A2推理产品 | x | 当前 ROLL NPU 配套不支持。 |
| Atlas推理系列产品 | x | 当前 ROLL NPU 配套不支持。 |
| Atlas训练系列产品 | x | 当前 ROLL NPU 配套不支持。 |

支持的操作系统：

| 部署场景 | 支持的操作系统 | 说明 |
| -------- | -------------- | ---- |
| 物理机宿主机 | Ubuntu 22.04 | 当前 ROLL 昇腾文档推荐并验证的宿主机操作系统。 |
| ROLL Docker | Ubuntu 22.04 (A2, A5), openEuler 24.03 (A3) | CANN 9.2.0, Python 3.12 |
| 其他宿主机 OS 上的虚拟机或容器部署 | 以昇腾/CANN 兼容性说明为准 | 请结合目标硬件查询昇腾兼容性查询助手，以及 CANN 软件安装文档中的操作系统兼容性说明。 |

## 安装

### 基础环境准备

| 软件 | 版本 |
|-----------|-------------|
| Python    |  3.12       |
| CANN      |  9.2.0      |

### A2、A3 和 A5 离线文本推理

训练环境请按 [Docker 指南](ascend_docker_usage.md) 构建。以下命令只安装推理依赖，请在 Linux aarch64 或 x86_64 上从仓库根目录执行。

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

按机型将 `chip` 设为 `a2`、`a3` 或 `a5`。保留两个 pip 参数，避免安装 CUDA 依赖，并确保先安装 Triton，再安装 Triton Ascend。A3 需要 glibc 2.38 或更高版本。

加载对应的 CANN 环境后，在**启动 Python/Ray 前**设置自定义算子路径：

```bash
vllm_ascend_dir="$(python -c 'import importlib.util; print(importlib.util.find_spec("vllm_ascend").submodule_search_locations[0])')"
fla_npu_dir="$(python -c 'import importlib.util; print(importlib.util.find_spec("fla_npu").submodule_search_locations[0])')"
export ASCEND_CUSTOM_OPP_PATH="$vllm_ascend_dir/_cann_ops_custom/vendors/custom_transformer:$fla_npu_dir/opp/vendors/fla_npu_transformer:$fla_npu_dir/opp"
export LD_LIBRARY_PATH="$vllm_ascend_dir/_cann_ops_custom/vendors/custom_transformer/op_impl/ai_core/tbe/op_tiling:${LD_LIBRARY_PATH}"
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export VLLM_ASCEND_ENABLE_NZ=0
```

Dockerfile 已设置算子路径。手动安装时请在启动 Ray 前设置这些变量，确保可以加载 `liboptiling.so`。

## 快速开始：单节点部署指引

正式使用前，建议您通过对单节点流水线的训练尝试以检验环境准备和安装的正确性。
本示例使用 FSDP2。A2、A3、A5 的 Dockerfile 也会通过 `requirements_torch2100_vllm_npu.txt` 安装 Megatron Core、Megatron Adaptor、MindSpeed 和 TransformerEngineNPU。


1. 使用 shell 执行单节点流水线：

```
bash examples/agentic_demo/run_agentic_pipeline_frozen_lake_single_node_demo.sh  
```

2. 使用配置文件执行 agentic pipeline：

```
# 确保当前位于 ROLL 项目目录的根目录下

python examples/start_agentic_pipeline.py \
        --config_path qwen2.5-0.5B-agentic \
        --config_name agentic_val_sokoban
```

- `--config_path` – 包含您的 YAML 配置文件的目录。
- `--config_name` – 文件名（不含 `.yaml` 后缀）。

## 支持现状

| 功能 | 示例 | 训练后端 | 推理后端 | 硬件 |
| ---- | ---- | -------- | -------- | ---- |
| Agentic | examples/qwen2.5-0.5B-agentic/run_agentic_pipeline_sokoban.sh | FSDP2 | vLLM | Atlas 900 A2/A3/Ascend 950 训练系列 |
| Agentic-Rollout | examples/qwen2.5-0.5B-agentic/run_agentic_rollout_sokoban.sh | FSDP2 | vLLM | Atlas 900 A2/A3/Ascend 950 训练系列 |
| RLVR | examples/ascend_examples/run_rlvr_pipeline.sh | FSDP2 | vLLM | Atlas 900 A2/A3/Ascend 950 训练系列 |

## 声明

ROLL 中提供的 Ascend 支持代码皆为参考样例，生产环境使用请通过官方正式途径沟通。
