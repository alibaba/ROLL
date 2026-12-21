# 使用 Docker 在昇腾 NPU 上运行 ROLL

最后更新：2026/12/15。

## 选择镜像

使用与硬件匹配的 CANN 9.2.0 基础镜像和 Python 3.12。

| 机型 | 构建文件 | 基础系统 | wheel 变体 |
| --- | --- | --- | --- |
| A2 | `docker/Dockerfile.A2` | Ubuntu 22.04 | 910b |
| A3 | `docker/Dockerfile.A3` | openEuler 24.03 | a3 |
| A5 (950DT / 950PR) | `docker/Dockerfile.A5` | Ubuntu 22.04 | 950 |

三个镜像使用 `requirements_torch2100_vllm_npu.txt` 安装公共依赖，再调用 `docker/install_ascend_wheels.sh` 安装机型对应的 vLLM-Ascend 0.30.0.post2 和 FLA 26.11.0。A3 使用 openEuler 以满足 glibc 2.38 要求。手动安装见[安装指南](ascend_usage.md)。

已验证三种 wheel 的安装和机型标记。已在 x86_64 + Ascend 950PR 上验证 Qwen3-0.6B 单卡推理。A3 尚未实机验证。

宿主机要求

| 项目 | 要求 |
|---|---|
| 宿主机操作系统 | Ubuntu 22.04 |
| Docker | >= 20.10 |
| 昇腾 NPU 驱动 | 安装在宿主机上 |

---

## 快速开始

从仓库根目录执行对应机型的构建命令。

```bash
docker build -f docker/Dockerfile.A2 -t roll:cann9.2-a2 .
docker build -f docker/Dockerfile.A3 -t roll:cann9.2-a3 .
docker build -f docker/Dockerfile.A5 -t roll:cann9.2-a5 .
```

## 运行容器

宿主机必须向容器暴露昇腾设备文件和驱动目录。下面的示例启动一个挂载 8 个 NPU 的 A2 容器：

```bash
docker run -dit \
    --name roll_a2 \
    --ulimit nofile=65536:65536 \
    --device /dev/davinci0 \
    --device /dev/davinci1 \
    --device /dev/davinci2 \
    --device /dev/davinci3 \
    --device /dev/davinci4 \
    --device /dev/davinci5 \
    --device /dev/davinci6 \
    --device /dev/davinci7 \
    --device /dev/davinci_manager \
    --device /dev/devmm_svm \
    --device /dev/hisi_hdc \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /usr/local/Ascend/add-ons:/usr/local/Ascend/add-ons \
    -v /usr/local/dcmi:/usr/local/dcmi \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
    -v /etc/ascend_install.info:/etc/ascend_install.info \
    -v /home/$USER:/home/$USER \
    -v /path/to/models:/path/to/models \
    -v /path/to/data:/path/to/data \
    --ipc=host \
    --net=host \
    roll:cann9.2-a2_npu2.10.0.post4-910b-ubuntu22.04-py3.12 \
    /bin/bash
```

A3 使用 `roll:cann9.2-a3_npu2.10.0.post4-a3-ubuntu22.04-py3.12`，并修改容器名称、增加可用的设备文件。完整的 16 卡 A3 节点还需要挂载 `/dev/davinci8` 到 `/dev/davinci15`：

```bash
docker run -dit \
    --name roll_a3 \
    --ulimit nofile=65536:65536 \
    --device /dev/davinci0 \
    --device /dev/davinci1 \
    --device /dev/davinci2 \
    --device /dev/davinci3 \
    --device /dev/davinci4 \
    --device /dev/davinci5 \
    --device /dev/davinci6 \
    --device /dev/davinci7 \
    --device /dev/davinci8 \
    --device /dev/davinci9 \
    --device /dev/davinci10 \
    --device /dev/davinci11 \
    --device /dev/davinci12 \
    --device /dev/davinci13 \
    --device /dev/davinci14 \
    --device /dev/davinci15 \
    --device /dev/davinci_manager \
    --device /dev/devmm_svm \
    --device /dev/hisi_hdc \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /usr/local/Ascend/add-ons:/usr/local/Ascend/add-ons \
    -v /usr/local/dcmi:/usr/local/dcmi \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
    -v /etc/ascend_install.info:/etc/ascend_install.info \
    -v /home/$USER:/home/$USER \
    -v /path/to/models:/path/to/models \
    -v /path/to/data:/path/to/data \
    --ipc=host \
    --net=host \
    roll:cann9.2-a3_npu2.10.0.post4-a3-ubuntu22.04-py3.12 \
    /bin/bash
```

根据宿主机上的 NPU 数量调整 `/dev/davinciX` 条目。进行多 NPU 训练时，请挂载训练拓扑所需的全部设备。

进入运行中的容器：

```bash
# A2
docker exec -it roll_a2 /bin/bash

# A3
docker exec -it roll_a3 /bin/bash
```

---

## 验证环境

在容器内执行以下检查：

```bash
# 检查 NPU 是否可见
npu-smi info

# 检查 CANN 环境变量
env | grep -E "ASCEND|LD_LIBRARY_PATH|PATH"

# 检查 Python 软件包和 NPU 可用性
python -c "import torch; import torch_npu; print(torch.npu.is_available())"
python -c "import vllm; print(f'vllm: {vllm.__version__}')"
python -c "import vllm_ascend; print('vllm_ascend available')"
```

---

## 在昇腾 NPU 上运行 ROLL 流水线

以下示例使用 FSDP2。启动前请修改模型路径，并根据可用 NPU 设置 `device_mapping`。

RLVR 流水线示例：

```bash
python examples/start_rlvr_pipeline.py \
    --config_path examples/ascend_examples \
    --config_name qwen3_8b_rlvr_fsdp2
```

仓库还在 `examples/ascend_examples` 下提供了 `qwen3_30b_rlvr_fsdp2.yaml` 和 `run_rlvr_pipeline.sh`。请根据可用 NPU 的显存和拓扑选择配置。

---

## 注意事项

- 启动容器前，请在宿主机上安装兼容的昇腾 NPU 驱动。
- 如果无法导入 `vLLM-Ascend`，请在容器内重新加载昇腾环境：

  ```bash
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/nnal/atb/set_env.sh
  ```

- 镜像构建时会将这些命令写入 `/root/.bashrc`。如果切换到非 root 用户，必要时请手动执行这些命令。
- 如果 NPU 不可见，请检查挂载的设备文件、驱动路径和 `npu-smi info` 输出。

---

## 许可证

ROLL 基于 [Apache License 2.0](https://github.com/alibaba/ROLL/blob/main/LICENSE) 发布。

CANN、昇腾驱动组件、Python 软件包、系统库和其他预安装依赖可能分别受其各自许可证约束。
