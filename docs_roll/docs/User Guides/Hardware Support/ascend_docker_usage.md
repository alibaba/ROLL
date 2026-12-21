# ROLL on Ascend NPU with Docker

Last updated: 12/15/2026.

## Choose an image

Each Dockerfile uses a hardware-specific CANN 9.2.0 base image with Python 3.12.

| Hardware | Dockerfile | Base OS | Wheel variant |
| --- | --- | --- | --- |
| A2 | `docker/Dockerfile.A2` | Ubuntu 22.04 | 910b |
| A3 | `docker/Dockerfile.A3` | openEuler 24.03 | a3 |
| A5 (950DT / 950PR) | `docker/Dockerfile.A5` | Ubuntu 22.04 | 950 |

All three images install shared dependencies from `requirements_torch2100_vllm_npu.txt`, then run `docker/install_ascend_wheels.sh` to install device-specific vLLM-Ascend 0.30.0.post2 and FLA 26.11.0 wheels. A3 uses openEuler for glibc 2.38. See the [installation guide](ascend_usage.md) for manual setup.

Installation and device labels were checked for all three variants. Single-device Qwen3-0.6B inference passed on x86_64 with Ascend 950PR. A3 hardware testing is pending.

Host requirements

| Item | Requirement |
|---|---|
| Host OS | Ubuntu 22.04 |
| Docker | >= 20.10 |
| Ascend NPU driver | Installed on the host |

---

## Quick Start

Run the command for your hardware from the repository root.

```bash
docker build -f docker/Dockerfile.A2 -t roll:cann9.2-a2 .
docker build -f docker/Dockerfile.A3 -t roll:cann9.2-a3 .
docker build -f docker/Dockerfile.A5 -t roll:cann9.2-a5 .
```

## Run Container

The host must expose the Ascend device files and driver directories to the container. The following example starts an A2 container with eight NPUs:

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

For A3, use `roll:cann9.2-a3_npu2.10.0.post4-a3-ubuntu22.04-py3.12`, change the container name, and add the available device files. A full 16-NPU A3 node also requires `/dev/davinci8` through `/dev/davinci15`:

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

Adjust the `/dev/davinciX` entries to the number of NPUs available on the host. For multi-NPU training, mount every device required by the training topology.

Enter a running container:

```bash
# A2
docker exec -it roll_a2 /bin/bash

# A3
docker exec -it roll_a3 /bin/bash
```

---

## Verify Environment

Run these checks inside the container:

```bash
# NPU visibility
npu-smi info

# CANN environment variables
env | grep -E "ASCEND|LD_LIBRARY_PATH|PATH"

# Python packages and NPU availability
python -c "import torch; import torch_npu; print(torch.npu.is_available())"
python -c "import vllm; print(f'vllm: {vllm.__version__}')"
python -c "import vllm_ascend; print('vllm_ascend available')"
```

---

## Run ROLL Pipeline on Ascend NPU

This example uses FSDP2. Set the model paths and adjust `device_mapping` to the available NPUs.

Example RLVR pipeline:

```bash
python examples/start_rlvr_pipeline.py \
    --config_path examples/ascend_examples \
    --config_name qwen3_8b_rlvr_fsdp2
```

The repository also includes `qwen3_30b_rlvr_fsdp2.yaml` and `run_rlvr_pipeline.sh` under `examples/ascend_examples`. Use a configuration that matches the available NPU memory and topology.

---

## Notes

- Install a compatible Ascend NPU driver on the host before starting the container.
- If `vLLM-Ascend` cannot be imported, reload the Ascend environment inside the container:

  ```bash
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/nnal/atb/set_env.sh
  ```

- These commands are added to `/root/.bashrc` during image build. If you switch to a non-root user, source them manually when necessary.
- If an NPU is not visible, check the mounted device files, driver paths, and `npu-smi info` output.

---

## License

ROLL is released under the [Apache License 2.0](https://github.com/alibaba/ROLL/blob/main/LICENSE).

CANN, Ascend driver components, Python packages, system libraries, and other pre-installed dependencies may be subject to their own licenses.
