#!/usr/bin/env bash
set -euo pipefail

chip=${1:-}
case "$chip" in
    a2) variant=910b; glibc=34 ;;
    a3) variant=a3;   glibc=38 ;;
    a5) variant=950;  glibc=34 ;;
    *) echo "Usage: bash $0 {a2|a3|a5}" >&2; exit 2 ;;
esac

# Standard pip needs the platform tag intact but cannot parse the variant suffix.
base=https://repo.huaweicloud.com/ascend/repos/pypi/variant/vllm-ascend
wheel=vllm_ascend-0.30.0.post2-cp312-cp312-manylinux_2_${glibc}_$(uname -m)
fla=flash-linear-attention-npu-${chip}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
curl -fsSL --retry 3 "$base/$wheel-$variant.whl" -o "$tmp/$wheel.whl"
python -m pip install --no-deps --no-index --force-reinstall \
    --find-links "https://mirrors.huaweicloud.com/ascend/repos/pypi/$fla/" \
    "$tmp/$wheel.whl" "$fla==26.11.0"

# Check the build without initializing an NPU during docker build.
python - "$chip" <<'PY'
import runpy
import sys
from importlib.metadata import distribution

info = distribution("vllm-ascend").locate_file("vllm_ascend/_build_info.py")
device = runpy.run_path(str(info))["__device_type__"]
if device.lower() != sys.argv[1]:
    raise SystemExit(f"Expected {sys.argv[1]}, got {device}")
print(f"Installed vLLM-Ascend for {device}")
PY
