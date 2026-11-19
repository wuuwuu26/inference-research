#!/usr/bin/env bash
# 环境核验：每次实验前跑一次，确认版本未漂移、GPU 可用、vLLM 可导入。
# 对应设计文档 §6「评测纪律」——硬件/版本固定是可复现性的地基。
set -u
source "$HOME/miniconda3/etc/profile.d/conda.sh" 2>/dev/null || { echo "conda 未安装"; exit 1; }
conda activate infer 2>/dev/null || { echo "env infer 不存在，先建环境"; exit 1; }

echo "=== 系统 ==="
. /etc/os-release && echo "$PRETTY_NAME ($VERSION_ID)"
uname -r
echo
echo "=== GPU / 驱动 ==="
nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,driver_version,compute_cap --format=csv
echo
echo "=== 编译链 ==="
gcc --version | head -1
nvcc --version 2>/dev/null | tail -1 || echo "nvcc: 未装（预编译 wheel 已足够，进阶再装）"
echo
echo "=== 版本锁定 ==="
python --version
python - <<'PY'
import importlib
mods = ["torch", "vllm", "transformers", "datasets", "lm_eval",
        "torchaudio", "torchvision", "torchcodec", "flashinfer"]
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"{m:14} {getattr(mod, '__version__', '(no __version__)')}")
    except Exception as e:
        print(f"{m:14} MISSING ({type(e).__name__})")
try:
    import torch
    print(f"torch.cuda.is_available() = {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"device = {torch.cuda.get_device_name(0)}")
        print(f"torch cuda = {torch.version.cuda}")
except Exception as e:
    print("torch import failed:", e)
PY
