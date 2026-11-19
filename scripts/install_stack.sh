#!/usr/bin/env bash
# 第 0 步软件栈安装（分两段，避免 pip 并发冲突）：
#   段 1（已由后台完成）：conda create -n infer python=3.12; pip install torch==2.14.0+cu130
#   段 2（本脚本）：vLLM 0.33.0 及评测配套
#
# 版本对齐（2026-11-16 实测查证）：
#   · vllm 0.33.0 requires_python >=3.11,<3.15 → 选 3.12（配套轮子最齐，见 environment.md）
#   · vllm 硬依赖 torch==2.14.0 / torchaudio==2.11.0 / torchvision==0.29.0 / torchcodec>=0.14
#     这些在 PyTorch cu130 索引里都有 cp312 轮装；必须用 --extra-index-url 指向该索引，
#     否则 pip 会从 PyPI 拉到不带 +cu130 的 CPU 版或版本对不上。
#   · vllm 0.33.0 的依赖里【没有 flash-attn】：attention 后端改为
#     flashinfer-python / tilelang / quack-kernels 等。显式装 flash-attn 既不必要，
#     又会触发源码编译（设计文档反复警告的 8GB 卡编译坑）→ 故不装。
#     （设计文档 §5 里列 flash-attn 是旧经验，已在 environment.md 决策小节记录此修正。）
set -euo pipefail
# /tmp 是带 usrquota 的 tmpfs，大 wheel 会触发 EDQUOT；临时目录放到 / 的 ext4 大分区。
mkdir -p "$HOME/.pip-tmp" "$HOME/.cache/pip"
export TMPDIR="$HOME/.pip-tmp"
export PIP_CACHE_DIR="$HOME/.cache/pip"
PIP="$HOME/miniconda3/envs/infer/bin/pip"
PY="$HOME/miniconda3/envs/infer/bin/python"

echo "=== 装 vLLM 0.33.0 + 评测配套（复用已装 torch 2.14.0+cu130）==="
"$PIP" install vllm==0.33.0 transformers datasets lm_eval \
    --extra-index-url https://download.pytorch.org/whl/cu130

echo "=== 版本核验 ==="
"$PY" - <<'PY'
import torch, importlib
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "avail:", torch.cuda.is_available())
for m in ("vllm","transformers","datasets","lm_eval","torchaudio","torchvision","torchcodec"):
    try:
        mod=importlib.import_module(m); print(f"{m:14}", getattr(mod,"__version__","?"))
    except Exception as e:
        print(f"{m:14} MISSING", type(e).__name__, e)
PY
echo "INSTALL_STACK_DONE"
