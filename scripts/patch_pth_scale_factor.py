#!/usr/bin/env python
"""幂等 patch：给 per-token-head 量化 kernel 的 scale 加 factor 旋钮。

根因/动机：2026-11-18 发现 per-tensor fp8 的 `absmax/448` 口径对 Qwen2.5-7B
重尾 K 偏大约 3×（最优 ×0.35，见 runs/qwen7b_acc/fp8_redone.md）。
per-token-head 写路径用同样的 `absmax/QUANT_MAX` 口径，怀疑同样偏大，
但它的 scale 在 Triton kernel 内动态算，VLLM_KV_SCALE_JSON 注入够不到。
本 patch 给 kernel 的 scale 加 factor：`scale = max(absmax/QUANT_MAX*factor, 1e-6)`，
读取路径直接读同一份 scale cache，故只改写入即可、自动同步。

环境变量 `VLLM_PTH_SCALE_FACTOR`（默认 1.0 = 上游逐位一致）：
  - 未设/1.0：行为与上游完全相同；
  - 0.35：复现 per-tensor 的 tuned 效果，做判别实验。

保留 .pthfactor_bak 备份，`--revert` 回滚；重复运行检测 marker 跳过。

用法：
  python scripts/patch_pth_scale_factor.py
  python scripts/patch_pth_scale_factor.py --revert
"""
import os
import shutil
import sys

VLLM_PTH = os.path.expanduser(
    "~/miniconda3/envs/infer/lib/python3.12/site-packages/"
    "vllm/v1/attention/ops/triton_reshape_and_cache_flash.py"
)
MARKER = "# [PTH_SCALE_FACTOR_PATCH]"
BAK = ".pthfactor_bak"

# 在 kernel 签名加 constexpr SCALE_FACTOR（放在 IS_INT_QUANT 之后）
OLD_SIG = """    QUANT_MAX: tl.constexpr = 127.0,
    QUANT_MIN: tl.constexpr = -128.0,
    IS_INT_QUANT: tl.constexpr = False,
):"""
NEW_SIG = """    QUANT_MAX: tl.constexpr = 127.0,
    QUANT_MIN: tl.constexpr = -128.0,
    IS_INT_QUANT: tl.constexpr = False,
    SCALE_FACTOR: tl.constexpr = 1.0,  # [PTH_SCALE_FACTOR_PATCH]
):"""

# K 和 V 两处 scale 计算（max(absmax/QUANT_MAX,1e-6) → 乘 factor，且 factor 在 clamp 内）
OLD_K = "    k_scale = tl.maximum(tl.max(tl.abs(k_h)) / QUANT_MAX, 1e-6)"
NEW_K = ("    # [PTH_SCALE_FACTOR_PATCH] factor 在 clamp 内乘，保持 1e-6 下限\n"
         "    k_scale = tl.maximum(tl.max(tl.abs(k_h)) / QUANT_MAX * SCALE_FACTOR, 1e-6)")
OLD_V = "    v_scale = tl.maximum(tl.max(tl.abs(v_h)) / QUANT_MAX, 1e-6)"
NEW_V = ("    # [PTH_SCALE_FACTOR_PATCH]\n"
         "    v_scale = tl.maximum(tl.max(tl.abs(v_h)) / QUANT_MAX * SCALE_FACTOR, 1e-6)")

# Python 侧：函数开头读环境变量，kernel 调用处传 SCALE_FACTOR
OLD_PY = """    cache_dtype = key_cache.dtype
    quant_params = _PER_TOKEN_HEAD_QUANT_PARAMS.get(cache_dtype)"""
NEW_PY = """    # [PTH_SCALE_FACTOR_PATCH] 从环境变量读 scale factor（默认 1.0 = 上游行为）
    import os as _os
    _scale_factor = float(_os.environ.get("VLLM_PTH_SCALE_FACTOR", "1.0"))
    if _scale_factor <= 0:
        _scale_factor = 1.0

    cache_dtype = key_cache.dtype
    quant_params = _PER_TOKEN_HEAD_QUANT_PARAMS.get(cache_dtype)"""

OLD_LAUNCH = """        QUANT_MAX=quant_max,
        QUANT_MIN=quant_min,
        IS_INT_QUANT=cache_dtype == torch.int8,
        num_warps=num_warps,
    )"""
NEW_LAUNCH = """        QUANT_MAX=quant_max,
        QUANT_MIN=quant_min,
        IS_INT_QUANT=cache_dtype == torch.int8,
        SCALE_FACTOR=_scale_factor,  # [PTH_SCALE_FACTOR_PATCH]
        num_warps=num_warps,
    )"""


def apply(path=VLLM_PTH):
    with open(path, encoding="utf-8") as f:
        src = f.read()
    if MARKER in src:
        print(f"already patched: {path}")
        return 0
    for name, old in [("sig", OLD_SIG), ("k_scale", OLD_K), ("v_scale", OLD_V),
                      ("py", OLD_PY), ("launch", OLD_LAUNCH)]:
        if old not in src:
            print(f"target [{name}] not found (vLLM 版本变了？)", file=sys.stderr)
            return 1
    shutil.copy2(path, path + BAK)
    out = src
    for old, new in [(OLD_SIG, NEW_SIG), (OLD_K, NEW_K), (OLD_V, NEW_V),
                     (OLD_PY, NEW_PY), (OLD_LAUNCH, NEW_LAUNCH)]:
        out = out.replace(old, new, 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(out)
    print(f"patched: {path}\nbackup: {path}{BAK}")
    return 0


def revert(path=VLLM_PTH):
    bak = path + BAK
    if not os.path.exists(bak):
        print(f"no backup: {bak}", file=sys.stderr)
        return 1
    shutil.move(bak, path)
    print(f"reverted: {path}")
    return 0


def main():
    return revert() if "--revert" in sys.argv else apply()


if __name__ == "__main__":
    sys.exit(main())
