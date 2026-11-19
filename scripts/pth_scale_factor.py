"""per-token-head 动态 scale 的 factor 计算（纯逻辑，可单测）。

`scale = max(absmax / QUANT_MAX, 1e-6) * factor`
factor 来自环境变量 VLLM_PTH_SCALE_FACTOR（默认 1.0 = 上游行为）。

为何需要：per-tensor fp8 的 absmax/448 口径偏大约 3×、最优 ×0.35；
per-token-head 同为 absmax 口径，加 factor 旋钮复现 tuned 以做判别实验。
factor 只影响 scale 大小，clamp 由 kernel 内 QUANT_MAX 处理（scale 变小 →
更多离群值饱和 → 与 per-tensor tuned 的效果方向一致）。
"""
import os

MIN_SCALE = 1e-6
ENV_NAME = "VLLM_PTH_SCALE_FACTOR"


def get_factor():
    """从环境变量读 factor；非法值回退 1.0（安全默认）。"""
    try:
        v = float(os.environ.get(ENV_NAME, "1.0"))
        return v if v > 0 else 1.0
    except (TypeError, ValueError):
        return 1.0


def scaled_absmax_scale(absmax, quant_max, factor=1.0):
    """与 kernel 对齐：`max(absmax / QUANT_MAX * factor, 1e-6)`。

    factor 在 clamp 之前乘——否则 factor<1 会把 1e-6 下限一起缩小，
    破坏「scale 不能为 0」的保护（单测 test_zero_absmax_is_guarded 抓到）。
    """
    return max(float(absmax) / float(quant_max) * float(factor), MIN_SCALE)
