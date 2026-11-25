"""per-channel KV 量化纯逻辑（无 vLLM 依赖，可单测）。

per-channel scale = 沿 token（和 head）维 reduce 的 absmax / qmax，
保留 head_dim 每一维独立的 scale。用于判决 fp8 KV 的 U 型是否由
「单一 absmax 被重尾拉偏」造成。
"""
import numpy as np

FP8_MAX = 448.0
MIN_SCALE = 1e-6


def per_channel_scale(x, qmax=FP8_MAX):
    """x:(tokens, heads, dim) 或已 reduce 的 (dim,) absmax → scale:(dim,)。

    3D 时沿 token+head 维取 absmax；1D 时视为已 reduce 的逐维 absmax，
    直接除 qmax（标定脚本跨窗口累计 absmax 后走这条）。
    """
    a = np.abs(x)
    if a.ndim == 1:
        absmax = a
    elif a.ndim == 3:
        absmax = a.max(axis=1).max(axis=0)
    else:
        raise ValueError(f"expected 1D or 3D input, got {a.ndim}D")
    return np.maximum(absmax / float(qmax), MIN_SCALE).astype(np.float32)


def per_tensor_scale(x, qmax=FP8_MAX):
    """对照：整张量一个 scale。"""
    return np.maximum(float(np.abs(x).max()) / float(qmax), MIN_SCALE)


def _to_fp8(q):
    """float32 → e4m3fn → float32（hardware cast，clamp 已在外层做）。"""
    import torch
    return torch.from_numpy(q).float().to(torch.float8_e4m3fn).float().numpy()


def quant_dequant_per_channel(x, scale):
    q = np.clip(x / scale[None, None, :], -FP8_MAX, FP8_MAX)
    return _to_fp8(q) * scale[None, None, :]


def quant_dequant_per_tensor(x, scale):
    q = np.clip(x / scale, -FP8_MAX, FP8_MAX)
    return _to_fp8(q) * scale
