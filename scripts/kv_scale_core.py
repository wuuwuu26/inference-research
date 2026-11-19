"""KV cache 标定的纯数值逻辑（无 vLLM 依赖，可单测、可复算）。

研究问题：fp8_e4m3 KV 在本机 PPL 286（float16 为 7.82）。要先分清两种解释：
  A) 「无标定」——检查点没有 k/v_scale，vLLM 0.33 用 scale=1.0；
  B) 「fp8 元素精度不够」——e4m3 只有 3 位尾数。
办法：用真实 K/V 的 absmax 做静态标定（scale = absmax / qmax），再对比
int8 / fp8 两种元素格式在 per-tensor 与 per-(token,head) 两种粒度下的
相对 RMS 量化误差。误差指标统一为 ||x - deq(x)|| / ||x||。

两遍法：第一遍只统计 absmax（得到 per-tensor 标定 scale），第二遍带着
固定 scale 累加平方误差——这样 chunked prefill 的分块顺序不影响结论。
"""
import torch

FP8_E4M3_MAX = 448.0
INT8_MAX = 127.0

SCHEMES = ("int8_pth", "fp8_pth", "fp8_tensor")
_MIN_SCALE = 1e-6


def scale_from_absmax(absmax, qmax):
    """scale = absmax / qmax；全 0 输入用 1e-6 兜底（不能为 0，否则反量化丢数据）。"""
    return max(float(absmax) / float(qmax), _MIN_SCALE)


def per_tensor_scale(x, qmax):
    """整层一个 scale（K、V 各自一套），覆盖 x 的全部元素。"""
    return scale_from_absmax(x.abs().max().item(), qmax)


def per_token_head_scales(x, qmax):
    """x: (tokens, heads, dim) → (tokens, heads)，与 vLLM 的 per-token-head 口径一致。"""
    return (x.abs().amax(dim=-1) / float(qmax)).clamp_min(_MIN_SCALE)


def quantize_dequantize(x, scale, qmax, kind="int8"):
    """按 scale 量化再反量化；kind=fp8 时用 float8_e4m3fn（先 clamp 避免 inf）。"""
    q = x / scale
    if kind == "int8":
        q = torch.clamp(torch.round(q), -qmax, qmax)
        return q * scale
    if kind == "fp8":
        q = torch.clamp(q, -qmax, qmax).to(torch.float8_e4m3fn)
        return q.to(torch.float32) * scale
    raise ValueError(f"unknown kind: {kind!r}")


def rel_rms(x, deq):
    """相对 RMS 误差：||x-deq|| / ||x||，跨层可直接比较。"""
    x = x.float()
    deq = deq.float()
    denom = float(x.norm())
    if denom == 0:
        return 0.0
    return float((x - deq).norm() / denom)


def new_accumulator():
    """跨 chunk 累加器：chunked prefill 每次只给几百 token，必须累加平方和。"""
    return {
        "k_absmax": 0.0,
        "v_absmax": 0.0,
        "k_ss": 0.0,
        "v_ss": 0.0,
        "v_scale_sum": 0.0,
        "v_scale_n": 0,
        "err": {s: {"k": 0.0, "v": 0.0} for s in SCHEMES},
    }


def tensor_scales_from(acc):
    """第一遍结束后得到 per-tensor 标定 scale（K/V 各自一套）。"""
    return {
        "k": scale_from_absmax(acc["k_absmax"], FP8_E4M3_MAX),
        "v": scale_from_absmax(acc["v_absmax"], FP8_E4M3_MAX),
    }


def accumulate(acc, k, v, fixed_tensor_scales=None):
    """累加一次 forward 的 K/V（tokens, heads, dim）。

    per-token-head 方案的 scale 是逐次动态算的（与线上实现一致）；
    per-tensor 方案需要第一遍统计出的 fixed_tensor_scales，否则跳过（只统计 absmax）。
    """
    k = k.float()
    v = v.float()
    acc["k_absmax"] = max(acc["k_absmax"], float(k.abs().max()))
    acc["v_absmax"] = max(acc["v_absmax"], float(v.abs().max()))
    acc["k_ss"] += float(k.pow(2).sum())
    acc["v_ss"] += float(v.pow(2).sum())
    v_pth = per_token_head_scales(v, FP8_E4M3_MAX)
    v_pth_i8 = per_token_head_scales(v, INT8_MAX)
    acc["v_scale_sum"] += float(v_pth.sum())
    acc["v_scale_n"] += v_pth.numel()

    pairs = {}

    ks = per_token_head_scales(k, INT8_MAX)[:, :, None]
    pairs["int8_pth"] = (
        quantize_dequantize(k, ks, INT8_MAX, kind="int8"),
        quantize_dequantize(v, v_pth_i8[:, :, None], INT8_MAX, kind="int8"),
    )

    ks = per_token_head_scales(k, FP8_E4M3_MAX)[:, :, None]
    pairs["fp8_pth"] = (
        quantize_dequantize(k, ks, FP8_E4M3_MAX, kind="fp8"),
        quantize_dequantize(v, v_pth[:, :, None], FP8_E4M3_MAX, kind="fp8"),
    )

    if fixed_tensor_scales is not None:
        pairs["fp8_tensor"] = (
            quantize_dequantize(
                k, fixed_tensor_scales["k"], FP8_E4M3_MAX, kind="fp8"
            ),
            quantize_dequantize(
                v, fixed_tensor_scales["v"], FP8_E4M3_MAX, kind="fp8"
            ),
        )

    for scheme, (kdq, vdq) in pairs.items():
        acc["err"][scheme]["k"] += float((k - kdq).pow(2).sum())
        acc["err"][scheme]["v"] += float((v - vdq).pow(2).sum())


def finalize(acc, schemes=SCHEMES):
    """平方和 → 相对 RMS。"""
    out = {
        "k_absmax": acc["k_absmax"],
        "v_absmax": acc["v_absmax"],
        # per-token-head 的 v_scale 量级决定 attention 权重 (P * v_scale) 的可表示性
        "v_scale_pth_mean": (
            acc["v_scale_sum"] / acc["v_scale_n"] if acc["v_scale_n"] else 0.0
        ),
    }
    for scheme in schemes:
        out[scheme] = {
            "k_rel_rms": _sqrt_ratio(acc["err"][scheme]["k"], acc["k_ss"]),
            "v_rel_rms": _sqrt_ratio(acc["err"][scheme]["v"], acc["v_ss"]),
        }
    return out


def layer_stats(k, v):
    """单次调用的便捷入口（测试/小样本用）：三种方案都用本次数据定标。"""
    acc = new_accumulator()
    accumulate(
        acc,
        k,
        v,
        fixed_tensor_scales={
            "k": per_tensor_scale(k, FP8_E4M3_MAX),
            "v": per_tensor_scale(v, FP8_E4M3_MAX),
        },
    )
    return finalize(acc)


def _sqrt_ratio(num, den):
    if den <= 0:
        return 0.0
    return float((num / den) ** 0.5)
