#!/usr/bin/env python
"""scale 扫描探针：写入 kernel 的元素级误差随 scale 如何变化？

目的：定位「PPL 最优 scale ≈ 标定×0.3」的根因。
  - 若元素误差也在 ×0.3 最小 → 写入 kernel 的量化语义/量程问题；
  - 若元素误差在 ×1 最小但 PPL 在 ×0.3 最小 → attention score 对离群 K 敏感。

对固定张量（absmax 已知），扫 scale 倍数，测写→读往返的 rel_rms
与饱和率（|x/scale|>448 被 clamp 的比例）。

用法：python scripts/fp8_scale_scan_probe.py
"""
import torch

import vllm._custom_ops as vllm_ops  # noqa: F401  注册自定义算子

NT, NH, D, BS, NB = 16, 4, 128, 16, 1
FP8_MAX = 448.0


def rel(a, b):
    return float((a.float() - b.float()).norm() / a.float().norm())


def main():
    torch.manual_seed(0)
    dev = "cuda"
    # 模拟真实 K：大部分小值 + 少量离群（Qwen K absmax 高达 172-416）
    base = torch.randn(NT, NH, D, device=dev) * 2.0
    outlier = torch.zeros_like(base)
    outlier[0, 0, 0] = 400.0  # 极端离群，模拟 absmax 被少数元素拉高
    k = (base + outlier).half()
    absmax = float(k.abs().max())
    s0 = absmax / FP8_MAX  # 理论最优：用满量程
    print(f"k absmax={absmax:.2f}  理论 scale(absmax/448)={s0:.6f}")

    for mul in [0.0625, 0.125, 0.25, 0.3125, 0.5, 1.0, 2.0, 4.0, 8.0]:
        scale = s0 * mul
        kc = torch.zeros(NB, BS, NH, D, dtype=torch.uint8, device=dev)
        vc = torch.zeros_like(kc)
        slots = torch.arange(NT, dtype=torch.int64, device=dev)
        ks = torch.tensor(scale, dtype=torch.float32, device=dev)
        torch.ops._C_cache_ops.reshape_and_cache_flash(
            k, k, kc, vc, slots, "fp8_e4m3", ks, ks
        )
        torch.cuda.synchronize()
        deq = kc[0, :NT].view(torch.float8_e4m3fn).float() * scale
        sat = float((k.abs() / scale > FP8_MAX).float().mean()) * 100
        print(f"  ×{mul:<7} scale={scale:.6f}  rel_rms={rel(k, deq)*100:7.3f}%  "
              f"饱和率={sat:5.2f}%  max|q|={float((k.abs()/scale).max()):.1f}")


if __name__ == "__main__":
    main()
