#!/usr/bin/env python
"""fp8 KV 往返探针：只测 `reshape_and_cache_flash` 的写→读是否保真。

背景：Qwen2.5-7B-AWQ 上 fp8_e4m3 KV 的 PPL
  - scale=1.0            → 286（float16 为 7.82）
  - 静态标定 scale        → 315（FlashInfer）/ 380（Triton）
  - 生成文本：前几个词正常，随后退化成 "Se Se Se Se" 重复
静态元素级误差只有 2.6% rel-RMS，解释不了 40× 退化；两个后端都坏，说明问题在
共用的写路径/布局，而不是某个后端的读取分支。

关键设计：vLLM 的真实 cache 是打包张量 (B, H, N, 2*hs) uint8，写入前用
`kv_cache.transpose(1, 2).split(hs, dim=-1)` 得到**非连续**的 k_cache/v_cache。
本探针对比两种布局：
  - contiguous (B, N, H, D)：理想情况；
  - vLLM 真实视图（transpose+split，非连续）：线上情况。
若后者误差爆炸而前者正常 → 写内核在 fp8 路径上不尊重 stride（fp16 拷贝路径不受影响，
解释了为什么 float16 KV 一切正常）。

用法：python scripts/fp8_kv_roundtrip_probe.py
"""
import torch

# vLLM 的自定义算子是按需注册的：必须先 import vllm._custom_ops，
# 否则 torch.ops._C_cache_ops 是空命名空间（AttributeError）。
import vllm._custom_ops as vllm_ops

NUM_TOKENS = 8
NUM_HEADS = 2
HEAD_SIZE = 128
BLOCK_SIZE = 16
NUM_BLOCKS = 1
FP8_MAX = 448.0


def dequantize(cache_u8, scale, layout):
    data = cache_u8.view(torch.float8_e4m3fn).float()
    if layout == "vllm_view":
        # (B, N, H, D) 视图：与读内核看到的逻辑布局一致
        data = data
    return data * scale


def rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / a.norm())


def make_caches(layout):
    """返回 (k_cache, v_cache, read_k, read_v) —— read_* 是按逻辑 (T,H,D) 取回的视图。"""
    if layout == "contiguous":
        k_cache = torch.zeros(
            NUM_BLOCKS, BLOCK_SIZE, NUM_HEADS, HEAD_SIZE,
            dtype=torch.uint8, device="cuda",
        )
        v_cache = torch.zeros_like(k_cache)
        return k_cache, v_cache, k_cache[0, :NUM_TOKENS], v_cache[0, :NUM_TOKENS]

    # vLLM 真实布局：打包 (B, H, N, 2*hs) → transpose(1,2) → split(hs)
    packed = torch.zeros(
        NUM_BLOCKS, NUM_HEADS, BLOCK_SIZE, 2 * HEAD_SIZE,
        dtype=torch.uint8, device="cuda",
    )
    k_cache, v_cache = packed.transpose(1, 2).split(HEAD_SIZE, dim=-1)
    return (
        k_cache,
        v_cache,
        k_cache[0, :NUM_TOKENS],
        v_cache[0, :NUM_TOKENS],
    )


def main():
    torch.cuda.init()
    dev = "cuda"
    torch.manual_seed(0)

    # 贴近真实 7B 的量级：K absmax ~172，V absmax ~2.3
    k = (torch.randn(NUM_TOKENS, NUM_HEADS, HEAD_SIZE, device=dev) * 40).half()
    v = (torch.randn(NUM_TOKENS, NUM_HEADS, HEAD_SIZE, device=dev) * 0.5).half()

    cases = [
        ("scale=1.0（vLLM 默认）", 1.0, 1.0),
        ("标定 scale（absmax/448）", 172.0 / FP8_MAX, 2.32 / FP8_MAX),
    ]

    for layout in ("contiguous", "vllm_view"):
        print(f"\n########## cache 布局：{layout} ##########")
        for label, k_scale, v_scale in cases:
            k_cache, v_cache, rk, rv = make_caches(layout)
            slots = torch.arange(NUM_TOKENS, dtype=torch.int64, device=dev)
            ks = torch.tensor(k_scale, dtype=torch.float32, device=dev)
            vs = torch.tensor(v_scale, dtype=torch.float32, device=dev)

            torch.ops._C_cache_ops.reshape_and_cache_flash(
                k, v, k_cache, v_cache, slots, "fp8_e4m3", ks, vs
            )
            torch.cuda.synchronize()

            k_deq = dequantize(rk, k_scale, layout)
            v_deq = dequantize(rv, v_scale, layout)

            print(f"\n[{label}]  k_scale={k_scale:.6g} v_scale={v_scale:.6g}")
            print(f"  k_cache strides={tuple(k_cache.stride())} "
                  f"contiguous={k_cache.is_contiguous()}")
            print(f"  K rel_rms = {rel(k, k_deq) * 100:.3f}%   "
                  f"V rel_rms = {rel(v, v_deq) * 100:.3f}%")
            print(f"  K 幅度比 deq/orig = {float(k_deq.norm() / k.float().norm()):.4g}  "
                  f"V 幅度比 = {float(v_deq.norm() / v.float().norm()):.4g}")

            # 备用解释：若写入端是「乘 scale」，则按 1/scale 反量化才对得上
            k_alt = dequantize(rk, 1.0 / k_scale, layout)
            v_alt = dequantize(rv, 1.0 / v_scale, layout)
            print(f"  [反向假设] 按 1/scale 反量化：K rel_rms = "
                  f"{rel(k, k_alt) * 100:.3f}%  V rel_rms = {rel(v, v_alt) * 100:.3f}%")

            # 交叉检查：拿 k 的位置上会不会写进了 v？（打包布局错位的典型症状）
            cross = rel(k, dequantize(rk, v_scale, layout))
            print(f"  [错位检查] 用 v_scale 反量化 k 区：K rel_rms = {cross * 100:.3f}%")


if __name__ == "__main__":
    main()
