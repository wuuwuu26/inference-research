#!/usr/bin/env python
"""per-token-head 量化往返探针：用 7B 真实量级的 K/V 测动态 scale 量化误差。

背景：opt-125m 上 fp8_pth 完全正常（28.553 vs fp16 28.565），7B 上 314→最好 40，
「v_scale 下溢」已被否证（opt-125m v_scale 也小却没事）。差异在 7B 的 K absmax
极大（11.6–416.5）→ per-token-head 动态 scale=absmax/448 在重尾 K 下偏大。

本探针不加载模型，直接调 per-token-head 写 kernel，测：
  1. 正常分布 K（absmax~几）的量化误差 —— 应正常
  2. 重尾分布 K（含 absmax~400 离群）的量化误差 —— 复现 7B 情况
  3. 对比 int8_pth 在同样重尾下的误差 —— int8 应远好于 fp8（QUANT_MAX=127）

用法：python scripts/pth_roundtrip_probe.py
"""
import torch

import vllm._custom_ops as vllm_ops  # noqa
from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
    triton_reshape_and_cache_flash_per_token_head_quant,
)
from vllm.v1.kv_cache_interface import KVQuantMode

FP8_MAX = 448.0
NT, NH, D, BS, NB = 12, 4, 128, 16, 1


def rel(a, b):
    return float((a.float() - b.float()).norm() / a.float().norm()) * 100


def run(k, v, mode, cache_dtype):
    kc = torch.zeros(NB, BS, NH, D, dtype=cache_dtype, device="cuda")
    vc = torch.zeros_like(kc)
    ks = torch.zeros(NB, BS, NH, dtype=torch.float32, device="cuda")
    vs = torch.zeros_like(ks)
    slots = torch.arange(NT, dtype=torch.int64, device="cuda")
    triton_reshape_and_cache_flash_per_token_head_quant(
        k, v, kc, vc, ks, vs, slots, mode,
    )
    torch.cuda.synchronize()
    # ks/vs 形状 (blocks, block_size, heads)，按 slot 映射回 token
    # 单 block：ks[0, :NT] 就是 (tokens, heads)
    ksc = ks[0, :NT]
    vsc = vs[0, :NT]
    # kc[0,:NT] 是 (tokens, heads, dim)；scale 在 head 维 (dim1) broadcast
    kdq = kc[0, :NT].float() * ksc[:, :, None]
    vdq = vc[0, :NT].float() * vsc[:, :, None]
    return rel(k, kdq), rel(v, vdq), float(ks.max()), float(vs.max())


def main():
    torch.manual_seed(0)
    dev = "cuda"
    # case 1: 正常分布
    k1 = (torch.randn(NT, NH, D, device=dev) * 2).half()
    v1 = (torch.randn(NT, NH, D, device=dev) * 0.5).half()
    # case 2: 重尾 — 少量 token 的某些 head 有巨大离群（模拟 7B K absmax 416）
    k2 = (torch.randn(NT, NH, D, device=dev) * 2).half()
    k2[0, 0, :] = 400.0  # 离群
    k2[1, 1, :] = -350.0
    v2 = (torch.randn(NT, NH, D, device=dev) * 0.5).half()
    v2[0, 0, :] = 20.0  # V 也有较大值

    for name, k, v in [("正常分布", k1, v1), ("重尾(7B-like)", k2, v2)]:
        print(f"\n===== {name}  k_absmax={float(k.abs().max()):.1f} =====")
        for label, mode, cd in [
            ("fp8_pth", KVQuantMode.FP8_PER_TOKEN_HEAD, torch.float8_e4m3fn),
            ("int8_pth", KVQuantMode.INT8_PER_TOKEN_HEAD, torch.int8),
        ]:
            ke, ve, ksmax, vsmax = run(k, v, mode, cd)
            print(f"  {label:9}: K rel_rms={ke:7.3f}%  V rel_rms={ve:7.3f}%  "
                  f"k_scale_max={ksmax:.4f} v_scale_max={vsmax:.5f}")


if __name__ == "__main__":
    main()
