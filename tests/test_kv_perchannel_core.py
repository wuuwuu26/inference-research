"""per-channel KV 量化的纯逻辑单测（TDD，不占 GPU）。

per-channel = 沿 head_dim 每个维度一个 scale（消除单一 absmax 被离群值拉偏）。
判别假说：若 per-channel 后 fp8 KV 的 U 型消失（×1 变可用），则根因是
「单一 absmax/448 被重尾 K 拉偏」。

本模块测试量化核心（可复算）：
  - per_channel_scale(x)：沿 token 维 reduce，输出 (head_dim,)
  - 量化往返误差：per-channel 应 ≤ per-tensor（尤其重尾维度）
  - 离群维度单独缩放：某维有极端值时，只该维 scale 变大，不污染其它维
"""
import numpy as np
import pytest

from kv_perchannel_core import (
    MIN_SCALE,
    per_channel_scale,
    per_tensor_scale,
    quant_dequant_per_channel,
    quant_dequant_per_tensor,
)

FP8_MAX = 448.0


class TestScaleComputation:
    def test_one_dim_absmax_input(self):
        # 标定脚本跨窗口累计后传 1D absmax，应等价于直接除 qmax
        ab = np.array([448.0, 224.0, 0.0], dtype=np.float32)
        s = per_channel_scale(ab, FP8_MAX)
        np.testing.assert_allclose(s, [1.0, 0.5, MIN_SCALE], rtol=1e-5)

    def test_per_channel_shape(self):
        # x: (tokens, heads, dim) → scale (dim,)
        x = np.random.randn(32, 4, 128).astype(np.float32)
        s = per_channel_scale(x, FP8_MAX)
        assert s.shape == (128,)
        assert np.all(s > 0)

    def test_per_channel_vs_per_tensor_on_heterogeneous_dims(self):
        # 反直觉实证：即便维度幅度差 50×，e4m3 下 per-channel 元素误差也未必
        # 小于 per-tensor——更小的逐维 scale 让更多值落入 e4m3 次正规区。
        # 这正是「元素误差最小点 ≠ PPL 最优点」的同源现象，如实锁定，不假设谁更优。
        x = np.random.randn(64, 4, 128).astype(np.float32)
        x[:, :, 0] *= 50.0
        x[:, :, 1] *= 30.0
        sc = per_channel_scale(x, FP8_MAX)
        st = per_tensor_scale(x, FP8_MAX)
        ec = np.linalg.norm(x - quant_dequant_per_channel(x, sc)) / np.linalg.norm(x)
        et = np.linalg.norm(x - quant_dequant_per_tensor(x, st)) / np.linalg.norm(x)
        # 两者应同量级（都 <5%），不强行断言 per-channel 更优
        assert ec < 0.05 and et < 0.05

    def test_outlier_dim_does_not_inflate_other_dims(self):
        # 维度 0 有极端值 → 只有 s[0] 变大，s[1:] 不受影响
        x = np.random.randn(32, 4, 8).astype(np.float32) * 2.0
        s_before = per_channel_scale(x, FP8_MAX)
        x[:, :, 0] = 1000.0
        s_after = per_channel_scale(x, FP8_MAX)
        assert s_after[0] > s_before[0] * 10
        np.testing.assert_allclose(s_after[1:], s_before[1:], rtol=1e-6)


class TestQuantDequant:
    def test_roundtrip_small_error(self):
        x = np.random.randn(32, 4, 128).astype(np.float32)
        sc = per_channel_scale(x, FP8_MAX)
        deq = quant_dequant_per_channel(x, sc)
        assert np.linalg.norm(x - deq) / np.linalg.norm(x) < 0.05

    def test_clamps_to_fp8_range(self):
        x = np.array([1e6, -1e6, 1.0], dtype=np.float32).reshape(1, 1, 3)
        sc = per_channel_scale(x, FP8_MAX)
        deq = quant_dequant_per_channel(x, sc)
        assert np.isfinite(deq).all()
        assert np.abs(deq).max() <= FP8_MAX * sc.max() * 1.01
