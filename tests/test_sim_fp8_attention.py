"""离线 fp8 attention 仿真的单测（不占 GPU，验证核心逻辑）。"""
import numpy as np
import pytest

from sim_fp8_attention import attention, fp8_quant_deq, int8_quant_deq, rel_err


class TestQuantDeq:
    def test_fp8_roundtrip_small_error(self):
        x = np.linspace(-1, 1, 1000).astype(np.float32)
        deq = fp8_quant_deq(x, 1.0 / 448)
        assert rel_err(x, deq) < 0.05

    def test_fp8_clamps_outliers(self):
        x = np.array([-1000, -1, 0, 1, 1000], dtype=np.float32)
        deq = fp8_quant_deq(x, 1.0)  # qmax=448，±1000 被 clamp
        assert np.all(np.abs(deq) <= 448.0 + 1e-3)
        assert np.isfinite(deq).all()

    def test_int8_roundtrip(self):
        x = np.linspace(-1, 1, 1000).astype(np.float32)
        deq = int8_quant_deq(x, 1.0 / 127)
        assert rel_err(x, deq) < 0.01


class TestAttention:
    def test_gqa_output_shape(self):
        q = np.random.randn(16, 28, 128).astype(np.float32)
        k = np.random.randn(16, 4, 128).astype(np.float32)
        v = np.random.randn(16, 4, 128).astype(np.float32)
        out = attention(q, k, v)
        assert out.shape == q.shape

    def test_near_identity_with_fine_scale(self):
        # scale 足够细（每元素映射到 e4m3 正常区间，不落次正规/不饱和）→ 输出接近基线。
        # 不能用极大 scale：x/scale 会落进 e4m3 次正规(<~0.002)全部变 0（这本身是
        # e4m3 的真实特性，见另一测试 test_fp8_tiny_values_flush_to_zero）。
        q = np.random.randn(8, 4, 64).astype(np.float32)
        k = np.random.randn(8, 1, 64).astype(np.float32)
        v = np.random.randn(8, 1, 64).astype(np.float32)
        ref = attention(q, k, v)
        # absmax/448 ≈ 正常区间上界
        kq = fp8_quant_deq(k, float(np.abs(k).max()) / 448)
        vq = fp8_quant_deq(v, float(np.abs(v).max()) / 448)
        out = attention(q, kq, vq)
        assert rel_err(ref, out) < 0.1

    def test_fp8_tiny_values_flush_to_zero(self):
        # 文档化 e4m3 特性：scale 过大 → x/scale 落次正规 → 归零（这正是
        # 仿真里大 scale 分支 NLL 爆炸的机制之一）。
        x = np.array([1.0, 2.0], dtype=np.float32)
        deq = fp8_quant_deq(x, 1e6)
        assert np.all(deq == 0.0)
