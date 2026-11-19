"""per-token-head scale factor 逻辑单测（TDD，不占 GPU）。

背景：fp8_per_token_head 静态读 kernel 内 scale=absmax/QUANT_MAX，
2026-11-18 发现 per-tensor fp8 的 absmax/448 偏大约 3×、最优 ×0.35。
per-token-head 也用 absmax 口径，怀疑同样偏大，需给它的 scale 加 factor 旋钮。

本模块只测纯逻辑（patch 会调用它）：
  - factor=1.0 → scale 不变（与上游逐位一致）
  - factor<1 → scale 缩小，量化整数变大（更多离群值被 clamp，复现 tuned 效果）
  - 边界：scale 有 1e-6 下限保护，不能为 0
"""
import pytest

from pth_scale_factor import scaled_absmax_scale


class TestScaledAbsmaxScale:
    def test_factor_one_is_identity(self):
        # factor=1.0 必须与上游 absmax/QUANT_MAX 完全一致
        assert scaled_absmax_scale(448.0, 448.0, 1.0) == pytest.approx(1.0)
        assert scaled_absmax_scale(127.0, 127.0, 1.0) == pytest.approx(1.0)

    def test_factor_scales_down(self):
        # tuned ×0.35：scale 变成 absmax/QUANT_MAX × 0.35
        base = 448.0 / 448.0  # = 1.0
        assert scaled_absmax_scale(448.0, 448.0, 0.35) == pytest.approx(base * 0.35)

    def test_factor_scales_up(self):
        assert scaled_absmax_scale(127.0, 127.0, 2.0) == pytest.approx(2.0)

    def test_zero_absmax_is_guarded(self):
        # 全 0 head：即使 factor 很小也不能让 scale=0（否则除零/丢数据）
        assert scaled_absmax_scale(0.0, 448.0, 0.35) >= 1e-6

    def test_tiny_factor_still_positive(self):
        assert scaled_absmax_scale(1.0, 448.0, 1e-9) > 0.0
