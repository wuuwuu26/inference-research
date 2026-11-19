"""长上下文退化分析纯逻辑单测(TDD)。不起引擎、不占 GPU。"""
import pytest

from degradation import (extract_curve, degradation_ratio, detect_anomalies,
                         render_degradation)


class TestExtractCurve:
    def _acc(self, pairs, kv="auto"):
        return {
            "meta": {"kv_cache_dtype": kv, "model": "m"},
            "scores": {str(s): {"ppl": p} for s, p in pairs},
        }

    def test_sorted_by_seqlen(self):
        curve = extract_curve(self._acc([(8192, 10.0), (2048, 8.0)]))
        assert curve == [(2048, 8.0), (8192, 10.0)]

    def test_skips_none_ppl(self):
        curve = extract_curve(self._acc([(2048, 8.0), (8192, None)]))
        assert curve == [(2048, 8.0)]


class TestDegradationRatio:
    def test_ratio(self):
        # 末/首 PPL 比：>1 表示长上下文退化
        assert degradation_ratio([(2048, 8.0), (8192, 12.0)]) == pytest.approx(1.5)

    def test_single_point(self):
        assert degradation_ratio([(2048, 8.0)]) is None

    def test_empty(self):
        assert degradation_ratio([]) is None


class TestDetectAnomalies:
    def test_flags_big_jump(self):
        # 相邻 PPL 增幅超过阈值 → 反常点（本方向要抓的"长上下文突然崩"）
        curve = [(2048, 8.0), (8192, 9.0), (32768, 40.0)]
        anomalies = detect_anomalies(curve, jump_ratio=2.0)
        assert len(anomalies) == 1
        assert anomalies[0][0] == 32768
        assert anomalies[0][1] == pytest.approx(40.0)          # ppl
        assert anomalies[0][2] == pytest.approx(40.0 / 9.0)    # ratio

    def test_no_anomaly_when_smooth(self):
        curve = [(2048, 8.0), (8192, 9.0), (32768, 10.0)]
        assert detect_anomalies(curve, jump_ratio=2.0) == []

    def test_ignores_decrease(self):
        # PPL 下降（更多上下文信息）不是退化，不标记
        curve = [(2048, 50.0), (8192, 10.0)]
        assert detect_anomalies(curve, jump_ratio=1.5) == []


class TestRender:
    def test_markdown_has_curve_and_anomaly(self):
        data = {
            "auto": [(2048, 8.0), (8192, 9.0), (32768, 40.0)],
            "fp8_e4m3": [(2048, 8.1), (8192, 9.5), (32768, 45.0)],
        }
        md = render_degradation(data, jump_ratio=2.0)
        assert "32768" in md
        assert "auto" in md and "fp8_e4m3" in md
        assert "反常" in md or "⚠" in md
