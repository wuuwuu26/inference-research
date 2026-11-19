"""KV scale 标定纯逻辑单测（TDD，不占 GPU）。

背景：vLLM 0.33 已移除 `--calculate-kv-scales`，Qwen2.5-AWQ 检查点也不带
k_scale/v_scale，于是 `--kv-cache-dtype fp8_e4m3` 实际以 scale=1.0 运行
（实测 PPL 286 vs float16 7.82）。要判断这是「无标定」还是「fp8 精度不足」，
必须补上静态标定：用真实 K/V 的 absmax 算 scale = absmax / qmax。

本模块只做数值口径（可复算、可对拍）：
  - per-tensor / per-(token,head) 两种粒度
  - int8 / fp8_e4m3 两种元素格式
  - 相对 RMS 误差作为「量化代价」的可比指标
"""
import pytest
import torch

from kv_scale_core import (
    FP8_E4M3_MAX,
    INT8_MAX,
    SCHEMES,
    accumulate,
    finalize,
    layer_stats,
    new_accumulator,
    tensor_scales_from,
    per_tensor_scale,
    per_token_head_scales,
    quantize_dequantize,
    rel_rms,
    scale_from_absmax,
)


class TestScaleFromAbsmax:
    def test_divides_by_qmax(self):
        assert scale_from_absmax(448.0, FP8_E4M3_MAX) == pytest.approx(1.0)
        assert scale_from_absmax(127.0, INT8_MAX) == pytest.approx(1.0)

    def test_zero_absmax_is_guarded(self):
        # 全 0 的 K/V 不该除零，也不能把 scale 设成 0（否则反量化乘 0 丢数据）
        assert scale_from_absmax(0.0, FP8_E4M3_MAX) > 0.0


class TestQuantizeDequantize:
    def test_int8_roundtrip_error_is_small(self):
        x = torch.linspace(-1, 1, 1024)
        scale = scale_from_absmax(x.abs().max().item(), INT8_MAX)
        deq = quantize_dequantize(x, scale, INT8_MAX, kind="int8")
        assert rel_rms(x, deq) < 0.01

    def test_fp8_roundtrip_error_is_coarser_than_int8(self):
        x = torch.linspace(-1, 1, 1024)
        s8 = scale_from_absmax(x.abs().max().item(), INT8_MAX)
        sf = scale_from_absmax(x.abs().max().item(), FP8_E4M3_MAX)
        e8 = rel_rms(x, quantize_dequantize(x, s8, INT8_MAX, kind="int8"))
        ef = rel_rms(x, quantize_dequantize(x, sf, FP8_E4M3_MAX, kind="fp8"))
        # e4m3 只有 3 位尾数 → 元素级精度天然比 int8 粗
        assert ef > e8

    def test_fp8_saturates_instead_of_inf(self):
        x = torch.tensor([1e6, -1e6, 1.0])
        deq = quantize_dequantize(x, 1.0, FP8_E4M3_MAX, kind="fp8")
        assert torch.isfinite(deq).all()
        assert deq.abs().max() <= FP8_E4M3_MAX


class TestGranularity:
    def test_per_token_head_beats_per_tensor_for_int8_heterogeneous_tokens(self):
        """token 间幅度差异大时，per-(token,head) 缩放应优于 per-tensor。"""
        torch.manual_seed(0)
        x = torch.randn(8, 2, 16)
        x[0] *= 100.0  # 一个 token 的幅度远大于其它
        s_pt = per_tensor_scale(x, INT8_MAX)
        s_pth = per_token_head_scales(x, INT8_MAX)
        e_pt = rel_rms(x, quantize_dequantize(x, s_pt, INT8_MAX, kind="int8"))
        e_pth = rel_rms(
            x, quantize_dequantize(x, s_pth[:, :, None], INT8_MAX, kind="int8")
        )
        assert e_pth < e_pt

    def test_per_token_head_shape(self):
        x = torch.randn(4, 3, 8)
        s = per_token_head_scales(x, INT8_MAX)
        assert s.shape == (4, 3)
        assert torch.allclose(s, x.abs().amax(dim=-1) / INT8_MAX, atol=1e-6)


class TestLayerStats:
    def test_reports_all_three_schemes(self):
        torch.manual_seed(0)
        k = torch.randn(16, 4, 8) * 3.0
        v = torch.randn(16, 4, 8)
        st = layer_stats(k, v)
        assert st["k_absmax"] > 0
        assert st["v_absmax"] > 0
        for key in ("int8_pth", "fp8_pth", "fp8_tensor"):
            assert 0.0 <= st[key]["k_rel_rms"] < 1.0
            assert 0.0 <= st[key]["v_rel_rms"] < 1.0

    def test_int8_error_below_fp8_for_both_k_and_v(self):
        torch.manual_seed(0)
        k = torch.randn(32, 4, 8)
        v = torch.randn(32, 4, 8)
        st = layer_stats(k, v)
        assert st["int8_pth"]["k_rel_rms"] < st["fp8_pth"]["k_rel_rms"]
        assert st["int8_pth"]["v_rel_rms"] < st["fp8_pth"]["v_rel_rms"]


class TestAccumulator:
    """标定脚本按 chunk 逐次喂 K/V（chunked prefill 512 token/次），
    必须累加平方和后再算 RMS，不能对每 chunk 的 rel_rms 取平均。"""

    def test_single_chunk_matches_layer_stats(self):
        torch.manual_seed(0)
        k = torch.randn(16, 4, 8)
        v = torch.randn(16, 4, 8)
        acc = new_accumulator()
        accumulate(
            acc, k, v,
            fixed_tensor_scales={
                "k": per_tensor_scale(k, FP8_E4M3_MAX),
                "v": per_tensor_scale(v, FP8_E4M3_MAX),
            },
        )
        st = finalize(acc)
        ref = layer_stats(k, v)
        for scheme in SCHEMES:
            assert st[scheme]["k_rel_rms"] == pytest.approx(
                ref[scheme]["k_rel_rms"], rel=1e-5
            )
            assert st[scheme]["v_rel_rms"] == pytest.approx(
                ref[scheme]["v_rel_rms"], rel=1e-5
            )

    def test_two_chunks_use_global_absmax(self):
        """两遍法：第一遍定 absmax → 第二遍带固定 scale 算误差，顺序无关。"""
        x1 = torch.ones(4, 2, 8)
        x2 = torch.ones(4, 2, 8) * 10.0
        probe = new_accumulator()
        accumulate(probe, x1, x1)
        accumulate(probe, x2, x2)
        scales = tensor_scales_from(probe)
        assert scales["k"] == pytest.approx(10.0 / FP8_E4M3_MAX)

        acc = new_accumulator()
        accumulate(acc, x2, x2, fixed_tensor_scales=scales)
        accumulate(acc, x1, x1, fixed_tensor_scales=scales)
        st = finalize(acc)
        assert st["k_absmax"] == pytest.approx(10.0)
        # 小 chunk(=1.0) 相对全局 absmax(10) 只用到 1/10 量程 → 误差明显 > 0
        assert st["fp8_tensor"]["k_rel_rms"] > 0.0
        assert st["k_absmax"] == pytest.approx(st["v_absmax"])
