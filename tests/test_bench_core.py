"""第 1 周评测纪律的单元测试（TDD）。

针对纯计算逻辑，不起 vLLM 引擎、不占 GPU：
  · TTFT/TPOT/吞吐 的正确口径（设计文档 §6「审稿人第一刀」）
  · Pareto 参数网格生成（§7「位宽 × 上下文 × batch」）
  · 多次重复运行的聚合统计
"""
import pytest

from bench_core import (compute_metrics, pareto_grid, aggregate,
                        stream_timings_to_metrics, pareto_frontier)
from make_pareto_table import build_table
from bench_core import build_engine_kwargs


class TestComputeMetrics:
    """TTFT = 到首 token；TPOT = 解码阶段每 token 平均（不含 TTFT）。"""

    def test_typical_stream_timings(self):
        # t_first=0.10s 首 token；之后 4 个 token 各 0.05s；总 n_out=5
        r = compute_metrics(t_start=0.0, t_first=0.10, t_end=0.30, n_tokens_out=5)
        assert r["ttft_s"] == pytest.approx(0.10)
        assert r["decode_s"] == pytest.approx(0.20)
        assert r["tpot_ms"] == pytest.approx(50.0)          # 0.20 / 4
        assert r["throughput_tok_s"] == pytest.approx(4 / 0.20)
        assert r["total_s"] == pytest.approx(0.30)

    def test_single_token_has_no_tpot(self):
        # 只出 1 个 token:没有「每 token」时间,TPOT/吞吐应为 None 而非编造
        r = compute_metrics(t_start=0.0, t_first=0.12, t_end=0.12, n_tokens_out=1)
        assert r["ttft_s"] == pytest.approx(0.12)
        assert r["tpot_ms"] is None
        assert r["throughput_tok_s"] is None

    def test_zero_tokens_is_empty(self):
        r = compute_metrics(t_start=0.0, t_first=None, t_end=0.05, n_tokens_out=0)
        assert r["ttft_s"] is None
        assert r["tpot_ms"] is None
        assert r["throughput_tok_s"] is None

    def test_tpot_must_not_include_ttft(self):
        # 回归:旧骨架 elapsed/n_out 当 TPOT,把 prefill 混进 decode。
        # 这里 prefill 2.0s、decode 每 token 0.01s,正确 TPOT≈10ms。
        r = compute_metrics(t_start=0.0, t_first=2.0, t_end=2.04, n_tokens_out=5)
        assert r["ttft_s"] == pytest.approx(2.0)
        assert r["tpot_ms"] == pytest.approx(10.0)
        assert r["tpot_ms"] < 100  # 旧算法 2.04/5=408ms 会失败


class TestParetoGrid:
    def test_cardinal_product_and_stable_order(self):
        grid = pareto_grid(
            dtypes=["float16", "int4"], seqlens=[2048, 8192], batches=[1, 8],
        )
        assert len(grid) == 8
        assert grid[0] == {"dtype": "float16", "seqlen": 2048, "batch": 1}
        assert grid[-1] == {"dtype": "int4", "seqlen": 8192, "batch": 8}
        assert len({(g["dtype"], g["seqlen"], g["batch"]) for g in grid}) == 8

    def test_empty_axis_returns_empty(self):
        assert pareto_grid(dtypes=[], seqlens=[2048], batches=[1]) == []


class TestStreamTimings:
    """逐 token 时间戳列表 → 指标；TTFT 是第一个相对 t_start 的间隔。"""

    def test_first_interval_is_ttft_rest_are_tpot(self):
        # t_start=1.0; 首 token 1.15(TTFT 150ms); 之后 1.17/1.19/1.21(各 20ms)
        r = stream_timings_to_metrics(
            t_start=1.0, token_times=[1.15, 1.17, 1.19, 1.21],
        )
        assert r["ttft_s"] == pytest.approx(0.15)
        assert r["tokens_out"] == 4
        assert r["tpot_ms"] == pytest.approx(20.0)          # 后 3 个间隔平均
        assert r["throughput_tok_s"] == pytest.approx(3 / 0.06)

    def test_single_token_ttft_only(self):
        r = stream_timings_to_metrics(t_start=0.0, token_times=[0.09])
        assert r["ttft_s"] == pytest.approx(0.09)
        assert r["tpot_ms"] is None
        assert r["tokens_out"] == 1

    def test_no_tokens(self):
        r = stream_timings_to_metrics(t_start=0.0, token_times=[])
        assert r["ttft_s"] is None
        assert r["tpot_ms"] is None
        assert r["tokens_out"] == 0


class TestParetoFrontier:
    """双目标 Pareto 前沿：两点权衡时哪些配置「都没必要被淘汰」。"""

    def test_classic_two_objective(self):
        # 全 minimize（延迟、显存越低越好）。C 被 A 支配，D 被 B 支配。
        pts = [
            {"name": "A", "ttft": 0.10, "mem": 8.0},
            {"name": "B", "ttft": 0.20, "mem": 6.0},
            {"name": "C", "ttft": 0.15, "mem": 9.0},  # A 在两维都更好
            {"name": "D", "ttft": 0.30, "mem": 7.0},  # B 在两维都更好
        ]
        front = pareto_frontier(pts, [("ttft", "min"), ("mem", "min")])
        assert front == ["A", "B"]

    def test_single_point_is_frontier(self):
        pts = [{"name": "only", "x": 1.0}]
        assert pareto_frontier(pts, [("x", "min")]) == ["only"]

    def test_max_objective(self):
        # 吞吐越高越好。A(100,8) 与 B(80,6) 互不支配；C(90,9) 被 A 支配。
        pts = [
            {"name": "A", "tput": 100, "mem": 8},
            {"name": "B", "tput": 80, "mem": 6},
            {"name": "C", "tput": 90, "mem": 9},
        ]
        front = pareto_frontier(pts, [("tput", "max"), ("mem", "min")])
        assert set(front) == {"A", "B"}

    def test_none_values_are_ignored(self):
        # 目标值为 None 的配置无法比较，应排除出前沿
        pts = [
            {"name": "ok", "x": 1.0},
            {"name": "bad", "x": None},
        ]
        assert pareto_frontier(pts, [("x", "min")]) == ["ok"]


class TestBuildTable:
    """把多份 benchmark JSON 的 aggregate 汇总成 Pareto 表行。"""

    def _run(self, model, seqlen, batch, ttft, tpot, peak):
        return {
            "meta": {"model": model, "seqlen": seqlen, "batch": batch,
                     "dtype": "float16"},
            "aggregate": {
                "ttft_s": {"mean": ttft},
                "tpot_ms": {"mean": tpot},
                "peak_mem_gb": {"mean": peak},
            },
        }

    def test_rows_and_frontier(self):
        runs = [
            self._run("qwen7b", 2048, 1, 0.10, 20.0, 8.0),
            self._run("qwen7b", 8192, 1, 0.40, 21.0, 8.5),  # 显存/延迟都更差 → 被支配
            self._run("qwen7b", 2048, 8, 0.30, 25.0, 7.5),  # 显存更低 → 前沿
        ]
        rows, frontier = build_table(runs)
        assert len(rows) == 3
        assert rows[0]["name"] == "qwen7b_s2048_b1_kvauto"
        assert rows[0]["ttft_ms"] == 100.0             # 0.10s → 100ms
        assert "qwen7b_s8192_b1_kvauto" not in frontier   # 被支配
        assert "qwen7b_s2048_b8_kvauto" in frontier
        assert "qwen7b_s2048_b1_kvauto" in frontier

    def test_missing_aggregate_is_skipped(self):
        runs = [{"meta": {"model": "m", "seqlen": 1, "batch": 1}, "aggregate": {}}]
        rows, frontier = build_table(runs)
        assert rows == [] and frontier == []


class TestBuildTableKVCacheDtype:
    """KV dtype 是核心变量；同名 model/seqlen/batch 的不同 dtype 不得在表里冲突。"""

    def _run(self, kv_dtype, ttft, peak):
        return {
            "meta": {"model": "qwen7b", "seqlen": 2048, "batch": 1,
                     "dtype": "float16", "kv_cache_dtype": kv_dtype},
            "aggregate": {
                "ttft_s": {"mean": ttft},
                "tpot_ms": {"mean": 20.0},
                "peak_mem_gb": {"mean": peak},
            },
        }

    def test_dtype_in_name_and_column(self):
        runs = [self._run("auto", 0.10, 8.0), self._run("float16", 0.11, 8.0)]
        rows, frontier = build_table(runs)
        assert len({r["name"] for r in rows}) == 2, "不同 KV dtype 的行名必须不同"
        assert rows[0]["kv_cache_dtype"] == "auto"
        assert rows[1]["kv_cache_dtype"] == "float16"

    def test_missing_kv_dtype_defaults_auto(self):
        run = self._run("auto", 0.1, 8.0)
        del run["meta"]["kv_cache_dtype"]
        rows, _ = build_table([run])
        assert rows[0]["kv_cache_dtype"] == "auto"
        assert rows[0]["name"].endswith("_kvauto")


class TestBuildEngineKwargs:
    """benchmark 传给 vLLM LLM 的 kwargs；KV dtype 必须是 Pareto 变量。"""

    def test_kv_cache_dtype_is_forwarded(self):
        kw = build_engine_kwargs(
            model="Qwen/Qwen2.5-7B-Instruct-AWQ", dtype="float16", seed=0,
            gpu_memory_utilization=0.75, max_model_len=4096, enforce_eager=True,
            trust_remote_code=True, kv_cache_dtype="fp8_e4m3",
        )
        assert kw["kv_cache_dtype"] == "fp8_e4m3"
        assert kw["max_model_len"] == 4096
        assert kw["gpu_memory_utilization"] == 0.75
        assert kw["enforce_eager"] is True

    def test_default_kv_dtype_is_auto(self):
        kw = build_engine_kwargs(
            model="m", dtype="float16", seed=0, gpu_memory_utilization=0.8,
            max_model_len=1024, enforce_eager=False, trust_remote_code=True,
        )
        assert kw["kv_cache_dtype"] == "auto"

    def test_max_num_batched_tokens_forwarded(self):
        """8GB 卡跑 152k 词表模型：限制 profile dummy forward 的 logits 峰值。"""
        kw = build_engine_kwargs(
            model="m", dtype="float16", seed=0, gpu_memory_utilization=0.8,
            max_model_len=1024, enforce_eager=False, trust_remote_code=True,
            max_num_batched_tokens=512,
        )
        assert kw["max_num_batched_tokens"] == 512

    def test_max_num_batched_tokens_default_absent(self):
        """未指定时不塞入 kwargs，交给 vLLM 默认（不破坏 opt-125m 冒烟）。"""
        kw = build_engine_kwargs(
            model="m", dtype="float16", seed=0, gpu_memory_utilization=0.8,
            max_model_len=1024, enforce_eager=False, trust_remote_code=True,
        )
        assert "max_num_batched_tokens" not in kw

    def test_kv_cache_memory_bytes_forwarded(self):
        """8GB 卡跑 fp8 KV：KV 池必须独立于 utilization 精确控制，
        才能同时保住运行时激活余量（util 高则运行时 OOM、低则 KV 池不足）。"""
        kw = build_engine_kwargs(
            model="m", dtype="float16", seed=0, gpu_memory_utilization=0.82,
            max_model_len=2048, enforce_eager=True, trust_remote_code=True,
            kv_cache_dtype="fp8_e4m3", kv_cache_memory_bytes=322122547,
        )
        assert kw["kv_cache_memory_bytes"] == 322122547

    def test_kv_cache_memory_bytes_default_absent(self):
        """未指定时交给 vLLM 按 gpu_memory_utilization 自动推断。"""
        kw = build_engine_kwargs(
            model="m", dtype="float16", seed=0, gpu_memory_utilization=0.8,
            max_model_len=1024, enforce_eager=False, trust_remote_code=True,
        )
        assert "kv_cache_memory_bytes" not in kw

    def test_attention_backend_forwarded(self):
        """per-token-head KV 量化只由 TRITON_ATTN 支持，必须可显式切换后端。"""
        kw = build_engine_kwargs(
            model="m", dtype="float16", seed=0, gpu_memory_utilization=0.82,
            max_model_len=2048, enforce_eager=True, trust_remote_code=True,
            kv_cache_dtype="fp8_per_token_head", attention_backend="TRITON_ATTN",
        )
        assert kw["attention_backend"] == "TRITON_ATTN"

    def test_attention_backend_default_absent(self):
        """未指定时交给 vLLM 自动选后端（float16 走 FLASH_ATTN）。"""
        kw = build_engine_kwargs(
            model="m", dtype="float16", seed=0, gpu_memory_utilization=0.8,
            max_model_len=1024, enforce_eager=False, trust_remote_code=True,
        )
        assert "attention_backend" not in kw

    def test_enable_prefix_caching_forwarded_when_set(self):
        """评测协议要求固定 enable_prefix_caching=False（避免 hash/ref_cnt 干扰驱逐）。"""
        kw = build_engine_kwargs(
            model="m", dtype="float16", seed=0, gpu_memory_utilization=0.8,
            max_model_len=1024, enforce_eager=True, trust_remote_code=True,
            enable_prefix_caching=False,
        )
        assert kw["enable_prefix_caching"] is False

    def test_enable_prefix_caching_default_absent(self):
        """未指定时不塞入 kwargs，交 vLLM 默认，保持既有脚本口径不变。"""
        kw = build_engine_kwargs(
            model="m", dtype="float16", seed=0, gpu_memory_utilization=0.8,
            max_model_len=1024, enforce_eager=False, trust_remote_code=True,
        )
        assert "enable_prefix_caching" not in kw


class TestAggregate:
    def test_mean_median_min_max(self):
        runs = [{"tpot_ms": 10.0}, {"tpot_ms": 20.0}, {"tpot_ms": 30.0}]
        a = aggregate(runs, "tpot_ms")
        assert a["mean"] == pytest.approx(20.0)
        assert a["median"] == pytest.approx(20.0)
        assert a["min"] == pytest.approx(10.0)
        assert a["max"] == pytest.approx(30.0)
        assert a["n"] == 3

    def test_skips_none_values(self):
        runs = [{"tpot_ms": None}, {"tpot_ms": 10.0}, {"tpot_ms": 20.0}]
        a = aggregate(runs, "tpot_ms")
        assert a["n"] == 2
        assert a["mean"] == pytest.approx(15.0)

    def test_all_none_returns_none(self):
        assert aggregate([{"x": None}, {"x": None}], "x") is None
