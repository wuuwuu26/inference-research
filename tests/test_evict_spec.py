"""自定义 StreamingLLMSpec + env 门控的单测（TDD，不占 GPU）。

锁定三件事（对应 task-1-brief Step 1）：
  1. StreamingLLMSpec 字段可读，且 sink_len 必为 block_size 整数倍；
  2. make_streamingllm_spec 从 base FullAttentionSpec 构造 StreamingLLMSpec，
     并继承 head/dtype 等字段；
  3. env 门控关闭（VLLM_EVICT_SPEC != "streamingllm"）时原样返回 base 对象（identity），
     与上游逐位一致——这是整条研究链"未设 env 零影响"的第一道锁。

这些测试只依赖 vLLM 的 spec 数据类型，不加载模型、不占显存。
"""
import pytest
import torch

from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

from evict_spec import (
    ENV_SINK_LEN,
    ENV_SPEC,
    ENV_WINDOW,
    SPEC_VALUE,
    StreamingLLMSpec,
    make_streamingllm_spec,
)


def _base_spec(**overrides):
    """构造一个典型的 Qwen2.5 attention FullAttentionSpec（字段按上游签名）。"""
    kw = dict(
        block_size=16,
        num_kv_heads=4,
        head_size=128,
        dtype=torch.int8,
    )
    kw.update(overrides)
    return FullAttentionSpec(**kw)


class TestSpecFields:
    def test_spec_fields(self):
        spec = StreamingLLMSpec(
            block_size=16,
            sink_len=32,
            window_size=256,
            num_kv_heads=4,
            head_size=128,
            dtype=torch.int8,
        )
        assert spec.sink_len == 32
        assert spec.window_size == 256
        assert spec.block_size == 16
        assert spec.sink_len % spec.block_size == 0

    def test_sink_len_rounded_up_to_block_multiple(self):
        # 非 block 倍数向上取整（设计文档地基事实 3）
        spec = StreamingLLMSpec(
            block_size=16,
            sink_len=33,
            window_size=250,
            num_kv_heads=4,
            head_size=128,
            dtype=torch.int8,
        )
        assert spec.sink_len % spec.block_size == 0
        assert spec.sink_len == 48
        assert spec.window_size % spec.block_size == 0
        assert spec.window_size == 256


class TestMakeSpecFromBase:
    def test_make_spec_from_base(self, monkeypatch):
        monkeypatch.setenv(ENV_SPEC, SPEC_VALUE)
        base = _base_spec()
        out = make_streamingllm_spec(base, sink_len=32, window_size=256)
        assert isinstance(out, StreamingLLMSpec)
        # 继承 head/dtype 字段
        assert out.num_kv_heads == base.num_kv_heads
        assert out.head_size == base.head_size
        assert out.dtype == base.dtype
        assert out.block_size == base.block_size
        assert out.sink_len == 32
        assert out.window_size == 256
        # 不是同一个对象（新建的）
        assert out is not base


class TestEnvGuard:
    def test_env_guard_off(self, monkeypatch):
        monkeypatch.delenv(ENV_SPEC, raising=False)
        base = _base_spec()
        out = make_streamingllm_spec(base, sink_len=32, window_size=256)
        assert out is base

    def test_env_guard_other_value(self, monkeypatch):
        monkeypatch.setenv(ENV_SPEC, "something_else")
        base = _base_spec()
        out = make_streamingllm_spec(base, sink_len=32, window_size=256)
        assert out is base

    def test_env_names(self):
        # 精确命名，供后续 Task 2 依赖
        assert ENV_SPEC == "VLLM_EVICT_SPEC"
        assert ENV_SINK_LEN == "VLLM_EVICT_SINK_LEN"
        assert ENV_WINDOW == "VLLM_EVICT_WINDOW"
        assert SPEC_VALUE == "streamingllm"


class TestSlidingWindowBase:
    """Review round 1 Important #1: base 为 SlidingWindowSpec 时不得崩。

    SlidingWindowSpec 独有 `extra_retained_tokens`，而 StreamingLLMSpec 继承
    FullAttentionSpec、不接受该字段。旧实现用 base 的全部 init 字段构造，env 打开
    遇到 SlidingWindowSpec 会抛 TypeError。这里锁定字段交集过滤后：
      - 不抛异常；
      - 得到 StreamingLLMSpec；
      - 公共字段（head/dtype/sliding_window）保留，独有字段安全丢弃。
    """

    def _sliding_spec(self):
        return SlidingWindowSpec(
            block_size=16,
            num_kv_heads=4,
            head_size=128,
            dtype=torch.int8,
            sliding_window=256,
            extra_retained_tokens=16,
        )

    def test_make_spec_from_sliding_window_base(self, monkeypatch):
        monkeypatch.setenv(ENV_SPEC, SPEC_VALUE)
        base = self._sliding_spec()
        out = make_streamingllm_spec(base, sink_len=32, window_size=256)
        assert isinstance(out, StreamingLLMSpec)
        # 公共字段继承
        assert out.num_kv_heads == base.num_kv_heads
        assert out.head_size == base.head_size
        assert out.dtype == base.dtype
        assert out.block_size == base.block_size
        # FullAttentionSpec 继承来的 sliding_window 也保留
        assert out.sliding_window == base.sliding_window
        # sink/window 正常设置
        assert out.sink_len == 32
        assert out.window_size == 256

    def test_sliding_window_env_off_still_identity(self, monkeypatch):
        monkeypatch.delenv(ENV_SPEC, raising=False)
        base = self._sliding_spec()
        assert make_streamingllm_spec(base, 32, 256) is base

    def test_evict_wrap_spec_with_sliding_window(self, monkeypatch):
        """patch 注入的 wrap 钩子走同一路径，env 打开遇 SlidingWindowSpec 也不崩。"""
        from evict_spec import _evict_wrap_spec

        monkeypatch.setenv(ENV_SPEC, SPEC_VALUE)
        monkeypatch.delenv(ENV_SINK_LEN, raising=False)
        monkeypatch.delenv(ENV_WINDOW, raising=False)
        base = self._sliding_spec()
        out = _evict_wrap_spec(None, base)
        assert isinstance(out, StreamingLLMSpec)
        assert out.sink_len == 32
        assert out.window_size == 256
