"""自定义 StreamingLLM manager 的单测（TDD，不占 GPU）。

锁定 task-2-brief Step 1 的四个用例：
  1. skipped_block_range 保留 sink 段（开头 sink_blocks 个块不进驱逐集合）；
  2. 超短序列（processed < sink+window）不驱逐，返回空 range；
  3. admission_blocks 远小于全量（16K/16=1024）；
  4. StreamingLLMSpec.max_memory_usage_bytes < FullAttentionSpec 同参数值
     ——证明 16K 启动检查（check_enough_kv_cache_memory）能过。

另附 StreamingLLMSManager 的直接行为测试：remove_skipped_blocks 只置空中间块、
sink 段与最近窗口不变；get_num_skipped_tokens 返回中间区 token 数；
manager 的 admission cap 被设置成小值。
"""
import types

import pytest
import torch

from vllm.v1.kv_cache_interface import FullAttentionSpec

from evict_spec import StreamingLLMSpec
from evict_manager import (
    StreamingLLMSManager,
    admission_blocks,
    skipped_block_range,
)

BLOCK = 16


def _common(**overrides):
    kw = dict(block_size=BLOCK, num_kv_heads=4, head_size=128, dtype=torch.int8)
    kw.update(overrides)
    return kw


def _dummy_vllm_config(max_model_len=16384, max_in_flight_tokens=0):
    return types.SimpleNamespace(
        model_config=types.SimpleNamespace(max_model_len=max_model_len),
        parallel_config=types.SimpleNamespace(decode_context_parallel_size=1),
        max_in_flight_tokens=max_in_flight_tokens,
    )


class TestSkippedRangePreservesSink:
    def test_skipped_range_preserves_sink(self):
        # brief: processed=100 tokens, sink=32(=2 blocks),
        # window=256(=16 blocks), total=10 blocks。
        # 窗口覆盖全部已处理块 → 无驱逐；但 range 的起点必须落在 sink 边界，
        # 且绝不含开头两个 sink 块（0/1）。
        r = skipped_block_range(100, 2, 16, 10, block_size=BLOCK)
        assert r.start == 2
        assert 0 not in r and 1 not in r

        # 真正发生驱逐时：开头 sink_blocks 个块同样不进 skipped 集合。
        # processed=400 -> cdiv(400,16)=25 blocks; keep_from=25-16=9 -> range(2,9)
        r2 = skipped_block_range(400, 2, 16, 30, block_size=BLOCK)
        assert r2.start == 2
        assert 0 not in r2 and 1 not in r2
        assert len(r2) > 0
        assert 2 in r2
        assert r2.stop <= 25

    def test_skipped_range_empty_when_short(self):
        # processed 小于 sink+window（按块）时不驱逐。
        assert len(skipped_block_range(100, 2, 16, 10, block_size=BLOCK)) == 0
        assert len(skipped_block_range(48, 2, 16, 10, block_size=BLOCK)) == 0
        assert len(skipped_block_range(0, 2, 16, 10, block_size=BLOCK)) == 0


class TestAdmissionBlocks:
    def test_admission_blocks(self):
        # sink=32(=2 blocks), window=256(=16 blocks), block=16, in-flight=0
        # -> 2 + 16 + 0 + 1(对齐) = 19
        n = admission_blocks(2, 16, 0, BLOCK)
        assert n == 19
        # 远小于 16K/16 = 1024
        assert n < 16384 // 16
        # 即使算上 mbt256 的 in-flight，仍远小于全量
        n2 = admission_blocks(2, 16, 256, BLOCK)
        assert n2 == 35
        assert n2 < 16384 // 16


class TestMaxMemoryUsageOverride:
    def test_max_memory_usage_override(self):
        cfg = _dummy_vllm_config()
        full = FullAttentionSpec(**_common())
        stream = StreamingLLMSpec(**_common(), sink_len=32, window_size=256)
        full_bytes = full.max_memory_usage_bytes(cfg)
        stream_bytes = stream.max_memory_usage_bytes(cfg)
        # 只报 sink+window 容量 → 小于全量 → 16K 启动检查可过
        assert stream_bytes < full_bytes
        assert stream_bytes == 19 * full.page_size_bytes

    def test_merge_preserves_sink_and_window(self):
        """KV 分组会 merge 同组 spec；新字段必须被透传，否则 16K 启动即 TypeError。"""
        s1 = StreamingLLMSpec(**_common(), sink_len=32, window_size=256)
        s2 = StreamingLLMSpec(**_common(), sink_len=32, window_size=256)
        merged = StreamingLLMSpec.merge([s1, s2])
        assert isinstance(merged, StreamingLLMSpec)
        assert merged.sink_len == 32
        assert merged.window_size == 256


class _FakeBlock:
    def __init__(self, idx):
        self.idx = idx


class _NullBlock(_FakeBlock):
    def __init__(self):
        super().__init__(-1)


class _FakePool:
    def __init__(self):
        self.null_block = _NullBlock()
        self.freed = []

    def free_blocks(self, blocks):
        self.freed.extend(blocks)


def _make_manager():
    spec = StreamingLLMSpec(**_common(), sink_len=32, window_size=256)
    pool = _FakePool()
    mgr = StreamingLLMSManager(
        kv_cache_spec=spec,
        block_pool=pool,
        enable_caching=False,
        kv_cache_group_id=0,
        scheduler_block_size=BLOCK,
    )
    return mgr, pool


class TestManagerBehavior:
    def test_remove_skipped_blocks_preserves_sink_and_window(self):
        mgr, pool = _make_manager()
        blocks = [_FakeBlock(i) for i in range(20)]
        mgr.req_to_blocks["r"] = blocks
        # processed=400 -> keep_from=min(20, cdiv(400,16)-16=9)=9 -> range(2,9)
        mgr.remove_skipped_blocks("r", processed_computed_tokens=400)
        assert blocks[0].idx == 0 and blocks[1].idx == 1  # sink 不变
        assert all(blocks[i] is pool.null_block for i in range(2, 9))  # 中间释放
        assert blocks[9].idx == 9  # 最近窗口起点不变
        assert len(pool.freed) == 7

    def test_get_num_skipped_tokens_is_middle_count(self):
        mgr, _ = _make_manager()
        # 400 - sink(32) - window(256) = 112
        assert mgr.get_num_skipped_tokens(400) == 112
        assert mgr.get_num_skipped_tokens(100) == 0

    def test_manager_sets_small_admission_cap(self):
        mgr, _ = _make_manager()
        assert mgr.max_admission_blocks_per_request is not None
        assert mgr.max_admission_blocks_per_request < 16384 // 16
