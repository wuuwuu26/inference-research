#!/usr/bin/env python
"""Task 3 TDD：sink+window mask 纯逻辑测试。

对齐 TRITON_ATTN 的 RSWA kernel mask 语义
（triton_attention_helpers.compute_kv_seq_mask）以及 StreamingLLM：
    visible(kv) = causal(kv <= q) AND (kv < sink_len OR (q - kv) < window_size)

纯逻辑、无 vLLM 依赖，便于 Task 4/5 复用。
"""
import pytest

from evict_mask import sink_window_mask, streamingllm_mask_params


def test_sink_and_window_visible():
    """sink 段 [0,32) 与最近窗口 [745,1000] 都可见。"""
    q_pos = 1000
    kv = [0, 8, 16, 900, 992, 1000]
    mask = sink_window_mask(q_pos, kv, sink_len=32, window_size=256)
    assert mask == [True] * len(kv), (
        f"sink(0/8/16) 与 window(900/992/1000) 应全部可见，实际 {mask}"
    )


def test_middle_blocked():
    """中间段（非 sink、非窗口）被屏蔽。"""
    q_pos = 1000
    kv = [500]
    mask = sink_window_mask(q_pos, kv, sink_len=32, window_size=256)
    assert mask == [False], f"中间 kv=500 应不可见，实际 {mask}"


def test_causal_still_holds():
    """kv > q_pos（未来 token）必须不可见，保持因果。"""
    q_pos = 1000
    kv = [1001, 1200, 9999]
    mask = sink_window_mask(q_pos, kv, sink_len=32, window_size=256)
    assert mask == [False] * len(kv), (
        f"未来 kv 应全部不可见，实际 {mask}"
    )


def test_mixed_and_empty():
    """混合列表 + 空列表 + 边界（恰好 sink_len / 恰好窗口下界）。"""
    # 边界：kv=sink_len 不再是 sink；窗口下界 q-window+1=745 恰好可见
    kv = [31, 32, 744, 745, 1000, 1001]
    mask = sink_window_mask(1000, kv, sink_len=32, window_size=256)
    # 31<32 -> sink 可见; 32 非 sink 且 32<745 -> blocked;
    # 744<745 blocked; 745>=745 可见; 1000 可见; 1001>q blocked
    assert mask == [True, False, False, True, True, False], (
        f"边界语义不符，实际 {mask}"
    )
    assert sink_window_mask(1000, [], 32, 256) == []


class _Spec:
    def __init__(self, sink_len=None, window_size=None):
        if sink_len is not None:
            self.sink_len = sink_len
        if window_size is not None:
            self.window_size = window_size


def test_mask_params_env_off_is_none():
    """env 未设 / 非 streamingllm → None（不改上游 metadata，逐位一致）。"""
    assert streamingllm_mask_params(_Spec(32, 256), {}) is None
    assert streamingllm_mask_params(_Spec(32, 256),
                                    {"VLLM_EVICT_SPEC": "h2o"}) is None


def test_mask_params_env_on_returns_params():
    env = {"VLLM_EVICT_SPEC": "streamingllm"}
    assert streamingllm_mask_params(_Spec(32, 256), env) == (32, 256)


def test_mask_params_missing_attrs_is_none():
    """普通 FullAttentionSpec（无 sink/window）即使 env 打开也不改 mask。"""
    env = {"VLLM_EVICT_SPEC": "streamingllm"}
    assert streamingllm_mask_params(_Spec(), env) is None
