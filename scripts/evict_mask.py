#!/usr/bin/env python
"""StreamingLLM sink+window attention mask（纯逻辑，Task 3）。

语义与 vLLM 0.33 的 RSWA kernel 完全一致
（``triton_attention_helpers.compute_kv_seq_mask`` 中 ``USE_R_SWA`` 分支）::

    seq_mask = causal AND (in_prefix OR in_window)
    in_prefix = kv < prefix_len          # sink 段
    in_window = (q - kv) < R_SWA_WINDOW  # 最近窗口

映射：``prefix_len -> sink_len``，``R_SWA_WINDOW -> window_size``。因此：

    visible(kv) = (kv <= q) AND (kv < sink_len OR (q - kv) < window_size)

这一纯逻辑既供单测锁定语义，也供 Task 3 的 mask builder patch 复用，
Task 4/5 的评测可直接 import。无 vLLM / torch 依赖，便于独立验证。
"""
from typing import Sequence

ENV_SPEC = "VLLM_EVICT_SPEC"
SPEC_VALUE = "streamingllm"


def streamingllm_mask_params(spec, environ=None) -> tuple[int, int] | None:
    """从 spec 提取 StreamingLLM mask 参数 ``(sink_len, window_size)``。

    供 mask builder patch 在 vLLM 的 TritonAttentionMetadataBuilder.build() 中
    调用：env 未设 / 值不是 streamingllm / spec 无 sink_len+window_size 时返回
    None（表示不要改默认 metadata，保持逐位一致）。

    - `spec`：builder 的 `kv_cache_spec`（Task 2 的 StreamingLLMSpec 经 customize_spec
      后仍是该类，带 sink_len/window_size 属性）。
    - `environ`：可注入的 env 映射，便于单测；默认 os.environ。
    """
    import os

    environ = environ if environ is not None else os.environ
    if environ.get(ENV_SPEC, "") != SPEC_VALUE:
        return None
    sink_len = getattr(spec, "sink_len", None)
    window_size = getattr(spec, "window_size", None)
    if sink_len is None or window_size is None:
        return None
    return (int(sink_len), int(window_size))


def is_visible(
    q_pos: int,
    kv_pos: int,
    sink_len: int,
    window_size: int,
) -> bool:
    """单个 (query, kv) 位置对是否可见。

    - 因果：``kv_pos > q_pos`` 恒不可见（无论是否落在 sink/window）。
      这保证即使 sink 段数字很大也不会破坏因果关系。
    - sink 段：``kv_pos < sink_len`` 可见。
    - 最近窗口：``kv_pos >= q_pos - window_size + 1`` 可见
      （等价于 ``(q_pos - kv_pos) < window_size``，与 kernel 一致）。

    注意 sink 段同样受因果约束：当 q_pos 本身落在 sink 内（如 q_pos=8），
    kv=16（虽 <sink_len 但 >q_pos）仍不可见。
    """
    if kv_pos > q_pos:
        return False
    if kv_pos < sink_len:
        return True
    return (q_pos - kv_pos) < window_size


def sink_window_mask(
    q_pos: int,
    kv_positions: Sequence[int],
    sink_len: int,
    window_size: int,
) -> list[bool]:
    """返回每个 kv 位置对 query ``q_pos`` 的可见性掩码。

    Args:
        q_pos: 当前 query 的（逻辑）绝对位置。
        kv_positions: 待判定的 kv 逻辑位置序列。
        sink_len: 开头 sink 段长度（可见区间 ``[0, sink_len)``）。
        window_size: 最近窗口大小（可见区间 ``(q-window, q]``）。

    Returns:
        与 ``kv_positions`` 等长的 ``list[bool]``，True=可见。

    实现刻意保持为纯 Python 列表推导，便于单测与复用到 vLLM 之外的评测。
    """
    return [
        is_visible(q_pos, int(kv), sink_len, window_size) for kv in kv_positions
    ]
