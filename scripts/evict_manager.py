#!/usr/bin/env python
"""自定义 `StreamingLLMSManager`：释放中间块 + 超容量 admission（Task 2）。

StreamingLLM 保留两类 KV 块：
  - **sink 段**：block_table 开头 `sink_blocks` 个块，永远常驻；
  - **最近窗口**：末尾 `window_blocks` 个块，永远常驻。

中间区间 `[sink_blocks, keep_from)` 的块在序列增长后不再被 attention 使用，
可释放（置 null_block 并归还 block_pool）——这就是本模块的核心驱逐逻辑。

`max_memory_usage_bytes` 只报 sink+window 容量（在 `evict_spec.StreamingLLMSpec`
上 override），让启动期的 `check_enough_kv_cache_memory` 不再要求整段 16K
装进物理 KV 池（物理上限 ~10.9K），从而支持超容量上下文。

env 未设时本模块不会改变任何上游行为：spec/manager 只在
`VLLM_EVICT_SPEC=streamingllm` 时由 patch 注入与注册。

精确命名供 Task 3（mask）/后续评测依赖，勿改名。
"""
from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.kv_cache_spec_registry import (
    KVCacheSpecRegistry,
    register_kv_cache_spec,
)

from evict_spec import StreamingLLMSpec


def skipped_block_range(
    processed_tokens: int,
    sink_blocks: int,
    window_blocks: int,
    total_blocks: int,
    block_size: int = 16,
) -> range:
    """返回应被释放的中间块索引区间 `[sink_blocks, keep_from)`。

    - 开头 `sink_blocks` 个块（sink 段）**永不**进入区间；
    - 末尾 `window_blocks` 个块（最近窗口）也保留，故上界为
      `max(sink_blocks, processed_blocks - window_blocks)`；
    - 当已处理块数不足 `sink_blocks + window_blocks` 时返回空区间（不驱逐）。

    上界再用 `total_blocks` 封顶，避免对尚未分配的块做释放。
    """
    processed_blocks = cdiv(processed_tokens, block_size)
    start = min(sink_blocks, total_blocks)
    keep_from = max(sink_blocks, processed_blocks - window_blocks)
    stop = min(keep_from, total_blocks)
    if stop <= start:
        return range(start, start)  # 空区间，但 start 仍落在 sink 边界
    return range(start, stop)


def admission_blocks(
    sink_blocks: int,
    window_blocks: int,
    max_in_flight_tokens: int,
    block_size: int = 16,
) -> int:
    """每请求 admission 上界（块数）= sink + window + 在途 + 1（对齐）。

    与 `StreamingLLMSpec.max_admission_blocks_per_request` 保持同一公式；
    远小于全量 `max_model_len / block_size`（16K/16=1024）。
    """
    return (
        sink_blocks
        + window_blocks
        + cdiv(max_in_flight_tokens, block_size)
        + 1  # 窗口可能不从块边界开始，多留一块对齐
    )


class StreamingLLMSManager(FullAttentionManager):
    """StreamingLLM 的 manager：释放中间块、保留 sink + 最近窗口。

    继承 `FullAttentionManager` 的默认分配/缓存行为，只 override 驱逐相关方法。
    """

    def __init__(self, kv_cache_spec: StreamingLLMSpec, *args, **kwargs) -> None:
        super().__init__(kv_cache_spec, *args, **kwargs)
        self.sink_len = kv_cache_spec.sink_len
        self.window_size = kv_cache_spec.window_size
        bs = self.block_size
        self.sink_blocks = self.sink_len // bs
        self.window_blocks = self.window_size // bs

        # 运行时 admission cap 与启动期 pool sizer 同源；尽量取当前 config 的
        # max_in_flight_tokens，取不到（如单测）时退化为 0。
        max_in_flight_tokens = 0
        try:
            from vllm.config import get_current_vllm_config_or_none

            cfg = get_current_vllm_config_or_none()
            if cfg is not None:
                max_in_flight_tokens = cfg.max_in_flight_tokens
        except Exception:
            pass
        self.max_admission_blocks_per_request = admission_blocks(
            self.sink_blocks, self.window_blocks, max_in_flight_tokens, bs
        )

    def get_num_skipped_tokens(self, num_computed_tokens: int) -> int:
        """中间区（sink+window 之外）的 token 数；超短序列返回 0。

        注意：上游基类把 skipped token 当作「前缀」，而 StreamingLLM 跳的是
        中间段。prefix caching 关闭（研究协议要求）时相关前缀语义路径不会被
        触发；真正的可见性由 Task 3 的 mask 决定。
        """
        return max(0, num_computed_tokens - self.sink_len - self.window_size)

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        """释放 `[sink_blocks, keep_from)` 中间块（保留 sink + 最近窗口）。"""
        del num_prompt_tokens
        if request_id not in self.req_to_blocks:
            return
        blocks = self.req_to_blocks[request_id]
        r = skipped_block_range(
            processed_computed_tokens,
            self.sink_blocks,
            self.window_blocks,
            len(blocks),
            self.block_size,
        )
        if len(r) > 0:
            self._remove_blocks_in_range(request_id, r.start, r.stop)


def ensure_manager_registered() -> None:
    """把 `StreamingLLMSpec` 映射到 `StreamingLLMSManager`（幂等）。

    先调用 `_ensure_registered()` 让内置 spec 完成注册——否则本 spec 抢先写入
    注册表会让上游的 `_ensure_registered()` 误判「已注册」而跳过内置注册，
    导致 `FullAttentionSpec` 找不到 manager。

    用 decorator 的函数式调用（效果等同 `@register_kv_cache_spec(...)`），避免
    `evict_spec` ↔ `evict_manager` 的循环 import。重复注册同一映射是合法的
    （`KVCacheSpecRegistry.register` 对相同登记直接放行），故天然幂等。
    """
    try:
        from vllm.config import get_current_vllm_config_or_none

        cfg = get_current_vllm_config_or_none()
    except Exception:
        cfg = None
    KVCacheSpecRegistry._ensure_registered(cfg)
    register_kv_cache_spec(
        manager_class=StreamingLLMSManager,
        uniform_type_base_spec=FullAttentionSpec,
    )(StreamingLLMSpec)


# 模块被 patch 注入 import 时即完成注册（env 关闭时本模块根本不会被导入）。
ensure_manager_registered()
