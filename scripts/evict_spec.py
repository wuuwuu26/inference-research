#!/usr/bin/env python
"""自定义 `StreamingLLMSpec` + env 门控（Task 1）。

研究目标（见 docs/superpowers/specs/2026-11-19-kv-eviction-pareto-design.md）：
在 8GB 卡上用 int8 KV + 驱逐策略（StreamingLLM）服务超过物理 KV 池的上下文。
vLLM 0.33 的 Qwen2Attention 无条件产出 FullAttentionSpec，没有 env/CLI 钩子，
因此需要模型层 patch（见 patch_evict_spec.py）让 attention 层在 env 打开时
产出本模块定义的 `StreamingLLMSpec(sink_len, window_size)`。

env 门控（未设时与上游逐位一致，这是整条研究链的零影响保证）：
  - `VLLM_EVICT_SPEC != "streamingllm"`（含未设）：`make_streamingllm_spec` 原样
    返回传入的 base spec（identity），patch 后的 attention 行为与上游完全相同；
  - `VLLM_EVICT_SPEC == "streamingllm"`：产出 `StreamingLLMSpec`。

`VLLM_EVICT_SINK_LEN` / `VLLM_EVICT_WINDOW` 供 patch 侧读取 sink/window 的
默认整数值（必须是 block_size 整数倍；非整数倍在 spec 内向上取整）。

精确命名供后续 Task 2（自定义 manager）依赖，勿改名。
"""
import dataclasses
import os

from vllm.v1.kv_cache_interface import FullAttentionSpec

ENV_SPEC = "VLLM_EVICT_SPEC"
ENV_SINK_LEN = "VLLM_EVICT_SINK_LEN"
ENV_WINDOW = "VLLM_EVICT_WINDOW"
SPEC_VALUE = "streamingllm"

DEFAULT_SINK_LEN = 32
DEFAULT_WINDOW = 256


def _round_up_to_multiple(value: int, block_size: int) -> int:
    """把正整数向上取整到 block_size 的整数倍（设计文档地基事实 3）。"""
    if block_size <= 0:
        raise ValueError(f"block_size 必须为正，实际 {block_size}")
    return ((int(value) + block_size - 1) // block_size) * block_size


@dataclasses.dataclass(frozen=True, kw_only=True)
class StreamingLLMSpec(FullAttentionSpec):
    """StreamingLLM 驱逐策略的 KV cache spec。

    继承 `FullAttentionSpec` 的全部字段（head/dtype/quant 等），新增：
      - `sink_len`：始终保留的开头 sink token 数；
      - `window_size`：始终保留的最近窗口 token 数。

    两者都必须是 `block_size` 的整数倍；非整数倍在 `__post_init__` 中向上取整
    （frozen dataclass，用 `object.__setattr__` 写回）。
    """

    sink_len: int
    window_size: int

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(
            self, "sink_len", _round_up_to_multiple(self.sink_len, self.block_size)
        )
        object.__setattr__(
            self, "window_size", _round_up_to_multiple(self.window_size,
                                                       self.block_size)
        )


def _copy_base_fields(base_spec):
    """从 base spec 抽出 StreamingLLMSpec 能接受的 init 字段。

    关键：base 可能是 FullAttentionSpec 或 SlidingWindowSpec。两者字段集不同——
    `SlidingWindowSpec` 独有 `extra_retained_tokens`（见 vLLM kv_cache_interface.py），
    而 `StreamingLLMSpec` 继承 FullAttentionSpec、不接受该字段。若把 base 的全部
    init 字段原样塞进 `StreamingLLMSpec(**kwargs)`，env 打开时遇到 SlidingWindowSpec
    会抛 TypeError。故只复制目标类 init 字段集合的交集。

    用 `dataclasses.fields` 计算交集（而非硬编码白名单），兼容 vLLM 版本字段增减。
    """
    target_fields = {
        f.name for f in dataclasses.fields(StreamingLLMSpec) if f.init
    }
    return {
        f.name: getattr(base_spec, f.name)
        for f in dataclasses.fields(base_spec)
        if f.init and f.name in target_fields
    }


def make_streamingllm_spec(base_spec, sink_len: int, window_size: int):
    """按 env 门控决定是否把 base spec 换成 StreamingLLMSpec。

    未设 `VLLM_EVICT_SPEC` 或值 != "streamingllm"：原样返回 `base_spec`（identity），
    与上游逐位一致。否则返回新的 `StreamingLLMSpec`，继承 base 中目标类可接受的字段。

    `base_spec` 一般是 `FullAttentionSpec`，也可能是 `SlidingWindowSpec`（两者的
    公共字段被继承，SlidingWindowSpec 独有的 extra_retained_tokens 会被安全丢弃）；
    若传 None（encoder-only 层）则原样返回。
    """
    if base_spec is None:
        return base_spec
    if os.environ.get(ENV_SPEC, "") != SPEC_VALUE:
        return base_spec
    kwargs = _copy_base_fields(base_spec)
    kwargs["sink_len"] = sink_len
    kwargs["window_size"] = window_size
    return StreamingLLMSpec(**kwargs)


def _evict_wrap_spec(layer, spec):
    """patch 注入到 `Attention.get_kv_cache_spec` 的钩子。

    - `layer`：attention 层实例（保留签名，便于后续按 layer_name 做细粒度门控）。
    - `spec`：上游刚构造好的 KVCacheSpec / None。

    env 关闭时原样返回；打开时从 `VLLM_EVICT_SINK_LEN` / `VLLM_EVICT_WINDOW`
    读整数（缺省用 DEFAULT_*），再委托 `make_streamingllm_spec`。
    """
    del layer  # 当前不做按层过滤；保留参数以稳定 patch 调用签名
    if os.environ.get(ENV_SPEC, "") != SPEC_VALUE:
        return spec
    if spec is None:
        return spec
    sink_len = int(os.environ.get(ENV_SINK_LEN, str(DEFAULT_SINK_LEN)))
    window_size = int(os.environ.get(ENV_WINDOW, str(DEFAULT_WINDOW)))
    return make_streamingllm_spec(spec, sink_len, window_size)
