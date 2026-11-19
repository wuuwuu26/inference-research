#!/usr/bin/env python
"""Task 3：直接验证注入到 TritonAttentionMetadataBuilder.build() 的 mask hook
逻辑——给定 (sink_len, window_size)，是否正确写入 attn_metadata 的 rswa 字段。

不依赖完整引擎，用最小 mock 复现注入代码块本身（从 patch 常量 exec），
确认 StreamingLLM 语义落到 metadata 上：
  rswa_prefix_lens = sink_len（每请求）
  rswa_window = window_size
env 关闭 / 普通 spec → 不写字段。
"""
import os
import textwrap

import patch_evict_spec as p


class _Meta:
    pass


class _Builder:
    device = "cpu"

    def __init__(self, spec):
        self.kv_cache_spec = spec
        self._evict_persistent_prefix_lens = None


class _Spec:
    def __init__(self, sink_len, window_size):
        self.sink_len = sink_len
        self.window_size = window_size


def _run_hook(builder, num_reqs, environ):
    """在隔离命名空间里 exec helper + build hook，返回 attn_metadata。"""
    ns = {"_evict_streamingllm_mask_params":
          _make_param_helper(environ)}
    meta = _Meta()
    ns["attn_metadata"] = meta
    ns["num_reqs"] = num_reqs
    ns["self"] = builder
    ns["_torch"] = _FakeTorch()
    # 注入块里 `import torch as _torch` 会被本地 ns 的 _torch 覆盖（exec 的
    # import 不会用 ns，但块里也引用了外层 _torch 变量——用 exec globals 提供）
    code = p.MASK_HELPER.replace("import torch as _torch", "pass")
    exec(textwrap.dedent(code), ns)
    return meta


def _make_param_helper(environ):
    def f(spec):
        if environ.get("VLLM_EVICT_SPEC", "") != "streamingllm":
            return (None, None)
        s = getattr(spec, "sink_len", None)
        w = getattr(spec, "window_size", None)
        if s is None or w is None:
            return (None, None)
        return (int(s), int(w))
    return f


class _FakeTensor:
    def __init__(self, n):
        self.shape = (n,)
        self.vals = [None] * n

    def __getitem__(self, sl):
        return self

    def fill_(self, v):
        self.vals = [v] * len(self.vals)
        return self


class _FakeTorch:
    int32 = "int32"

    def full(self, shape, value, dtype, device):
        return _FakeTensor(shape[0])


def test_hook_writes_sink_window_into_metadata():
    env = {"VLLM_EVICT_SPEC": "streamingllm"}
    b = _Builder(_Spec(32, 256))
    meta = _run_hook(b, num_reqs=4, environ=env)
    assert meta.rswa_prefix_lens.vals == [32] * 4
    assert meta.rswa_window == 256


def test_hook_env_off_does_not_touch_metadata():
    b = _Builder(_Spec(32, 256))
    meta = _run_hook(b, num_reqs=4, environ={})
    assert not hasattr(meta, "rswa_prefix_lens")
    assert not hasattr(meta, "rswa_window")


def test_hook_plain_spec_does_not_touch_metadata():
    env = {"VLLM_EVICT_SPEC": "streamingllm"}
    b = _Builder(object())  # 无 sink_len/window_size
    meta = _run_hook(b, num_reqs=2, environ=env)
    assert not hasattr(meta, "rswa_prefix_lens")
