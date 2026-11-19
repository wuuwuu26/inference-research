#!/usr/bin/env python
"""幂等 patch：让 `Attention.get_kv_cache_spec` 产出自定义 StreamingLLMSpec（env 门控）。

根因/动机：vLLM 0.33 的 Qwen2Attention 无条件产出 FullAttentionSpec / SlidingWindowSpec，
没有 env/CLI 钩子能让模型层产出自定义 KV spec（见 spec 的 builder check 地基事实）。
研究路线 A′ 需要模型层在 env 打开时产出 `StreamingLLMSpec(sink_len, window_size)`，
供后续 Task 2 的自定义 manager + mask 接管驱逐。

做法：把上游 `Attention.get_kv_cache_spec` 整体改名为 `_evict_original_get_kv_cache_spec`
（**原函数体一字不改**），再新增一个同名 `get_kv_cache_spec` 包裹层：

    spec = self._evict_original_get_kv_cache_spec(vllm_config)
    return _evict_wrap_spec(self, spec)      # 从 scripts/evict_spec 导入

`_evict_wrap_spec` 读 `VLLM_EVICT_SPEC`：
  - 未设 / 值 != "streamingllm"：原样返回上游 spec（identity），**与上游逐位一致**；
  - 值 == "streamingllm"：产出 `StreamingLLMSpec`，sink/window 从 env 读。

这样所有 return 分支（None / SlidingWindowSpec / FullAttentionSpec）统一被门控，
避免逐分支替换多段多行代码带来的脆弱性。

保留 `attention.py.evict_bak` 备份，`--revert` 回滚；重复运行检测 marker 跳过。
注意：本脚本**只在运行时（main→apply）改 site-packages**，写脚本/导入时绝不改动。

用法：
  python scripts/patch_evict_spec.py             # 应用全部（spec + mask，幂等）
  python scripts/patch_evict_spec.py --revert    # 回滚全部
  python scripts/patch_evict_spec.py --apply-mask / --revert-mask   # 仅 mask
  python scripts/patch_evict_spec.py --revert-spec                   # 仅 spec
"""
import os
import shutil
import sys

VLLM_ATTENTION = os.path.expanduser(
    "~/miniconda3/envs/infer/lib/python3.12/site-packages/"
    "vllm/model_executor/layers/attention/attention.py"
)
MARKER = "# [EVICT_SPEC_PATCH]"
BAK_SUFFIX = ".evict_bak"

# --- Task 3: StreamingLLM sink+window mask patch on TRITON_ATTN -------------
# vLLM 0.33 的 TRITON_ATTN 已内建 RSWA mask（USE_R_SWA 分支）：
#   seq_mask = causal AND (kv < prefix_len OR (q - kv) < window)
# 这与 StreamingLLM「开头 sink 段 + 最近 window 可见、中间不可见」完全同构，
# 只是上游 prefix_len 来自 model_config.rswa_window + 每请求 prompt 长度。
# 因此无需改 kernel：在 metadata builder 里把 rswa_prefix_lens 设为 sink_len、
# rswa_window 设为 window_size 即可复用该 kernel mask（forward() 已经把这两个
# metadata 字段透传给 unified_attention，无需触碰）。
VLLM_TRITON = os.path.expanduser(
    "~/miniconda3/envs/infer/lib/python3.12/site-packages/"
    "vllm/v1/attention/backends/triton_attn.py"
)
MASK_MARKER = "# [EVICT_MASK_PATCH]"
MASK_BAK_SUFFIX = ".evict_mask_bak"

# ---------------------------------------------------------------------------
# Task 3 mask: 注入到 TritonAttentionMetadataBuilder.build() 的钩子。
# 必须放在 build() 末尾（return attn_metadata 之前），且用独立 marker 与独立
# .evict_mask_bak，与 spec patch 互不干扰、可独立 revert。
# 逻辑：从 builder.kv_cache_spec 提取 (sink_len, window_size)（env 门控），
# 若有效则分配 persistent buffer 把每请求 prefix 全填 sink_len，并设置
# attn_metadata.rswa_window = window_size。kernel 的 USE_R_SWA 分支据此产出
# causal AND (kv < sink_len OR (q - kv) < window_size)，正是 StreamingLLM mask。
# env 关闭 / spec 无 sink/window → 不写入任何字段，逐位一致。
MASK_HELPER = '''        # [EVICT_MASK_PATCH] begin
        _evict_sink, _evict_window = _evict_streamingllm_mask_params(self.kv_cache_spec)
        if _evict_sink is not None:
            import torch as _torch
            if (self._evict_persistent_prefix_lens is None
                    or self._evict_persistent_prefix_lens.shape[0] < num_reqs):
                self._evict_persistent_prefix_lens = _torch.full(
                    (num_reqs,), int(_evict_sink), dtype=_torch.int32,
                    device=self.device,
                )
            _pl = self._evict_persistent_prefix_lens[:num_reqs]
            _pl.fill_(int(_evict_sink))
            attn_metadata.rswa_prefix_lens = _pl
            attn_metadata.rswa_window = int(_evict_window)
        # [EVICT_MASK_PATCH] end
'''

# builder __init__ 里初始化 persistent buffer 的属性（在 rswa_window 赋值后插入）
MASK_INIT_ANCHOR = (
    "        self.rswa_window = model_config.rswa_window\n"
)
MASK_INIT = (
    "        self.rswa_window = model_config.rswa_window\n"
    "        # [EVICT_MASK_PATCH] StreamingLLM sink mask 的 persistent buffer\n"
    "        self._evict_persistent_prefix_lens = None\n"
)

# build() 末尾插入钩子（锚点为 build 内唯一的 return，后跟 update_draft_decode）
MASK_BUILD_ANCHOR = (
    "\n"
    "        return attn_metadata\n"
    "\n"
    "    def update_draft_decode_metadata(self, _metadata: TritonAttentionMetadata) -> None:\n"
)
MASK_BUILD = (
    "\n" + MASK_HELPER +
    "        return attn_metadata\n"
    "\n"
    "    def update_draft_decode_metadata(self, _metadata: TritonAttentionMetadata) -> None:\n"
)

# helper：模块级函数，放在 logger 定义之后（triton_attn.py 里 logger 唯一）
MASK_FUNC_ANCHOR = "logger = init_logger(__name__)\n"
MASK_FUNC = '''logger = init_logger(__name__)

# [EVICT_MASK_PATCH] 从 spec + env 提取 StreamingLLM mask 参数
def _evict_streamingllm_mask_params(spec):
    import os as _os
    if _os.environ.get("VLLM_EVICT_SPEC", "") != "streamingllm":
        return (None, None)
    sink_len = getattr(spec, "sink_len", None)
    window_size = getattr(spec, "window_size", None)
    if sink_len is None or window_size is None:
        return (None, None)
    return (int(sink_len), int(window_size))
'''

# 模块级 helper：延迟到 env 打开时才 import evict_spec——env 关闭时连 import
# 都不发生，彻底保证与上游逐位一致（无额外依赖、无副作用）。
# runtime 兜底：若 scripts/ 不在 sys.path（例如 EngineCore 子进程未继承 PYTHONPATH），
# 追加已知路径后重试，保证 env 打开时在任何启动方式下都能 import。
HELPER = '''# [EVICT_SPEC_PATCH] begin
def _evict_wrap_spec(layer, spec):
    import os as _os
    import sys as _sys
    if _os.environ.get("VLLM_EVICT_SPEC", "") != "streamingllm":
        return spec
    try:
        from evict_spec import _evict_wrap_spec as _f
        from evict_manager import ensure_manager_registered as _reg
    except ImportError:
        _scripts = _os.path.expanduser("~/inference-research/scripts")
        if _scripts not in _sys.path:
            _sys.path.insert(0, _scripts)
        from evict_spec import _evict_wrap_spec as _f
        from evict_manager import ensure_manager_registered as _reg
    _reg()  # 注册 StreamingLLMSpec -> StreamingLLMSManager（幂等）
    return _f(layer, spec)
# [EVICT_SPEC_PATCH] end

'''

# 锚点 1：在 logger 定义后插入 helper（该行在 attention.py 中唯一）。
ANCHOR_LOGGER = "logger = init_logger(__name__)\n"

# 锚点 2：把 get_kv_cache_spec 改名为原函数，并在其位置插入包裹层。
OLD_METHOD = (
    "    def get_kv_cache_spec(self, vllm_config: VllmConfig) "
    "-> KVCacheSpec | None:\n"
    "        # Block size may get updated after model loading, refresh it\n"
)
NEW_METHOD = (
    "    def get_kv_cache_spec(self, vllm_config: VllmConfig) "
    "-> KVCacheSpec | None:\n"
    "        # [EVICT_SPEC_PATCH] env 门控：未设 VLLM_EVICT_SPEC 时与上游逐位一致\n"
    "        spec = self._evict_original_get_kv_cache_spec(vllm_config)\n"
    "        return _evict_wrap_spec(self, spec)\n"
    "\n"
    "    def _evict_original_get_kv_cache_spec(self, vllm_config: VllmConfig) "
    "-> KVCacheSpec | None:\n"
    "        # Block size may get updated after model loading, refresh it\n"
)


def apply(path=VLLM_ATTENTION):
    with open(path, encoding="utf-8") as f:
        src = f.read()
    if MARKER in src:
        print(f"already patched: {path}")
        return 0
    if ANCHOR_LOGGER not in src:
        print(f"logger anchor not found in {path} (vLLM 版本变了？)", file=sys.stderr)
        return 1
    if OLD_METHOD not in src:
        print(f"get_kv_cache_spec anchor not found in {path} (vLLM 版本变了？)",
              file=sys.stderr)
        return 1
    shutil.copy2(path, path + BAK_SUFFIX)
    out = src.replace(ANCHOR_LOGGER, ANCHOR_LOGGER + "\n" + HELPER, 1)
    out = out.replace(OLD_METHOD, NEW_METHOD, 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(out)
    print(f"patched: {path}\nbackup: {path}{BAK_SUFFIX}")
    return 0


def revert(path=VLLM_ATTENTION):
    bak = path + BAK_SUFFIX
    if not os.path.exists(bak):
        print(f"no backup to revert: {bak}", file=sys.stderr)
        return 1
    shutil.move(bak, path)
    print(f"reverted: {path}")
    return 0


def apply_mask(path=VLLM_TRITON):
    """幂等 patch TRITON_ATTN metadata builder，接入 StreamingLLM sink+window mask。"""
    with open(path, encoding="utf-8") as f:
        src = f.read()
    if MASK_MARKER in src:
        print(f"mask already patched: {path}")
        return 0
    for name, anchor in (
        ("logger", MASK_FUNC_ANCHOR),
        ("init", MASK_INIT_ANCHOR),
        ("build-return", MASK_BUILD_ANCHOR),
    ):
        if anchor not in src:
            print(f"mask anchor '{name}' not found in {path} (vLLM 版本变了？)",
                  file=sys.stderr)
            return 1
    shutil.copy2(path, path + MASK_BAK_SUFFIX)
    out = src.replace(MASK_FUNC_ANCHOR, MASK_FUNC, 1)
    out = out.replace(MASK_INIT_ANCHOR, MASK_INIT, 1)
    out = out.replace(MASK_BUILD_ANCHOR, MASK_BUILD, 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(out)
    print(f"mask patched: {path}\nbackup: {path}{MASK_BAK_SUFFIX}")
    return 0


def revert_mask(path=VLLM_TRITON):
    bak = path + MASK_BAK_SUFFIX
    if not os.path.exists(bak):
        print(f"no mask backup to revert: {bak}", file=sys.stderr)
        return 1
    shutil.move(bak, path)
    print(f"mask reverted: {path}")
    return 0


def main():
    args = sys.argv[1:]
    if "--revert" in args:
        rc = revert()
        rc |= revert_mask()
        return rc
    if "--revert-spec" in args:
        return revert()
    if "--revert-mask" in args:
        return revert_mask()
    if "--apply-mask" in args:
        return apply_mask()
    rc = apply()
    rc |= apply_mask()
    return rc


if __name__ == "__main__":
    sys.exit(main())
