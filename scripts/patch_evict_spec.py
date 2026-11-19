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
  python scripts/patch_evict_spec.py
  python scripts/patch_evict_spec.py --revert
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


def main():
    return revert() if "--revert" in sys.argv else apply()


if __name__ == "__main__":
    sys.exit(main())
