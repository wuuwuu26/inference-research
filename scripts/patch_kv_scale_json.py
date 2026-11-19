#!/usr/bin/env python
"""幂等 patch：让 vLLM 从 `$VLLM_KV_SCALE_JSON` 读取逐层静态 KV scale。

根因：vLLM 0.33 移除了 `--calculate-kv-scales`，而 Qwen2.5-AWQ 检查点不带
k_scale/v_scale。AWQ 不是「KV 量化 checkpoint」（`BaseKVCacheMethod` 不会被
创建），所以 `--kv-cache-dtype fp8_e4m3` 的 scale 永远停在 1.0——实测 PPL 286
vs float16 7.82，日志只有一句泛泛的「may cause accuracy drop」。

注入点（第一版踩过的坑）：不能改 `kv_cache.py` 的「检查点无 scale」分支，
那条分支只对 modelopt/compressed-tensors 这类声明了 KV 量化的 checkpoint 生效，
AWQ + CLI fp8 KV 根本走不到（改完 PPL 一位不差，就是最直接的证据）。
真正的重置点是 `Attention.process_weights_after_loading`：权重加载完后
`set_default_quant_scales(self, register_buffer=False)` 把 k/v scale 刷回 1.0。
在那里挂 `_apply_kv_scale_json(self)` 即可，且 `self.layer_name` 与标定脚本
写入 JSON 的键完全一致。

行为：
  - 未设 `VLLM_KV_SCALE_JSON`：无任何操作，与上游逐位一致；
  - 设了：按层写入 `_k_scale/_v_scale`（device buffer，Triton 用）、
    `_k_scale_float/_v_scale_float`（host float，FlashInfer 用）、
    `_k_scale_cpu/_v_scale_cpu`（CPU buffer，AITER 用）。

保留 `.kvscale_bak` 备份，`--revert` 回滚；重复运行检测 marker 后跳过。

用法：
  python scripts/patch_kv_scale_json.py            # 应用
  python scripts/patch_kv_scale_json.py --revert   # 回滚
"""
import os
import shutil
import sys

VLLM_ATTENTION = os.path.expanduser(
    "~/miniconda3/envs/infer/lib/python3.12/site-packages/"
    "vllm/model_executor/layers/attention/attention.py"
)
MARKER = "# [KV_SCALE_JSON_PATCH]"
BAK_SUFFIX = ".kvscale_bak"

# 旧版 patch（kv_cache.py）——应用过就顺手回滚，避免留下死代码。
LEGACY_KV_CACHE = os.path.expanduser(
    "~/miniconda3/envs/infer/lib/python3.12/site-packages/"
    "vllm/model_executor/layers/quantization/kv_cache.py"
)
LEGACY_MARKER = "# [KV_SCALE_JSON_PATCH]"

HELPER = '''# [KV_SCALE_JSON_PATCH] begin
_KV_SCALE_JSON_CACHE: dict = {}


def _kv_scale_json_lookup(layer_name):
    """读 $VLLM_KV_SCALE_JSON 里这一层的 (k_scale, v_scale)；未配置返回 None。"""
    import json
    import os

    path = os.environ.get("VLLM_KV_SCALE_JSON")
    if not path:
        return None
    if path not in _KV_SCALE_JSON_CACHE:
        with open(path, encoding="utf-8") as f:
            _KV_SCALE_JSON_CACHE[path] = json.load(f).get("layers", {})
    entry = _KV_SCALE_JSON_CACHE[path].get(layer_name or "")
    if not entry:
        return None
    return float(entry["k_scale"]), float(entry["v_scale"])


def _apply_kv_scale_json(layer):
    """把 scripts/calibrate_kv_scale.py 的静态标定 scale 写进 attention 层。

    vLLM 0.33 移除了 --calculate-kv-scales，AWQ 检查点又没有 k/v_scale，
    于是 fp8 KV 会静默以 scale=1.0 运行。未设 VLLM_KV_SCALE_JSON 时本函数
    直接返回，行为与上游逐位一致。
    """
    scales = _kv_scale_json_lookup(getattr(layer, "layer_name", None))
    if scales is None:
        return
    k_scale, v_scale = scales
    layer._k_scale.fill_(k_scale)            # Triton per-tensor 读这个
    layer._v_scale.fill_(v_scale)
    layer._k_scale_float = k_scale           # FlashInfer 读 host float
    layer._v_scale_float = v_scale
    layer._k_scale_cpu.fill_(k_scale)        # AITER/CPU 侧
    layer._v_scale_cpu.fill_(v_scale)
    logger.info_once(
        "KV scale injected from VLLM_KV_SCALE_JSON (first layer %s: "
        "k=%.6g v=%.6g)",
        layer.layer_name,
        k_scale,
        v_scale,
    )
# [KV_SCALE_JSON_PATCH] end


'''

ANCHOR = "def _init_kv_cache_quant(\n"

OLD_BRANCH = """        if not should_load_quant_weights(quant_method):
            set_default_quant_scales(self, register_buffer=False)
"""

NEW_BRANCH = """        if not should_load_quant_weights(quant_method):
            set_default_quant_scales(self, register_buffer=False)
            # [KV_SCALE_JSON_PATCH] 静态标定 scale（未设环境变量时无操作）
            _apply_kv_scale_json(self)
"""


def revert_legacy():
    bak = LEGACY_KV_CACHE + BAK_SUFFIX
    try:
        with open(LEGACY_KV_CACHE, encoding="utf-8") as f:
            src = f.read()
    except FileNotFoundError:
        return
    if LEGACY_MARKER in src and os.path.exists(bak):
        shutil.move(bak, LEGACY_KV_CACHE)
        print(f"reverted legacy patch: {LEGACY_KV_CACHE}")


def apply(path=VLLM_ATTENTION):
    with open(path, encoding="utf-8") as f:
        src = f.read()
    if MARKER in src:
        print(f"already patched: {path}")
        return 0
    if ANCHOR not in src:
        print(f"anchor not found in {path}", file=sys.stderr)
        return 1
    if OLD_BRANCH not in src:
        print("target branch not found (vLLM 版本变了？)", file=sys.stderr)
        return 1
    shutil.copy2(path, path + BAK_SUFFIX)
    out = src.replace(ANCHOR, HELPER + ANCHOR, 1)
    out = out.replace(OLD_BRANCH, NEW_BRANCH, 1)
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
    if "--revert" in sys.argv:
        return revert()
    revert_legacy()
    return apply()


if __name__ == "__main__":
    sys.exit(main())
