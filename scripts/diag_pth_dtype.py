#!/usr/bin/env python
"""per-token-head attention 路径 dtype/scale 取证（Phase 1，不急着改）。

背景矛盾：`_cast_kv_tile` mode3 返回 `data.to(Q.dtype)`。本实验 Q=fp16，
按代码 V 应是 fp16，那么「fp8 次正规下溢 + 缺 p_scale 保护」的根因分析就不成立
（p_scale 只在 V.dtype 是 fp8 时生效）。此前分析疑似错误，本脚本直接插桩取证：

  1. monkey-patch triton_attn 的 forward，打印 query/key_cache/value_cache 的 dtype、
     kv_quant_mode、scale cache dtype；
  2. 对比 fp8_per_token_head 与 int8_per_token_head 两条路径。

需要 VLLM_ENABLE_V1_MULTIPROCESSING=0。

用法：
  python -u scripts/diag_pth_dtype.py --kv-cache-dtype fp8_per_token_head --model ...
"""
import os

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import argparse

from bench_core import build_engine_kwargs

_SEEN = set()


def install():
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

    orig = TritonAttentionImpl.forward

    def traced(self, layer, query, key, value, kv_cache, attn_metadata, output,
               *args, **kwargs):
        name = getattr(layer, "layer_name", "?")
        if name not in _SEEN and getattr(attn_metadata, "num_actual_tokens", 1) > 0:
            _SEEN.add(name)
            print(
                f"[PTH-DIAG] {name}\n"
                f"  query.dtype={query.dtype}  key_cache(dtype of kv_cache)={kv_cache.dtype}\n"
                f"  kv_quant_mode={self._kv_quant_mode}  is_pth={self._is_per_token_head_quant}\n"
                f"  fp8_dtype={self.fp8_dtype}  scale={self.scale}\n"
                f"  k_scale(dev)={float(layer._k_scale)} v_scale(dev)={float(layer._v_scale)}",
                flush=True,
            )
        return orig(self, layer, query, key, value, kv_cache, attn_metadata, output,
                    *args, **kwargs)

    TritonAttentionImpl.forward = traced
    print("[PTH-DIAG] probe installed", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kv-cache-dtype", default="fp8_per_token_head")
    ap.add_argument("--seqlen", type=int, default=128)
    args = ap.parse_args()
    install()
    from vllm import LLM, SamplingParams
    llm = LLM(**build_engine_kwargs(
        model=args.model, dtype="float16", seed=0,
        gpu_memory_utilization=0.72, max_model_len=args.seqlen + 8,
        enforce_eager=True, trust_remote_code=True,
        kv_cache_dtype=args.kv_cache_dtype, attention_backend="TRITON_ATTN",
        max_num_batched_tokens=256, kv_cache_memory_bytes=67108864,
    ))
    sp = SamplingParams(max_tokens=2, temperature=0.0, seed=0)
    llm.generate([{"prompt_token_ids": list(range(1, args.seqlen + 1))}], sp)
    print("[PTH-DIAG] done", flush=True)


if __name__ == "__main__":
    main()
