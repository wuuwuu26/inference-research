#!/usr/bin/env python
"""fp8 scale 时序诊断：在「写入边界」和「读取边界」同时插桩取证。

疑点（2026-11-18）：静态标定 scale 注入在 `process_weights_after_loading`，
但 FlashInfer backend 的 `bmm1_scale/bmm2_scale` 是 forward 内懒初始化的。
若 backend 在注入前就锁定为 1.0，则「写入用标定 scale、读取用 1.0」，
这正是「标定只值 2×」的可能真凶。

本脚本不修改 vLLM 源码，只 monkey-patch 两个类的 forward，记录：
  - 读取边界（FlashInferImpl.forward）：第一次 forward 时 layer 的 scale 值、
    以及 backend 算出的 bmm1_scale/bmm2_scale；
  - 写入边界（reshape_and_cache_flash via do_kv_cache_update）：写入用的
    layer._k_scale/_v_scale。
对比两者是否一致 → 判定疑点成立与否。

需要 VLLM_ENABLE_V1_MULTIPROCESSING=0 让 patch 在引擎进程生效。

用法：
  VLLM_KV_SCALE_JSON=... python -u scripts/diag_fp8_scale.py \
      --model ... --kv-cache-dtype fp8_e4m3 --attention-backend FLASHINFER
"""
import os

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import argparse

from bench_core import build_engine_kwargs

# 每个 (layer_name, kind) 只记录第一次，避免刷屏
_SEEN = {}


def _log_once(key, msg):
    if key in _SEEN:
        return
    _SEEN[key] = True
    print(f"[FP8-DIAG] {msg}", flush=True)


def install_probes():
    from vllm.v1.attention.backends.flashinfer import FlashInferImpl

    # ---- 读取边界：FlashInfer forward 懒初始化 bmm1/bmm2 -------------------
    orig_fwd = FlashInferImpl.forward

    def traced_forward(self, layer, query, key, value, kv_cache, attn_metadata,
                       output, *args, **kwargs):
        name = getattr(layer, "layer_name", "?")
        is_real = attn_metadata is not None
        phase = "REAL" if is_real else "prof"
        # profile 阶段也记一下（证明注入早于一切 forward）
        _log_once(
            (f"{phase}_pre", name),
            f"{name} READ-{phase}-pre : _k_scale_float="
            f"{getattr(layer, '_k_scale_float', None)} "
            f"_v_scale_float={getattr(layer, '_v_scale_float', None)} "
            f"bmm1(before)={self.bmm1_scale} bmm2(before)={self.bmm2_scale}",
        )
        result = orig_fwd(self, layer, query, key, value, kv_cache, attn_metadata,
                          output, *args, **kwargs)
        # 真实 forward 才记录 bmm 最终值（懒初始化只发生在这里）
        if is_real:
            _log_once(
                ("REAL_post", name),
                f"{name} READ-REAL-post: bmm1_scale={self.bmm1_scale} "
                f"bmm2_scale={self.bmm2_scale} "
                f"(layer0 expect bmm1=(1/sqrt128)*0.3848="
                f"{0.088388*0.384766:.5g}, bmm2=0.00657)",
            )
        return result

    FlashInferImpl.forward = traced_forward

    # ---- 写入边界：do_kv_cache_update 用的 layer._k_scale/_v_scale ----------
    orig_update = FlashInferImpl.do_kv_cache_update

    def traced_update(self, layer, key, value, kv_cache, slot_mapping):
        name = getattr(layer, "layer_name", "?")
        _log_once(
            ("write", name),
            f"{name} WRITE   : _k_scale(dev)={float(layer._k_scale)} "
            f"_v_scale(dev)={float(layer._v_scale)} "
            f"cache_dtype={self.cache_dtype}",
        )
        return orig_update(self, layer, key, value, kv_cache, slot_mapping)

    FlashInferImpl.do_kv_cache_update = traced_update
    print("[FP8-DIAG] probes installed on FlashInferImpl.forward / "
          "do_kv_cache_update", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kv-cache-dtype", default="fp8_e4m3")
    ap.add_argument("--attention-backend", default="FLASHINFER")
    ap.add_argument("--max-num-batched-tokens", type=int, default=256)
    ap.add_argument("--kv-cache-memory-bytes", type=int, default=67108864)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.72)
    ap.add_argument("--seqlen", type=int, default=256)
    args = ap.parse_args()

    install_probes()

    from vllm import LLM, SamplingParams

    llm = LLM(**build_engine_kwargs(
        model=args.model, dtype="float16", seed=0,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.seqlen + 8, enforce_eager=True,
        trust_remote_code=True, kv_cache_dtype=args.kv_cache_dtype,
        attention_backend=args.attention_backend,
        max_num_batched_tokens=args.max_num_batched_tokens,
        kv_cache_memory_bytes=args.kv_cache_memory_bytes,
    ))
    print("[FP8-DIAG] engine built; running 1 short prompt...", flush=True)
    sp = SamplingParams(max_tokens=2, temperature=0.0, seed=0)
    llm.generate([{"prompt_token_ids": list(range(1, args.seqlen + 1))}], sp)
    print("[FP8-DIAG] done", flush=True)


if __name__ == "__main__":
    main()
