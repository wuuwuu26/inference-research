#!/usr/bin/env python
"""fp8 KV 质量探针：同一 prompt 下对比 float16 / fp8 KV 的实际生成文本。

为什么需要：7B 上 fp8_e4m3 KV 的 PPL 是 286（scale=1.0）/ 315（标定 scale），
但 kernel 级往返探针证明 KV 存储保真（rel_rms 2.6%，幅度比 1.0000）。
于是只剩两种可能：
  A) fp8 KV 的 attention 数学真的坏了 → 生成文本会是乱码；
  B) 只是 PPL 的 prompt_logprobs 度量路径在 fp8 KV 下不对 → 生成文本正常。
本探针用裸生成（不做 logprob）回答这个问题。

用法：
  python scripts/fp8_kv_quality_probe.py --kv-cache-dtype float16
  VLLM_KV_SCALE_JSON=runs/qwen7b_calib/kv_scale.json \
    python scripts/fp8_kv_quality_probe.py --kv-cache-dtype fp8_e4m3
"""
import os

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import argparse

from bench_core import build_engine_kwargs

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Q: What is the boiling point of water at sea level?\nA:",
    "Translate to Chinese: The quick brown fox jumps over the lazy dog.\n",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kv-cache-dtype", default="float16")
    ap.add_argument("--attention-backend", default=None)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    ap.add_argument("--max-num-batched-tokens", type=int, default=512)
    ap.add_argument("--kv-cache-memory-bytes", type=int, default=100663296)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    llm = LLM(
        **build_engine_kwargs(
            model=args.model,
            dtype="float16",
            seed=0,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=2048,
            enforce_eager=True,
            trust_remote_code=True,
            kv_cache_dtype=args.kv_cache_dtype,
            attention_backend=args.attention_backend,
            max_num_batched_tokens=args.max_num_batched_tokens,
            kv_cache_memory_bytes=args.kv_cache_memory_bytes,
        )
    )
    sp = SamplingParams(max_tokens=args.max_tokens, temperature=0.0, seed=0)
    outs = llm.generate(PROMPTS, sampling_params=sp)

    print(f"\n===== kv_cache_dtype={args.kv_cache_dtype} "
          f"backend={args.attention_backend or 'auto'} =====", flush=True)
    for out in outs:
        text = out.outputs[0].text.replace("\n", "\\n")
        print(f"\n[prompt] {out.prompt!r}\n[output] {text}", flush=True)


if __name__ == "__main__":
    main()
