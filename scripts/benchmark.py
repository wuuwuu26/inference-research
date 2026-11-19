#!/usr/bin/env python
"""可复用 benchmark —— 第 1 周「评测纪律」的核心交付物。

来源：被批准的设计文档 §6「评测纪律」+ §7「第一个实验」。
发论文成败在此：所有实验必须跑在同一协议上，产出可比的 Pareto 表。

测什么（设计文档 §6 固定项与指标）：
  · 延迟：TTFT（首 token，对应 prefill 瓶颈）、TPOT（每 token，对应 decode 瓶颈）
  · 效率：吞吐 tokens/s、峰值显存、KV Cache 占用
  · 精度：本脚本只跑性能；PPL/下游/长上下文精度见 accuracy.py（待补）
  · 归因：Nsight / torch profiler 的 kernel 时间分布（见 profile.sh，待补）

TTFT/TPOT 口径（审稿人第一刀，务必精确）：
  用 llm_engine.add_request() + step() 逐 token 拿时间戳（不猜、不用 elapsed/n_out）：
    TTFT = 首 token 时刻 - 请求起始
    TPOT = (末 token - 首 token) / (n_out - 1)     —— 不含 prefill
  纯口径计算在 bench_core.py（有单元测试），本文件只负责采集时间戳喂给它。

固定项（写进每条结果的 meta）：
  GPU/驱动/CUDA/库版本、模型、dtype、序列长度、batch、warmup、重复次数、随机种子。

用法：
  conda activate infer
  python scripts/benchmark.py --model facebook/opt-125m --seqlen 32 \
      --max-tokens 8 --batch 1 --repeat 2 --warmup 0 --enforce-eager \
      --out runs/smoke.json
  python scripts/benchmark.py --model Qwen/Qwen2.5-7B-Instruct \
      --seqlen 2048 --batch 1 --repeat 3 --warmup 1 --dtype float16 \
      --out runs/bench_qwen7b_s2048_b1.json
"""
import os
# 必须在 import vllm 之前：本机无系统 CUDA toolkit，关掉 flashinfer JIT sampler，
# 否则 vLLM 启动 profile_run 会因 nvcc 缺失报 "Engine core initialization failed"。
# 走 PyTorch-native sampler，对 KV Cache 研究无影响。conda activate.d 亦已固化。
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import argparse
import json
import platform
import subprocess
import time
from datetime import datetime, timezone

from bench_core import aggregate, stream_timings_to_metrics, build_engine_kwargs


def gpu_info():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap",
             "--format=csv,noheader"], text=True).strip()
        return out
    except Exception as e:
        return f"unavailable ({e})"


def gpu_used_gb():
    """从驱动层(NVML)读整卡已用显存 GB。

    vLLM 在 EngineCore 子进程分配显存，主进程 torch.cuda.max_memory_allocated()
    读到 0。NVML 看到整卡，故用「LLM 加载前/后的差值」得到 vLLM 占用
    （模型权重 + 预分配 KV cache），这才是 Pareto 显存轴要的数。
    """
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        used = pynvml.nvmlDeviceGetMemoryInfo(h).used / 1e9
        pynvml.nvmlShutdown()
        return used
    except Exception:
        return None


def make_prompt(tokenizer, seqlen):
    """造一段可复现、长度受控的 prompt（用 token id 精确截断到 seqlen）。"""
    base = "The quick brown fox jumps over the lazy dog. " * 200
    text = base * (seqlen // 200 + 1)
    ids = tokenizer(text, return_tensors="pt").input_ids[0][:seqlen]
    return ids.tolist(), tokenizer.decode(ids)


def measure_stream(llm, prompt_ids, max_tokens, batch=1, mem_baseline_gb=None):
    """单次请求（可 batch）：用 add_request + step 逐 token 计时。

    返回 dict：
      per_request: 每个 request 一份指标（ttft_s/tpot_ms/throughput_tok_s/...）
      mem_delta_gb: 相对 mem_baseline 的整卡显存增量（= vLLM 权重+KV 常驻占用）
      kv_cache_gb: 待接入（第 4–5 周改 KVCacheManager 时取真实占用，不编造）
    """
    from vllm import SamplingParams

    eng = llm.llm_engine
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)

    t0 = time.perf_counter()
    times = {f"req-{i}": [] for i in range(batch)}
    for i in range(batch):
        # TokensPrompt：直接喂 token id，避免 vLLM 内部二次 tokenize 改变 seqlen
        eng.add_request(f"req-{i}", {"prompt_token_ids": list(prompt_ids)}, sp)

    while eng.has_unfinished_requests():
        now = time.perf_counter()
        for out in eng.step():
            rid = out.request_id
            if rid in times:
                times[rid].append(now)  # 每个 step 产出一个 token（probe 已验证）

    used_now = gpu_used_gb()
    mem_delta = (used_now - mem_baseline_gb) if (used_now is not None and mem_baseline_gb is not None) else None
    per_request = [
        stream_timings_to_metrics(t0, ts, peak_mem_gb=mem_delta, kv_cache_gb=None)
        for rid, ts in sorted(times.items())
    ]
    return {"per_request": per_request, "mem_delta_gb": mem_delta,
            "gpu_used_gb": used_now, "kv_cache_gb": None}


def build_meta(args, torch):
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "dtype": args.dtype,
        "seqlen": args.seqlen,
        "batch": args.batch,
        "max_tokens": args.max_tokens,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "seed": args.seed,
        "kv_policy": args.kv_policy,
        "kv_cache_dtype": args.kv_cache_dtype,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "kv_cache_memory_bytes": args.kv_cache_memory_bytes,
        "attention_backend": args.attention_backend,
        "enforce_eager": args.enforce_eager,
        "gpu": gpu_info(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "python": platform.python_version(),
        "os": platform.platform(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--seed", type=int, default=0)
    # 本机 8GB 卡 + 桌面(OpenChamber/Chrome)常驻 ~0.4GiB，0.9 要求 6.89GiB 会 OOM
    # 启动失败；默认 0.8 留余量。真实稳态 Pareto 数据用同一 utilization 全程一致即可。
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    ap.add_argument("--kv-policy", default="default",
                    help="占位：第 4–5 周挂 StreamingLLM/H2O/SnapKV/KIVI 驱逐策略")
    ap.add_argument("--enforce-eager", action="store_true",
                    help="禁用 CUDA graph；第 1 周求稳可开，稳态延迟真值用默认(False)复测")
    ap.add_argument("--kv-cache-dtype", default="auto",
                    help="KV cache 精度 = 本研究核心 Pareto 变量："
                         "auto/float16/fp8/fp8_e4m3/int8_per_token_head/int4_per_token_head/...")
    ap.add_argument("--max-num-batched-tokens", type=int, default=None,
                    help="限制 profile dummy forward 的 logits 峰值；152k 词表模型在 "
                         "8GB 卡上须降到 <=1024（默认 2048 会产生 592MB logits 而 OOM）。"
                         "未指定则沿用 vLLM 默认，不影响小模型冒烟。")
    ap.add_argument("--kv-cache-memory-bytes", type=int, default=None,
                    help="显式指定 KV 池字节数（vLLM 设置后跳过 KV 内存测量、忽略 "
                         "gpu_memory_utilization 的 KV 推断）。8GB 卡 fp8 KV 用它同时"
                         "保住 KV 容量与运行时激活余量。")
    ap.add_argument("--attention-backend", default=None,
                    help="强制 attention 后端；per-token-head KV 量化须 TRITON_ATTN")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch
    torch.manual_seed(args.seed)
    from transformers import AutoTokenizer
    from vllm import LLM

    meta = build_meta(args, torch)
    print(json.dumps({"meta": meta}, ensure_ascii=False, indent=2))

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompt_ids, prompt_text = make_prompt(tokenizer, args.seqlen)
    print(f"prompt tokens (actual)={len(prompt_ids)} / seqlen target={args.seqlen}", flush=True)

    # 基线：LLM 加载前的整卡显存（桌面进程等常驻占用）。之后 delta = vLLM 占用。
    mem_baseline = gpu_used_gb()
    print(f"GPU used baseline = {mem_baseline} GB", flush=True)

    engine_kwargs = build_engine_kwargs(
        model=args.model, dtype=args.dtype, seed=args.seed,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.seqlen + args.max_tokens + 8,
        enforce_eager=args.enforce_eager, trust_remote_code=True,
        kv_cache_dtype=args.kv_cache_dtype,
        max_num_batched_tokens=args.max_num_batched_tokens,
        kv_cache_memory_bytes=args.kv_cache_memory_bytes,
        attention_backend=args.attention_backend,
    )
    print(f"engine kv_cache_dtype = {engine_kwargs['kv_cache_dtype']}", flush=True)
    llm = LLM(**engine_kwargs)

    for _ in range(args.warmup):
        measure_stream(llm, prompt_ids, args.max_tokens, args.batch, mem_baseline)

    runs = [measure_stream(llm, prompt_ids, args.max_tokens, args.batch, mem_baseline)
            for _ in range(args.repeat)]

    # 跨所有 (repeat × batch) 的 request 聚合延迟指标；显存按 run 聚合
    all_requests = [r for run in runs for r in run["per_request"]]
    agg = {k: aggregate(all_requests, k) for k in
           ("ttft_s", "tpot_ms", "throughput_tok_s", "decode_s", "total_s", "tokens_out")}
    agg["mem_delta_gb"] = aggregate(runs, "mem_delta_gb")
    # 兼容 make_pareto_table 的 peak_mem_gb 字段
    agg["peak_mem_gb"] = agg["mem_delta_gb"]

    meta["gpu_used_baseline_gb"] = mem_baseline
    result = {
        "meta": meta,
        "runs": runs,
        "aggregate": agg,
        "note": "TTFT/TPOT 用 add_request+step 逐 token 实测；显存=NVML 整卡 used 相对"
                "加载前基线的增量(=vLLM 权重+预分配 KV)。KV Cache 精确占用与精度"
                "(PPL/下游)待第 4–5 周接入。所有 meta 固定以保证跨实验可比。",
    }
    out = args.out or f"runs/bench_{args.model.replace('/','_')}_s{args.seqlen}_b{args.batch}.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result["aggregate"], ensure_ascii=False, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
