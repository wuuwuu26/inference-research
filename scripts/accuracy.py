#!/usr/bin/env python
"""精度轴评测 —— 第 2 周「评测纪律」的精度实现。

设计文档 §6/§7：只报 PPL 是硬伤，但 PPL 是基础轴，且必须口径正确：
    PPL = exp(mean per-token NLL)，NLL_i = -log p(token_i | context)
用 vLLM 引擎 + prompt_logprobs=0 逐个窗口算，与 benchmark.py 共用引擎构造和 meta
（模型/dtype/kv_cache_dtype/seed 全固定），保证精度数字与性能数字可比。

三类精度（本脚本实现前两类，长上下文退化用「同文本不同 seqlen 的 PPL 差」近似）：
  1) PPL（WikiText-2）—— 本脚本核心
  2) 长上下文退化：seqlen 2K/8K/32K 下 PPL 变化（本方向最该盯的失效区）
  3) 下游任务（MMLU/GSM8K）与 RULER/NIAH —— 用 --lm-eval 开关接 lm_eval（较重，按需）

用法：
  conda activate infer
  python scripts/accuracy.py --model facebook/opt-125m --seqlens 256,512 \
      --dtype float16 --out runs/acc_opt125m.json
  python scripts/accuracy.py --model Qwen/Qwen2.5-7B-Instruct-AWQ \
      --seqlens 2048,8192,32768 --kv-cache-dtype fp8 --out runs/acc_qwen7b.json
"""
import os
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import argparse
import json
import platform
from datetime import datetime, timezone

from accuracy_core import nll_from_logprob_entry, perplexity_from_nlls
from bench_core import build_engine_kwargs


def make_windows(tokenizer, text, seqlen, n_windows=4):
    """把长文本切成 n_windows 个长度=seqlen 的 token 窗口（可复现，固定起点）。"""
    ids = tokenizer(text, return_tensors="pt").input_ids[0].tolist()
    windows = []
    stride = seqlen
    for w in range(n_windows):
        s = w * stride
        chunk = ids[s:s + seqlen]
        if len(chunk) < 16:  # 太短无统计意义
            break
        windows.append(chunk)
    return windows


def compute_ppl(llm, windows):
    """对每个窗口用 prompt_logprobs=0 取 NLL，汇总成整体 PPL。"""
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)
    all_nlls = []
    per_window = []
    for w, ids in enumerate(windows):
        out = llm.generate([{"prompt_token_ids": ids}], sp)[0]
        pl = out.prompt_logprobs or []
        tok = out.prompt_token_ids
        nlls = [
            nll_from_logprob_entry(pl[i], tok[i])
            for i in range(1, len(tok))  # i=0 的 entry 恒为 None
        ]
        valid = [x for x in nlls if x is not None]
        ppl = perplexity_from_nlls(valid)
        per_window.append({"window": w, "tokens": len(tok), "n_nll": len(valid),
                           "ppl": ppl, "mean_nll": sum(valid) / len(valid) if valid else None})
        all_nlls.extend(valid)
    return {"ppl": perplexity_from_nlls(all_nlls), "total_nll": len(all_nlls),
            "per_window": per_window}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--kv-policy", default="default")
    ap.add_argument("--kv-cache-dtype", default="auto")
    ap.add_argument("--seqlens", default="2048,8192,32768",
                    help="逗号分隔；同一文本在不同上下文长度下的 PPL = 长上下文退化信号")
    ap.add_argument("--n-windows", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--max-text-chars", type=int, default=200000,
                    help="从 WikiText 取多少字符作为评测文本")
    ap.add_argument("--max-num-batched-tokens", type=int, default=None,
                    help="限制 profile dummy forward 的 logits 峰值；152k 词表模型在 "
                         "8GB 卡上须降到 <=1024（默认 2048 会产生 592MB logits 而 OOM）。")
    ap.add_argument("--kv-cache-memory-bytes", type=int, default=None,
                    help="显式指定 KV 池字节数；8GB 卡 fp8 KV 必用（避免 util 两难）")
    ap.add_argument("--attention-backend", default=None,
                    help="强制 attention 后端；per-token-head KV 量化须 TRITON_ATTN")
    ap.add_argument("--enable-prefix-caching", default=None,
                    action=argparse.BooleanOptionalAction,
                    help="是否启用 prefix caching；KV 驱逐研究协议要求 --no-enable-prefix-caching。"
                         "默认 None 交 vLLM 决定（保持既有脚本口径不变）。")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM
    from datasets import load_dataset

    seqlens = [int(x) for x in args.seqlens.split(",") if x.strip()]
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model, "dtype": args.dtype,
        "kv_policy": args.kv_policy, "kv_cache_dtype": args.kv_cache_dtype,
        "seqlens": seqlens, "n_windows": args.n_windows, "seed": args.seed,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "kv_cache_memory_bytes": args.kv_cache_memory_bytes,
        "attention_backend": args.attention_backend,
        "enforce_eager": args.enforce_eager,
        "enable_prefix_caching": args.enable_prefix_caching,
        "python": platform.python_version(),
        "note": "PPL=exp(mean per-token NLL) via vLLM prompt_logprobs；与 benchmark 共用协议",
    }
    print(json.dumps({"meta": meta}, ensure_ascii=False, indent=2), flush=True)

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n".join(ds["text"])[:args.max_text_chars]
    print(f"wikitext test chars used = {len(text)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    max_len = max(seqlens) + 8
    engine_kwargs = build_engine_kwargs(
        model=args.model, dtype=args.dtype, seed=args.seed,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=max_len, enforce_eager=args.enforce_eager,
        trust_remote_code=True, kv_cache_dtype=args.kv_cache_dtype,
        max_num_batched_tokens=args.max_num_batched_tokens,
        kv_cache_memory_bytes=args.kv_cache_memory_bytes,
        attention_backend=args.attention_backend,
        enable_prefix_caching=args.enable_prefix_caching,
    )
    llm = LLM(**engine_kwargs)

    scores = {}
    for sl in seqlens:
        print(f"--- PPL @ seqlen={sl} ---", flush=True)
        windows = make_windows(tokenizer, text, sl, args.n_windows)
        scores[str(sl)] = compute_ppl(llm, windows)
        print(f"PPL@{sl} = {scores[str(sl)]['ppl']}", flush=True)

    result = {"meta": meta, "scores": scores,
              "status": "ppl_done",
              "note": "长上下文退化 = PPL 随 seqlen 上升的幅度；下游/RULER 用 --lm-eval 另跑"}
    out = args.out or f"runs/acc_{args.model.replace('/','_')}.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
