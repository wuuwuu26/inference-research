#!/usr/bin/env python
"""抓真实 Q/K/V（post-RoPE）保存为 npz，供离线 fp8 量化仿真。

为什么需要：判别 fp8 KV 的 U 型机制（为何最优 scale=absmax/448×0.35）。
元素级误差在 ×1 最小，但 PPL 在 ×0.35 最小 → 要用真实 Q·K 的
attention score 误差来判断，而不是元素 rel_rms。

Attention.forward 的 forward_pre_hook 第一个参数是 query，但 Q 已经过
q_proj + reshape + rotary，正是 attention 内核所用。K/V 同理（post-RoPE）。

需要 VLLM_ENABLE_V1_MULTIPROCESSING=0。

用法：
  python -u scripts/dump_qkv.py --model ... --seqlen 2048 --n-prompts 2 \
      --out runs/qwen7b_calib/qkv.npz
"""
import os

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import argparse
import numpy as np

from bench_core import build_engine_kwargs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--n-prompts", type=int, default=2)
    ap.add_argument("--layers", default="0,10,20,27", help="抓哪几层")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    ap.add_argument("--max-num-batched-tokens", type=int, default=512)
    ap.add_argument("--out", default="runs/qwen7b_calib/qkv.npz")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams, TokensPrompt
    from vllm.model_executor.layers.attention.attention import Attention

    llm = LLM(**build_engine_kwargs(
        model=args.model, dtype="float16", seed=0,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.seqlen + 8, enforce_eager=True,
        trust_remote_code=True, kv_cache_dtype="float16",
        max_num_batched_tokens=args.max_num_batched_tokens,
    ))
    model = llm.llm_engine.model_executor.driver_worker.model_runner.model

    from datasets import load_dataset
    from transformers import AutoTokenizer
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n".join(ds["text"])[:200000]
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    ids = tok(text, return_tensors="pt").input_ids[0].tolist()
    windows = [ids[i * args.seqlen:(i + 1) * args.seqlen] for i in range(args.n_prompts)]

    want = {int(x) for x in args.layers.split(",")}
    captured = {}
    counts = {}

    def make_hook(name, idx):
        def hook(module, inputs):
            if idx not in want or counts.get(idx, 0) >= args.n_prompts:
                return
            q, k, v = inputs[0], inputs[1], inputs[2]
            nq, nkv = module.num_heads, module.num_kv_heads
            d = module.head_size
            # q: (tokens, nq*d), k/v: (tokens, nkv*d)
            q = q.detach().reshape(-1, nq, d).float().cpu().numpy()
            k = k.detach().reshape(-1, nkv, d).float().cpu().numpy()
            v = v.detach().reshape(-1, nkv, d).float().cpu().numpy()
            captured.setdefault(idx, {"q": [], "k": [], "v": []})
            captured[idx]["q"].append(q)
            captured[idx]["k"].append(k)
            captured[idx]["v"].append(v)
            counts[idx] = counts.get(idx, 0) + 1
        return hook

    handles = []
    import re
    for name, mod in model.named_modules():
        if isinstance(mod, Attention):
            m = re.search(r"layers\.(\d+)\.", getattr(mod, "layer_name", "") or name)
            idx = int(m.group(1)) if m else -1
            handles.append(mod.register_forward_pre_hook(make_hook(name, idx)))

    sp = SamplingParams(max_tokens=1, temperature=0.0, seed=0)
    try:
        for i, w in enumerate(windows):
            llm.generate([TokensPrompt(prompt_token_ids=w)], sp)
            print(f"window {i+1}/{len(windows)} done", flush=True)
    finally:
        for h in handles:
            h.remove()

    out = {}
    for idx, d in captured.items():
        # 只取第一个窗口（避免 GPU 上分块拼接复杂），token 数=seqlen
        q = d["q"][0]; k = d["k"][0]; v = d["v"][0]
        out[f"layer{idx}"] = {"q": q, "k": k, "v": v}
        print(f"layer{idx}: q={q.shape} k={k.shape} v={v.shape}", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, **{f"{lay}_{arr}": val
                                     for lay, dd in out.items()
                                     for arr, val in dd.items()})
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
