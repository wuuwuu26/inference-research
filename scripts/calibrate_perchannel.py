#!/usr/bin/env python
"""抓真实 post-RoPE K/V 的 per-channel scale（沿 head_dim 每维一个 absmax/448）。

供 per-channel 判决实验：与 per-tensor（单一 absmax）对比，看能否消除 fp8 KV 的 U 型。
复用 calibrate_kv_scale.py 的 hook 框架，唯一区别是 reduce 维度：
  - per-tensor: absmax over (tokens, heads, dim) → 标量
  - per-channel: absmax over (tokens, heads) → (dim,)

需要 VLLM_ENABLE_V1_MULTIPROCESSING=0。

用法：
  python -u scripts/calibrate_perchannel.py --model ... --seqlen 2048 --n-prompts 2 \
      --out runs/qwen7b_acc/fp8_perchannel/kv_scale_per_channel.json
"""
import os

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import argparse
import json

import numpy as np

from bench_core import build_engine_kwargs
from kv_perchannel_core import per_channel_scale

FP8_MAX = 448.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--n-prompts", type=int, default=2)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    ap.add_argument("--max-num-batched-tokens", type=int, default=512)
    ap.add_argument("--out", default="runs/qwen7b_acc/fp8_perchannel/kv_scale_per_channel.json")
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

    # 累计每层的 per-dim absmax（跨窗口取 max）
    acc = {}

    def make_hook(name):
        def hook(module, inputs):
            key, value = inputs[1], inputs[2]
            heads, dim = module.num_kv_heads, module.head_size
            k = key.detach().reshape(-1, heads, dim).float().cpu().numpy()
            v = value.detach().reshape(-1, heads, dim).float().cpu().numpy()
            st = acc.setdefault(name, {"k_ab": None, "v_ab": None})
            for side, x in (("k", k), ("v", v)):
                ab = np.abs(x).max(axis=(0, 1))  # (dim,)
                if st[f"{side}_ab"] is None:
                    st[f"{side}_ab"] = ab
                else:
                    st[f"{side}_ab"] = np.maximum(st[f"{side}_ab"], ab)
        return hook

    handles = []
    for name, mod in model.named_modules():
        if isinstance(mod, Attention):
            handles.append(mod.register_forward_pre_hook(make_hook(
                getattr(mod, "layer_name", None) or name
            )))

    sp = SamplingParams(max_tokens=1, temperature=0.0, seed=0)
    try:
        for i, w in enumerate(windows):
            llm.generate([TokensPrompt(prompt_token_ids=w)], sp)
            print(f"window {i+1}/{len(windows)} done", flush=True)
    finally:
        for h in handles:
            h.remove()

    layers = {}
    for name, st in acc.items():
        layers[name] = {
            "k_scale": per_channel_scale(st["k_ab"], FP8_MAX).tolist(),
            "v_scale": per_channel_scale(st["v_ab"], FP8_MAX).tolist(),
            "k_absmax": st["k_ab"].tolist(),
            "v_absmax": st["v_ab"].tolist(),
        }

    out = {
        "meta": {
            "model": args.model, "seqlen": args.seqlen, "n_prompts": args.n_prompts,
            "fp8_max": FP8_MAX,
            "note": "per-channel scale: absmax over (tokens,heads) per dim /448; "
                    "consumed by per-channel kernel patch via VLLM_KV_SCALE_CH_JSON",
        },
        "layers": layers,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {args.out} ({len(layers)} layers)", flush=True)
    l0 = layers["model.layers.0.self_attn.attn"]
    print(f"layer0 k_scale[0:4]={[round(x,4) for x in l0['k_scale'][:4]]}", flush=True)


if __name__ == "__main__":
    main()
