#!/usr/bin/env python
"""诊断 spike：抓真实 post-RoPE K/V 的分布形态（分位数 + 离群度）。

背景：fp8_e4m3 KV 的 PPL 最优点在 scale=absmax/448 × 0.35，而非理论最优 ×1
（元素误差最优点）。三个假说：
  H1 离群值：absmax 被极少数离群 K 拉高 → scale 偏大 → ×0.35 补偿
  H2 score 量纲：softmax(Q·K/√d) 对 K 量纲敏感，与元素误差解耦
  H3 分辨率：e4m3 尾数粗，scale 影响有效位利用

本脚本只抓分布（不改 vLLM、不评测），回答 H1：
  - 每层 K/V 的 absmax、p50/p90/p99/p99.9、分位比 (absmax/p99)
  - 离群度 = absmax / p99：若 >>1 说明 absmax 被少数离群值拉高
  - 理论 scale(absmax/448) 下：有多少比例元素 |x/scale|>448 会饱和(应为0，因按absmax标定)
  - tuned scale(×0.35) 下：饱和比例(离群值被 clamp 的比例)

需要 VLLM_ENABLE_V1_MULTIPROCESSING=0（hook 同进程）。

用法：
  python -u scripts/probe_kv_distribution.py --model ... --seqlen 2048 --n-prompts 2 \
      --out runs/qwen7b_calib/kv_distribution.json
"""
import os

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import argparse
import json

from bench_core import build_engine_kwargs

FP8_MAX = 448.0


def quantiles(x, qs=(0.5, 0.9, 0.99, 0.999)):
    a = x.abs().flatten().float().cpu()
    return [float(a.quantile(q)) for q in qs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--n-prompts", type=int, default=2)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    ap.add_argument("--max-num-batched-tokens", type=int, default=512)
    ap.add_argument("--out", default="runs/qwen7b_calib/kv_distribution.json")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams, TokensPrompt

    llm = LLM(**build_engine_kwargs(
        model=args.model, dtype="float16", seed=0,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.seqlen + 8, enforce_eager=True,
        trust_remote_code=True, kv_cache_dtype="float16",
        max_num_batched_tokens=args.max_num_batched_tokens,
    ))
    # 同进程找模型
    model = llm.llm_engine.model_executor.driver_worker.model_runner.model

    windows = []
    from datasets import load_dataset
    from transformers import AutoTokenizer
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n".join(ds["text"])[:200000]
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    ids = tok(text, return_tensors="pt").input_ids[0].tolist()
    for i in range(args.n_prompts):
        windows.append(ids[i * args.seqlen:(i + 1) * args.seqlen])

    stats = {}

    def make_hook(name):
        def hook(module, inputs):
            key, value = inputs[1], inputs[2]
            heads, dim = module.num_kv_heads, module.head_size
            k = key.detach().reshape(-1, heads, dim).float()
            v = value.detach().reshape(-1, heads, dim).float()
            st = stats.setdefault(name, {"k": _new(), "v": _new()})
            _accum(st["k"], k)
            _accum(st["v"], v)
        return hook

    from vllm.model_executor.layers.attention.attention import Attention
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

    out = {}
    for name, st in stats.items():
        out[name] = {}
        for side in ("k", "v"):
            s = st[side]
            absmax = s["absmax"]
            q = [x / max(1, s["n"]) for x in s["qsum"]]  # 分位是逐 chunk 平均(近似)
            p50, p90, p99, p999 = q
            s_tuned = absmax / FP8_MAX * 0.35
            sat_tuned = (s["over_tuned"] / max(1, s["n"])) if "over_tuned" in s else None
            out[name][side] = {
                "absmax": absmax, "p50": p50, "p90": p90, "p99": p99, "p999": p999,
                "outlier_ratio_absmax_over_p99": absmax / p99 if p99 > 0 else None,
                "scale_theory": absmax / FP8_MAX,
                "scale_tuned": s_tuned,
            }

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"meta": {"model": args.model, "seqlen": args.seqlen,
                            "n_prompts": args.n_prompts,
                            "note": "分位为逐 chunk 平均；outlier_ratio=absmax/p99 越大越重尾"},
                   "layers": out}, f, indent=2)
    print(f"wrote {args.out}", flush=True)
    _print_summary(out)


def _new():
    return {"n": 0, "absmax": 0.0, "qsum": [0.0, 0.0, 0.0, 0.0],
            "over_tuned": 0.0}


def _accum(st, x):
    st["n"] += 1
    st["absmax"] = max(st["absmax"], float(x.abs().max()))
    qs = quantiles(x)
    for i, q in enumerate(qs):
        st["qsum"][i] += q
    s_tuned = st["absmax"] / FP8_MAX * 0.35
    st["over_tuned"] += float((x.abs() > s_tuned * FP8_MAX).float().mean())


def _print_summary(out):
    import statistics as st
    for side in ("k", "v"):
        ratios = [d[side]["outlier_ratio_absmax_over_p99"]
                  for d in out.values() if d[side]["outlier_ratio_absmax_over_p99"]]
        print(f"\n[{side.upper()}] absmax/p99 离群度 (min/median/max): "
              f"{min(ratios):.2f} / {st.median(ratios):.2f} / {max(ratios):.2f}")
    # 打印几个代表层
    for name in list(out)[:3]:
        d = out[name]["k"]
        print(f"  {name} K: absmax={d['absmax']:.1f} p99={d['p99']:.1f} "
              f"ratio={d['outlier_ratio_absmax_over_p99']:.2f}")


if __name__ == "__main__":
    main()
