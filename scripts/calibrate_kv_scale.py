#!/usr/bin/env python
"""静态 KV scale 标定：用真实 K/V 的 absmax 给 fp8 KV 算 per-tensor scale。

为什么需要：vLLM 0.33 移除了 `--calculate-kv-scales`，Qwen2.5-AWQ 检查点
也不带 k_scale/v_scale，于是 `--kv-cache-dtype fp8_e4m3` 实际以 scale=1.0
运行（实测 PPL 286 vs float16 7.82，日志明确警告）。要区分「无标定」与
「fp8 元素精度不足」，必须补上标定这一格。

做法：
  1. 用 float16 KV 引擎跑 2 个 WikiText 窗口（与 accuracy.py 同协议）；
  2. forward_pre_hook 抓住每个 Attention 层**进 KV cache 之前**的 post-RoPE
     K/V（即 `self.attn(q, k, v)` 的 k/v）；
  3. 第一遍统计 absmax → per-tensor scale = absmax / 448（e4m3 上界）；
     第二遍带固定 scale 累加误差，得到 int8/fp8 × per-token-head/per-tensor
     三种方案的相对 RMS 量化误差；
  4. 写 JSON（供 `scripts/patch_kv_scale_json.py` 注入 vLLM）+ Markdown 报告。

注意：需要 `VLLM_ENABLE_V1_MULTIPROCESSING=0` 让 EngineCore 与主进程同进程，
否则 hook 抓不到模型。8GB 卡上 7B AWQ 可跑（与 benchmark 同一套稳定参数）。

用法：
  python scripts/calibrate_kv_scale.py \
      --model models/Qwen2.5-7B-Instruct-AWQ --seqlen 2048 --n-prompts 2 \
      --out runs/qwen7b_calib/kv_scale.json
"""
import os

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
# hooks 必须在同进程：V1 默认把 EngineCore 放到子进程
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import argparse
import json
import platform
from datetime import datetime, timezone

from bench_core import build_engine_kwargs
from kv_scale_core import (
    FP8_E4M3_MAX,
    accumulate,
    finalize,
    new_accumulator,
    scale_from_absmax,
    tensor_scales_from,
)


def find_engine_model(llm):
    """拿到同进程内的模型（V1 关闭多进程后 model_executor 在主进程）。"""
    for path in (
        "llm_engine.model_executor.driver_worker.model_runner.model",
        "llm_engine.engine_core.model_executor.driver_worker.model_runner.model",
    ):
        obj = llm
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        return obj
    raise RuntimeError("找不到模型对象：VLLM_ENABLE_V1_MULTIPROCESSING 是否生效？")


def iter_attention_layers(model):
    from vllm.model_executor.layers.attention.attention import Attention

    for name, mod in model.named_modules():
        if isinstance(mod, Attention):
            yield getattr(mod, "layer_name", None) or name, mod


def make_hook(accs, fixed=None):
    """forward_pre_hook: args = (query, key, value)，key/value 已过 RoPE。"""

    def hook(module, args):
        name = getattr(module, "layer_name", None) or "?"
        key, value = args[1], args[2]
        heads, dim = module.num_kv_heads, module.head_size
        k = key.detach().reshape(-1, heads, dim)
        v = value.detach().reshape(-1, heads, dim)
        accs.setdefault(name, new_accumulator())
        accumulate(accs[name], k, v,
                   fixed_tensor_scales=(fixed or {}).get(name))

    return hook


def load_windows(model, seqlen, n_prompts):
    """与 accuracy.py 同一份 WikiText 文本、同样切窗方式（可复现）。"""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n".join(ds["text"])[:200000]
    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    ids = tok(text, return_tensors="pt").input_ids[0].tolist()
    return [ids[i * seqlen:(i + 1) * seqlen] for i in range(n_prompts)]


def render_md(payload):
    layers = payload["layers"]
    lines = [
        "# KV 静态标定报告（真实 7B K/V absmax）",
        "",
        f"- 模型：`{payload['meta']['model']}`",
        f"- 协议：seqlen={payload['meta']['seqlen']}，prompts={payload['meta']['n_prompts']}，"
        f"dtype={payload['meta']['dtype']}，max_num_batched_tokens={payload['meta']['max_num_batched_tokens']}",
        f"- 标定口径：`scale = absmax / {FP8_E4M3_MAX:.0f}`（e4m3 上界，K/V 各一套、逐层）",
        "",
        "| 层 | K absmax | V absmax | k_scale | v_scale | int8-PTH K/V 误差 | fp8-PTH K/V 误差 | fp8-tensor K/V 误差 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, st in layers.items():
        lines.append(
            f"| {name} | {st['k_absmax']:.4g} | {st['v_absmax']:.4g} | "
            f"{st['k_scale']:.4g} | {st['v_scale']:.4g} | "
            f"{st['int8_pth']['k_rel_rms']*100:.2f}% / {st['int8_pth']['v_rel_rms']*100:.2f}% | "
            f"{st['fp8_pth']['k_rel_rms']*100:.2f}% / {st['fp8_pth']['v_rel_rms']*100:.2f}% | "
            f"{st['fp8_tensor']['k_rel_rms']*100:.2f}% / {st['fp8_tensor']['v_rel_rms']*100:.2f}% |"
        )
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--n-prompts", type=int, default=2)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.82)
    ap.add_argument("--max-num-batched-tokens", type=int, default=512)
    ap.add_argument("--enforce-eager", action="store_true", default=True)
    ap.add_argument("--out", default="runs/qwen7b_calib/kv_scale.json")
    ap.add_argument("--md", default=None)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams, TokensPrompt

    llm = LLM(**build_engine_kwargs(
        model=args.model, dtype=args.dtype, seed=args.seed,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.seqlen + 8, enforce_eager=args.enforce_eager,
        trust_remote_code=True, kv_cache_dtype="float16",
        max_num_batched_tokens=args.max_num_batched_tokens,
    ))
    model = find_engine_model(llm)
    windows = load_windows(args.model, args.seqlen, args.n_prompts)
    sp = SamplingParams(max_tokens=1, temperature=0.0, seed=args.seed)
    print(f"calib windows = {len(windows)} x {args.seqlen} tokens", flush=True)

    # ---- pass 1: 只统计 absmax，得到 per-tensor scale -------------------
    pass1 = {}
    handles = [mod.register_forward_pre_hook(make_hook(pass1))
               for _, mod in iter_attention_layers(model)]
    try:
        for i, ids in enumerate(windows):
            llm.generate([TokensPrompt(prompt_token_ids=ids)], sampling_params=sp)
            print(f"pass1 prompt {i+1}/{len(windows)} done", flush=True)
    finally:
        for h in handles:
            h.remove()

    fixed = {name: tensor_scales_from(acc) for name, acc in pass1.items()}

    # ---- pass 2: 带固定 per-tensor scale，累加三种方案的误差 -------------
    pass2 = {}
    handles = [mod.register_forward_pre_hook(make_hook(pass2, fixed=fixed))
               for _, mod in iter_attention_layers(model)]
    try:
        for i, ids in enumerate(windows):
            llm.generate([TokensPrompt(prompt_token_ids=ids)], sampling_params=sp)
            print(f"pass2 prompt {i+1}/{len(windows)} done", flush=True)
    finally:
        for h in handles:
            h.remove()

    layers = {}
    for name, acc in pass1.items():
        st = finalize(pass2[name])
        st["k_scale"] = fixed[name]["k"]
        st["v_scale"] = fixed[name]["v"]
        layers[name] = st

    payload = {
        "meta": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model": args.model, "dtype": args.dtype, "seqlen": args.seqlen,
            "n_prompts": args.n_prompts, "seed": args.seed,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "max_num_batched_tokens": args.max_num_batched_tokens,
            "kv_cache_dtype_during_calib": "float16",
            "fp8_e4m3_max": FP8_E4M3_MAX,
            "python": platform.python_version(),
            "note": "scale=absmax/448 per layer；consumed by patch_kv_scale_json.py "
                    "via VLLM_KV_SCALE_JSON",
        },
        "layers": layers,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"wrote {args.out}", flush=True)

    md = render_md(payload)
    md_path = args.md or os.path.join(os.path.dirname(args.out) or ".", "kv_scale.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print(f"wrote {md_path}", flush=True)


if __name__ == "__main__":
    main()
