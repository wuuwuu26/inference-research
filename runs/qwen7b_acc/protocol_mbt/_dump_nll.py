"""Dump per-token NLL for one prompt window at fp8_per_token_head, seqlen S.

Reuses accuracy.py's protocol exactly (one window, prompt_logprobs=0).
Writes NLL list to JSON for cross-seqlen comparison over overlapping positions.
"""
import os, sys, json
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
import argparse
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from accuracy_core import nll_from_logprob_entry
from bench_core import build_engine_kwargs

ap = argparse.ArgumentParser()
ap.add_argument("--seqlen", type=int, required=True)
ap.add_argument("--window", type=int, default=0)
ap.add_argument("--out", required=True)
ap.add_argument("--mbt", type=int, default=256)
args = ap.parse_args()

MODEL = "/home/dwyane/inference-research/models/Qwen2.5-7B-Instruct-AWQ"
from datasets import load_dataset
ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
text = "\n".join(ds["text"])[:200000]
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
ids = tok(text, return_tensors="pt").input_ids[0].tolist()
s = args.window * args.seqlen
chunk = ids[s:s + args.seqlen]

ek = build_engine_kwargs(
    model=MODEL, dtype="float16", seed=0, gpu_memory_utilization=0.72,
    max_model_len=args.seqlen + 8, enforce_eager=True, trust_remote_code=True,
    kv_cache_dtype="fp8_per_token_head", max_num_batched_tokens=args.mbt,
    kv_cache_memory_bytes=67108864, attention_backend="TRITON_ATTN",
)
llm = LLM(**ek)
sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)
out = llm.generate([{"prompt_token_ids": chunk}], sp)[0]
pl = out.prompt_logprobs or []
tk = out.prompt_token_ids
nlls = [nll_from_logprob_entry(pl[i], tk[i]) for i in range(1, len(tk))]
valid = [x for x in nlls if x is not None]
with open(args.out, "w") as f:
    json.dump({"seqlen": args.seqlen, "window": args.window, "n": len(valid),
               "nlls": valid, "tokens": tk}, f)
print(f"wrote {args.out}: n={len(valid)} mean_nll={sum(valid)/len(valid):.4f}")
