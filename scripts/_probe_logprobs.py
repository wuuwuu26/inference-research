"""一次性探查:vLLM 0.33 prompt_logprobs 的真实返回结构,为 PPL 实现定接口。"""
import os
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
from vllm import LLM, SamplingParams

llm = LLM(model="facebook/opt-125m", dtype="float16", gpu_memory_utilization=0.4,
          max_model_len=256, enforce_eager=True)

# 关键:prompt_logprobs 参数在 SamplingParams 还是别处?
import dataclasses
sp_fields = [f.name for f in dataclasses.fields(SamplingParams)] if dataclasses.is_dataclass(SamplingParams) else dir(SamplingParams)
print("HAS prompt_logprobs in SamplingParams:", "prompt_logprobs" in sp_fields, flush=True)

sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)
out = llm.generate(["The capital of France is Paris and the capital of Germany is Berlin"], sp)[0]
print("has prompt_logprobs attr:", hasattr(out, "prompt_logprobs"), flush=True)
pl = out.prompt_logprobs
print("len(prompt_logprobs):", len(pl) if pl else None, flush=True)
print("first 3 entries:", flush=True)
for e in (pl or [])[:3]:
    print("  ", repr(e)[:300], flush=True)
# 找到 target token 的 logprob 怎么取
tok = out.prompt_token_ids
print("prompt_token_ids[:5]:", tok[:5] if tok else None, flush=True)
if pl:
    idx = 1  # 第一个 non-None
    entry = pl[idx]
    print(f"entry[{idx}] type:", type(entry), flush=True)
    if isinstance(entry, dict):
        print("  keys (token ids):", list(entry.keys())[:5], flush=True)
        for k in list(entry.keys())[:1]:
            print(f"  entry[{k}] repr:", repr(entry[k])[:200], flush=True)
            print(f"  entry[{k}].logprob:", getattr(entry[k], 'logprob', 'N/A'), flush=True)
print("PROBE_LOGPROBS_DONE", flush=True)
