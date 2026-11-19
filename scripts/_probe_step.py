"""一次性探查脚本:确认 llm_engine.add_request + step 逐 token 计时的可行性与返回结构。"""
import os
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
import time
from vllm import LLM, SamplingParams

llm = LLM(model="facebook/opt-125m", dtype="float16", gpu_memory_utilization=0.4,
          max_model_len=512, enforce_eager=True)
eng = llm.llm_engine
print("ENGINE_TYPE:", type(eng), flush=True)
print("HAS add_request:", hasattr(eng, "add_request"), "step:", hasattr(eng, "step"), flush=True)

sp = SamplingParams(temperature=0.0, max_tokens=8)
rid = "probe-1"
t0 = time.perf_counter()
eng.add_request(rid, "The capital of France is", sp)
print("ADDED, unfinished:", eng.has_unfinished_requests(), flush=True)

steps = 0
prev = 0
while eng.has_unfinished_requests():
    outs = eng.step()
    steps += 1
    now = time.perf_counter() - t0
    for o in outs:
        n = len(o.outputs[0].token_ids) if o.outputs else 0
        finished = o.finished if hasattr(o, "finished") else None
        print(f"STEP {steps}: t={now:.4f}s request_id={o.request_id} "
              f"n_tokens={n} new={n-prev} finished={finished}", flush=True)
        prev = n
    if steps > 40:
        print("TOO_MANY_STEPS_BREAK", flush=True)
        break
print("PROBE_DONE steps=", steps, flush=True)
