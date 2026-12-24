# inference-research

**KV-cache quantization and eviction on a consumer GPU — reproducible experiments, calibration diagnostics, and honest failure analysis.**

A research codebase for studying **KV-cache compression and eviction** for LLM inference
on a single 8 GB GPU (NVIDIA RTX 4070 Laptop, SM89). Built on vLLM 0.33, it ships
reproducible benchmark and accuracy pipelines, real 7B-model measurements, kernel-level
experiments, and an extensive failure-case analysis.

<p align="center">
  <img alt="python" src="https://img.shields.io/badge/python-3.12-blue">
  <img alt="vLLM" src="https://img.shields.io/badge/vLLM-0.33.0-green">
  <img alt="torch" src="https://img.shields.io/badge/torch-2.14.0%2Bcu130-orange">
  <img alt="tests" src="https://img.shields.io/badge/tests-191%20passed-brightgreen">
  <img alt="gpu" src="https://img.shields.io/badge/GPU-RTX%204070%20Laptop%208GB-76b900">
</p>

> **English** | [简体中文](README_zh.md)

---

## Highlights

- **Reproducible protocol** — fixed seeds, fixed sequence lengths, JSON artifacts for
  every number, 191 unit tests. No number is reported without a recorded JSON.
- **Real 7B results** — `Qwen2.5-7B-Instruct-AWQ` (INT4 weights) with KV cache as the
  sole independent variable.
- **A calibration paradox** — FP8 KV with the nominal `absmax/448` scale has a sharp
  U-shaped perplexity curve: the optimum is at ×0.35, while the theory-optimal ×1 is
  catastrophic. Single-layer error metrics are minimized at ×1 — opposite to PPL.
- **Kernel-level interventions** — env-gated, idempotent, revertible patches for
  per-channel FP8 scales and StreamingLLM-style sink+window eviction.
- **Honest failure analysis** — three self-corrections (framework-bug claims that turned
  out to be calibration/protocol mistakes) distilled into a diagnostic checklist.

## Key Findings (Qwen2.5-7B-Instruct-AWQ, WikiText-2 PPL)

| Scheme | KV dtype | PPL@2048 | Note |
|---|---|---|---|
| Baseline | float16 | 7.82 | reference |
| Per-token-head | int8 | 7.91 | +1.1%, near-lossless |
| Per-tensor (tuned ×0.35) | fp8 e4m3 | 10.89 | +39%, usable |
| Per-tensor (nominal ×1) | fp8 e4m3 | 315.5 @1024 | catastrophic |
| Per-channel | fp8 e4m3 | 38.4 @1024 | ×1 fixed, residual gap open |

- **KV quantization pays off in capacity, not speed**: batch-1 decode is unchanged
  (weight-bandwidth bound); same 0.30 GiB KV budget holds 5,600 tokens (fp16) vs
  10,871 tokens (int8 per-token-head, 1.94×).
- **StreamingLLM eviction** (sink 32, window 256) extends the serviceable context
  beyond the physical ~10.9K limit to 16K tokens, with the expected trade-off
  (NIAH preserved at sink/end, 0 in the evicted middle).

## Repository Structure

```
inference-research/
├── environment.md          # Pinned versions & environment notes
├── scripts/
│   ├── bench_core.py       # Metric definitions (pure, unit-tested)
│   ├── benchmark.py        # TTFT/TPOT/throughput/memory Pareto protocol
│   ├── accuracy.py         # WikiText-2 PPL via prompt_logprobs
│   ├── accuracy_evict.py   # Dual-protocol PPL (clean vs evicted-mask)
│   ├── niah.py             # Needle-in-a-haystack two-region evaluation
│   ├── run_matrix*.py      # KV dtype × seqlen × batch matrix orchestrators
│   ├── calibrate_*.py      # Static per-tensor / per-channel KV scale calibration
│   ├── patch_*.py          # Idempotent, revertible vLLM patches (AWQ, eviction,
│   │                       #   per-channel scales, FP8 scale injection)
│   ├── evict_{spec,manager,mask,h2o}.py  # StreamingLLM eviction components
│   ├── kv_*_core.py        # Pure quantization/scale logic (unit-tested)
│   └── summarize_*.py      # Pareto / degradation summarizers
├── tests/                  # 191 unit tests
└── runs/                   # Recorded JSON artifacts (real 7B measurements)
```

## Quickstart

```bash
# 1. Create the environment (Python 3.12 + vLLM 0.33 + torch 2.14+cu130)
conda create -n infer python=3.12 -y
conda activate infer
bash scripts/install_stack.sh

# 2. Verify the environment (versions + GPU)
bash scripts/env_verify.sh

# 3. Run the test suite (no GPU needed)
PYTHONPATH=scripts:tests pytest tests/ -q
```

Run a benchmark or accuracy point:

```bash
# Accuracy (PPL) for one KV dtype
PYTHONPATH=scripts python scripts/accuracy.py \
    --model Qwen/Qwen2.5-7B-Instruct-AWQ \
    --kv-cache-dtype int8_per_token_head \
    --attention-backend TRITON_ATTN \
    --seqlens 2048 --max-num-batched-tokens 256 \
    --out runs/qwen7b_acc/acc_int8.json
```

> **Notes for this hardware**: on an 8 GB card with a desktop session, keep
> `VLLM_USE_FLASHINFER_SAMPLER=0`, `--max-num-batched-tokens 256`, and a fixed
> `--kv-cache-memory-bytes`; these are recorded in `environment.md` together with the
> full list of environment pitfalls (AWQ unpack OOM, profile-logits OOM, FP8 KV memory).

## Methodological Lessons

Three plausible conclusions were overturned by later evidence — each is documented as a
failure case and distilled into a diagnostic checklist (`papers/` is kept private; the
checklist lives in `runs/` summaries):

1. **Verify dtype/protocol assumptions before blaming the framework** — an FP8 "read-path
   bug" was actually a calibration issue; the suspected FP8 path was never executed.
2. **Never compare PPL across protocols** — an apparent chunk-size effect was entirely a
   sequence-length change (token-set difference).
3. **Prefer the smallest instrumented experiment over static inference** — a two-line
   dtype probe plus a cross-model control refuted a static-analysis bug claim.

## Status & Scope

- Single model (`Qwen2.5-7B-Instruct-AWQ`), single GPU (SM89), batch size 1,
  `enforce_eager=True`, prefix-caching disabled.
- Performance conclusions do not transfer to SM90/production configurations; accuracy
  numbers are only comparable at a fixed sequence length and token set.
- Online H2O/SnapKV eviction and multi-GPU/cloud replication are out of scope for this
  hardware; they are documented as future work.

## License

Research code. See repository settings for license details.
