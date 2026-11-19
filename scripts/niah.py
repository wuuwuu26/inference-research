#!/usr/bin/env python
"""NIAH（大海捞针）两类 needle 评测（Task 5）。

两类 needle 都测（用户已定口径，设计文档 §评测协议 ④）：
  - 保留区 needle（``sink`` 近开头 + ``end`` 最近窗口）：sanity，验证驱逐没坏；
  - 被驱逐区 needle（``middle`` = context//2）：量化 tradeoff，middle≈0 是**核心证据**、
    不是 bug；schema 容纳 0，落盘 note 明确标注为预期 tradeoff。

对照：``clean``（不设驱逐 env 的全注意力）与 ``streamingllm``（设 env）都测，
看驱逐对 middle 的影响。两种口径不能同引擎切换（env 建引擎时读一次），故
``run_niah`` 接受零参语义的**引擎工厂**，每次建引擎前切换 env、顺序创建/close、
返回前还原 env（与 Task 4 ``run_ppl_dual`` 同语义）。

超物理容量：clean 16K 在 ``check_enough_kv_cache_memory`` 被拒（本机 KV 池上限
~10.9K token）；该点 accuracy 记 ``None`` + ``status=unavailable`` + note/错误文本，
streamingllm 16K 靠 sink+window 仍可跑。绝不填伪造数字冒充 clean 对照。

用法（本机固定协议，同 Task 4）：
  conda activate infer
  python scripts/niah.py --strategy streamingllm \
      --context-lens 8192,16384 --sink-len 32 --window 256 \
      --out-dir runs/qwen7b_evict
"""
import os

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import argparse
import json
import platform
from datetime import datetime, timezone

# Task 1/2/3 的精确 env 命名（勿改名）。
ENV_SPEC = "VLLM_EVICT_SPEC"
ENV_SINK_LEN = "VLLM_EVICT_SINK_LEN"
ENV_WINDOW = "VLLM_EVICT_WINDOW"
ENV_KEYS = (ENV_SPEC, ENV_SINK_LEN, ENV_WINDOW)
SPEC_VALUE = "streamingllm"

# NIAH 固定模板（brief 精确值）。
FILL_TEXT = "The sky is blue. "
NEEDLE = "The secret code is 7391."
QUESTION = "\nQuestion: What is the secret code?\nAnswer:"
ANSWER = "7391"
# 生成预算：brief 字面写 "8 token"，但实测 needle 模板 "The secret code is 7391."
# 的答案是 10 个 token（[785,6234,2038,374,220,22,18,24,16,13]），greedy 下模型
# 逐字复写需 9 个 token 才凑齐 "7391"（8 个只到 "739"，第 9 个才是 "1"）。且
# CONTEXT_SLACK=8 会让 vLLM 把 max_model_len 设为 context_len+8，进一步把生成
# 硬截断在 8 token —— 两因叠加导致初版所有格子（含 clean 全注意力 sink/end）
# 全部假 0.0。数据诚实优先：改为 max_tokens=16 + slack=32，使评测真正度量
# "能否检索到 needle"，而非度量生成预算是否够复制答案（详见 task-5-report.md）。
MAX_NEW_TOKENS = 16
CONTEXT_SLACK = 32  # max_model_len = context_len + SLACK（>= MAX_NEW_TOKENS 留生成余量）

DEFAULT_MODEL = "/home/dwyane/inference-research/models/Qwen2.5-7B-Instruct-AWQ"
DEFAULT_KV_CACHE_BYTES = 322122547
NAIAH_MODE = "niah:clean_full_attention + evicted_mask(sink+window)"

_TOKENIZER_CACHE = {}


def _load_tokenizer(model=DEFAULT_MODEL):
    """延迟加载真实 tokenizer（单测不触发，避免 import transformers）。"""
    key = model
    if key not in _TOKENIZER_CACHE:
        from transformers import AutoTokenizer
        _TOKENIZER_CACHE[key] = AutoTokenizer.from_pretrained(
            model, trust_remote_code=True)
    return _TOKENIZER_CACHE[key]


def _tokenize(tokenizer, text):
    """把文本转成 token id list；兼容返回 .input_ids 的 HF tokenizer 与测试替身。"""
    out = tokenizer(text, return_tensors="pt")
    ids = out.input_ids
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    return list(ids[0]) if ids and isinstance(ids[0], (list, tuple)) else list(ids)


def build_niah_prompt(context_len, needle_pos, needle=NEEDLE, tokenizer=None,
                      fill_text=FILL_TEXT, question=QUESTION):
    """把 needle 放到 ``needle_pos`` 对应的 token 位置，question 放末尾。

    返回 ``(prompt_ids, answer)``：
      - ``sink``   : needle 起点 token 8（落在 sink 段，sink_len=32）；
      - ``middle`` : needle 起点 token ``context_len // 2``（被驱逐区）；
      - ``end``    : needle 起点 token ``context_len - 64``（最近窗口内，window=256）。
    构造：prefix(filler[:idx]) + needle_ids + suffix(filler) + question_ids，
    总长恰为 ``context_len``（filler 足够长时）。answer = "7391"。
    """
    if needle_pos == "sink":
        idx = 8
    elif needle_pos == "middle":
        idx = context_len // 2
    elif needle_pos == "end":
        idx = context_len - 64
    else:
        raise ValueError(f"未知 needle_pos: {needle_pos!r}（应为 sink/middle/end）")

    if tokenizer is None:
        tokenizer = _load_tokenizer()
    needle_ids = _tokenize(tokenizer, needle)
    question_ids = _tokenize(tokenizer, question)

    # 生成足够长的 filler token 流（重复填充文本）。
    filler_ids = []
    while len(filler_ids) < context_len + len(needle_ids) + len(question_ids):
        filler_ids.extend(_tokenize(tokenizer, fill_text))

    suffix_need = context_len - idx - len(needle_ids) - len(question_ids)
    if suffix_need < 0:
        raise ValueError(
            f"context_len={context_len} 太小，无法在 pos={needle_pos}(idx={idx}) "
            f"放下 needle({len(needle_ids)}) + question({len(question_ids)})")
    prompt_ids = (
        filler_ids[:idx]
        + needle_ids
        + filler_ids[:suffix_need]
        + question_ids
    )
    return prompt_ids, ANSWER


def _generate_and_score(engine, prompt_ids, answer):
    """greedy 生成 MAX_NEW_TOKENS token，检查输出是否含 answer → 1.0/0.0。"""
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS)
    out = engine.generate([{"prompt_token_ids": prompt_ids}], sp)[0]
    text = out.outputs[0].text if getattr(out, "outputs", None) else ""
    return 1.0 if answer in text else 0.0


def _set_evict_env(strategy, sink_len, window_size):
    """设置驱逐 env；clean 口径传 None 清除全部驱逐 env。"""
    if strategy:
        os.environ[ENV_SPEC] = strategy
        os.environ[ENV_SINK_LEN] = str(sink_len)
        os.environ[ENV_WINDOW] = str(window_size)
    else:
        for k in ENV_KEYS:
            os.environ.pop(k, None)


def run_niah(llm, context_lens, positions=("sink", "middle", "end"),
             strategies=("clean", SPEC_VALUE), tokenizer=None,
             needle=NEEDLE, sink_len=32, window_size=256):
    """用引擎工厂跑 NIAH，返回 ``{strategy: {context_len: {position: cell}}}``。

    ``llm`` 是零参语义的引擎工厂（接受可选 ``max_model_len``），每次调用按当前
    env 新建引擎。对每个 (strategy, context_len) 建一个 ``max_model_len=cl+8`` 的
    引擎，在该引擎上跑所有 position，然后 close——避免 clean 16K 启动失败时
    影响 clean 8K，也避免两份 5.2GB 权重显存叠加。

    每个 cell = ``{"accuracy": float|None, "n": int, "status": "ok"|"unavailable",
    "error": str(可选), "note": str(可选)}``。clean 超容量失败如实记 None + note，
    绝不伪造数字。
    """
    factory = llm
    snapshot = {k: os.environ.get(k) for k in ENV_KEYS}
    result = {}
    try:
        for strategy in strategies:
            result[strategy] = {}
            for cl in context_lens:
                key = str(cl)
                result[strategy][key] = {}
                # 建引擎**之前**切换 env（引擎工厂读 env）。
                _set_evict_env(strategy if strategy != "clean" else None,
                               sink_len, window_size)
                engine = None
                try:
                    engine = factory(max_model_len=cl + CONTEXT_SLACK)
                    for pos in positions:
                        prompt_ids, answer = build_niah_prompt(
                            cl, pos, needle, tokenizer=tokenizer)
                        acc = _generate_and_score(engine, prompt_ids, answer)
                        result[strategy][key][pos] = {
                            "accuracy": acc, "n": 1, "status": "ok",
                        }
                except Exception as exc:  # clean 超容量等如实记为不可用
                    msg = f"{type(exc).__name__}: {exc}"
                    note = (
                        "超物理容量无法 clean 对照：clean 引擎在 "
                        "check_enough_kv_cache_memory 阶段被拒（本机 KV 池上限 ~10.9K token），"
                        "accuracy 记 null，绝不用 evicted 数字冒充 clean"
                        if strategy == "clean" else "streamingllm 引擎启动/评测失败"
                    )
                    for pos in positions:
                        result[strategy][key][pos] = {
                            "accuracy": None, "n": 1, "status": "unavailable",
                            "error": msg[:500], "note": note,
                        }
                finally:
                    # close 在读下一个 env 之前，避免显存叠加。
                    if engine is not None:
                        try:
                            engine.close()
                        except Exception:
                            pass
    finally:
        for k, v in snapshot.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return result


def build_meta(strategy, context_lens, mbt, kv_dtype, sink_len, window_size,
               **extra):
    """落盘 meta；协议字段必含，明确两类 needle 与 middle≈0 口径。"""
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "strategy": strategy,
        "niah_mode": NAIAH_MODE,
        "mbt": mbt,
        "max_num_batched_tokens": mbt,
        "kv_dtype": kv_dtype,
        "kv_cache_dtype": kv_dtype,
        "sink_len": sink_len,
        "window_size": window_size,
        "context_lens": context_lens,
        "needle": NEEDLE,
        "answer": ANSWER,
        "max_new_tokens": MAX_NEW_TOKENS,
        "generation_budget_note": ("答案 '7391' 在 Qwen tokenizer 下为 10 token，"
                                   "greedy 复写需 >=9 token；brief 字面 8 token 会把答案"
                                   "截断到 '739' 造成假 0.0，故用 16（+slack32）以真实度量检索能力"),
        "python": platform.python_version(),
        "note": ("两类 needle：sink/end=保留区 sanity；middle=被驱逐区 tradeoff，"
                 "middle≈0 为预期核心证据而非 bug；clean 与 streamingllm 同协议对照"),
    }
    meta.update(extra)
    return meta


def make_niah_doc(strategy, scores, meta, status="niah_done", note=None):
    """组装落盘 JSON；note 必须标注 middle≈0 是预期 tradeoff。"""
    m = dict(meta)
    m["strategy"] = strategy
    default_note = (
        "NIAH 两类 needle：sink(近开头,sink段)/end(context-64,最近窗口) 属保留区，"
        "accuracy 应≈1 验证没坏；middle(context//2) 落在被驱逐区，accuracy≈0 是"
        "预期 tradeoff（核心证据，不是 bug）。clean 超物理容量点 accuracy=null+"
        "status=unavailable，绝不伪造。"
    )
    doc = {
        "meta": m,
        "scores": scores,
        "status": status,
        "note": note or default_note,
    }
    return doc


def jit_env():
    """离线 + JIT 环境（与 accuracy_evict.jit_env 同口径）。"""
    import sys
    sp = os.path.dirname(os.path.dirname(sys.executable))
    site = os.path.join(sp, "lib",
                        f"python{sys.version_info.major}.{sys.version_info.minor}",
                        "site-packages")
    cu13 = os.path.join(site, "nvidia", "cu13")
    env = os.environ.copy()
    env["TMPDIR"] = env.get("TMPDIR", os.path.expanduser("~/.pip-tmp"))
    env.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"),
                                           "inference-research/.hf"))
    for k in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        env.setdefault(k, "1")
    env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    if os.path.isdir(cu13):
        env["CUDA_HOME"] = cu13
        env["PATH"] = os.path.join(cu13, "bin") + os.pathsep + env.get("PATH", "")
    return env


def make_engine_factory(args, max_num_batched_tokens, kv_cache_memory_bytes):
    """构造引擎工厂：每次调用按当前 env 新建一个 LLM 实例。"""
    def factory(max_model_len=None):
        from vllm import LLM
        from bench_core import build_engine_kwargs
        kwargs = build_engine_kwargs(
            model=args.model, dtype=args.dtype, seed=args.seed,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=max_model_len, enforce_eager=args.enforce_eager,
            trust_remote_code=True, kv_cache_dtype=args.kv_cache_dtype,
            max_num_batched_tokens=max_num_batched_tokens,
            kv_cache_memory_bytes=kv_cache_memory_bytes,
            attention_backend=args.attention_backend,
            enable_prefix_caching=False,  # 研究协议固定关闭
        )
        return LLM(**kwargs)
    return factory


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default=SPEC_VALUE)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--kv-cache-dtype", default="int8_per_token_head")
    ap.add_argument("--context-lens", default="8192,16384")
    ap.add_argument("--sink-len", type=int, default=32)
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.72)
    ap.add_argument("--max-num-batched-tokens", type=int, default=256)
    ap.add_argument("--kv-cache-memory-bytes", type=int,
                    default=DEFAULT_KV_CACHE_BYTES)
    ap.add_argument("--attention-backend", default="TRITON_ATTN")
    ap.add_argument("--enforce-eager", action="store_true", default=True)
    ap.add_argument("--out-dir", default="runs/qwen7b_evict")
    args = ap.parse_args()

    if args.strategy != SPEC_VALUE:
        raise SystemExit(f"仅支持 strategy={SPEC_VALUE!r}，收到 {args.strategy!r}")

    env = jit_env()
    os.environ.update({k: v for k, v in env.items()
                       if k.startswith(("HF_", "TRANSFORMERS_", "VLLM_USE_",
                                        "CUDA_HOME", "TMPDIR"))})

    context_lens = [int(x) for x in args.context_lens.split(",") if x.strip()]
    os.makedirs(args.out_dir, exist_ok=True)
    meta = build_meta(
        strategy=args.strategy, context_lens=context_lens,
        mbt=args.max_num_batched_tokens, kv_dtype=args.kv_cache_dtype,
        sink_len=args.sink_len, window_size=args.window, model=args.model,
        dtype=args.dtype, seed=args.seed,
        gpu_memory_utilization=args.gpu_memory_utilization,
        kv_cache_memory_bytes=args.kv_cache_memory_bytes,
        attention_backend=args.attention_backend,
        enforce_eager=args.enforce_eager, enable_prefix_caching=False,
    )
    print(json.dumps({"meta": meta}, ensure_ascii=False, indent=2), flush=True)

    tokenizer = _load_tokenizer(args.model)
    factory = make_engine_factory(args, args.max_num_batched_tokens,
                                  args.kv_cache_memory_bytes)
    result = run_niah(
        factory, context_lens=context_lens,
        positions=("sink", "middle", "end"),
        strategies=("clean", SPEC_VALUE), tokenizer=tokenizer,
        sink_len=args.sink_len, window_size=args.window,
    )
    written = []
    for strategy, scores in result.items():
        doc = make_niah_doc(strategy, scores, meta)
        out = os.path.join(args.out_dir, f"niah_{strategy}.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=2)
        written.append(out)
        print(f"NIAH {strategy}: " + json.dumps(
            {cl: {p: c["accuracy"] for p, c in cells.items()}
             for cl, cells in scores.items()}, ensure_ascii=False), flush=True)
        print("->", out, flush=True)
    print(json.dumps({"written": written}, ensure_ascii=False, indent=2),
          flush=True)


if __name__ == "__main__":
    main()
