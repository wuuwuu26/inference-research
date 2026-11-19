#!/usr/bin/env python
"""PPL 双口径评测（Task 4）—— clean 全注意力 与 evicted-mask 严格分字段。

设计文档 §评测协议 ③：两种口径都报、都明确标注，禁止跨协议比数字：
  - ``clean``        ：不设驱逐 env 的全注意力引擎 PPL（与前几周基线可比）；
  - ``evicted_mask`` ：设 ``VLLM_EVICT_SPEC=streamingllm`` 的引擎 PPL
                       （真实反映驱逐策略损伤）。

两者**不能**在同一引擎内切换（env 在建引擎时读一次），因此 ``run_ppl_dual``
接受一个零参 ``llm_factory``，顺序创建两个引擎：
    清 env → 建 clean 引擎 → 算 PPL → close → 设 env → 建 evicted 引擎 → 算 PPL → close → 还原 env
close 在读下一个 env 之前发生，避免两份 5.2GB 显存叠加导致 OOM。

超物理容量：clean 16K 会被 ``check_enough_kv_cache_memory`` 拒绝（本机 KV 池上限
~10.9K token）；此时 clean 记 ``ppl=None`` + ``status=unavailable`` + 原因，
evicted 仍正常。绝不填一个伪造数字冒充 clean 对照。

用法（本机固定协议：int8_per_token_head / TRITON_ATTN / mbt256 / util0.72 /
kv-cache 322122547 / enforce_eager / no-prefix-caching / sink=32 window=256）：
  conda activate infer
  python scripts/accuracy_evict.py --strategy streamingllm \
      --seqlens 2048,4096,8192,10240,16384 \
      --sink-len 32 --window 256 --out-dir runs/qwen7b_evict
"""
import os

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import argparse
import json
import platform
from datetime import datetime, timezone

from accuracy import compute_ppl, make_windows
from bench_core import build_engine_kwargs

# Task 1/2/3 的精确 env 命名（勿改名）。
ENV_SPEC = "VLLM_EVICT_SPEC"
ENV_SINK_LEN = "VLLM_EVICT_SINK_LEN"
ENV_WINDOW = "VLLM_EVICT_WINDOW"
ENV_KEYS = (ENV_SPEC, ENV_SINK_LEN, ENV_WINDOW)
SPEC_VALUE = "streamingllm"

# 本机协议默认值（与 baseline_int8_10240 / task3_streamingllm_16384 一致）。
DEFAULT_MODEL = "/home/dwyane/inference-research/models/Qwen2.5-7B-Instruct-AWQ"
DEFAULT_KV_CACHE_BYTES = 322122547
DEFAULT_N_WINDOWS = 4
DEFAULT_MAX_TEXT_CHARS = 200000
PPL_MODE = "dual:clean_full_attention + evicted_mask"


def build_meta(strategy, mbt, kv_dtype, sink_len, window_size, **extra):
    """落盘 meta；六个协议字段必含，ppl_mode 显式标注双口径。"""
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "strategy": strategy,
        "ppl_mode": PPL_MODE,
        "mbt": mbt,
        "max_num_batched_tokens": mbt,
        "kv_dtype": kv_dtype,
        "kv_cache_dtype": kv_dtype,
        "sink_len": sink_len,
        "window_size": window_size,
        "python": platform.python_version(),
        "note": ("PPL 双口径分字段：clean=全注意力(可比基线)，evicted_mask=驱逐后"
                 "mask(真实损伤)；禁止跨口径比数字"),
    }
    meta.update(extra)
    return meta


def make_dual_doc(seqlen, dual, meta, status="ppl_dual_done", note=None):
    """组装落盘 JSON：scores[str(seqlen)] 下恰含 clean/evicted_mask 两键。"""
    m = dict(meta)
    m["seqlen"] = seqlen
    doc = {
        "meta": m,
        "scores": {str(seqlen): {
            "clean": dual["clean"],
            "evicted_mask": dual["evicted_mask"],
        }},
        "status": status,
    }
    if note:
        doc["note"] = note
    return doc


def _set_evict_env(strategy, sink_len, window_size):
    """设置驱逐 env；clean 口径调用时传 strategy=None 清除全部驱逐 env。"""
    if strategy:
        os.environ[ENV_SPEC] = strategy
        os.environ[ENV_SINK_LEN] = str(sink_len)
        os.environ[ENV_WINDOW] = str(window_size)
    else:
        for k in ENV_KEYS:
            os.environ.pop(k, None)


def run_ppl_dual(llm, windows, strategy=SPEC_VALUE,
                 sink_len=32, window_size=256):
    """用同一 windows 跑两种口径，返回 ``{"clean": {...}, "evicted_mask": {...}}``。

    ``llm`` 必须是零参可调用（引擎工厂），每次调用返回一个新的引擎实例
    （有 ``.close()``）。命名沿用 brief 的 ``run_ppl_dual(llm, windows)``，但语义是
    工厂而非单个引擎——因为两种口径需要不同 env、必须在建引擎前切换，单个引擎做不到。
    每个引擎创建前先把 env 切到对应口径；clean 先、evicted 后，各自 close。
    无论成功失败，函数返回前都把 env 还原到调用前的值。
    """
    factory = llm
    snapshot = {k: os.environ.get(k) for k in ENV_KEYS}
    out = {}

    def _run_mode(mode):
        # 每个口径都在创建引擎**之前**切换 env。
        _set_evict_env(strategy if mode == "evicted_mask" else None,
                       sink_len, window_size)
        engine = None
        try:
            engine = factory()
            result = compute_ppl(engine, windows)
            result = dict(result) if isinstance(result, dict) else {"ppl": result}
            result["ppl_mode"] = mode
            return result
        except Exception as exc:  # 起不来（如 clean 16K 超容量）如实记为不可用
            msg = f"{type(exc).__name__}: {exc}"
            unavailable = {
                "ppl": None,
                "ppl_mode": mode,
                "status": "unavailable",
                "error": msg[:500],
            }
            if mode == "clean":
                unavailable["note"] = (
                    "超物理容量无法 clean 对照：clean 引擎在 "
                    "check_enough_kv_cache_memory 阶段被拒（本机 KV 池上限 ~10.9K token），"
                    "ppl 记 null，绝不用 evicted 数字冒充 clean"
                )
            else:
                unavailable["note"] = "evicted 引擎启动/评测失败"
            return unavailable
        finally:
            # 关闭在读下一个 env 之前，避免显存叠加。
            if engine is not None:
                try:
                    engine.close()
                except Exception:
                    pass

    try:
        out["clean"] = _run_mode("clean")
        out["evicted_mask"] = _run_mode("evicted_mask")
    finally:
        for k, v in snapshot.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return {"clean": out["clean"], "evicted_mask": out["evicted_mask"]}


def make_engine_factory(args, max_model_len, max_num_batched_tokens,
                        kv_cache_memory_bytes):
    """构造零参引擎工厂：每次调用用当前 env 新建一个 LLM 实例。"""
    def factory():
        from vllm import LLM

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


def jit_env():
    """子进程/本进程离线 + JIT 环境（与 run_accuracy_matrix.jit_env 同口径）。"""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default=SPEC_VALUE,
                    help="驱逐策略；仅 streamingllm 已实现")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--kv-cache-dtype", default="int8_per_token_head")
    ap.add_argument("--seqlens", default="2048,4096,8192,10240,16384")
    ap.add_argument("--n-windows", type=int, default=DEFAULT_N_WINDOWS)
    ap.add_argument("--sink-len", type=int, default=32)
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--max-text-chars", type=int, default=DEFAULT_MAX_TEXT_CHARS)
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

    # 离线环境在 import transformers/datasets 之前注入。
    env = jit_env()
    os.environ.update({k: v for k, v in env.items()
                       if k.startswith(("HF_", "TRANSFORMERS_", "VLLM_USE_",
                                        "CUDA_HOME", "TMPDIR"))})

    seqlens = [int(x) for x in args.seqlens.split(",") if x.strip()]
    os.makedirs(args.out_dir, exist_ok=True)

    meta = build_meta(
        strategy=args.strategy, mbt=args.max_num_batched_tokens,
        kv_dtype=args.kv_cache_dtype, sink_len=args.sink_len,
        window_size=args.window, model=args.model, dtype=args.dtype,
        seqlens=seqlens, n_windows=args.n_windows, seed=args.seed,
        gpu_memory_utilization=args.gpu_memory_utilization,
        kv_cache_memory_bytes=args.kv_cache_memory_bytes,
        attention_backend=args.attention_backend,
        enforce_eager=args.enforce_eager, enable_prefix_caching=False,
    )
    print(json.dumps({"meta": meta}, ensure_ascii=False, indent=2), flush=True)

    from transformers import AutoTokenizer
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n".join(ds["text"])[:args.max_text_chars]
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    print(f"wikitext test chars used = {len(text)}", flush=True)

    written = []
    for sl in seqlens:
        windows = make_windows(tokenizer, text, sl, args.n_windows)
        if not windows:
            print(f"--- seqlen={sl}: 无有效窗口，跳过 ---", flush=True)
            continue
        print(f"--- PPL 双口径 @ seqlen={sl} (n_windows={len(windows)}) ---",
              flush=True)
        # 固定 KV 预算（同显存预算可比的 Pareto 协议）：全 seqlen 统一 322122547
        # （~11K token 物理上限）。clean 16K 会在此预算下被 check_enough_kv_cache_memory
        # 拒绝 → 记 null；evicted 16K 靠 sink+window 仍可启动（与 Task3 同协议）。
        kv_bytes = args.kv_cache_memory_bytes
        factory = make_engine_factory(args, sl + 8, args.max_num_batched_tokens,
                                      kv_bytes)
        dual = run_ppl_dual(factory, windows, strategy=args.strategy,
                            sink_len=args.sink_len, window_size=args.window)
        doc = make_dual_doc(sl, dual, meta)
        out = os.path.join(args.out_dir, f"ppl_{args.strategy}_{sl}.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=2)
        written.append(out)
        print(f"PPL@{sl}: clean={dual['clean']['ppl']} "
              f"evicted_mask={dual['evicted_mask']['ppl']} -> {out}", flush=True)

    print(json.dumps({"written": written}, ensure_ascii=False, indent=2),
          flush=True)


if __name__ == "__main__":
    main()
