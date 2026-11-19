#!/usr/bin/env python
"""一键跑「KV dtype × 上下文长度」PPL 精度矩阵 + 自动退化分析。

对每个 KV dtype 启动独立 accuracy.py（KV dtype 无法同引擎切换），
统一 meta（weight dtype/seed/utilization/n_windows）保证可比；
全部跑完自动调 degradation.py 检测长上下文反常点。

用法：
  conda activate infer
  python scripts/run_accuracy_matrix.py \
      --model /home/dwyane/inference-research/models/Qwen2.5-7B-Instruct-AWQ \
      --kv-dtypes auto,float16,fp8_e4m3 --seqlens 2048,8192,32768 \
      --gpu-memory-utilization 0.8 --out-dir runs/qwen7b_acc
"""
import argparse
import json
import os
import subprocess
import sys
import time

from run_accuracy_matrix_core import build_accuracy_cmd, collect_acc_files


def jit_env():
    """量化 KV 的 flashinfer JIT 环境（软链/CTK 已由 patch 脚本固化）。"""
    sp = os.path.dirname(os.path.dirname(sys.executable))
    site = os.path.join(sp, "lib", f"python{sys.version_info.major}.{sys.version_info.minor}",
                        "site-packages")
    cu13 = os.path.join(site, "nvidia", "cu13")
    env = os.environ.copy()
    env["TMPDIR"] = env.get("TMPDIR", os.path.expanduser("~/.pip-tmp"))
    env.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), "inference-research/.hf"))
    env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    # wikitext 已缓存，但 Hub 联网检查会让精度矩阵在引擎启动前挂起（实测 560s+ 无产物）。
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("HF_DATASETS_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    if os.path.isdir(cu13):
        env["CUDA_HOME"] = cu13
        env["PATH"] = os.path.join(cu13, "bin") + os.pathsep + env.get("PATH", "")
    return env


def needs_jit(kv_dtype):
    d = kv_dtype.lower()
    return not any(d.startswith(p) for p in ("auto", "float16", "bfloat16", "float32"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    ap.add_argument("--kv-dtypes", default="auto,float16,fp8_e4m3")
    ap.add_argument("--seqlens", default="2048,8192,32768")
    ap.add_argument("--n-windows", type=int, default=4)
    ap.add_argument("--max-text-chars", type=int, default=200000)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--jump-ratio", type=float, default=2.0)
    ap.add_argument("--max-num-batched-tokens", type=int, default=None,
                    help="限制 profile logits 峰值；8GB 卡跑 152k 词表模型时设 512")
    ap.add_argument("--kv-cache-memory-bytes", type=int, default=None,
                    help="显式 KV 池字节数；8GB 卡 fp8 KV 必用（避免 util 两难）")
    ap.add_argument("--attention-backend", default=None,
                    help="强制 attention 后端；per-token-head KV 量化须 TRITON_ATTN")
    ap.add_argument("--out-dir", default="runs/acc_matrix")
    args = ap.parse_args()

    dtypes = [x.strip() for x in args.kv_dtypes.split(",") if x.strip()]
    seqlens = [int(x) for x in args.seqlens.split(",") if x.strip()]
    os.makedirs(args.out_dir, exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)

    print(json.dumps({
        "kv_dtypes": dtypes, "seqlens": seqlens, "model": args.model,
        "meta": {"dtype": args.dtype, "seed": args.seed, "n_windows": args.n_windows,
                 "gpu_memory_utilization": args.gpu_memory_utilization,
                 "enforce_eager": args.enforce_eager, "max_text_chars": args.max_text_chars,
                 "max_num_batched_tokens": args.max_num_batched_tokens,
                 "kv_cache_memory_bytes": args.kv_cache_memory_bytes,
                 "attention_backend": args.attention_backend},
    }, ensure_ascii=False, indent=2), flush=True)

    env = jit_env()
    results, failures = [], []
    for i, kv in enumerate(dtypes):
        out = os.path.join(args.out_dir, f"acc_{kv}.json")
        cmd = build_accuracy_cmd(
            model=args.model, kv_dtype=kv, seqlens=seqlens, out=out,
            dtype=args.dtype, seed=args.seed,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enforce_eager=args.enforce_eager, n_windows=args.n_windows,
            max_text_chars=args.max_text_chars,
            script=os.path.join(here, "accuracy.py"),
            max_num_batched_tokens=args.max_num_batched_tokens,
            kv_cache_memory_bytes=args.kv_cache_memory_bytes,
            attention_backend=args.attention_backend,
        )
        use_env = env  # 所有 dtype 都继承离线 + JIT 环境（非量化也需 HF 离线）
        print(f"\n=== [{i+1}/{len(dtypes)}] PPL matrix kv={kv} ===", flush=True)
        t0 = time.time()
        try:
            p = subprocess.run(cmd, env=use_env, cwd=root, timeout=2400)
            if p.returncode != 0 or not os.path.exists(out):
                failures.append({"kv_dtype": kv, "reason": f"exit={p.returncode}"})
                print(f"FAIL {kv} (exit={p.returncode})", flush=True)
            else:
                results.append({"kv_dtype": kv, "json": out})
                print(f"OK {kv} ({time.time()-t0:.1f}s)", flush=True)
        except subprocess.TimeoutExpired:
            failures.append({"kv_dtype": kv, "reason": "timeout 2400s"})
            print(f"TIMEOUT {kv}", flush=True)
        except Exception as e:
            failures.append({"kv_dtype": kv, "reason": str(e)[:200]})
            print(f"ERROR {kv}: {e}", flush=True)

    # 自动退化分析
    acc_files = collect_acc_files(args.out_dir)
    summary = None
    if acc_files:
        deg_cmd = [sys.executable, os.path.join(here, "degradation.py"),
                   *acc_files, "--jump-ratio", str(args.jump_ratio),
                   "--out", os.path.join(args.out_dir, "degradation.md")]
        print("\n=== 退化分析 ===", flush=True)
        subprocess.run(deg_cmd, cwd=root)
        summary = os.path.join(args.out_dir, "degradation.md")

    with open(os.path.join(args.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"n_success": len(results), "n_fail": len(failures),
                   "failures": failures, "acc_files": acc_files,
                   "degradation": summary}, f, ensure_ascii=False, indent=2)
    print(f"\n=== ACC MATRIX DONE: {len(results)} ok / {len(failures)} fail ===")
    if summary:
        print("degradation report:", summary)


if __name__ == "__main__":
    main()
