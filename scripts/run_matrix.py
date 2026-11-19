#!/usr/bin/env python
"""一键跑「KV dtype × seqlen × batch」矩阵并汇总 Pareto（第 2–3 周核心交付）。

每个组合启动独立 benchmark.py 子进程（KV dtype 无法在同一引擎内切换），
统一 meta（dtype/seed/utilization/warmup/repeat）保证跨实验可比。
量化 KV dtype 自动注入 flashinfer JIT 环境（CUDA_HOME/PATH，软链由 patch 脚本建好）。
单个组合失败会记录并跳过，不中断全矩阵；最后汇总 Pareto 表 + 失败清单。

用法：
  conda activate infer
  # 7B 真实矩阵（模型下完后）
  python scripts/run_matrix.py \
      --model /home/dwyane/inference-research/models/Qwen2.5-7B-Instruct-AWQ \
      --kv-dtypes auto,float16,fp8_e4m3 \
      --seqlens 2048,8192 --batches 1,4 \
      --gpu-memory-utilization 0.8 --out-dir runs/qwen7b_matrix

  # 小模型冒烟
  python scripts/run_matrix.py --model facebook/opt-125m \
      --kv-dtypes auto,float16,fp8_e4m3 --seqlens 128,256 --batches 1 \
      --gpu-memory-utilization 0.5 --max-tokens 8 --repeat 1 --warmup 0 \
      --out-dir runs/matrix_smoke
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

from run_matrix_core import expand_matrix, build_cmd, needs_jit_env


def jit_env():
    """flashinfer JIT 编译所需环境（本机 pip CUDA 布局；软链由 patch_flashinfer_ctk 建好）。"""
    sp = os.path.dirname(os.path.dirname(sys.executable))
    site = os.path.join(sp, "lib", f"python{sys.version_info.major}.{sys.version_info.minor}",
                        "site-packages")
    cu13 = os.path.join(site, "nvidia", "cu13")
    env = os.environ.copy()
    env["TMPDIR"] = os.environ.get("TMPDIR", os.path.expanduser("~/.pip-tmp"))
    env.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), "inference-research", ".hf"))
    env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    if os.path.isdir(cu13):
        env["CUDA_HOME"] = cu13
        env["PATH"] = os.path.join(cu13, "bin") + os.pathsep + env.get("PATH", "")
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    ap.add_argument("--kv-dtypes", default="auto,float16,fp8_e4m3")
    ap.add_argument("--seqlens", default="2048,8192,32768")
    ap.add_argument("--batches", default="1,4")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--max-num-batched-tokens", type=int, default=None,
                    help="限制 profile logits 峰值；8GB 卡跑 152k 词表模型时设 512")
    ap.add_argument("--kv-cache-memory-bytes", type=int, default=None,
                    help="显式 KV 池字节数；8GB 卡 fp8 KV 必用（避免 util 两难）")
    ap.add_argument("--attention-backend", default=None,
                    help="强制 attention 后端；per-token-head KV 量化须 TRITON_ATTN")
    ap.add_argument("--out-dir", default="runs/matrix")
    args = ap.parse_args()

    dtypes = [x.strip() for x in args.kv_dtypes.split(",") if x.strip()]
    seqlens = [int(x) for x in args.seqlens.split(",") if x.strip()]
    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    combos = expand_matrix(dtypes, seqlens, batches)
    os.makedirs(args.out_dir, exist_ok=True)

    print(json.dumps({
        "matrix": {"kv_dtypes": dtypes, "seqlens": seqlens, "batches": batches},
        "n_combos": len(combos),
        "model": args.model,
        "meta": {"dtype": "float16", "seed": 0, "warmup": args.warmup,
                 "repeat": args.repeat, "gpu_memory_utilization": args.gpu_memory_utilization,
                 "enforce_eager": args.enforce_eager, "max_tokens": args.max_tokens,
                 "max_num_batched_tokens": args.max_num_batched_tokens,
                 "kv_cache_memory_bytes": args.kv_cache_memory_bytes,
                 "attention_backend": args.attention_backend},
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }, ensure_ascii=False, indent=2), flush=True)

    results, failures = [], []
    env = jit_env()
    for i, combo in enumerate(combos):
        name = f"s{combo['seqlen']}_b{combo['batch']}_kv{combo['kv_dtype']}"
        out = os.path.join(args.out_dir, f"bench_{name}.json")
        cmd = build_cmd(
            model=args.model, combo=combo, out=out,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enforce_eager=args.enforce_eager, warmup=args.warmup,
            repeat=args.repeat, max_tokens=args.max_tokens,
            max_num_batched_tokens=args.max_num_batched_tokens,
            kv_cache_memory_bytes=args.kv_cache_memory_bytes,
            attention_backend=args.attention_backend,
        )
        use_env = env if needs_jit_env(combo["kv_dtype"]) else None
        print(f"\n=== [{i+1}/{len(combos)}] {name} ===", flush=True)
        t0 = time.time()
        try:
            # JIT dtype 用注入环境；非量化用当前环境（干净、走 FLASH_ATTN）
            p = subprocess.run(cmd, env=use_env, timeout=1200)
            if p.returncode != 0 or not os.path.exists(out):
                failures.append({"combo": combo, "reason": f"exit={p.returncode}"})
                print(f"FAIL {name} (exit={p.returncode})", flush=True)
            else:
                with open(out, encoding="utf-8") as f:
                    results.append({"combo": combo, "json": out, "data": json.load(f)})
                print(f"OK {name} ({time.time()-t0:.1f}s)", flush=True)
        except subprocess.TimeoutExpired:
            failures.append({"combo": combo, "reason": "timeout 1200s"})
            print(f"TIMEOUT {name}", flush=True)
        except Exception as e:
            failures.append({"combo": combo, "reason": str(e)[:200]})
            print(f"ERROR {name}: {e}", flush=True)

    # 汇总 Pareto（复用已测过的 make_pareto_table.build_table / render）
    from make_pareto_table import build_table, render
    rows, frontier = build_table([r["data"] for r in results])
    md = render(rows, frontier)
    summary = os.path.join(args.out_dir, "matrix_summary.md")
    with open(summary, "w", encoding="utf-8") as f:
        f.write(md + "\n\n")
        f.write("## 失败组合\n\n")
        if failures:
            for fl in failures:
                f.write(f"- {fl['combo']}: {fl['reason']}\n")
        else:
            f.write("无\n")
    manifest = os.path.join(args.out_dir, "manifest.json")
    with open(manifest, "w", encoding="utf-8") as f:
        json.dump({"n_success": len(results), "n_fail": len(failures),
                   "failures": failures, "json_files": [r["json"] for r in results]},
                  f, ensure_ascii=False, indent=2)
    print(f"\n=== MATRIX DONE: {len(results)} ok / {len(failures)} fail ===")
    print(md)
    print("wrote", summary, "and", manifest)


if __name__ == "__main__":
    main()
