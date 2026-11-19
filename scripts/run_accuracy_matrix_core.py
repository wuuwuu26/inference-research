"""精度矩阵编排纯逻辑（无引擎/GPU/文件遍历副作用之外依赖，可单测）。"""
import glob
import os
import sys


def build_accuracy_cmd(model, kv_dtype, seqlens, out, dtype, seed,
                       gpu_memory_utilization, enforce_eager, n_windows,
                       max_text_chars, script="scripts/accuracy.py",
                       max_num_batched_tokens=None, kv_cache_memory_bytes=None,
                       attention_backend=None):
    """构造单个 accuracy.py 子进程命令，对所有 KV dtype 统一 meta。"""
    cmd = [
        sys.executable, "-u", script,
        "--model", model,
        "--kv-cache-dtype", kv_dtype,
        "--seqlens", ",".join(str(s) for s in seqlens),
        "--n-windows", str(n_windows),
        "--max-text-chars", str(max_text_chars),
        "--dtype", dtype,
        "--seed", str(seed),
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        "--out", out,
    ]
    if enforce_eager:
        cmd.append("--enforce-eager")
    if max_num_batched_tokens is not None:
        cmd += ["--max-num-batched-tokens", str(max_num_batched_tokens)]
    if kv_cache_memory_bytes is not None:
        cmd += ["--kv-cache-memory-bytes", str(kv_cache_memory_bytes)]
    if attention_backend is not None:
        cmd += ["--attention-backend", attention_backend]
    return cmd


def collect_acc_files(out_dir):
    """收集目录下所有 accuracy JSON（用于喂给 degradation.py）。"""
    return sorted(glob.glob(os.path.join(out_dir, "acc_*.json")))
