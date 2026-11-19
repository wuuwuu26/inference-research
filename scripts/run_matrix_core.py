"""矩阵 orchestrator 纯逻辑（无子进程/GPU 依赖，可单测）。

7B 实验要跑 KV dtype × seqlen × batch 矩阵；KV dtype 在同一引擎内无法切换，
故每个组合启动独立 benchmark.py 子进程，统一 meta 保证可比。这里只放可测的
纯函数：组合展开、命令构造、JIT 环境判断。
"""
import sys

# 需要 flashinfer JIT（CUDA_HOME/PATH/软链）的量化 KV dtype 前缀。
DEFAULT_JIT_DTYPES = ("fp8", "int8", "int4", "nvfp4", "turboquant", "octave", "ultraquant")

# 非量化 dtype：本机统一走 FLASH_ATTN 后端，性能对比干净。
NON_QUANT_DTYPES = ("auto", "float16", "bfloat16", "float32")


def expand_matrix(kv_dtypes, seqlens, batches):
    """笛卡尔积，顺序稳定（dtype → seqlen → batch）。"""
    return [
        {"kv_dtype": d, "seqlen": s, "batch": b}
        for d in kv_dtypes for s in seqlens for b in batches
    ]


def needs_jit_env(kv_dtype):
    """量化 KV dtype 需要 flashinfer JIT 编译环境；非量化走预编译 FLASH_ATTN。"""
    d = kv_dtype.lower()
    if d in NON_QUANT_DTYPES:
        return False
    return any(d.startswith(p) for p in DEFAULT_JIT_DTYPES)


def build_cmd(model, combo, out, gpu_memory_utilization, enforce_eager,
              warmup, repeat, max_tokens, script="scripts/benchmark.py",
              max_num_batched_tokens=None, kv_cache_memory_bytes=None,
              attention_backend=None):
    """构造单个 benchmark 子进程命令。核心 meta 参数全程一致以保证跨实验可比。"""
    cmd = [
        sys.executable, "-u", script,
        "--model", model,
        "--kv-cache-dtype", combo["kv_dtype"],
        "--seqlen", str(combo["seqlen"]),
        "--batch", str(combo["batch"]),
        "--max-tokens", str(max_tokens),
        "--warmup", str(warmup),
        "--repeat", str(repeat),
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        "--dtype", "float16",
        "--seed", "0",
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
