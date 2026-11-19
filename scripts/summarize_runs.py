#!/usr/bin/env python
"""把多个 runs 目录的 benchmark JSON 汇总成一张 Pareto 表（含 KV 容量换算）。

为什么需要：KV dtype 无法在同一引擎内切换，实测分散在多个目录
（float16/fp8 在 runs/qwen7b_matrix，int8+TRITON 在 runs/qwen7b_matrix_triton）。
论文表格必须一次读全，且显式给出「KV 池字节 → 可服务 token 数」，
因为本研究的核心结论是容量而非速度。

用法：
  python scripts/summarize_runs.py runs/qwen7b_matrix runs/qwen7b_matrix_triton \
      --out runs/qwen7b_summary.md
"""
import argparse
import glob
import json
import os
import sys

MODEL_LAYERS = 28
MODEL_KV_HEADS = 4
HEAD_DIM = 128

_BITS = {
    "auto": 16, "float16": 16, "bfloat16": 16, "float32": 32,
    "fp8": 8, "fp8_e4m3": 8, "fp8_e5m2": 8, "fp8_inc": 8,
    "fp8_per_token_head": 8, "int8_per_token_head": 8,
    "int4_per_token_head": 4,
}


def kv_bits(kv_dtype):
    """KV dtype → 每元素位数（本机支持的四类 + 别名）。"""
    key = (kv_dtype or "auto").lower()
    if key not in _BITS:
        raise ValueError(f"unknown kv_cache_dtype: {kv_dtype!r}")
    return _BITS[key]


def kv_bytes_per_token(kv_dtype, layers=MODEL_LAYERS,
                       kv_heads=MODEL_KV_HEADS, head_dim=HEAD_DIM):
    """每 token 的 KV 字节数 = 层 × 2(K,V) × KV头 × head_dim × 字节/元素。"""
    return layers * 2 * kv_heads * head_dim * kv_bits(kv_dtype) // 8


def capacity_tokens(kv_pool_bytes, kv_dtype):
    """给定 KV 池字节，可服务的 token 上限（向下取整）。"""
    return int(kv_pool_bytes) // kv_bytes_per_token(kv_dtype)


def load_runs(dirs):
    """读取所有目录下的 bench_*.json（跳过失败/临时文件）。"""
    out = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "bench_*.json"))):
            with open(f, encoding="utf-8") as fh:
                out.append((f, json.load(fh)))
    return out


def build_rows(runs):
    rows = []
    for path, data in runs:
        m, a = data["meta"], data["aggregate"]
        kv = m.get("kv_cache_dtype", "auto")
        pool = m.get("kv_cache_memory_bytes")
        rows.append({
            "path": path,
            "kv": kv,
            "backend": m.get("attention_backend") or "AUTO",
            "seqlen": m.get("seqlen"),
            "batch": m.get("batch"),
            "ttft_ms": a["ttft_s"]["mean"] * 1000,
            "tpot_ms": a["tpot_ms"]["mean"],
            "tok_s": a["throughput_tok_s"]["mean"],
            "pool_bytes": pool,
            "capacity": capacity_tokens(pool, kv) if pool else None,
            "used_gb": a.get("peak_mem_gb", {}).get("mean"),
        })
    return rows


def render(rows):
    lines = [
        "# 7B KV 量化 Pareto（真实实测汇总）",
        "",
        "> 口径：batch 1、enforce_eager、max_tokens=32、seed=0、warmup=1、repeat=2。",
        "> `容量` 由 KV 池字节 / 每 token 字节换算（float16 56KiB、8-bit 28KiB、4-bit 14KiB）。",
        "> `整卡used` 含桌面 UI 与 PyTorch 缓存，不是 KV 池大小；容量以 vLLM `GPU KV cache size` 为准。",
        "",
        "| KV dtype | 后端 | seqlen | TTFT(ms) | TPOT(ms) | tok/s | KV池(GiB) | 容量(tok) | 整卡used(GB) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(rows, key=lambda x: (x["kv"], x["backend"], x["seqlen"] or 0)):
        pool = f"{r['pool_bytes'] / 2**30:.2f}" if r["pool_bytes"] else "自动"
        cap = f"{r['capacity']:,}" if r["capacity"] else "自动"
        used = f"{r['used_gb']:.2f}" if r["used_gb"] is not None else "-"
        lines.append(
            f"| {r['kv']} | {r['backend']} | {r['seqlen']} | {r['ttft_ms']:.2f} | "
            f"{r['tpot_ms']:.2f} | {r['tok_s']:.2f} | {pool} | {cap} | {used} |"
        )
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default="runs/qwen7b_summary.md")
    args = ap.parse_args()

    rows = build_rows(load_runs(args.dirs))
    if not rows:
        print("no bench_*.json found", file=sys.stderr)
        sys.exit(1)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(render(rows))
    print(render(rows))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
