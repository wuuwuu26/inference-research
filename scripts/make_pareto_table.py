#!/usr/bin/env python
"""把多份 benchmark JSON 汇总成 Pareto 表（第 1 周交付物 #2）。

用法：
  python scripts/make_pareto_table.py runs/bench_*.json --out runs/pareto.md

表按 (model, seqlen, batch) 组织，每行给出 TTFT/TPOT/吞吐/峰值显存均值，
并用双目标 (TTFT↓, 峰值显存↓) 计算 Pareto 前沿、在前沿行打 ★。
纯逻辑在 build_table（可单测）；本文件只负责读 JSON / 渲染 Markdown。
"""
import argparse
import glob
import json
import os

from bench_core import pareto_frontier


def build_table(runs):
    """输入若干 benchmark 结果 dict，返回 (rows, frontier_names)。

    rows: 每份结果一行，字段 name/model/seqlen/batch/dtype/ttft_ms/tpot_ms/
          throughput_tok_s/peak_mem_gb/tokens_out；aggregate 缺指标则跳过该行。
    frontier: 以 (ttft↓, peak_mem_gb↓) 计算的 Pareto 前沿行 name 列表。
    """
    rows = []
    for d in runs:
        meta = d.get("meta", {})
        agg = d.get("aggregate", {})
        if "ttft_s" not in agg or "peak_mem_gb" not in agg:
            continue
        ttft = agg["ttft_s"]
        tpot = agg.get("tpot_ms")
        tput = agg.get("throughput_tok_s")
        peak = agg["peak_mem_gb"]
        kv_dtype = meta.get("kv_cache_dtype", "auto")
        name = (f"{meta.get('model','?')}_s{meta.get('seqlen','?')}"
                f"_b{meta.get('batch','?')}_kv{kv_dtype}")
        rows.append({
            "name": name,
            "model": meta.get("model"),
            "dtype": meta.get("dtype"),
            "kv_cache_dtype": kv_dtype,
            "seqlen": meta.get("seqlen"),
            "batch": meta.get("batch"),
            "ttft_ms": (ttft.get("mean") * 1000) if ttft and ttft.get("mean") is not None else None,
            "tpot_ms": tpot.get("mean") if tpot else None,
            "throughput_tok_s": tput.get("mean") if tput else None,
            "peak_mem_gb": peak.get("mean") if peak else None,
            "tokens_out": (agg.get("tokens_out") or {}).get("mean"),
        })

    # Pareto 只纳入两个目标都有值的行；缺显存的 (0.0 视为无效) 不参与前沿
    pts = [
        {**r, "ttft": r["ttft_ms"], "mem": r["peak_mem_gb"]}
        for r in rows
        if r["ttft_ms"] is not None and r["peak_mem_gb"]
    ]
    frontier = pareto_frontier(pts, [("ttft", "min"), ("mem", "min")])
    return rows, frontier


def render(rows, frontier):
    lines = [
        "# Pareto 表：位宽 × 上下文 × batch",
        "",
        "> 口径：TTFT/TPOT 用 add_request+step 逐 token 实测；★= (TTFT↓, 峰值显存↓) Pareto 前沿。",
        "> 所有实验共用同一 meta（dtype/seed/warmup/repeat/utilization）才可比。",
        "",
        "| ★ | 配置 | 权重dtype | KV dtype | seqlen | batch | TTFT(ms) | TPOT(ms) | 吞吐(tok/s) | 峰值显存(GB) |",
        "|---|------|-----------|----------|--------|-------|----------|----------|-------------|--------------|",
    ]
    for r in rows:
        star = "★" if r["name"] in frontier else ""
        def fmt(v, unit=""):
            return "—" if v is None else f"{v:.2f}{unit}"
        lines.append(
            f"| {star} | {r['name']} | {r['dtype']} | {r['kv_cache_dtype']} "
            f"| {r['seqlen']} | {r['batch']} "
            f"| {fmt(r['ttft_ms'])} | {fmt(r['tpot_ms'])} "
            f"| {fmt(r['throughput_tok_s'])} | {fmt(r['peak_mem_gb'])} |"
        )
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json_files", nargs="+", help="benchmark 输出 JSON（支持 glob）")
    ap.add_argument("--out", default="runs/pareto.md")
    args = ap.parse_args()

    paths = []
    for pat in args.json_files:
        paths.extend(sorted(glob.glob(pat)) or [pat])
    runs = []
    for p in paths:
        if not os.path.exists(p):
            print(f"skip (missing): {p}")
            continue
        with open(p, encoding="utf-8") as f:
            runs.append(json.load(f))

    rows, frontier = build_table(runs)
    md = render(rows, frontier)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(md + "\n")
    print(md)
    print(f"\nwrote {args.out}  ({len(rows)} rows, {len(frontier)} on frontier)")


if __name__ == "__main__":
    main()
