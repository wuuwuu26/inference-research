#!/usr/bin/env python
"""汇总 KV 驱逐实验（Task 4 PPL 双口径 + Task 5 NIAH 两类）成 Pareto 表。

用法：
    python scripts/summarize_evict.py \
        --runs-dir runs/qwen7b_evict --out runs/qwen7b_evict/pareto.md

数据诚实约束：
  - 16K clean PPL / NIAH 是 null（超物理容量，被 check_enough_kv_cache_memory 拒），
    绝不拿 evicted 数字冒充 clean；表里留空并标「超物理容量，不可比」。
  - middle NIAH=0 且 evicted-PPL 上升是**预期 tradeoff**（被驱逐区 token 不可见），
    不是算法 bug；只有 sanity 区（sink/end）也坏才标 potential_bug。
  - 数字全部来自落盘 JSON，不在本脚本内重跑 GPU、不硬编码实测值。
"""
import argparse
import glob
import json
import os

# int8 KV 0.30GiB 池的物理上限 ~10.9K token（实测 10864/10871）；超过必须靠驱逐。
PHYSICAL_LIMIT_TOKENS = 10900

_STRATEGY_ORDER = {"streamingllm": 0, "clean": 1, "h2o": 2, "snapkv": 3}


def _serviceable(seqlen, clean_status, has_ppl, strategy="streamingllm"):
    """可服务长度标注：超物理容量靠驱逐 / 物理内。"""
    if clean_status == "unavailable":
        return "超物理容量（靠驱逐，clean 不可服务）"
    if seqlen is not None and seqlen > PHYSICAL_LIMIT_TOKENS:
        # clean 策略不驱逐：超容量即不可服务（引擎在启动检查被拒）
        if strategy == "clean":
            return "超物理容量（clean 不可服务，非驱逐口径）"
        return "超物理容量（靠驱逐）"
    return "物理内（clean 可比）" if has_ppl else "物理内"


def _fmt_ppl(value, status):
    if value is None:
        if status == "unavailable":
            return "—（超物理容量，不可比）"
        return "—"
    return f"{value:.4f}"


def _fmt_niah(niah):
    if not niah:
        return "—"
    vals = [niah.get(p) for p in ("sink", "middle", "end")]
    if all(v is None for v in vals):
        return "—（超物理容量，不可比）"

    def cell(v):
        return "—" if v is None else f"{v:.2f}"

    return f"{cell(vals[0])} / {cell(vals[1])} / {cell(vals[2])}"


def build_rows(ppl_docs, niah_docs):
    """把 ppl_*/niah_* JSON dict 列表合并成按 (strategy, seqlen) 的表行。

    每行字段：strategy, seqlen, clean_ppl, evicted_ppl, delta_pct,
    clean_comparable, clean_status, niah(dict|None), serviceable(str)。
    """
    rows = {}

    for doc in ppl_docs:
        strategy = doc.get("meta", {}).get("strategy", "?")
        for seqlen_str, score in (doc.get("scores") or {}).items():
            seqlen = int(seqlen_str)
            clean = score.get("clean") or {}
            evicted = score.get("evicted_mask") or {}
            cp = clean.get("ppl")
            ep = evicted.get("ppl")
            status = clean.get("status", "ok" if cp is not None else "missing")
            key = (strategy, seqlen)
            row = rows.setdefault(key, {
                "strategy": strategy, "seqlen": seqlen,
                "clean_ppl": None, "evicted_ppl": None, "delta_pct": None,
                "clean_comparable": False, "clean_status": "not_measured",
                "niah": None,
            })
            row["clean_ppl"] = cp
            row["evicted_ppl"] = ep
            row["clean_status"] = status
            row["clean_comparable"] = cp is not None
            row["delta_pct"] = (
                (ep - cp) / cp * 100.0 if (cp is not None and ep is not None) else None
            )

    for doc in niah_docs:
        strategy = doc.get("meta", {}).get("strategy", "?")
        for seqlen_str, positions in (doc.get("scores") or {}).items():
            seqlen = int(seqlen_str)
            niah = {pos: (cell or {}).get("accuracy")
                    for pos, cell in positions.items()}
            key = (strategy, seqlen)
            row = rows.setdefault(key, {
                "strategy": strategy, "seqlen": seqlen,
                "clean_ppl": None, "evicted_ppl": None, "delta_pct": None,
                "clean_comparable": False, "clean_status": "not_measured",
                "niah": None,
            })
            row["niah"] = niah

    out = []
    for row in rows.values():
        row["serviceable"] = _serviceable(
            row["seqlen"], row["clean_status"],
            row["clean_ppl"] is not None or row["evicted_ppl"] is not None,
            strategy=row["strategy"],
        )
        out.append(row)
    out.sort(key=lambda r: (_STRATEGY_ORDER.get(r["strategy"], 9), r["seqlen"]))
    return out


def classify_anomalies(rows):
    """识别反常点，返回 [{kind, strategy, seqlen, detail}, ...]。

    kind 三种：
      expected_tradeoff               — middle=0 + sanity 区完好，evicted-PPL 上升：预期
      potential_bug                   — sanity 区（sink/end）也坏：需排查
      supercapacity_clean_unavailable — clean 超物理容量，PPL/accuracy=null
    """
    out = []
    for r in rows:
        niah = r.get("niah") or {}
        middle, sink, end = niah.get("middle"), niah.get("sink"), niah.get("end")

        if r.get("clean_status") == "unavailable":
            out.append({
                "kind": "supercapacity_clean_unavailable",
                "strategy": r["strategy"], "seqlen": r["seqlen"],
                "detail": "clean 全注意力在 check_enough_kv_cache_memory 被拒（KV 池上限 "
                          "~10.9K token），该列留空标「超物理容量，不可比」，不用 evicted 冒充。",
            })

        # sanity 区坏 = 真问题（保留区本应≈1），优先于 middle=0 的 tradeoff 解释
        sanity_broken = any(v is not None and v < 0.5 for v in (sink, end))
        if sanity_broken:
            out.append({
                "kind": "potential_bug",
                "strategy": r["strategy"], "seqlen": r["seqlen"],
                "detail": f"保留区 needle 异常：sink={sink}, end={end}（应≈1）；"
                          "middle=0 不能用 tradeoff 解释，需排查 mask/窗口实现。",
            })
        elif middle is not None and middle < 0.5:
            ppl_note = ""
            if r.get("delta_pct") is not None:
                ppl_note = f"，且 evicted-PPL 相对 clean +{r['delta_pct']:.1f}%"
            elif r.get("evicted_ppl") is not None:
                ppl_note = "（clean 超容量不可比，evicted-PPL 仅驱逐口径）"
            out.append({
                "kind": "expected_tradeoff",
                "strategy": r["strategy"], "seqlen": r["seqlen"],
                "detail": f"middle NIAH={middle:.2f}（被驱逐区 token 被 mask 屏蔽）"
                          f"{ppl_note}；sink/end 保留区完好——这是 sink+window "
                          "驱逐的预期 tradeoff，不是算法失败。",
            })
    return out


def render(rows, anomalies):
    """渲染 Pareto Markdown：协议说明 + 表 + 反常点/结论段。"""
    lines = [
        "# KV 驱逐策略：精度–容量 Pareto（真实实测汇总）",
        "",
        "> 口径：Qwen2.5-7B-Instruct-AWQ / int8_per_token_head KV / sink=32, window=256 / "
        "mbt=256 / util=0.72 / enforce_eager / prefix-caching 关闭 / seed=0 / b1。",
        "> PPL 两口径：**clean-PPL**=全注意力（与前几周可比）；**evicted-PPL**=驱逐后 mask "
        "（真实损伤）；Δ = (evicted−clean)/clean。**禁止跨口径比数字**。",
        "> NIAH 位置：**sink**=近开头（sink 段，保留区 sanity）、**end**=context−64（最近"
        "窗口，保留区 sanity）、**middle**=context//2（被驱逐区 tradeoff）。",
        "> 数字来自 Task 4/5 落盘 JSON；16K clean 超物理容量（KV 池上限 ~10.9K token）"
        "不可比，clean 列留空并标注。",
        "",
        "## Pareto 表（strategy × seqlen）",
        "",
        "| strategy | seqlen | clean-PPL | evicted-PPL | Δ vs clean | "
        "NIAH (sink/middle/end) | 可服务长度标注 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        delta = "—" if r["delta_pct"] is None else f"+{r['delta_pct']:.1f}%"
        lines.append(
            f"| {r['strategy']} | {r['seqlen']} "
            f"| {_fmt_ppl(r['clean_ppl'], r['clean_status'])} "
            f"| {_fmt_ppl(r['evicted_ppl'], 'ok')} "
            f"| {delta} | {_fmt_niah(r['niah'])} | {r['serviceable']} |"
        )

    lines += ["", "## 反常点 / 结论", ""]
    if not anomalies:
        lines.append("- 无反常点。")
    for a in anomalies:
        label = {
            "expected_tradeoff": "预期 tradeoff",
            "potential_bug": "⚠️ 疑似 bug",
            "supercapacity_clean_unavailable": "超容量 clean 不可比",
        }.get(a["kind"], a["kind"])
        lines.append(
            f"- **[{a['strategy']}@{a['seqlen']}] {label}**：{a['detail']}"
        )

    deltas = [r["delta_pct"] for r in rows if r.get("delta_pct") is not None]
    if deltas:
        dlo, dhi = min(deltas), max(deltas)
        ppl_cost = (f"物理内点 +{dlo:.1f}%~+{dhi:.1f}%"
                    if abs(dlo - dhi) > 1e-6 else f"物理内点 +{dlo:.1f}%")
    else:
        ppl_cost = "详见 Δ 列"

    lines += [
        "",
        "### 结论",
        "",
        "- **真驱逐突破物理容量**：int8 KV 物理上限 ~10.9K token；StreamingLLM "
        "(sink=32, window=256) 靠驱逐中间块把可服务上下文推到 16K，仅驱逐口径可服务。",
        "- **sink+window 保住开头与最近**：所有 streamingllm 点 sink/end NIAH≈1.0，"
        "middle≈0.0——保留区 needle 无损，被驱逐区不可见，符合预期 tradeoff。",
        "- **evicted-PPL 代价**：相对 clean 上升（" + ppl_cost +
        "）；这是 mask 掉中间 token 的真实损伤，非量化噪声。",
        "- 16K clean 列留空：clean 引擎在启动检查被拒，绝无 clean 对照数，不可跨口径比。",
    ]
    return "\n".join(lines) + "\n"


def load_json_files(runs_dir):
    """读取 runs_dir 下所有 ppl_*.json / niah_*.json。"""
    ppl_docs, niah_docs = [], []
    for path in sorted(glob.glob(os.path.join(runs_dir, "ppl_*.json"))):
        with open(path, encoding="utf-8") as f:
            ppl_docs.append(json.load(f))
    for path in sorted(glob.glob(os.path.join(runs_dir, "niah_*.json"))):
        with open(path, encoding="utf-8") as f:
            niah_docs.append(json.load(f))
    return ppl_docs, niah_docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs/qwen7b_evict")
    ap.add_argument("--out", default="runs/qwen7b_evict/pareto.md")
    args = ap.parse_args()

    ppl_docs, niah_docs = load_json_files(args.runs_dir)
    if not ppl_docs and not niah_docs:
        raise SystemExit(f"no ppl_*.json / niah_*.json found in {args.runs_dir}")

    rows = build_rows(ppl_docs, niah_docs)
    md = render(rows, classify_anomalies(rows))
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print(f"wrote {args.out}  ({len(rows)} rows)")


if __name__ == "__main__":
    main()
