"""长上下文退化分析（纯逻辑，无引擎/GPU 依赖）。

设计文档 §7 核心失效区：量化/驱逐策略在短序列几乎无损，到长上下文突然崩。
本模块把多份 accuracy.py 的 PPL 结果汇总成退化曲线，并自动标记反常点
（相邻 seqlen 的 PPL 增幅超过阈值）——这是找论文 finding 的自动化工具。
"""
import os


def extract_curve(acc):
    """从一份 accuracy JSON 取 (seqlen, ppl) 曲线，按 seqlen 升序，跳过无效 PPL。"""
    scores = acc.get("scores", {})
    pts = []
    for s, v in scores.items():
        ppl = v.get("ppl") if isinstance(v, dict) else None
        if ppl is not None:
            pts.append((int(s), ppl))
    return sorted(pts)


def degradation_ratio(curve):
    """末点/首点 PPL 比。>1 表示长上下文退化；单点或无数据返回 None。"""
    if len(curve) < 2:
        return None
    first, last = curve[0][1], curve[-1][1]
    if first == 0:
        return None
    return last / first


def detect_anomalies(curve, jump_ratio=2.0):
    """检测相邻 seqlen 间 PPL 突变（>jump_ratio 倍），返回 [(seqlen, ppl, ratio)]。

    这是"长上下文突然崩"的自动信号；PPL 下降（更多信息）不算退化。
    """
    out = []
    for (s0, p0), (s1, p1) in zip(curve, curve[1:]):
        if p0 > 0 and p1 / p0 > jump_ratio:
            out.append((s1, p1, p1 / p0))
    return out


def render_degradation(curves, jump_ratio=2.0):
    """把 {kv_dtype: curve} 渲染成 Markdown 退化曲线表 + 反常点。"""
    lines = [
        "# 长上下文 PPL 退化分析",
        "",
        f"> PPL=exp(mean per-token NLL)；反常点 = 相邻 seqlen PPL 增幅 > {jump_ratio}×（⚠ 长上下文突然崩）。",
        "> KV dtype 固定权重 INT4，仅 KV 精度变化——退化差异即 KV 压缩的代价。",
        "",
    ]
    seqlens = sorted({s for c in curves.values() for s, _ in c})
    header = "| KV dtype | " + " | ".join(f"PPL@{s}" for s in seqlens) + " | 末/首比 |"
    lines += [header, "|" + "---|" * (len(seqlens) + 2)]
    any_anomaly = False
    for kv, curve in curves.items():
        d = dict(curve)
        cells = [("—" if s not in d else f"{d[s]:.2f}") for s in seqlens]
        ratio = degradation_ratio(curve)
        ratio_s = "—" if ratio is None else f"{ratio:.2f}×"
        lines.append(f"| {kv} | " + " | ".join(cells) + f" | {ratio_s} |")
    lines += ["", "## ⚠ 反常点", ""]
    for kv, curve in curves.items():
        anomalies = detect_anomalies(curve, jump_ratio)
        if anomalies:
            any_anomaly = True
            for s, p, r in anomalies:
                lines.append(f"- **{kv}** @ seqlen {s}: PPL={p:.2f}（相邻 {r:.2f}× 突变）")
    if not any_anomaly:
        lines.append("无（各 KV dtype 的 PPL 随上下文平滑变化）")
    return "\n".join(lines)


def load_and_render(acc_files, jump_ratio=2.0):
    """读多份 acc JSON → {kv_dtype: curve} → Markdown。主程序用。"""
    import json
    curves = {}
    for path in acc_files:
        with open(path, encoding="utf-8") as f:
            acc = json.load(f)
        kv = acc.get("meta", {}).get("kv_cache_dtype", "auto")
        curve = extract_curve(acc)
        # 同 dtype 多份：取并集后按 seqlen 去重（后者覆盖）
        merged = dict(curves.get(kv, []))
        merged.update(dict(curve))
        curves[kv] = sorted(merged.items())
    return render_degradation(curves, jump_ratio)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="长上下文 PPL 退化分析 + 反常点检测")
    ap.add_argument("acc_files", nargs="+", help="accuracy.py 输出的多份 JSON（支持 glob 由 shell 展开）")
    ap.add_argument("--jump-ratio", type=float, default=2.0,
                    help="相邻 seqlen PPL 增幅超过该倍数即标为反常点（默认 2.0）")
    ap.add_argument("--out", default="runs/degradation.md")
    args = ap.parse_args()
    md = load_and_render(args.acc_files, args.jump_ratio)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(md + "\n")
    print(md)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
