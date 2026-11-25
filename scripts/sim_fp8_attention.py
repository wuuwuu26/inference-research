#!/usr/bin/env python
"""离线仿真：fp8 KV 量化对 attention 输出的影响，扫 scale 判别 U 型机制。

用真实 Q/K/V（dump_qkv.py 抓取），复现 vLLM per-tensor fp8 量化→反量化路径，
直接测 attention 输出误差（真正决定 PPL 的量），对比元素误差最优点。

三个假说判别：
  H1 离群 clamp：统计 tuned scale 下 |x|>qmax 被 clamp 的 K/V 比例
  H2 score 量纲：输出误差最小点是否落在 ×0.35（与元素误差最优 ×1 分离）
  H3 e4m3 分辨率：对比 int8（均匀 256 级）——int8 若在 ×1 就好 = e4m3 非均匀尾数问题

注意：这是仿真（float32 计算 + fp8 cast），非逐位复现 vLLM kernel，
但机制判别（哪个 scale 最优、误差是否来自 attention 路径）是有效的。

用法：
  python -u scripts/sim_fp8_attention.py --qkv runs/qwen7b_calib/qkv.npz \
      --out runs/qwen7b_calib/fp8_attn_sim.json
"""
import argparse
import json

import numpy as np

FP8_MAX = 448.0
INT8_MAX = 127.0
FACTORS = [0.0625, 0.125, 0.1875, 0.25, 0.3125, 0.35, 0.4, 0.5, 0.75, 1.0, 2.0, 4.0, 8.0]


def fp8_quant_deq(x, scale):
    """e4m3 近似：clamp 到 ±qmax 后除以 scale，再量化到 e4m3 可表示值，反乘 scale。

    torch.float8_e4m3fn 用 hardware cast 最准；这里用 torch 实现。
    """
    import torch
    q = torch.clamp(torch.from_numpy(x).float() / scale, -FP8_MAX, FP8_MAX)
    q8 = q.to(torch.float8_e4m3fn).float()
    return (q8 * scale).numpy()


def int8_quant_deq(x, scale):
    import torch
    q = torch.clamp(torch.round(torch.from_numpy(x).float() / scale), -INT8_MAX, INT8_MAX)
    return (q * scale).numpy()


def attention(q, k, v):
    """q:(T,28,128) k/v:(T,4,128) GQA；返回 (T,28,128)。float32 精确计算。"""
    import torch
    q = torch.from_numpy(q).float()
    k = torch.from_numpy(k).float()
    v = torch.from_numpy(v).float()
    nq, nkv = q.shape[1], k.shape[1]
    g = nq // nkv
    # (T,28,128) -> (g,28/g...) 用 repeat_interleave 对齐 kv head
    k = k.repeat_interleave(g, dim=1)  # (T,28,128)
    v = v.repeat_interleave(g, dim=1)
    d = q.shape[-1]
    # 转 (heads, T, d)
    qt = q.transpose(0, 1)  # (28,T,128)
    kt = k.transpose(0, 1)
    vt = v.transpose(0, 1)
    scores = torch.bmm(qt, kt.transpose(1, 2)) / (d ** 0.5)
    attn = torch.softmax(scores, dim=-1)
    out = torch.bmm(attn, vt).transpose(0, 1)  # (T,28,128)
    return out.numpy()


def rel_err(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qkv", default="runs/qwen7b_calib/qkv.npz")
    ap.add_argument("--out", default="runs/qwen7b_calib/fp8_attn_sim.json")
    ap.add_argument("--layers", default="0,10,20,27")
    args = ap.parse_args()

    z = np.load(args.qkv)
    layers = [int(x) for x in args.layers.split(",")]
    results = {}
    for idx in layers:
        q = z[f"layer{idx}_q"]; k = z[f"layer{idx}_k"]; v = z[f"layer{idx}_v"]
        # float16 基线 attention 输出
        out_ref = attention(q, k, v)
        ab_k = float(np.abs(k).max()); ab_v = float(np.abs(v).max())
        s_k = ab_k / FP8_MAX; s_v = ab_v / FP8_MAX

        fp8_rows = []
        for fac in FACTORS:
            sk = s_k * fac; sv = s_v * fac
            kq = fp8_quant_deq(k, sk); vq = fp8_quant_deq(v, sv)
            # 元素误差
            e_k = rel_err(k, kq); e_v = rel_err(v, vq)
            # attention 输出误差（真正决定 PPL）
            out_q = attention(q, kq, vq)
            e_out = rel_err(out_ref, out_q)
            # 被 clamp 比例（|x/scale|>qmax，即 |x|>scale*qmax）
            clamp_k = float((np.abs(k) > sk * FP8_MAX).mean())
            clamp_v = float((np.abs(v) > sv * FP8_MAX).mean())
            fp8_rows.append({"factor": fac, "e_k": e_k, "e_v": e_v,
                             "e_out": e_out,
                             "clamp_k": clamp_k, "clamp_v": clamp_v})

        # int8 对照（均匀量化）
        int8_rows = []
        for fac in FACTORS:
            sk = ab_k / INT8_MAX * fac; sv = ab_v / INT8_MAX * fac
            kq = int8_quant_deq(k, sk); vq = int8_quant_deq(v, sv)
            out_q = attention(q, kq, vq)
            int8_rows.append({"factor": fac,
                              "e_k": rel_err(k, kq), "e_v": rel_err(v, vq),
                              "e_out": rel_err(out_ref, out_q)})

        results[f"layer{idx}"] = {
            "absmax_k": ab_k, "absmax_v": ab_v,
            "fp8": fp8_rows, "int8": int8_rows,
        }

    # 汇总：跨层平均的 e_out 曲线
    summary = {}
    for fac in FACTORS:
        fo = np.mean([next(r["e_out"] for r in d["fp8"] if r["factor"] == fac)
                      for d in results.values()])
        io = np.mean([next(r["e_out"] for r in d["int8"] if r["factor"] == fac)
                      for d in results.values()])
        fe = np.mean([next((r["e_k"] + r["e_v"]) / 2 for r in d["fp8"] if r["factor"] == fac)
                      for d in results.values()])
        summary[str(fac)] = {"fp8_out_err": float(fo), "int8_out_err": float(io),
                             "fp8_elem_err": float(fe)}

    def best(key):
        return min(summary.items(), key=lambda kv: kv[1][key])

    out = {"meta": {"qkv": args.qkv, "layers": layers,
                    "note": "e_out=attention输出相对误差(决定PPL); e_elem=元素误差; clamp=|x|>qmax比例; 仿真非逐位复现kernel"},
           "layers": results, "summary": summary,
           "best_fp8_out": best("fp8_out_err"),
           "best_int8_out": best("int8_out_err"),
           "best_fp8_elem": best("fp8_elem_err")}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("\n=== 跨层平均 attention 输出误差 vs scale 倍率（×absmax/qmax）===")
    print(f"{'factor':>7} {'fp8_out_err':>12} {'int8_out_err':>13} {'fp8_elem_err':>13}")
    for fac in FACTORS:
        s = summary[str(fac)]
        print(f"{fac:>7} {s['fp8_out_err']:>12.5f} {s['int8_out_err']:>13.5f} {s['fp8_elem_err']:>13.5f}")
    print(f"\nfp8 输出误差最优: ×{out['best_fp8_out'][0]} (err={out['best_fp8_out'][1]['fp8_out_err']:.5f})")
    print(f"fp8 元素误差最优: ×{out['best_fp8_elem'][0]} (err={out['best_fp8_elem'][1]['fp8_elem_err']:.5f})")
    print(f"int8 输出误差最优: ×{out['best_int8_out'][0]} (err={out['best_int8_out'][1]['int8_out_err']:.5f})")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
