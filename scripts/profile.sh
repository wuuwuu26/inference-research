#!/usr/bin/env bash
# 归因占位 —— 设计文档 §6「Nsight / torch profiler 的 kernel 时间分布」
# 目的：判断 memory-bound / compute-bound，避免优化错瓶颈（§4 找 idea 第 3 步）。
# 待补：nsys/torch.profiler 的实测命令；把 kernel 时间分布写进 runs/ 与 Pareto 表对照。
set -u
echo "profile.sh: 占位。第 6 周对反常点做 ablation + profiling 归因时实现："
echo "  nsys profile -o runs/profile_<tag> python scripts/benchmark.py ..."
echo "  torch.profiler.profile(activities=[CPU, CUDA]) ..."
echo "归因三问：compute-bound? memory-bound? 调度/通信开销?"
