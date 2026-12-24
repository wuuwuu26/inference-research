# inference-research

**消费级 GPU 上的 KV 缓存量化与驱逐 —— 可复现实验、标定诊断与诚实的失效分析。**

面向论文发表的大模型推理优化研究代码库，聚焦 **KV 缓存压缩与驱逐**，在单张 8 GB 显卡
（NVIDIA RTX 4070 Laptop，SM89）上完成。基于 vLLM 0.33，包含可复现的基准与精度评测
流水线、真实 7B 模型数据、内核级实验以及系统的失效案例分析。

<p align="center">
  <img alt="python" src="https://img.shields.io/badge/python-3.12-blue">
  <img alt="vLLM" src="https://img.shields.io/badge/vLLM-0.33.0-green">
  <img alt="torch" src="https://img.shields.io/badge/torch-2.14.0%2Bcu130-orange">
  <img alt="tests" src="https://img.shields.io/badge/tests-191%20passed-brightgreen">
  <img alt="gpu" src="https://img.shields.io/badge/GPU-RTX%204070%20Laptop%208GB-76b900">
</p>

> [English](README.md) | **简体中文**

---

## 核心亮点

- **可复现的评测协议** —— 固定随机种子、固定序列长度，每个数字都有落盘的 JSON 产物，
  191 个单元测试。没有 JSON 记录就不报数字。
- **真实 7B 结果** —— `Qwen2.5-7B-Instruct-AWQ`（INT4 权重），KV 缓存 dtype 是唯一自变量。
- **标定悖论** —— FP8 KV 用标称 `absmax/448` 缩放因子时，困惑度呈尖锐 U 型：最优点在
  ×0.35，而理论最优的 ×1 反而灾难性。单层误差指标都在 ×1 最小，与 PPL 方向相反。
- **内核级干预** —— 环境变量门控、幂等、可回滚的补丁：逐通道 FP8 缩放因子，以及
  StreamingLLM 风格的 sink+window 驱逐。
- **诚实的失效分析** —— 三次自我纠错（以为是框架 bug，实为标定/协议错误）提炼成一份
  诊断清单。

## 主要发现（Qwen2.5-7B-Instruct-AWQ，WikiText-2 PPL）

| 方案 | KV dtype | PPL@2048 | 说明 |
|---|---|---|---|
| 基线 | float16 | 7.82 | 参照 |
| Per-token-head | int8 | 7.91 | +1.1%，近无损 |
| Per-tensor（调优 ×0.35） | fp8 e4m3 | 10.89 | +39%，可用 |
| Per-tensor（标称 ×1） | fp8 e4m3 | 315.5 @1024 | 灾难性 |
| Per-channel | fp8 e4m3 | 38.4 @1024 | ×1 修好，残余差距仍开放 |

- **KV 量化的价值在容量而非速度**：batch-1 decode 速度不变（权重带宽瓶颈）；同样
  0.30 GiB KV 预算下，float16 可服务 5,600 token，int8 per-token-head 可服务 10,871 token
  （1.94×）。
- **StreamingLLM 驱逐**（sink 32，window 256）把可服务上下文从物理上限 ~10.9K 推到
  16K token，并呈现预期 trade-off（NIAH 在 sink/end 保留，在被驱逐的 middle 区为 0）。

## 仓库结构

```
inference-research/
├── environment.md          # 版本锁定与环境说明
├── scripts/
│   ├── bench_core.py       # 指标口径纯函数（可单测）
│   ├── benchmark.py        # TTFT/TPOT/吞吐/显存 Pareto 协议
│   ├── accuracy.py         # WikiText-2 PPL（prompt_logprobs）
│   ├── accuracy_evict.py   # PPL 双口径（clean vs 驱逐 mask）
│   ├── niah.py             # 大海捞针（NIAH）两区域评测
│   ├── run_matrix*.py      # KV dtype × seqlen × batch 矩阵编排
│   ├── calibrate_*.py      # 静态 per-tensor / per-channel KV scale 标定
│   ├── patch_*.py          # 幂等可回滚的 vLLM 补丁（AWQ、驱逐、
│   │                       #   逐通道 scale、FP8 scale 注入）
│   ├── evict_{spec,manager,mask,h2o}.py  # StreamingLLM 驱逐组件
│   ├── kv_*_core.py        # 量化/scale 纯逻辑（可单测）
│   └── summarize_*.py      # Pareto / 退化汇总器
├── tests/                  # 191 个单元测试
└── runs/                   # 落盘的 JSON 产物（真实 7B 测量）
```

## 快速开始

```bash
# 1. 创建环境（Python 3.12 + vLLM 0.33 + torch 2.14+cu130）
conda create -n infer python=3.12 -y
conda activate infer
bash scripts/install_stack.sh

# 2. 核验环境（版本 + GPU）
bash scripts/env_verify.sh

# 3. 跑测试（无需 GPU）
PYTHONPATH=scripts:tests pytest tests/ -q
```

跑一个精度（PPL）评测点：

```bash
PYTHONPATH=scripts python scripts/accuracy.py \
    --model Qwen/Qwen2.5-7B-Instruct-AWQ \
    --kv-cache-dtype int8_per_token_head \
    --attention-backend TRITON_ATTN \
    --seqlens 2048 --max-num-batched-tokens 256 \
    --out runs/qwen7b_acc/acc_int8.json
```

> **本机（8GB 卡）注意**：保持 `VLLM_USE_FLASHINFER_SAMPLER=0`、
> `--max-num-batched-tokens 256` 与固定的 `--kv-cache-memory-bytes`；完整的环境坑
> （AWQ 解包 OOM、profile logits OOM、FP8 KV 显存）见 `environment.md`。

## 方法论教训

三次看似合理的结论后来被证据推翻，每次均记录为失效案例并提炼成诊断清单
（论文 `papers/` 私有；清单要点见 `runs/` 汇总）：

1. **归咎框架前先核实 dtype/协议假设** —— 所谓 FP8「读路径 bug」实为标定问题，
   怀疑的 FP8 路径根本没执行。
2. **绝不跨协议比较 PPL** —— 表面的分块大小效应完全是序列长度变化（token 集合不同）。
3. **优先做最小插桩实验而非静态推断** —— 两行 dtype 探针加跨模型对照否证了静态分析 bug 断言。

## 范围与边界

- 单模型（`Qwen2.5-7B-Instruct-AWQ`）、单卡（SM89）、batch 1、`enforce_eager=True`、
  关闭 prefix-caching。
- 性能结论不外推到 SM90/生产配置；精度数字仅在固定序列长度与 token 集合下可比。
- 在线 H2O/SnapKV 驱逐、多卡/上云复现超出本机能力，列为 future work。

## 许可

研究代码，具体许可见仓库设置。
