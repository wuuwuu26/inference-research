# inference-research

面向论文发表的大模型推理优化入门实验仓库（Ubuntu 26.04 / RTX 4070 Laptop 8GB）。

## 来源
来自 Windows 侧 opencode 会话「大模型量化与推理优化」中被批准的设计文档。
完整落地计划见 OpenChamber 项目知识库 Plan《面向论文发表的大模型推理优化入门 · Ubuntu 26.04 落地计划》。

- 目标：产出可发表结果（复现 → Pareto 曲线 → 找失效 case → 定位空白象限）
- 方向：**KV Cache 压缩 / 驱逐**
- 排除：PD 分离 / 多卡并行 / MoE / 超长上下文训练（入门期）

## 环境
```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate infer                 # 自动设好 TMPDIR / CUDA 相关开关
bash scripts/env_verify.sh           # 每次实验前核对版本与 GPU
```
版本锁定见 `environment.md`（发论文的数字必须能追溯到这里）。

> ⚠️ 本机必须带 `VLLM_USE_FLASHINFER_SAMPLER=0`（已固化进 conda activate.d、
> `.bashrc` 和 `benchmark.py`）：本机无系统 CUDA toolkit，flashinfer 的 JIT sampler
> 会因找不到 nvcc 让 vLLM 启动失败。关掉它走 PyTorch-native sampler，对 KV Cache
> 研究无影响。详见 `environment.md`「关键配置」小节。

## 目录
```
inference-research/
├── environment.md          # 版本锁文件（§5 交付物）
├── scripts/
│   ├── env_verify.sh       # 实验前环境核验
│   ├── oom_baseline.py     # 第 0 步验收：7B FP16 → OOM
│   ├── bench_core.py       # 指标口径纯函数（可单测）
│   ├── benchmark.py        # 第 1 周：TTFT/TPOT/吞吐/显存 的 Pareto 协议
│   ├── make_pareto_table.py# 汇总多份 JSON → Pareto 表（含 KV dtype 列）
│   ├── accuracy.py         # 第 2 周：PPL（vLLM prompt_logprobs）+ 长上下文退化
│   ├── accuracy_core.py    # PPL/NLL 纯函数（可单测）
│   ├── run_matrix.py       # 第 2–3 周：一键跑 KV dtype×seqlen×batch 矩阵
│   ├── run_matrix_core.py  # 矩阵编排纯函数（可单测）
│   ├── degradation.py      # 长上下文 PPL 退化曲线 + 反常点自动检测
│   ├── run_accuracy_matrix.py  # 一键跑 KV dtype × seqlen 的 PPL 精度矩阵
│   ├── download_ms.py      # modelscope 断点续传下载器（本机带宽硬限）
│   ├── patch_flashinfer_ctk.py # 幂等修复 flashinfer JIT 的 CTK/cudart 问题
│   └── profile.sh          # 占位：Nsight/torch profiler 归因
├── tests/                  # pytest：54 个测试锁定口径（TTFT/TPOT/Pareto/PPL/矩阵/退化/守卫）
├── runs/                   # 每次实验的 JSON 结果 + meta
│   ├── grid_smoke/         # opt-125m 2×2 流水线冒烟（非研究结论）
│   └── matrix_smoke/       # opt-125m 矩阵编排冒烟
├── models/                 # 下载的模型权重（Qwen2.5-7B-Instruct-AWQ）
├── .hf/                    # HF_HOME（模型/数据集缓存，放单一大分区 ~/）
└── papers/
    └── vllm-kvcache-source-notes.md # vLLM 0.33 KV cache 源码地图 + 3 个 hook 点
```

## 第 0 步（一次性）
```bash
conda activate infer
python scripts/oom_baseline.py      # 验收：亲眼看一次 7B FP16 OOM
```

## 第 1 周（评测纪律）
```bash
# 单配置：opt-125m 快速冒烟（本机 8GB + 桌面占用，utilization 用 0.5）
python scripts/benchmark.py --model facebook/opt-125m --seqlen 32 \
    --max-tokens 8 --repeat 2 --warmup 0 --gpu-memory-utilization 0.5 \
    --enforce-eager --out runs/smoke_bench.json

# 真实 7B AWQ（权重固定 INT4，utilization 0.8；本机 8GB 卡装不下 FP16 7B）
python scripts/benchmark.py \
    --model /home/dwyane/inference-research/models/Qwen2.5-7B-Instruct-AWQ \
    --seqlen 2048 --batch 1 --repeat 3 --warmup 1 \
    --kv-cache-dtype float16 \
    --out runs/bench_qwen7b_s2048_b1.json

# 汇总多份 JSON → Pareto 表（★ = TTFT↓/显存↓ 前沿，含 KV dtype 列）
python scripts/make_pareto_table.py 'runs/bench_*.json' --out runs/pareto.md

# 口径回归测试（54 项：TTFT/TPOT/Pareto/PPL/矩阵/退化/守卫）
PYTHONPATH=scripts python -m pytest tests/ -q
```
TTFT/TPOT 用 `add_request()+step()` 逐 token 实测（非 elapsed/n_out）；显存用 NVML
相对加载前基线的增量。⚠️ `gpu_memory_utilization` 决定 vLLM 预分配 KV pool 大小，
当前显存数字反映 pool 预留而非真实 KV 占用——真正的 KV 显存轴第 4–5 周接
`KVCacheManager` 时读实际 block 占用。详见 `environment.md`。

## 第 2–3 周（KV 精度轴 + 真实 7B）

```bash
# 精度轴：PPL=exp(mean per-token NLL)，--seqlens 多长度 PPL 差=长上下文退化信号
python scripts/accuracy.py --model facebook/opt-125m \
    --seqlens 256,512 --n-windows 1 --dtype float16 \
    --gpu-memory-utilization 0.5 --enforce-eager --out runs/acc_smoke.json

# 一键跑 KV dtype × seqlen × batch 矩阵（每个 dtype 独立引擎，统一 meta）
python scripts/run_matrix.py \
    --model /home/dwyane/inference-research/models/Qwen2.5-7B-Instruct-AWQ \
    --kv-dtypes auto,float16,fp8_e4m3 --seqlens 2048,8192 --batches 1,4 \
    --gpu-memory-utilization 0.8 --out-dir runs/qwen7b_matrix
# → runs/qwen7b_matrix/matrix_summary.md（Pareto 表）+ manifest.json

# 一键跑多 KV dtype 的 PPL（2K/8K/32K）+ 自动退化分析
python scripts/run_accuracy_matrix.py \
    --model /home/dwyane/inference-research/models/Qwen2.5-7B-Instruct-AWQ \
    --kv-dtypes auto,float16,fp8_e4m3 --seqlens 2048,8192,32768 \
    --gpu-memory-utilization 0.8 --out-dir runs/qwen7b_acc
# → runs/qwen7b_acc/acc_*.json + degradation.md（自动标出长上下文反常点）
```

**KV 精度四档本机全通**：`auto`/`float16`/`bfloat16`（走预编译 FLASH_ATTN）、
`fp8_e4m3`（走 flashinfer JIT）。fp8 首次用需跑 `python scripts/patch_flashinfer_ctk.py`
一次（幂等：修 CCCL CTK 误判 + 建 libcudart 软链），细节见 `environment.md`。
对比方法论：性能结论以同后端三档为主，fp8 性能可上云 SM90 复核；精度(PPL)四档可直接比。

## 读论文顺序
FlashAttention/roofline → GPTQ/AWQ/SmoothQuant/QuIP#/SpinQuant →
PagedAttention/vLLM/Orca → **StreamingLLM/H2O/SnapKV/KIVI/KVQuant/PyramidKV** →
EAGLE/Medusa → Sarathi/DistServe/Mooncake/LMCache → 近一年顶会。
