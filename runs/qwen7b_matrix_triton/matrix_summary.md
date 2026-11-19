# Pareto 表：位宽 × 上下文 × batch

> 口径：TTFT/TPOT 用 add_request+step 逐 token 实测；★= (TTFT↓, 峰值显存↓) Pareto 前沿。
> 所有实验共用同一 meta（dtype/seed/warmup/repeat/utilization）才可比。

| ★ | 配置 | 权重dtype | KV dtype | seqlen | batch | TTFT(ms) | TPOT(ms) | 吞吐(tok/s) | 峰值显存(GB) |
|---|------|-----------|----------|--------|-------|----------|----------|-------------|--------------|
| ★ | /home/dwyane/inference-research/models/Qwen2.5-7B-Instruct-AWQ_s10240_b1_kvint8_per_token_head | float16 | int8_per_token_head | 10240 | 1 | 0.81 | 23.15 | 43.20 | 6.78 |

## 失败组合

无
