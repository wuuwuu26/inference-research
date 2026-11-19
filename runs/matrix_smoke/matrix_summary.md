# Pareto 表：位宽 × 上下文 × batch

> 口径：TTFT/TPOT 用 add_request+step 逐 token 实测；★= (TTFT↓, 峰值显存↓) Pareto 前沿。
> 所有实验共用同一 meta（dtype/seed/warmup/repeat/utilization）才可比。

| ★ | 配置 | 权重dtype | KV dtype | seqlen | batch | TTFT(ms) | TPOT(ms) | 吞吐(tok/s) | 峰值显存(GB) |
|---|------|-----------|----------|--------|-------|----------|----------|-------------|--------------|
| ★ | facebook/opt-125m_s128_b1_kvauto | float16 | auto | 128 | 1 | 0.41 | 1.96 | 510.00 | 4.27 |
|  | facebook/opt-125m_s256_b1_kvauto | float16 | auto | 256 | 1 | 0.53 | 1.99 | 502.73 | 4.21 |
| ★ | facebook/opt-125m_s128_b1_kvfloat16 | float16 | float16 | 128 | 1 | 0.44 | 1.88 | 532.73 | 3.60 |
|  | facebook/opt-125m_s256_b1_kvfloat16 | float16 | float16 | 256 | 1 | 0.48 | 2.11 | 474.59 | 4.18 |

## 失败组合

无
