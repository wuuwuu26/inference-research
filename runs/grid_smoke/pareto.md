# Pareto 表：位宽 × 上下文 × batch

> 口径：TTFT/TPOT 用 add_request+step 逐 token 实测；★= (TTFT↓, 峰值显存↓) Pareto 前沿。
> 所有实验共用同一 meta（dtype/seed/warmup/repeat/utilization）才可比。

| ★ | 配置 | dtype | seqlen | batch | TTFT(ms) | TPOT(ms) | 吞吐(tok/s) | 峰值显存(GB) |
|---|------|-------|--------|-------|----------|----------|-------------|--------------|
| ★ | facebook/opt-125m_s256_b1 | float16 | 256 | 1 | 0.38 | 9.71 | 163.33 | 4.12 |
|  | facebook/opt-125m_s256_b4 | float16 | 256 | 4 | 4.73 | 7.78 | 171.86 | 4.12 |
| ★ | facebook/opt-125m_s64_b1 | float16 | 64 | 1 | 0.34 | 10.40 | 163.27 | 4.15 |
|  | facebook/opt-125m_s64_b4 | float16 | 64 | 4 | 3.70 | 7.87 | 190.31 | 4.17 |
