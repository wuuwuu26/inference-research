# 长上下文 PPL 退化分析

> PPL=exp(mean per-token NLL)；反常点 = 相邻 seqlen PPL 增幅 > 2.0×（⚠ 长上下文突然崩）。
> KV dtype 固定权重 INT4，仅 KV 精度变化——退化差异即 KV 压缩的代价。

| KV dtype | PPL@256 | PPL@512 | 末/首比 |
|---|---|---|---|
| auto | 47.44 | 27.95 | 0.59× |
| float16 | 47.44 | 27.95 | 0.59× |

## ⚠ 反常点

无（各 KV dtype 的 PPL 随上下文平滑变化）
