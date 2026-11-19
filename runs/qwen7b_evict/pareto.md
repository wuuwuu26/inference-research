# KV 驱逐策略：精度–容量 Pareto（真实实测汇总）

> 口径：Qwen2.5-7B-Instruct-AWQ / int8_per_token_head KV / sink=32, window=256 / mbt=256 / util=0.72 / enforce_eager / prefix-caching 关闭 / seed=0 / b1。
> PPL 两口径：**clean-PPL**=全注意力（与前几周可比）；**evicted-PPL**=驱逐后 mask （真实损伤）；Δ = (evicted−clean)/clean。**禁止跨口径比数字**。
> NIAH 位置：**sink**=近开头（sink 段，保留区 sanity）、**end**=context−64（最近窗口，保留区 sanity）、**middle**=context//2（被驱逐区 tradeoff）。
> 数字来自 Task 4/5 落盘 JSON；16K clean 超物理容量（KV 池上限 ~10.9K token）不可比，clean 列留空并标注。

## Pareto 表（strategy × seqlen）

| strategy | seqlen | clean-PPL | evicted-PPL | Δ vs clean | NIAH (sink/middle/end) | 可服务长度标注 |
|---|---|---|---|---|---|---|
| streamingllm | 2048 | 7.9078 | 9.8599 | +24.7% | — | 物理内（clean 可比） |
| streamingllm | 4096 | 6.0362 | 7.7942 | +29.1% | — | 物理内（clean 可比） |
| streamingllm | 8192 | 6.4000 | 8.5406 | +33.4% | 1.00 / 0.00 / 1.00 | 物理内（clean 可比） |
| streamingllm | 10240 | 6.4087 | 8.6375 | +34.8% | — | 物理内（clean 可比） |
| streamingllm | 16384 | —（超物理容量，不可比） | 7.3323 | — | 1.00 / 0.00 / 1.00 | 超物理容量（靠驱逐，clean 不可服务） |
| clean | 8192 | — | — | — | 1.00 / 1.00 / 1.00 | 物理内 |
| clean | 16384 | — | — | — | —（超物理容量，不可比） | 超物理容量（clean 不可服务，非驱逐口径） |

## 反常点 / 结论

- **[streamingllm@8192] 预期 tradeoff**：middle NIAH=0.00（被驱逐区 token 被 mask 屏蔽），且 evicted-PPL 相对 clean +33.4%；sink/end 保留区完好——这是 sink+window 驱逐的预期 tradeoff，不是算法失败。
- **[streamingllm@16384] 超容量 clean 不可比**：clean 全注意力在 check_enough_kv_cache_memory 被拒（KV 池上限 ~10.9K token），该列留空标「超物理容量，不可比」，不用 evicted 冒充。
- **[streamingllm@16384] 预期 tradeoff**：middle NIAH=0.00（被驱逐区 token 被 mask 屏蔽）（clean 超容量不可比，evicted-PPL 仅驱逐口径）；sink/end 保留区完好——这是 sink+window 驱逐的预期 tradeoff，不是算法失败。

### 结论

- **真驱逐突破物理容量**：int8 KV 物理上限 ~10.9K token；StreamingLLM (sink=32, window=256) 靠驱逐中间块把可服务上下文推到 16K，仅驱逐口径可服务。
- **sink+window 保住开头与最近**：所有 streamingllm 点 sink/end NIAH≈1.0，middle≈0.0——保留区 needle 无损，被驱逐区不可见，符合预期 tradeoff。
- **evicted-PPL 代价**：相对 clean 上升（物理内点 +24.7%~+34.8%）；这是 mask 掉中间 token 的真实损伤，非量化噪声。
- 16K clean 列留空：clean 引擎在启动检查被拒，绝无 clean 对照数，不可跨口径比。
