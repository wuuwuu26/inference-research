# per-channel 38 vs tuned 11：剩余 3× 差距分析（第 6 周，2026-12-02）

## 问题
两个"声称都用合适 scale"的方案，PPL@1024 差 3.5×：
- per-channel（逐维 absmax/448，×1）：**38.4**
- per-tensor tuned（absmax/448 ×0.35，统一标量）：**11.0**

## 已排除的解释（都有实测数据）

| 假说 | 验证 | 结果 |
|---|---|---|
| per-channel 有接线 bug | 等价对照（tuned 复制每维）逐位复现 11.0133；代码审查 dim 轴一致 | ❌ 排除 |
| per-channel 落 e4m3 次正规区 | 两种方案次正规比例均 <0.05% | ❌ 排除 |
| attention 输出误差解释 PPL | 仿真：per-ch 输出误差 0.349 < tuned 0.415，但 PPL 反序 | ❌ 指标与 PPL 排序不一致 |
| per-channel 再缩放能补上 | perch ×0.35 = 376（更差，过度缩小） | ❌ 排除 |

## 已确认的关键差异

- per-channel 逐维 scale 中位数仅为 tuned 标量的 **~0.1×**（小 10 倍），但 max 维度
  达 tuned 的 2.86×；即 per-channel "精细但保留离群"，tuned "统一偏大但故意 clamp 1-6% 的 K"。
- tuned 的 clamp 比例（K 1.2-6%）是 per-channel（~0%）的数量级差异。
- 之前 scale 扫描的核心洞察：**PPL 最优点 ≠ 元素误差最优点**（attention score 分布主导）。
  本次"attention 输出误差排序也与 PPL 相反"是同一现象的另一面。

## 结论（诚实的开放问题）

剩余 3× 差距的精确机制**未定位**。确定的是：
1. per-channel 消除了"离群维拉偏单一 absmax"（×1 灾难从 315→38.4）；
2. tuned 的"统一缩小 + 故意 clamp 离群 K"带来额外收益（38.4→11），
   且这个收益无法用元素误差 / 次正规 / attention 输出误差解释——
   **PPL 由自回归序列的 logprob 累积决定，单层统计指标不足以预测它**。

这是论文级的 insight：**量化 KV 的精度-困惑度关系不能只用单层误差度量建模**；
需要序列级分析（如逐 token NLL 累积、logit 分布 KL）才能解释。列为 future work：
- 用真实 LM head 算完整词表 logits 的 KL(p_tuned || p_perchannel) 逐 token 分布；
- 检查收益是否集中在特定 token 位置（如离群 K 之后）；
- 跨层 scale 交互（某层 clamp 改变下游层输入分布）。

## 方法论教训
两次试图用离线单层指标（元素误差、attention 输出误差）解释 PPL 都失败/反序。
教训：对自回归模型，任何"量化误差 → 困惑度"的归因必须在**序列 logprob 层**验证，
单层统计只能作辅助。这与第 6 周"profiling 归因"的要求一致——缺口就在序列级工具。
