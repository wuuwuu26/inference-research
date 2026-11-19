# H2O 在线驱逐可行性核查与阻塞记录（Task 7）

日期：2026-11-19
状态：**在线驱逐不可行（诚实降级）** — 仅交付打分逻辑，不产出任何 H2O PPL/NIAH 数字。

> 研究诚信声明：本文记录「为什么 brief 设想的 H2O 接入路径在本环境不通」。
> `scripts/evict_h2o.py` 的打分逻辑与 `tests/test_evict_h2o.py`（12 用例全绿）是真实、
> 可复用的交付物，但**它不等于实现了在线 H2O 驱逐**。论文 §10 已据此标注 H2O 为
> future work，Pareto 表不含伪造的 H2O 行。

## 1. 结论先行

brief 设想的具体机制是：

> 「借 `KVCacheMetricsCollector.on_block_accessed` 累积计数，释放低频块」。

经源码核查，**这条路径在本环境不成立**，且真正的在线 H2O 需要侵入 attention kernel
+ worker + mask，超出合理努力范围。因此按 Task 3 的同款诚实回退原则：记录阻塞点、
保留有价值部分（打分逻辑单测）、如实标注降级，**不跑伪 H2O 数字**。

## 2. 具体阻塞点（附源码证据）

### 阻塞点 A：`KVCacheMetricsCollector` 是**观测性**组件，默认关闭且采样

- 定义：`vllm/v1/core/kv_cache_metrics.py:46` 的 `KVCacheMetricsCollector`。
- 仅在 `observability_config.kv_cache_metrics == True` 时由 scheduler 创建
  （`vllm/v1/core/sched/scheduler.py:111-115`），而该配置**默认 False**
  （`vllm/config/observability.py:62`：`kv_cache_metrics: bool = False`）。
- 默认采样率 0.01（`observability.py:67`：`kv_cache_metrics_sample` 默认 0.01；
  collector 构造默认 `sample_rate=0.01`）。`on_block_allocated` 只在
  `should_sample_block()`（1%）通过时才登记该块（`kv_cache_metrics.py:62-64`），
  **99% 的块根本没有 metrics state**；`on_block_accessed` 对未登记块直接跳过
  （`kv_cache_metrics.py:66-69`：`metrics = ...get(...); if metrics: metrics.record_access()`）。
- 它采集的是「块生命周期 / 空闲时间 / 复用间隔」（`BlockMetricsState` +
  `KVCacheEvictionEvent`），**不是 H2O 定义的逐块累积注意力质量**。
- 其设计用途是 metrics 导出（`drain_events()` → `loggers.py`），**不是**驱逐决策输入；
  把它接到 manager 的 skip 决策需要跨进程（scheduler 侧 collector → EngineCore 侧 manager）
  传递采样状态，本身就无现成通道。

结论：即使强行打开 `kv_cache_metrics` 并把采样率设为 1.0，拿到的也仅是「前缀复用
touch 次数」（见阻塞点 B），与 H2O 的累积注意力分数语义不同，且采样统计不足以
驱动在线逐块驱逐。

### 阻塞点 B：`on_block_accessed` 在本研究协议下**从不触发**

- 唯一生产调用点：`BlockPool.touch()`（`vllm/v1/core/block_pool.py:792-810`），
  对每个被 touch 的块调用 `self.metrics_collector.on_block_accessed(block)`。
- `BlockPool.touch()` 在 `SingleTypeKVCacheManager` 里**只有一处**调用：
  `allocate_slots` 中 `if self.enable_caching: self.block_pool.touch(new_computed_blocks)`
  （`single_type_kv_cache_manager.py:303-309`）。`enable_caching` 即 prefix caching。
- 研究协议（spec §评测协议、`accuracy_evict.py:176/246`、`niah.py:291/334`）
  **固定 `enable_prefix_caching=False`**。此时 `new_computed_blocks` 恒为空
  （源码断言 `assert not any(new_computed_blocks)`），`touch()` 不被调用 →
  `on_block_accessed` 在主路径上**永不触发**。
- 其余 `block_pool.touch(...)` 调用都在 KV offload / KV connector / hisparse 等
  本实验未启用的子系统（`kv_transfer/...`、`kv_offload/...`、`hisparse/...`），
  与 int8-per-token-head + TRITON_ATTN 的 b1 解码路径无关。

结论：brief 的「累积 on_block_accessed 计数」在本协议下连**数据源都没有**——这是
比「采样不足」更根本的阻塞：信号恒为 0。

### 阻塞点 C：真正的 H2O 分数在 attention kernel 内，未导出

H2O（Zhang et al., 2024）的 heavy hitter 分数是**累积的 softmax 注意力质量**
（每个 token 的 attention 权重对历史 KV 的累积贡献），需要：

1. 在 attention kernel 内逐 head 读出 softmax(QKᵀ/√d) 权重并按 KV 位置/块累加；
2. 在 prefill 与每步 decode 持续累积到一块分数表。

vLLM 0.33 的 TRITON_ATTN 实现里，softmax 是分块（tiled）计算的：中间量
`softmax_segm_output/max/expsum` 只是并行 softmax 的分段归约临时 buffer
（`triton_attn.py:92-95, 718-721, 746-748`），**逐 KV token 的注意力概率在 Triton tile
的寄存器里算完即弃，未写回任何张量**；`unified_attention(...)` 只输出 `out`
（`triton_attn.py:725-764`），不导出 attention weights。要拿到 H2O 分数必须改
`unified_attention` 及其 Triton kernel，新增分数累加输出 + worker 侧聚合，
属侵入内核的大改，且需为 int8-per-token-head 量化路径单独验证。

### 阻塞点 D：即使有分数，驱逐机制也不匹配（victim 形态 + mask）

- StreamingLLM 的 victim 集是**连续中间段** `[sink, processed−window)`，
  `skipped_block_range()` 返回单个 `range`，正好与 TRITON_ATTN 内建 RSWA mask
  「`kv < prefix_len OR (q−kv) < window`」同构（Task 3 结论）。
- H2O 的 victim 是**任意分散的低分块**（heavy hitter 可能散布在任意位置），
  没有连续区间结构；现有 `remove_skipped_blocks` 只能按单个连续 `range` 置 null，
  现有 mask 只能编码「prefix_len + window」两参数，**无法表达任意块集合的可见性**。
  真接 H2O 还需自写「按 block_table 中的 H2O 保留集生成 mask」的 TRITON_ATTN
  元数据/builder，并逐块维护 null 化与释放——又是一轮 kernel/mask 大改与验证。

## 3. 试过 / 评估过的方案（及为何不通）

| 方案 | 结论 | 原因 |
|---|---|---|
| 按 brief 直接打开 `kv_cache_metrics` 并把 `on_block_accessed` 接到 manager skip | 不通 | 阻塞点 A+B：协议关闭 prefix caching → 信号恒 0；且采样 1% 且语义是前缀复用非注意力质量 |
| 把 `kv_cache_metrics_sample` 设为 1.0 消除采样 | 仍不通 | 采样率只解决 A 的一半；B（不触发）与语义错配仍在 |
| 只在 prefill 阶段离线算一次 H2O 分数，decode 用固定保留集 | 属"伪 H2O" | 这是离线/静态近似，不是在线动态驱逐；用它跑 PPL/NIAH 并标成 H2O 会误导论文，违反研究诚信，故不采用 |
| 侵入 `unified_attention`/Triton kernel 导出逐 token 注意力分数 + worker 聚合 | 合理努力外 | 阻塞点 C：内核大改 + 量化路径验证 + 显存开销，远超单任务范围 |
| 自写任意块集合的 attention mask + 分散 victim 释放 | 合理努力外 | 阻塞点 D：mask/manager 机制与 H2O victim 形态不匹配，需重做 Task 3 的 mask 工作 |

## 4. 最小可行替代（如实标注，不伪造）

- **已交付**：`scripts/evict_h2o.py` 的纯打分逻辑（`access_score_update` /
  `select_victims`）+ `tests/test_evict_h2o.py` 12 个真实断言（低频进 skip、
  高频/sink 保护、确定性 tie、预算边界、端到端 heavy hitter 存活）。这部分是
  H2O 算法的**可信核心**，未来若内核能导出分数可直接复用。
- **论文口径**：§10 Threats 明确写「H2O 仅实现打分逻辑，未接通在线驱逐」，
  H2O 列为 future work；Pareto 表**不含** H2O 行，不产出 H2O PPL/NIAH。
- **若未来要做真 H2O（路线图，供后续立项）**：①改 TRITON_ATTN kernel 导出逐 token
  注意力分数并在 worker 聚合成分块分数表；②扩展到任意分散 victim 的释放与
  block_table 维护；③自写按 H2O 保留集生成的 attention mask；④重跑 PPL 双口径 +
  NIAH + Pareto。这是独立高风险子项目，与 SnapKV 同级，应另立计划。

## 5. 验证证据

- `pytest tests/test_evict_h2o.py -q` → **12 passed**（打分逻辑 TDD 红→绿：先
  `ModuleNotFoundError`，实现后全绿）。
- `pytest tests/ -q` → **167 passed**（Task 1-6 的 155 + 本任务 12，无回归）。
- 未运行任何 GPU 实验，未产出任何 H2O 性能数字——符合「不跑伪 H2O」约束。
