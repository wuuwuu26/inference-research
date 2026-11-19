# fp8 KV 重做（2026-11-18）：推翻「饱和在 311、不可用」的旧结论

> **一句话**：旧结论「fp8_e4m3 KV 在本栈上无论怎么标定都 PPL≈311、不可用」是**错的**。
> 根因是**标定时 scale 口径错误**（`absmax/448` 对该模型的巨大 K 值偏大约 3×）。
> 把标定 scale 乘 0.35 后，PPL@2048 = **10.89**（TRITON）/ 10.75（FlashInfer），
> float16 基线 7.82 → 仅 **+39%**，生成文本完全正常。fp8 KV **可用**。

## 0. 这次为什么重做 + 证伪了什么疑点

重做的触发疑点：`scale` 注入在 `process_weights_after_loading`，
而 FlashInfer backend 的 `bmm1_scale/bmm2_scale` 是 forward 内懒初始化——
怀疑「写入用标定 scale、读取用旧 1.0」导致标定失效。

**插桩取证（`scripts/diag_fp8_scale.py`，monkey-patch 两个边界，不污染源码）证伪了该疑点**：

```
layer0 WRITE   : _k_scale(dev)=0.3848  _v_scale(dev)=0.00657    ← 写入
layer0 READ-pre: _k_scale_float=0.3848 _v_scale_float=0.00657   ← 读取拿到同一值
layer0 READ-post: bmm1_scale=0.0340  bmm2_scale=0.00657
```

校验：`bmm1=(1/√128)×0.3848=0.0340` ✓、`bmm2=0.00657` ✓。
写入/读取用同一套 scale，无错配。**疑点不成立**，但重跑暴露了更大的问题。

## 1. 统一协议重跑 → 发现 U 型（决定性）

旧曲线点数太稀（只有 ×0.125/×1/×8），漏掉最优点。这次固定
**TRITON_ATTN / seqlen 1024 / 4 窗口 / mbt 256 / kv 64MB / util 0.72**，
密集扫 scale 倍率（相对旧标定 `absmax/448`）：

| 倍率 | ×0.0625 | ×0.125 | ×0.1875 | ×0.25 | ×0.275 | ×0.3125 | **×0.35** | ×0.4 | ×0.5 | ×1.0 | ×8.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PPL | 72063 | 640 | 23.2 | 14.16 | 12.89 | 11.83 | **11.01** | 11.50 | 34.13 | 315.46 | 311.68 |

- **尖锐 U 型**：最优点 ×0.35 = 11.01，两侧各半个档就劣化（×0.25=14.16、×0.5=34.13）。
- 过小（≤×0.125）饱和/量程不足崩坏；过大（≥×1）锁死在 ~312 平台。
- 旧标定点 ×1.0 恰好落在坏平台上——这才是「标定只值 2×」的真相：**标定过头了**。

## 2. 跨后端 + 跨 seqlen 复核（可复现）

| 配置 | seqlen | PPL |
|---|---|---|
| ×0.3125 TRITON | 1024 | 11.827（复跑逐位相同） |
| ×0.3125 FlashInfer | 1024 | 11.735 |
| **×0.35 TRITON** | **2048** | **10.889** |
| **×0.35 FlashInfer** | **2048** | **10.752** |
| float16（基线） | 2048 | 7.822 |

两个独立后端、两个 seqlen 全部一致 → **不是后端假象，结论稳固**。

## 3. 生成质量佐证（从乱码到正常）

同一组 prompt，greedy 32 tokens：

| scale | "The capital of France is" |
|---|---|
| ×1.0（旧标定） | `Paris. Paris is located ... the Sene River Se Se Se Se`（乱码） |
| **×0.35** | `Paris. Paris is located in the northern central part of France. It is the largest city in France and is the capital of the Île-de-France region`（正常） |

fibonacci / 沸点 / 翻译四个 prompt 在 ×0.35 下全部连贯正确。

## 4. 根因分析（强证据 + 待确认的精确机制）

**已确认**：
- kernel 级元素误差探针（`scripts/fp8_scale_scan_probe.py`）：元素 rel_rms 在 ×1 最小（1.1%），
  ×0.35 更大（~1.6% 量级）——即 **PPL 最优点 ≠ 元素误差最优点**。
- Q 是 fp16（`dtype=torch.float16`）→ `Q_IS_FP8=False` → `USE_FP8_Q_DESCALE=False`，
  K/V 经 `_cast_kv_tile` 反量化到 fp16，`score_scale=scale` 纯 softmax scale，
  P@V 走 fp16 tensor core（`p_scale=1.0`）。
- 该模型 K 的 absmax 极大（实测 11.6–416.5，layer27 达 416），少数离群值把
  `absmax/448` 拉成偏大的 scale；逐层 scale 失配导致 attention score 分布系统性偏移。

**待 ablation 确认的假设**：PPL 最优偏离元素最优，是因为
`softmax(Q·K/√d)` 对 K 的**量纲/分布**敏感，而非对量化误差敏感——
逐层不同 scale 使各层 score 偏移量不同，×0.35 是让整体 score 分布回到接近
float16 的经验补偿点。验证路径：① 用 Q 也量化成 fp8（启用 `USE_FP8_Q_DESCALE`，
score 里显式乘 q/k scale）看最优是否回到 ×1；② 改用逐通道/分组 scale 消除离群值影响。

## 5. 对论文结论的修正

| 项 | 旧结论（错误） | 新结论 |
|---|---|---|
| fp8_e4m3 可用性 | ❌ 无论怎么标定都 311，不可用 | ✅ 正确 scale 下 10.89（+39%），可用 |
| 误差来源 | vLLM SM89 读路径实现缺陷 | **标定时 scale 口径错误**（absmax/448 偏大）；读路径无缺陷 |
| per-token-head fp8=877 | 读路径 bug | 需在新标尺下重测（动态 scale，理论上应更好） |
| 论文叙事 | fp8 作为负结果/失效分析 | fp8 作为「标定口径敏感」的正结果 + ablation |

**核心新洞察（可发表）**：fp8 KV 的可用性与**标定口径**强相关，
`absmax/qmax` 在 K 分布重尾时会系统性偏大；最优 scale 与元素级误差最优点**解耦**，
由 attention score 分布决定。这是一个比「fp8 精度不够」有价值得多的发现。

## 6. 下一步

1. 在 ×0.35 标尺下重测 **fp8_per_token_head**（预期从 877 大幅改善）。
2. 补 §4.待确认的两个 ablation：Q-fp8（`USE_FP8_Q_DESCALE`）、逐通道 scale。
3. 把 ×0.35 标定 scale 固化为新标定产物 `kv_scale_tuned.json`（现用临时 ×0.35 变体）。
4. 修订 `papers/week2-3-results.md` §4/6.4/6.5/7/9、`degradation.md`、`qwen7b_summary.md`、ledger。
5. **撤回**此前"上报 vLLM fp8 bug"的计划——读路径无缺陷，是标定问题。

## 产物

- 统一协议全曲线：`runs/qwen7b_acc/fp8_scale_sweep/sweep_*.json`（13 个 scale 点）
- scale 变体：`runs/qwen7b_acc/fp8_scale_sweep/scale_*.json`
- 时序诊断：`scripts/diag_fp8_scale.py`
- 元素误差扫描：`scripts/fp8_scale_scan_probe.py`
- 生成质量：`scripts/fp8_kv_quality_probe.py`（配合 `VLLM_KV_SCALE_JSON`）
