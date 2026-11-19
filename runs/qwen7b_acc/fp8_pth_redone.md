# fp8_per_token_head 重测（2026-11-18）— 含根因分析自我纠正

> **本文件的核心是「纠错」**：2026-11-17/18 曾把 fp8_per_token_head 的退化归因为
> 「P@V 权重下溢 / 缺 p_scale 保护 / 两因素叠加」，并打算据此上报 vLLM bug、打修复补丁。
> 2026-11-18 的 Phase-1 取证**推翻了这套分析**。本文件保留错误→纠正的全过程，
> 作为「先取证再下结论」的方法论案例。

## 0. 结论速览（当前有效）

| 事实 | 状态 |
|---|---|
| Q=fp16 → `_cast_kv_tile` 返回 fp16 → V 是 **fp16**，不是 fp8 | ✅ 插桩确证 |
| `p_scale=128/256` 保护仅当 `V.dtype` 是 fp8 时生效 → 本实验**根本不触发** | ✅ 代码确证 |
| opt-125m 上 fp8_per_token_head **完全正常**（PPL 28.553 ≈ int8 28.555 ≈ fp16 28.565） | ✅ 实测 |
| 写入量化正常：重尾 K 下 fp8_pth rel_rms 反而 0.065% | ✅ 探针实测 |
| 877→314 的改善来自**协议**（mbt 512→256），不是 scale；旧协议精确复现 877.10 | ✅ 实测 |
| factor 扫描高度非单调、协议依赖，不能支撑「两个 bug」结论 | ✅ 实测 |
| **per-token-head 的确切根因** | ❌ **未定位**（多种假设被证伪后停止，不强试补丁） |

**因此**：
- **撤回**「P@V 下溢 / 缺 p_scale 保护 / 两因素叠加」的根因结论；
- **不打** p_scale 修复补丁（对 fp16 V 无效）；
- **不单独上报** fp8_per_token_head bug（证据不足，opt-125m 正常说明路径本身没坏）；
- 论文只写可确证的**现象**（此配置下退化），不写未证实的**机制**。

## 1. 时间线：错误分析如何产生、如何被推翻

### 1.1 第一轮（2026-11-17）：「SM89 读路径 FP8 分支 bug」
静态读 kernel 看到 `P_v = (P * v_token_head_scales).to(V.dtype)`，
加上实测 v_scale_pth_mean 仅 0.0014–0.02，推断「P×v_scale 下溢，读路径缺陷」。
→ **后来发现这是静态推断，未验证 V.dtype。**

### 1.2 第二轮（2026-11-18 上半）：「标定口径偏大，两因素叠加」
给 scale 加 factor 旋钮重测，看到 314→40 的变化（非单调），
推断「①scale 偏大 ②P@V 下溢独立缺陷，两因素叠加」，准备上报 + 打 p_scale 补丁。
→ **后来发现 314→40 大部分是协议效应，且 V 是 fp16 根本不会下溢。**

### 1.3 第三轮（2026-11-18 下半，本次）：Phase-1 取证推翻上述
按 systematic-debugging 在动手前取证，四个判决性实验全部证伪旧分析：

1. **dtype 插桩**（`scripts/diag_pth_dtype.py`）：
   ```
   query.dtype=torch.float16  kv_cache.dtype=torch.float16
   kv_quant_mode=3  is_pth=True  fp8_dtype=float8_e4m3fn  scale=0.0884
   ```
   Q=fp16 → V cast 成 fp16。`p_scale`（仅当 V.dtype 是 fp8 时生效）**不触发**。
2. **跨模型对照**：opt-125m fp8_pth=28.553、int8_pth=28.555、fp16=28.565 三者一致。
   v_scale 同样小却完全正常 → 下溢假说不成立。
3. **写入探针**（`scripts/pth_roundtrip_probe.py`）：正常分布 fp8_pth rel_rms 2.57%，
   重尾（absmax 400）反而 0.065%，int8 始终 <1%。写入路径正常。
4. **协议复现**：旧协议（mbt512/kv322MB/util0.82）精确复现 877.10；
   新协议（mbt256/kv64MB/util0.72）得到 314。**改善来自协议，与 scale/factor 无关。**

按 systematic-debugging Phase 4.5（多个假设被证伪 → 质疑架构判断，不试第 4 个补丁），
**停止打补丁**，如实纠正文档。

## 2. 仍然有效的实验数据（现象，非机制）

统一协议（TRITON/s1024/mbt256/kv64MB/util0.72）scale factor 扫描：

| factor | 0.35 | 0.5 | 0.7 | 0.85 | 0.9 | 0.92 | 0.95 | 0.98 | 1.0 | 1.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| PPL@1024 | 232 | 67 | 64.5 | 36.2 | 140 | 91 | 30.1 | 53.6 | 314 | 52.5 |

- 高度非单调、f=0.95 复跑逐位相同（确定性）、但**机制未明**。
- 最佳 @2048=40.17，生成文本部分损坏 —— 这是**现象**。
- 不要据此写「两个 bug」——协议本身影响巨大（877→314），factor 效应可能与协议耦合。

## 3. 对论文/上报口径的最终修正

| 项 | 错误结论（已撤回） | 当前结论 |
|---|---|---|
| per-token-head 退化机制 | P@V 下溢 / 缺 p_scale 保护 / 两因素叠加 | **未定位**（多假设被证伪） |
| bug 上报 | 「成立，附 p_scale 证据」 | **撤回**（证据不足，opt-125m 正常） |
| 修复补丁 | 「加 p_scale 保护」 | **不打**（V 是 fp16，无效） |
| 可写进论文的 | 机制结论 | 仅现象：此配置下 fp8_pth 退化且对协议敏感 |

**对比 per-tensor fp8**（2026-11-18 已确证，见 `fp8_redone.md`）：
- per-tensor：标定口径偏大（absmax/448×0.35），改 scale 即修复 → 10.89，可用，bug 撤回。
- per-token-head：现象存在但根因未定位，opt-125m 正常 → 不上报、不修复、不写机制。

## 4. 产物（取证脚本，保留）

- `scripts/diag_pth_dtype.py` — dtype/scale 插桩（证伪下溢假说）
- `scripts/pth_roundtrip_probe.py` — 写入量化往返探针（证伪重尾误差假说）
- `scripts/patch_pth_scale_factor.py` — factor 旋钮 patch（实验用，`.pthfactor_bak` 可回滚）
- `scripts/pth_scale_factor.py` + `tests/test_pth_scale_factor.py` — 纯逻辑 + 5 测试
- `runs/qwen7b_acc/pth_factor_sweep/` — factor 扫描数据（现象记录）

## 5. 若未来要继续（不是当前任务）

1. 先查协议效应：mbt512 vs 256 为何让 7B fp8_pth 从 877→314（3D split-K kernel 数值路径？），
   这可能是比 p_scale 更值得查的真问题。
2. 在 float16 KV + 相同 per-token-head 机制下做控制（若支持），隔离「量化」与「机制」。
3. 根因定位前，不上报、不打补丁。
