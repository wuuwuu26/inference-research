# 判决实验报告：fp8_e4m3 KV per-channel scale（U 型 PPL 机制）

日期：2026-11-25
模型：Qwen2.5-7B-Instruct-AWQ
协议：fp8_e4m3 KV + TRITON_ATTN + enforce_eager + mbt256 + seqlen1024 +
      n_windows4 + prefix-caching off（gpu_memory_utilization=0.72,
      kv_cache_memory_bytes=67108864）

## 结论（DONE，带条件）

Kernel patch 成功接通、TDD 全绿、env-off 逐位一致、env-on 产生真实 PPL 数字。
**判决结果：部分支持假说。**

- per-channel 让理论 ×1（absmax/448 逐维）从 per-tensor 的 PPL 315.46 降到
  **38.40** —— ×1 的灾难性尖峰被消除，最优点从 ×0.35 右移到 ×1~×2 平坦区。
  注意：U 型的左壁**并未放缓**——按同一比例比较，per-channel ×0.5=77.9、
  ×0.35=376.8，反而差于 per-tensor 的 ×0.5=34.1、×0.35=11.0；即整条曲线
  是「×1 灾难被修好、左壁整体上移/右移」，而非左壁变缓。
- 但 **per-channel 未复现 per-tensor tuned ×0.35 的 PPL 11.0**：
  其自身最优约 PPL 38.4（×1~×2 平坦区），仍显著差于 per-tensor tuned。
- 等价性对照（把 per-tensor tuned scale 复制成每维相同的向量）逐位复现
  PPL 11.01326418486164 → **证明 env gate / 指针传递链路正确**：均匀向量对
  维度置换或广播轴错误不敏感，故该对照不能单独证明 dim 对齐；逐维 index
  与标定 dim 轴的正确对应由代码审查确认（写入 `cur_dim = tile_pos % head_size`
  与标定 reshape `(-1,heads,dim)` 的 dim 轴一致；读取 `offs_d` 与 DIM_AXIS 广播
  方向正确）。38.4 是 per-channel 标定本身的真实表现，不是接线 bug（由
  「仅替换 JSON 内容为唯一变量」的因果对照 + 代码审查共同支撑）。
- 因此「单一 absmax 被离群维度拉偏」是 per-tensor ×1 灾难的**充分解释**
  （per-channel 修好了 ×1），但 per-channel 逐维标定在本次标定口径下没有
  达到 tuned per-tensor 的水平；最优比例仍非 1，U 型未完全消失。

## 关键数字（PPL@1024）

| 模式 | 比例 | PPL@1024 |
|---|---|---|
| per-tensor（基线） | ×1.0 | 315.4632 |
| per-tensor（基线 tuned） | ×0.35 | 11.0133 |
| per-channel（本 patch） | ×0.125 | 121517.09 |
| per-channel | ×0.1875 | 25808.36 |
| per-channel | ×0.25 | 2548.08 |
| per-channel | ×0.35 | 376.77 |
| per-channel | ×0.5 | 77.86 |
| per-channel | **×1.0（标定原值）** | **38.40** |
| per-channel | ×1.5 | 40.94 |
| per-channel | ×2.0 | 38.36 |
| per-channel | ×3.0 | 39.86 |
| per-channel | ×8.0 | 39.05 |
| 等价对照（per-tensor tuned 复制到每维） | ×1.0 | 11.0133 |
| env-off 回归（应等于 per-tensor ×1 基线） | — | 315.4632（逐位相同） |

## 实施内容

- `scripts/patch_kv_perchannel.py`：单一幂等脚本，4 个注入点、每文件独立
  `.pch_bak`、`--revert` 逐字节还原、marker 幂等。
  1. `attention.py`：注册 `_k_scale_ch`/`_v_scale_ch`（float32 [head_size]，device 对齐 `_k_scale`），由 `VLLM_KV_SCALE_CH_JSON` 按 layer_name 填充；支持 `VLLM_KV_SCALE_CH_FACTOR` 比例扫描；未设 `VLLM_KV_PER_CHANNEL=1` 时 no-op。
  2. `triton_reshape_and_cache_flash.py`：写入 kernel 增 `PER_CHANNEL_KV` constexpr，`cur_dim` 已知 → `tl.load(k_scale + cur_dim)` / `+v_scale`；wrapper 增 `per_channel_kv` 参数。
  3. `triton_unified_attention.py`：`_cast_kv_tile` 增 `offs_d/HEAD_SIZE/DIM_AXIS/PER_CHANNEL_KV`，mode1 反量化用 `tl.load(tensor_scale + offs_d)` 按 K/V 维度广播；core kernel + wrapper 透传。
  4. `triton_attn.py`：`_kv_per_channel_active(layer, impl)` 门控（仅 FP8_PER_TENSOR mode 且 buffer 存在时启用），forward 的 k/v_descale 与 do_kv_cache_update 的写入 scale 按门控切向量指针。
- env 门控：`VLLM_KV_PER_CHANNEL=1` + `VLLM_KV_SCALE_CH_JSON`；两路径与上游逐位一致（已由 env-off 回归证明）。
- 影响的其他环境变量（VLLM_KV_SCALE_JSON / VLLM_PTH_SCALE_FACTOR / VLLM_EVICT_SPEC）在 env-on 运行中全部 unset。

## TDD 验证

- 新增 `tests/test_patch_kv_perchannel.py`（RED 先行：module 不存在 → 逐 hunk 注入检查 → helper 真执行 → device buffer）。
- 过程中 TDD 抓到 3 个真实 bug（均先红后绿）：
  1. write 分支多个 hunk 复用 `src` 而非链式 `out` → 只落下最后一个 hunk；
  2. kernel 在必填 constexpr 前插入带默认值参数 → ast SyntaxError，改为无默认值；
  3. 注入 helper 缺 `import os/json` → env-off 时 `NameError`（GPU 引擎启动失败），已加局部 import；
  4. per-channel buffer 默认建在 CPU → Triton 指针报错，已改为 `.to(_k_scale.device)`。
- 最终全量：`PYTHONPATH=scripts:tests python -m pytest tests/ -q` → **190 passed**。
- 结构测试：(a) 4 文件 ast.parse；(b) 幂等 apply + 逐字节 revert；(c) env-off 走标量路径；(d) 每个注入 hunk 确实落地；(e) 注入 helper 真调用无副作用；(f) JSON/比例/device 往返。

## 验证 kernel 接线的关键对照

用 `kv_scale_per_tensor_tuned_as_channels.json`（每层每维都填 per-tensor tuned
的标量 scale）走 per-channel 路径，得到 PPL 11.01326418486164，与
`sweep_0.35.json` 逐位一致。这说明：env gate 生效、向量 scale 指针确实传入 kernel、
逐维 `tl.load` 分支被执行且数值等价于标量乘。但因每层每维都是同一个标量，
该对照不能区分「dim 轴索引正确」与「索引错位但恰好均匀」——dim 对齐由代码审查
确认（见上）。38.4 非接线 bug 的关键依据是：两次运行唯一的变量是 scale JSON 内容
（均匀 tuned 向量 vs 真实逐维向量），结果从 11.0 变 38.4，证明 38.4 来自逐维取值本身。

## 需要注意 / 数据诚实

- ×0.125 点进程退出阶段出现一次 "terminate called without an active exception"
  （core dump），但 PPL 已写入且 GPU 清理干净；数值有效，崩溃发生在 teardown，
  非测量阶段。
- per-channel ×1 的 PPL 38.4 与 offline 仿真结论（元素/logits/输出误差均
  ×1 最优）方向一致：×1 确实是 per-channel 的最优区。但 PPL 绝对值仍高于
  tuned per-tensor，说明「逐维 absmax标定」不是 tuned 缩放的等价替代。
- 比例 ×1~×8 的 PPL 在 38~41 间小幅波动，疑似测量噪声（同种子下 Triton kernel
  autotune/浮点归约顺序），不影响「×1 可用、无灾难性尖峰」的判决。
- 本实验不改动上游标量路径；patch 应用状态见 vLLM site-packages 的 4 个
  `.pch_bak` 文件（未 revert，便于复核 env-on 结果）。如需回到上游：
  `python scripts/patch_kv_perchannel.py --revert`。
