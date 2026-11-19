# 7B KV 量化 Pareto（真实实测汇总）

> 口径：batch 1、enforce_eager、max_tokens=32、seed=0、warmup=1、repeat=2。
> `容量` 由 KV 池字节 / 每 token 字节换算（float16 56KiB、8-bit 28KiB、4-bit 14KiB）。
> `整卡used` 含桌面 UI 与 PyTorch 缓存，不是 KV 池大小；容量以 vLLM `GPU KV cache size` 为准。

| KV dtype | 后端 | seqlen | TTFT(ms) | TPOT(ms) | tok/s | KV池(GiB) | 容量(tok) | 整卡used(GB) |
|---|---|---|---|---|---|---|---|---|
| float16 | AUTO | 2048 | 0.82 | 20.92 | 47.81 | 自动 | 自动 | 6.78 |
| float16 | AUTO | 8192 | 1.32 | 22.63 | 44.18 | 自动 | 自动 | 6.78 |
| float16 | TRITON_ATTN | 2048 | 0.85 | 20.78 | 48.13 | 自动 | 自动 | 6.78 |
| float16 | TRITON_ATTN | 8192 | 1.34 | 22.36 | 44.73 | 自动 | 自动 | 6.78 |
| fp8_e4m3 | AUTO | 2048 | 0.84 | 20.64 | 48.45 | 0.30 | 11,234 | 7.18 |
| fp8_e4m3 | AUTO | 8192 | 1.19 | 21.53 | 46.45 | 0.30 | 11,234 | 7.18 |
| int8_per_token_head | TRITON_ATTN | 2048 | 0.81 | 20.78 | 48.11 | 0.30 | 11,234 | 6.77 |
| int8_per_token_head | TRITON_ATTN | 8192 | 1.17 | 22.54 | 44.36 | 0.30 | 11,234 | 6.77 |
| int8_per_token_head | TRITON_ATTN | 10240 | 0.81 | 23.15 | 43.20 | 0.30 | 11,234 | 6.78 |

## 精度（WikiText-2 PPL）与 fp8 归因（2026-11-18 重做纠正）

| KV dtype | scale | PPL@2048 | 判定 |
|---|---|---|---|
| float16 | — | 7.822 | 基线 |
| int8_per_token_head | 动态 per-(token,head) | 7.912 | ✅ +1.1% |
| **fp8_e4m3（tuned ×0.35）** | absmax/448 × 0.35 | **10.889** | ✅ 可用 +39%（跨后端 10.75） |
| fp8_e4m3 | 1.0（vLLM 默认） | 286.1 | ❌ |
| fp8_e4m3 | 静态标定 absmax/448 (×1) | 315.2 | ❌ 口径偏大约 3× |
| fp8_per_token_head | 动态 | 877.1 | ❌ 不可用；根因未定位（见下） |
| fp8_per_token_head（factor 0.95） | 动态×0.95 | 40.17 | ❌ 不可用；根因未定位 |
| int4_per_token_head | 动态 | 13,784 | ❌ 粒度不足 |

- **fp8 scale U 型**（seqlen1024，×absmax/448）：×0.125=640 → ×0.25=14.16 →
  ×0.3125=11.83 → **×0.35=11.01** → ×0.5=34.13 → ×1=315 → ×8=312。
  最优 ×0.35，与元素误差最优点（×1，用满量程）**解耦** → attention score 分布主导精度。
- 标定链路：`scripts/calibrate_kv_scale.py` → `runs/qwen7b_calib/kv_scale_tuned.json`（×0.35）
  → `scripts/patch_kv_scale_json.py`（`VLLM_KV_SCALE_JSON`，已验证直接消费得 10.889）。
- 时序取证 `scripts/diag_fp8_scale.py`：写入/读取同一套 scale，无错配 → 推翻「读路径 bug」。
- 生成质量：scale=1.0 是 `Se Se Se Se` 乱码，×0.35 全部 prompt 连贯正确。
- **fp8_per_token_head 重测（2026-11-18，含纠错）**：加 factor 旋钮扫得最佳 0.95 → PPL@2048=40.17、生成部分损坏（现象）。但此前「P@V 下溢 / 缺 p_scale 保护」根因**被取证推翻**：① Q=fp16 → V 是 fp16、p_scale 不触发；② opt-125m fp8_pth 全正常（28.55）；③ 写入探针正常；④ 877→314 改善来自协议 mbt512→256 而非 scale。**根因未定位 → 撤回 bug 上报、不打 p_scale 补丁、论文只写现象**。详见 `runs/qwen7b_acc/fp8_pth_redone.md`。
- 详见 `runs/qwen7b_acc/fp8_pth_redone.md`。
- 完整证据：`runs/qwen7b_acc/fp8_redone.md`。

## KV 驱逐（第 4–5 周）
- **精度-容量 Pareto（PPL 双口径 + NIAH 两类）见 `runs/qwen7b_evict/pareto.md`**；
  论文解读见 `papers/week2-3-results.md` §10。int8 底座上 StreamingLLM 真驱逐把可服务
  上下文从物理 ~10.9K 推到 16K；保留区 NIAH≈1、被驱逐区 middle=0（预期 tradeoff），
  evicted-PPL +24.7%~+34.8%；16K clean 超物理容量留空不可比。
