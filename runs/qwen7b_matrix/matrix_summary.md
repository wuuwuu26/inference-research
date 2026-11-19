# Pareto 表：位宽 × 上下文 × batch

> 口径：TTFT/TPOT 用 add_request+step 逐 token 实测；★= (TTFT↓, 峰值显存↓) Pareto 前沿。
> 所有实验共用同一 meta（dtype/seed/warmup/repeat/utilization）才可比。

| ★ | 配置 | 权重dtype | KV dtype | seqlen | batch | TTFT(ms) | TPOT(ms) | 吞吐(tok/s) | 峰值显存(GB) |
|---|------|-----------|----------|--------|-------|----------|----------|-------------|--------------|
| ★ | /home/dwyane/inference-research/models/Qwen2.5-7B-Instruct-AWQ_s2048_b1_kvfloat16 | float16 | float16 | 2048 | 1 | 0.82 | 20.92 | 47.81 | 6.78 |
|  | /home/dwyane/inference-research/models/Qwen2.5-7B-Instruct-AWQ_s2048_b1_kvfp8_e4m3 | float16 | fp8_e4m3 | 2048 | 1 | 0.84 | 20.64 | 48.45 | 7.18 |
|  | /home/dwyane/inference-research/models/Qwen2.5-7B-Instruct-AWQ_s8192_b1_kvfloat16 | float16 | float16 | 8192 | 1 | 1.32 | 22.63 | 44.18 | 6.78 |
|  | /home/dwyane/inference-research/models/Qwen2.5-7B-Instruct-AWQ_s8192_b1_kvfp8_e4m3 | float16 | fp8_e4m3 | 8192 | 1 | 1.19 | 21.53 | 46.45 | 7.18 |

## 8GB 显存约束下的失败配置（failure case，非结论缺失）

| 配置 | 失败点 | 根因 |
|------|--------|------|
| fp8_e4m3 + util 0.82（KV 池自动推断 0.47GiB） | decode 第一步 `silu` 激活需 ~20MB 时 free 仅 28MB | flashinfer-native workspace/激活超出 profile 估计；KV 池吃满剩余显存 |
| fp8_e4m3 + util 0.76 | KV 池仅 0.01GiB < 所需 0.06GiB | 权重 5.29GiB 已占满 utilization 预算，无 KV 空间 |
| fp8_e4m3 + util 0.70 | AWQ 解包前即可用显存不足（启动检查） | 桌面 UI 常驻 ~0.3GiB，util 过低时无法进入 profile |

**修复**：`--kv-cache-memory-bytes 322122547`（0.30GiB）显式指定 KV 池，绕过 utilization 的 KV 推断，同时留出运行时激活余量。vLLM 日志证据：`reserved 0.3 GiB ... skipped memory profiling`。

## 显存口径说明

- `峰值显存(GB)` = NVML 整卡 used（decode 结束后）− 引擎加载前基线，含桌面 UI 波动与 PyTorch 缓存。
- fp8 走 flashinfer-native 且跳过内存测量，PyTorch 激活缓存保留更多 → 整卡 used 偏高；**KV 池实际只有 0.30GiB**（日志 `GPU KV cache size` 为准）。
- 因此 KV 效率应用「KV 池字节 / 可服务 token 数」比较：float16 0.47GiB→8,798 tok（56KB/tok）；fp8 0.30GiB→11,189~11,221 tok（28KB/tok），**每字节容量 2.0×，且用更少显存服务更多 token**。
