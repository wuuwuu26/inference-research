# fp8_e4m3 KV 归因实验包（2026-11-17）

> 目的：7B 上 fp8 KV 的 PPL 是 float16 的 40×。要分清三件事：
> ① 缺标定（scale=1.0）？② fp8 元素精度不够？③ vLLM 读路径坏了？
> 结论：**① 被否证；③ 成立（且不止 per-token-head，per-tensor 同样坏）；② 不是主因。**

固定条件：`Qwen/Qwen2.5-7B-Instruct-AWQ`（INT4 权重 float16），WikiText-2 4 窗口，
`enforce_eager=True`，seed=0，`max_num_batched_tokens=256…512`（分块 prefill 数学等价）。

## 1. scale 响应曲线（同协议：seqlen 1024 / 4 窗口 / TRITON_ATTN）

| KV dtype | scale | PPL@1024 | 相对 float16 |
|---|---|---|---|
| float16 | — | **7.813** | 1.0× |
| fp8_e4m3 | 1.0（vLLM 默认） | 395.03 | 50.6× |
| fp8_e4m3 | 标定 × 0.125 | 640.18 | 81.9× |
| fp8_e4m3 | 标定 × 1 | 315.46 | 40.4× |
| fp8_e4m3 | 标定 × 8 | 311.68 | 39.9× |

读法：scale 缩小 → 明显变差（/8 到 640），放大到 ×8 后**在 311–315 饱和**。
即「标定对了」只能拿到 ~2× 改善，离 float16 还差 40×。**不存在一个 scale 能让 fp8 可用。**

产物：`acc_float16_s1024_triton.json`、`acc_fp8_e4m3_scale1.0_s1024.json`、
`acc_fp8_e4m3_calib_s1024.json`、`acc_fp8_e4m3_calib_div8_s1024.json`、
`acc_fp8_e4m3_calib_x8_s1024.json`

## 2. 静态标定确实生效了（不是「patch 没打上」）

`scripts/calibrate_kv_scale.py` 用真实 post-RoPE K/V 的 absmax 算出逐层 scale
（28 层，k_scale 0.028–0.938，v_scale 0.0039–0.153），
`scripts/patch_kv_scale_json.py` 注入 `Attention.process_weights_after_loading`，
日志逐层打印：

```
[attention.py:195] KV scale injected from VLLM_KV_SCALE_JSON
  (first layer model.layers.0.self_attn.attn: k=0.384766 v=0.00656564)
```

且 PPL 从 395（scale=1.0）变成 315（标定），说明注入生效、只是**不够**。

> 踩坑记录：第一版 patch 打在 `kv_cache.py` 的「检查点无 scale」分支上，
> AWQ + CLI `--kv-cache-dtype fp8_e4m3` 根本不创建 `BaseKVCacheMethod`，那条分支不执行，
> 所以改了之后 PPL **逐位相同**（286.10380785782627）。这个「一位不差」就是定位证据。

## 3. 写路径保真（kernel 级探针，不加载模型）

`scripts/fp8_kv_roundtrip_probe.py` 直接调用 `reshape_and_cache_flash`
（fp8_e4m3，K absmax≈172 / V absmax≈2.3 的真实量级），两种布局各测一遍：

| 布局 | scale | K rel_rms | V rel_rms | 幅度比 deq/orig |
|---|---|---|---|---|
| contiguous (B,N,H,D) | 标定 | 2.63% | 2.67% | 1.0000 |
| vLLM 真实视图（transpose+split，非连续） | 标定 | 2.63% | 2.67% | 1.0000 |

写→读往返只有 2.6% 元素误差、幅度完全对齐 → **缓存里的数据是对的**，
排除「写入 scale 约定反了」「非连续视图写错位」两个假设。

## 4. 不是整栈坏了：opt-125m 同协议对照

| 模型 | float16 KV | fp8_e4m3 KV | 变化 |
|---|---|---|---|
| opt-125m（MHA, head_dim 64, 无 RoPE） | 28.565 | 28.595 | **+0.1%** |
| Qwen2.5-7B-AWQ（GQA 28/4, head_dim 128, RoPE） | 7.813 | 315–395 | **40–50×** |

所以 fp8 KV 的编译/安装本身没问题（否则 opt-125m 也会崩），
崩坏与**模型配置**绑定：GQA + head_dim 128 + post-RoPE K 的数值分布。

## 5. 生成侧佐证（不只是 PPL 度量问题）

`scripts/fp8_kv_quality_probe.py`，greedy 32 tokens：

```
[The capital of France is]
  Paris. Paris is located in the northern central part of the country.
  The city is located on the banks of the Se the Sene River Se Se Se Se
[Q: What is the boiling point of water at sea level? A:]
  The boiling point of of water at at at at is 1: 1: 1: 1: 1: 1: 1:
```

前 ~25 token 连贯、随后退化为重复循环——注意力分数被污染，而不是缓存乱码。

## 6. 精度不是解释得通的量

| 方案 | 元素级 rel_rms | PPL@2048 |
|---|---|---|
| int8 per-token-head | 1.0% | 7.912 |
| fp8 per-token-head | 2.3% | 877.1 |
| fp8 per-tensor（标定） | 2.6% | 315.2 |

元素误差从 1.0% 涨到 2.6%，PPL 从 7.9 涨到 315–877（40–110×）。
量化误差翻倍不可能产生两个数量级的 PPL 变化 → **读路径实现问题**。

## 7. 结论与上报口径

- **可以写进论文的**：int8 per-token-head 是这台 8GB 卡上唯一可用的 KV 8-bit 方案
  （+1.1%/+0.4%，容量 1.94×）；fp8_e4m3 在 Qwen2.5-7B-AWQ 上无论怎么标定都不可用。
- **必须修正的旧结论**：之前把原因写成「per-token-head fp8 读取分支特有 bug」。
  现在证据表明 **per-tensor fp8 同样坏**（315 vs 7.81），且与 scale 无关（饱和在 311）。
- **上报 vLLM 需要的补丁**：本机拿不到中间尺寸模型（HF 直连超时），
  最小复现建议用一个纯 fp16 的 Qwen2.5-0.5B/1.5B（GQA + RoPE + head_dim 128）：
  若它也崩 → GQA/head_dim 组合问题，与 AWQ 无关；若它正常 → 与 AWQ/显存布局交互。
