# 协议效应调查：877 → 314 到底由什么驱动？

日期 2026-12-02。HEAD `306bcbb`。目标：隔离 `max_num_batched_tokens`（mbt），
判定 ledger 中「877→314 是 mbt512→256 协议效应（3D split-K kernel 数值路径？）」是否成立。

## 结论速览（verdict: **协议效应已解释 —— 不是 mbt，不是 kv-bytes/util，不是 3D/2D kernel 路径；是 seqlen 2048→1024 的口径变化 + fp8_pth 随位置累积的量化误差**）

1. **mbt 对 PPL 无实质影响**。seqlen 固定 2048、fp8_per_token_head、其余固定时，
   mbt ∈ {128,256,384,512,1024} 的 PPL 落在 **871–877**（噪声级差异，≤0.7%）。
2. **kv-cache-memory-bytes / util 无影响**。mbt512 固定时，kv=64MB/util0.72 与
   kv=322MB/util0.82 都精确复现 **877.10**。
3. **float16 KV 对照：mbt 256 vs 512 完全一致（7.8218 vs 7.8216）**，不存在 fp8 专属的 mbt 效应。
4. **877→314 完全由 seqlen 2048→1024 解释**。seqlen=2048 → PPL≈876；seqlen=1024 → PPL≈314，
   与 mbt 无关（两个 mbt 下 1024 都是 314、2048 都是 876）。
5. **决定性证据：逐 token NLL 对比**。同一段文本的前 1023 个 token 在 seqlen=1024 与 2048 下
   **逐位完全相同**（max abs diff = 0.0000，1023/1023 相同），无论 fp8_pth 还是 float16。
   因此「更长上下文改变早期 token 的预测」不成立；PPL 差异纯粹来自**被计入的 token 集合不同**
   （2048 多算了位置 1024–2047 的 1024 个 token）。
6. **kernel 路径：全部是 2D prefill，没有 3D split-K**。tracer 实测（896/448 次调用）
   `max_seqlen_q=256 > MAX_3D_QUERY_LEN=8`，`seq_threshold_3D=32`，`num_seqs=1`，
   每次调用都走 2D 路径。所谓「3D split-K 数值路径导致 877→314」**被证伪**。
7. **fp8_pth 的真实问题是随位置累积的量化误差**（真实现象，但不是协议效应）：
   fp8_pth 的 per-token NLL 从位置 0 的 ~5.1 单调升到位置 2048 的 ~8.1；
   float16 在同一批 token 上保持平坦（~1.6–2.4），且额外 token 反而**更易**（PPL 5.16）。
   即：fp8_pth 在长上下文中越来越差，而 float16 不会 —— 这就是「877 看着比 314 大」的来源，
   但它是 seqlen 口径 + fp8_pth 长上下文退化共同造成，与 mbt 无关。

> 数据诚实性：旧协议 877.10 在隔离 mbt=512 下**精确复现**（见 `fp8pth_mbt512_s2048.json`），
> 但 877→314 的改善**无法归因于 mbt**；它 100% 来自 seqlen。

## 1. mbt 扫描（fp8_per_token_head, seqlen=2048, kv=67108864, util=0.72, TRITON_ATTN, eager, n_windows=4, seed=0）

| mbt | PPL@2048 | note |
|----:|---------:|------|
| 128 | 872.59 | |
| 256 | 876.02 | 新协议 mbt，但 seqlen 仍是 2048 |
| 384 | 873.64 | |
| 512 | **877.10** | 精确复现旧协议 877.10 |
| 1024 | 871.22 | 单 chunk prefill，仍 ~877 |

→ 全区间波动 ≤0.7%，无 mbt 效应。

## 2. float16 对照（seqlen=2048, kv=268435456【64MB 对 fp16 不够】, util=0.72）

| mbt | PPL@2048 |
|----:|---------:|
| 256 | 7.8218 |
| 512 | 7.8216 |

→ 完全一致。64MB 对 fp16 KV 不足（需要 ≥0.11GiB 才能容纳 2056 token），故排除，
改用 256MB 固定值；两个 mbt 下相同。

## 3. kv-bytes / util 隔离（固定 mbt，seqlen=2048, fp8_pth）

| mbt | kv bytes | util | PPL@2048 |
|----:|---------:|-----:|---------:|
| 512 | 67108864 (64MB) | 0.72 | 877.10 |
| 512 | 322122547 (322MB) | 0.82 | 877.10 |
| 256 | 67108864 (64MB) | 0.72 | 876.02 |
| 256 | 322122547 (322MB) | 0.72 | 876.02 |

→ kv bytes / util 均无影响；mbt 仍决定 876 vs 877 的微小差异（实际是噪声/窗口边界）。

## 4. seqlen 才是关键变量（固定 mbt=256, fp8_pth）

| seqlen | PPL |
|-------:|----:|
| 1024 | 314.34 |
| 1280 | 534.41 |
| 1536 | 610.52 |
| 1792 | 508.78 |
| 2048 | 876.02 |

且 seqlen=1024 时 mbt=256/512 分别 314.34/313.92 —— 与 mbt 无关。
prefix caching 关闭后（`--no-enable-prefix-caching`）1024/2048 分别 314.34/876.02，完全不变，
排除 prefix cache 状态。

## 5. 逐 token NLL 对比（window 0，同文本同位置）—— 决定性证据

fp8_per_token_head：`nll_s1024_w0.json` vs `nll_s2048_w0.json`
- 前 1023 个 token：max abs diff = **0.0000**，1023/1023 完全相同。
- seqlen=1024 全段 PPL=996.35；seqlen=2048 前 1023 个 token 的 PPL 同样 =996.35。
- seqlen=2048 额外 1024 个 token（位置 1024–2047）mean NLL=8.03（PPL≈3069），远高于前段 6.90。
- 即 PPL 从 314→877 的唯一原因是「把更难的后续 token 纳入了平均」，不是 kernel 行为改变。

float16 对照：`nll_fp16_s1024_w0.json` vs `nll_fp16_s2048_w0.json`
- 前 1023 个 token 同样逐位相同（0.0000 diff，1023/1023）。
- 额外 token 反而**更易**（mean NLL 1.64，PPL 5.16），故 float16 的 PPL@2048 (5.61) < PPL@1024 (6.10)。
- 证明「后续 token 更难」是 fp8_pth 特有的位置退化，不是 WikiText 文本本身的分布突变。

fp8_pth vs float16 同位置 NLL 差（window 0, seqlen 2048）：
```
 pos-range   fp8_pth  fp16   diff
     0- 128     5.13   2.28   2.85
   128- 256     6.74   2.42   4.32
   ...
  1536-1664     8.38   1.73   6.65
  1920-2047     8.07   1.61   6.46
```
fp8_pth 随位置单调恶化（gap 2.85→6.5），float16 平稳 → 真实的长上下文量化退化。

## 6. kernel 路径溯源（read-only 源码 + runtime tracer）

源码条件（vLLM 0.33 installed，未修改）：
- `vllm/v1/attention/ops/triton_unified_attention.py:37` `MAX_3D_QUERY_LEN = 8`
- `vllm/v1/attention/backends/triton_attn.py:81` `MIN_LAUNCH_GRID_SIZE_2D = 128`；`:82` `NUM_PAR_SOFTMAX_SEGMENTS = 16`
- `vllm/v1/attention/backends/triton_attn.py:159` `seq_threshold_3D = 128 // num_heads_kv`（Qwen2.5-7B: 4 KV heads → 32）
- `vllm/v1/attention/ops/triton_unified_attention.py:1082-1108` 判断是否用 3D：
  ```
  use_3d = not (
      seq_threshold_3D is None or num_par_softmax_segments is None
      or softmax_segm_* is None
      or (max_seqlen_q > 1 and (max_seqlen_q > MAX_3D_QUERY_LEN
          or not use_causal or use_per_seq_causal or use_mm_prefix or tuned_large_head))
      or num_seqs * cdiv(max_seqlen_q, BLOCK_Q) > seq_threshold_3D
      or is_batch_invariant)
  ```
  → 只要 `max_seqlen_q > 8` 就**强制 2D prefill kernel**。

runtime tracer（`kernel_path_trace_fp8_s2048.jsonl` / `_s1024.jsonl`，经 sitecustomize 注入）：
- 2048: 896 次调用，全部 `max_seqlen_q=256, num_seqs=1, q_tokens=256, seq_threshold_3D=32, nsegs=16`
- 1024: 448 次调用，参数完全相同
- chunked prefill 把 prompt 切成 256-token 的 chunk（mbt=256），故 `max_seqlen_q` 恒为 256，
  永远 >8 → 两者都走 2D。mbt 无论 128/256/512/1024，`max_seqlen_q` 都 ≤ mbt 且 >8（除极端小值），
  仍是 2D。**不存在 2D→3D 切换，split-K 段归约的数值差异与本现象无关。**

关于「prompt_logprobs 在 3D/2D 是否算法不同」：
- 2D epilogue：`triton_unified_attention.py:676-677` `acc = acc / L[:, None]`（单次 softmax 归一化）。
- 3D epilogue：`:620-675` 写 per-segment partials，再由 `reduce_segments`（`:717+`）做跨段合并，
  属在线 softmax 的段归约，数值上可能有微小差异。
- 但本实验全部是 2D，故该差异**未被触发**，不是 877→314 的成因。

## 7. 副作用发现（真实性存疑但需记录）

安装版 vLLM 已被 `KV_PER_CHANNEL_PATCH`（2026-11-25）注入，其中
`vllm/v1/attention/backends/triton_attn.py:719` 只在**非 per-token-head 分支**里赋值
`per_channel_kv`，但 `:763` 无条件使用 → fp8_per_token_head 会因 `UnboundLocalError` 崩溃。
基线数字（11-17/18）早于该 patch。本实验用**运行时 shim**（`_shimdir/sitecustomize.py`，
仅内存 monkeypatch，未改 site-packages）在 `forward` 入口补 `per_channel_kv=False`（= gate-off 上游行为）
后复现。shim 对数值无影响：mbt512/seqlen2048 精确复现 877.10，与 patch 前基线一致。
**建议主会话**：这是独立的注入补丁 bug，需决定是否修复 site-packages 或在评测脚本中常驻 shim。

## 8. 交付物索引

- `fp8pth_mbt{128,256,384,512,1024}_s2048.json` — mbt 扫描（fp8_pth, seqlen2048）
- `fp8pth_mbt256_s{1024,1280,1536,1792,2048}.json` / `fp8pth_mbt512_s1024.json` — seqlen 扫描
- `fp8pth_mbt512_s2048_kv322m_util082.json` / `fp8pth_mbt256_s2048_kv322m_util072.json` — kv/util 隔离
- `fp8pth_nopc_s{1024,2048}.json` — prefix caching 关闭对照
- `fp16_mbt{256,512}_s2048_kv256m.json` — float16 KV 对照
- `nll_{,fp16_}s{1024,2048}_w0.json` — 逐 token NLL dump（决定性证据）
- `kernel_path_trace_fp8_s{1024,2048}.jsonl` — kernel 路径 tracer 日志
- `trace_fp8_s{1024,2048}.json` — tracer 下的 PPL 复算（与无 tracer 一致）
- `_run.sh` / `_run_trace.sh` / `_dump_nll.py` / `_shimdir/sitecustomize.py` — 复现脚本与 shim

## 9. 对 ledger 的建议措辞

原句「877→314 是 mbt512→256 的协议效应（3D split-K kernel 数值路径？）」应更正为：
> 877→314 来自 seqlen 2048→1024 的**评测口径变化**（纳入的 token 集合不同），与 mbt、kv 预算、
> util、prefix caching、2D/3D kernel 路径均无关。fp8_per_token_head 存在独立的**长上下文位置退化**
> （per-token NLL 随位置单调升高），float16 无此现象。跨协议比较 PPL 必须固定 seqlen。
