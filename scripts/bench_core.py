"""benchmark 的纯计算核心（无 GPU / 无 vLLM 依赖，可单元测试）。

抽出来是为了让「评测纪律」里的指标口径可被测试固定住：
发论文最忌 TTFT/TPOT 口径含糊、把 prefill 时间混进 decode（设计文档 §6）。
"""
import statistics


def compute_metrics(t_start, t_first, t_end, n_tokens_out, peak_mem_gb=None,
                    kv_cache_gb=None):
    """从一次流式请求的时间戳算出协议规定的指标。

    口径（§6）：
      TTFT (time to first token) = t_first - t_start   —— 对应 prefill 瓶颈
      TPOT (time per output token) = (t_end - t_first) / (n_out - 1)
                                                       —— 对应 decode 瓶颈
      throughput  = (n_out - 1) / (t_end - t_first)     —— decode 阶段 tokens/s
    注意 decode 只有 (n_out - 1) 个「每 token 间隔」，且不含 TTFT。
    """
    n = int(n_tokens_out or 0)
    ttft = None if (t_first is None or n <= 0) else (t_first - t_start)
    result = {
        "ttft_s": ttft,
        "total_s": (t_end - t_start) if t_start is not None else None,
        "decode_s": None,
        "tpot_ms": None,
        "throughput_tok_s": None,
        "tokens_out": n,
        "peak_mem_gb": peak_mem_gb,
        "kv_cache_gb": kv_cache_gb,
    }
    if ttft is None or n < 2 or t_end is None:
        return result
    decode_s = t_end - t_first
    if decode_s <= 0:
        return result
    intervals = n - 1
    result["decode_s"] = decode_s
    result["tpot_ms"] = decode_s / intervals * 1000
    result["throughput_tok_s"] = intervals / decode_s
    return result


def stream_timings_to_metrics(t_start, token_times, peak_mem_gb=None,
                              kv_cache_gb=None):
    """把「逐 token 生成的绝对时间戳列表」换算成协议指标。

    `step()` 循环每次产出一个 token 时记一个 time.perf_counter()，
    把列表喂进来即可。口径与 compute_metrics 完全一致：
      TTFT = token_times[0] - t_start
      TPOT = (token_times[-1] - token_times[0]) / (n - 1)
    直接委托给 compute_metrics，避免两套口径漂移。
    """
    if not token_times:
        return compute_metrics(t_start, None, t_start, 0, peak_mem_gb, kv_cache_gb)
    return compute_metrics(
        t_start=t_start,
        t_first=token_times[0],
        t_end=token_times[-1],
        n_tokens_out=len(token_times),
        peak_mem_gb=peak_mem_gb,
        kv_cache_gb=kv_cache_gb,
    )


def pareto_frontier(points, objectives):
    """计算多目标 Pareto 前沿，返回前沿点的 name 列表（保持输入顺序）。

    objectives: [(key, "min"|"max"), ...]，例如
        [("ttft", "min"), ("mem", "min")]  —— 延迟与显存都越低越好
    p 被支配 = 存在 q 在所有目标不差于 p、且至少一个目标严格更优。
    目标值为 None 的配置无法比较，排除出前沿。
    """
    valid = [p for p in points if all(p.get(k) is not None for k, _ in objectives)]

    def dominates(a, b):
        strict = False
        for key, direction in objectives:
            av, bv = a[key], b[key]
            if direction == "min":
                if av > bv:
                    return False
                if av < bv:
                    strict = True
            else:  # max
                if av < bv:
                    return False
                if av > bv:
                    strict = True
        return strict

    return [
        p.get("name") for p in valid
        if not any(q is not p and dominates(q, p) for q in valid)
    ]


def build_engine_kwargs(model, dtype, seed, gpu_memory_utilization, max_model_len,
                        enforce_eager, trust_remote_code, kv_cache_dtype="auto",
                        max_num_batched_tokens=None, kv_cache_memory_bytes=None,
                        attention_backend=None, enable_prefix_caching=None):
    """组装传给 vLLM LLM(**kwargs) 的引擎参数。

    kv_cache_dtype 是 KV 压缩研究的**核心 Pareto 变量**（auto/fp8/int8_per_token_head/...），
    抽成纯函数是为了让「参数确实透传、默认值正确」可被单测固定住。
    vLLM 0.33 的 LLM.__init__ 无该具名参数，但经 **kwargs 透传给 EngineArgs。
    """
    kwargs = {
        "model": model,
        "dtype": dtype,
        "seed": seed,
        "gpu_memory_utilization": gpu_memory_utilization,
        "max_model_len": max_model_len,
        "enforce_eager": enforce_eager,
        "trust_remote_code": trust_remote_code,
        "kv_cache_dtype": kv_cache_dtype,
    }
    if max_num_batched_tokens is not None:
        # 8GB 卡跑 152k 词表模型：profile dummy forward 的 logits 峰值
        # = max_num_batched_tokens × vocab × dtype_bytes，默认 2048 时达 592MB，
        # 叠加 5.2GB 权重 + 桌面 UI 会 OOM；显式降低可把峰值压到可控范围。
        kwargs["max_num_batched_tokens"] = max_num_batched_tokens
    if kv_cache_memory_bytes is not None:
        # 显式 KV 池大小（vLLM 设置后跳过 KV 内存测量、忽略 utilization 的 KV 推断）。
        # 8GB 卡 fp8 KV 的两难：util 0.82 时 KV 池吃满剩余显存→运行时激活 OOM；
        # util 0.76 时权重已占满→KV 池 0.01GiB 不足。显式指定可同时留出运行时余量。
        kwargs["kv_cache_memory_bytes"] = kv_cache_memory_bytes
    if attention_backend is not None:
        # per-token-head KV 量化（fp8/int8/int4_per_token_head）只由 TRITON_ATTN 支持；
        # 其余 dtype 留 None 让 vLLM 自动选（float16 → FLASH_ATTN）。
        kwargs["attention_backend"] = attention_backend
    if enable_prefix_caching is not None:
        # 评测协议要求固定（KV 驱逐研究默认关闭 prefix caching，避免 hash/ref_cnt 干扰）。
        # 默认 None：不塞入 kwargs、交 vLLM 默认，保持既有脚本/测试行为不变。
        kwargs["enable_prefix_caching"] = enable_prefix_caching
    return kwargs


def pareto_grid(dtypes, seqlens, batches):
    """§7 的「位宽(dtype) × 上下文长度 × batch」参数网格，笛卡尔积，顺序稳定。"""
    return [
        {"dtype": d, "seqlen": s, "batch": b}
        for d in dtypes
        for s in seqlens
        for b in batches
    ]


def aggregate(runs, key):
    """对多次重复的某个指标做 mean/median/min/max，跳过 None。"""
    vals = [r[key] for r in runs if r.get(key) is not None]
    if not vals:
        return None
    return {
        "mean": statistics.mean(vals),
        "median": statistics.median(vals),
        "min": min(vals),
        "max": max(vals),
        "n": len(vals),
    }
