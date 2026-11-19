"""精度轴纯计算核心（无引擎/GPU 依赖，可单测）。

设计文档 §6：量化论文只报 PPL 是硬伤——PPL 只是精度轴之一，
还需下游(MMLU/GSM8K)与长上下文(RULER/NIAH)。但 PPL 是基础且必须口径正确：
    PPL = exp( (1/N) Σ_i NLL_i ),  NLL_i = -log p(token_i | context)
注意是每 token 几何平均（mean NLL），不是 NLL 求和再 exp（那会随长度爆炸）。
"""
import math


def nll_from_logprob_entry(entry, target_id):
    """从 vLLM prompt_logprobs[i]（{token_id: Logprob} dict）取 target token 的 NLL。

    entry=None（第一个 token，无前文）返回 None；target 不在 dict 中返回 None（不编造）。
    """
    if not entry:
        return None
    lp = entry.get(target_id)
    if lp is None:
        return None
    logprob = getattr(lp, "logprob", None)
    if logprob is None:
        return None
    return -logprob


def perplexity_from_nlls(nlls):
    """PPL = exp(mean(NLL))。空列表返回 None。"""
    vals = [x for x in nlls if x is not None]
    if not vals:
        return None
    return math.exp(sum(vals) / len(vals))
