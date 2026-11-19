"""精度轴纯逻辑单测（TDD）：PPL 计算与 token-level NLL 提取。不起引擎、不占 GPU。"""
import math
import pytest

from accuracy_core import perplexity_from_nlls, nll_from_logprob_entry


class TestPerplexity:
    def test_ppl_is_exp_of_mean_nll(self):
        # NLL = -log p；PPL = exp(mean(NLL))
        nlls = [math.log(2), math.log(2), math.log(2)]  # 每 token p=0.5
        assert perplexity_from_nlls(nlls) == pytest.approx(2.0)

    def test_zero_nll_is_perfect(self):
        assert perplexity_from_nlls([0.0, 0.0]) == pytest.approx(1.0)

    def test_empty_returns_none(self):
        assert perplexity_from_nlls([]) is None

    def test_ppl_uses_mean_not_sum(self):
        # 回归：PPL 应是每 token 几何平均，不是 NLL 求和再 exp（会随长度爆炸）
        nlls = [math.log(2)] * 1000
        assert perplexity_from_nlls(nlls) == pytest.approx(2.0)


class TestNllFromLogprobEntry:
    """vLLM prompt_logprobs[i] 是 {token_id: Logprob} dict，取 target token 的 logprob 取负。"""

    def test_target_token_found(self):
        class LP:
            def __init__(self, v):
                self.logprob = v
        entry = {10: LP(-0.5), 20: LP(-2.0)}
        assert nll_from_logprob_entry(entry, target_id=20) == pytest.approx(2.0)

    def test_first_entry_is_none(self):
        # vLLM prompt_logprobs[0] 恒为 None（无前文预测第一个 token）
        assert nll_from_logprob_entry(None, target_id=10) is None

    def test_target_not_in_topk(self):
        # prompt_logprobs=0 时 dict 只含 target 自己；若缺失返回 None 而非编造
        entry = {10: object()}
        assert nll_from_logprob_entry(entry, target_id=999) is None
