"""H2O 打分逻辑单测（Task 7，TDD，纯逻辑不占 GPU）。

H2O（Heavy-Hitter Oracle）的核心：给每个块维护一个「累积访问/注意力分数」，
驱逐时挑分数最低的块（heavy hitter + 保护块保留）。本文件锁定两个纯函数：

  - ``access_score_update(counts, accessed_blocks, weights=None)``：累积计数/加权分数；
  - ``select_victims(counts, protect_blocks, n_evict)``：低频块进 skip、高频/保护块保留。

这些断言与在线驱逐是否接通无关——打分逻辑本身是可复用、可验证的交付物。

注意：本测试**不**声称实现了在线 H2O 驱逐。在线可行性判断见
``runs/qwen7b_evict/h2o_blocker.md`` 与 ``task-7-report.md``。
"""
import pytest

from evict_h2o import access_score_update, select_victims


class TestAccessScoreUpdate:
    def test_accumulates_counts_for_accessed_blocks(self):
        counts = {}
        access_score_update(counts, [1, 2, 1, 3])
        assert counts == {1: 2, 2: 1, 3: 1}

        # 再访问一次 block 2 → 累加而非覆盖
        ret = access_score_update(counts, [2])
        assert counts[2] == 2
        assert ret is counts  # 便于链式调用，返回同一对象

    def test_does_not_touch_unaccessed_blocks(self):
        counts = {0: 10, 1: 5}
        access_score_update(counts, [1])
        assert counts == {0: 10, 1: 6}  # block 0 未被访问，原样

    def test_weighted_score_accumulation(self):
        """H2O 分数是「累积注意力质量」，可加权；weights 与 blocks 等长。"""
        counts = {}
        access_score_update(counts, [7, 8], weights=[0.5, 2.0])
        access_score_update(counts, [7], weights=[0.25])
        assert counts[7] == pytest.approx(0.75)
        assert counts[8] == pytest.approx(2.0)

    def test_weight_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            access_score_update({}, [1, 2], weights=[1.0])


class TestSelectVictims:
    def test_selects_lowest_frequency_blocks(self):
        counts = {0: 10, 1: 1, 2: 5, 3: 2}
        # 选 2 个 victim → 频率最低的两个：block 1(1)、block 3(2)
        victims = select_victims(counts, protect_blocks=(), n_evict=2)
        assert victims == [1, 3]
        # 高频块 0、2 保留（不在 skip 集合）
        assert 0 not in victims and 2 not in victims

    def test_protects_sink_and_heavy_hitter(self):
        counts = {0: 1, 1: 2, 2: 100, 3: 3}
        # block 0 是 sink（低频但被保护）；block 2 是 heavy hitter（高频）
        victims = select_victims(counts, protect_blocks=(0, 2), n_evict=2)
        assert 0 not in victims  # sink 保留
        assert 2 not in victims  # heavy hitter 保留
        assert set(victims) == {1, 3}  # 剩下的低频块进 skip

    def test_deterministic_ties_by_block_id(self):
        counts = {5: 1, 2: 1, 9: 1}
        victims = select_victims(counts, protect_blocks=(), n_evict=2)
        # 同分按 block_id 升序决定驱逐顺序（确定性、可复现）
        assert victims == [2, 5]

    def test_zero_and_over_budget(self):
        counts = {0: 1, 1: 2}
        assert select_victims(counts, protect_blocks=(), n_evict=0) == []
        # 请求多于候选数 → 返回全部候选，不报错
        assert set(select_victims(counts, protect_blocks=(), n_evict=10)) == {0, 1}

    def test_all_protected_returns_empty(self):
        counts = {0: 1, 1: 2}
        assert select_victims(counts, protect_blocks=(0, 1), n_evict=1) == []

    def test_negative_n_evict_raises(self):
        with pytest.raises(ValueError):
            select_victims({0: 1}, protect_blocks=(), n_evict=-1)

    def test_empty_counts_returns_empty(self):
        assert select_victims({}, protect_blocks=(), n_evict=3) == []


class TestH2OSemanticsEndToEnd:
    def test_heavy_hitters_survive_middle_eviction(self):
        """合成一段访问流：sink 常驻 + 少量 heavy hitter 高频 + 其余一次性。

        期望：驱逐预算内只淘汰一次性块，sink 与 heavy hitter 全部保留——
        这正是 H2O 与 StreamingLLM「固定驱逐中间」的本质区别（按重要性选 victim）。
        """
        counts = {}
        sink_blocks = [0, 1]
        heavy = [10, 20]
        one_shot = list(range(2, 40))
        # sink 每次都访问
        for bid in sink_blocks + heavy:
            access_score_update(counts, [bid], weights=[100.0])
        # 一次性块各访问一次
        for bid in one_shot:
            if bid not in heavy:
                access_score_update(counts, [bid], weights=[1.0])

        protect = set(sink_blocks)
        victims = select_victims(counts, protect_blocks=protect, n_evict=8)
        assert set(victims).isdisjoint(protect)  # sink 不动
        assert set(victims).isdisjoint(heavy)  # heavy hitter 不动
        assert all(c in one_shot for c in victims)  # victim 全来自低频一次性块
