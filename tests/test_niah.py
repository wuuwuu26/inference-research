"""NIAH 两类 needle 评测的单测（TDD，不占 GPU）。

锁定 task-5-brief 的三个精确用例 + 安全约束：
  1. test_needle_positions：positions 含 sink(近0)/middle(context//2)/end(context-64)，
     build_niah_prompt 把 needle 放在对应 token 位置，answer 正确返回；
  2. test_score_schema：run_niah 返回按 position × context_len 的准确率 dict；
  3. test_middle_expected_zero：middle 在被驱逐区 accuracy=0 是预期 tradeoff，
     用 fake 结果断言 schema 能容纳 0 且落盘 note 标注；
  4. env 在每次建引擎前切换、顺序 close、结束还原；
  5. clean 超物理容量起不来 → accuracy=None + status=unavailable + note（绝不伪造）。
"""
import os

import pytest

import niah

NEEDLE = "The secret code is 7391."
ANSWER = "7391"


class _WordTokenizer:
    """确定性替身：每个词映射成唯一 token id（贴近真实 tokenizer 的压缩比）。

    字符级替身会让 question(43 字符) 塞不进 end 的 64-token 余量；真实 Qwen
    tokenizer 的 question 仅 ~10 token，故用词级更贴近实际、验证位置逻辑。
    """

    def __init__(self):
        self.vocab = {}

    def _id(self, tok):
        if tok not in self.vocab:
            self.vocab[tok] = len(self.vocab) + 1000
        return self.vocab[tok]

    def __call__(self, text, **kwargs):
        ids = [self._id(t) for t in text.split()]

        class _E:
            pass
        e = _E()
        e.input_ids = [ids]
        return e


class _FakeEngine:
    def __init__(self, tag="e"):
        self.tag = tag
        self.closed = False

    def close(self):
        self.closed = True


def _find_subseq(hay, needle):
    """返回 needle 在 hay 中首次出现的下标；不存在返回 -1。"""
    n = len(needle)
    for i in range(len(hay) - n + 1):
        if hay[i:i + n] == needle:
            return i
    return -1


class TestNeedlePositions:
    @pytest.mark.parametrize("pos,expected_idx", [
        ("sink", 8),              # 近开头，落在 sink 段（sink_len=32）
        ("middle", 8192 // 2),    # context//2，被驱逐区
        ("end", 8192 - 64),       # context-64，最近窗口内（window=256）
    ])
    def test_needle_positions(self, pos, expected_idx):
        """brief Step 1：needle 放到对应 token 位置，answer 正确返回。"""
        tok = _WordTokenizer()
        prompt_ids, answer = niah.build_niah_prompt(
            8192, pos, NEEDLE, tokenizer=tok)
        needle_ids = tok(NEEDLE).input_ids[0]
        assert _find_subseq(prompt_ids, needle_ids) == expected_idx, (
            f"{pos}: needle 未在 token {expected_idx}")
        assert answer == ANSWER


class TestScoreSchema:
    def test_score_schema(self, monkeypatch):
        """brief Step 1：run_niah 返回按 position × context_len 的准确率 dict。"""
        monkeypatch.setattr(niah, "_generate_and_score", lambda engine, ids, ans: 1.0)

        def factory(max_model_len=None):
            return _FakeEngine()

        result = niah.run_niah(
            factory, context_lens=[256, 512],
            positions=["sink", "middle", "end"],
            strategies=["clean", "streamingllm"],
            tokenizer=_WordTokenizer(),
        )
        for strat in ("clean", "streamingllm"):
            assert strat in result
            for cl in ("256", "512"):
                assert cl in result[strat]
                for pos in ("sink", "middle", "end"):
                    cell = result[strat][cl][pos]
                    assert set(("accuracy", "n", "status")).issubset(cell.keys())
                    assert isinstance(cell["accuracy"], float)
                    assert 0.0 <= cell["accuracy"] <= 1.0


class TestGenerationBudget:
    def test_budget_covers_answer(self):
        """生成预算必须 >= 答案 token 数，且 slack >= 预算（vLLM 按剩余长度截断）。

        回归护栏：初版 max_new_tokens=8 + slack=8 把 '7391' 截断成 '739'，
        导致含 clean 全注意力在内的所有格子假 0.0 —— 防再次发生。
        """
        assert niah.MAX_NEW_TOKENS >= 9, "8 token 只到 '739'，无法命中 '7391'"
        assert niah.CONTEXT_SLACK >= niah.MAX_NEW_TOKENS, (
            "max_model_len 余量必须 >= 生成预算，否则 vLLM 提前停在 context_len")


class TestMiddleExpectedZero:
    def test_middle_expected_zero(self):
        """brief Step 1：middle=0 作为预期 tradeoff 被 schema 容纳并标注。"""
        fake = {
            "8192": {
                "sink": {"accuracy": 1.0, "n": 1, "status": "ok"},
                "middle": {"accuracy": 0.0, "n": 1, "status": "ok"},
                "end": {"accuracy": 1.0, "n": 1, "status": "ok"},
            }
        }
        doc = niah.make_niah_doc("streamingllm", fake, {"strategy": "streamingllm"})
        assert doc["scores"]["8192"]["middle"]["accuracy"] == 0.0
        # 落盘 note 必须把 middle≈0 标为预期 tradeoff，而非 bug
        assert "tradeoff" in doc["note"]
        assert "middle" in doc["note"]


class TestEngineEnvOrdering:
    def test_env_switch_and_restore(self, monkeypatch):
        """env 在每次建引擎前切换：clean 清驱逐 env，streamingllm 设置；结束还原。"""
        monkeypatch.setattr(niah, "_generate_and_score", lambda engine, ids, ans: 1.0)
        seen = []

        def factory(max_model_len=None):
            seen.append(os.environ.get(niah.ENV_SPEC))
            return _FakeEngine()

        monkeypatch.setenv(niah.ENV_SPEC, "h2o")  # 预先污染
        monkeypatch.delenv(niah.ENV_SINK_LEN, raising=False)
        monkeypatch.delenv(niah.ENV_WINDOW, raising=False)

        niah.run_niah(
            factory, context_lens=[256], positions=["sink", "middle", "end"],
            strategies=["clean", "streamingllm"], tokenizer=_WordTokenizer(),
        )
        assert seen == [None, "streamingllm"]
        assert os.environ.get(niah.ENV_SPEC) == "h2o"  # 还原
        assert os.environ.get(niah.ENV_SINK_LEN) is None


class TestCleanUnavailable:
    def test_clean_super_capacity_recorded_as_null(self, monkeypatch):
        """clean 16K 超物理容量起不来 → accuracy=None + note；streamingllm 仍正常。"""
        monkeypatch.setattr(niah, "_generate_and_score", lambda engine, ids, ans: 1.0)

        def factory(max_model_len=None):
            if os.environ.get(niah.ENV_SPEC) is None:
                raise RuntimeError("check_enough_kv_cache_memory: too large")
            return _FakeEngine()

        result = niah.run_niah(
            factory, context_lens=[16384], positions=["sink", "middle", "end"],
            strategies=["clean", "streamingllm"], tokenizer=_WordTokenizer(),
        )
        for pos in ("sink", "middle", "end"):
            cell = result["clean"]["16384"][pos]
            assert cell["accuracy"] is None
            assert cell["status"] == "unavailable"
            assert cell["note"]
        # streamingllm 不受影响
        assert result["streamingllm"]["16384"]["sink"]["accuracy"] == 1.0
