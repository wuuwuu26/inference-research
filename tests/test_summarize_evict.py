"""Pareto 汇总纯逻辑单测（TDD，不占 GPU）。

锁定 task-6-brief 的用例：
  1. 汇总函数读样例 ppl_*/niah_* JSON 产出正确表行（clean/evicted PPL、Δ%、NIAH 合并）；
  2. 16K clean=null → 超物理容量、不可比数（clean_comparable=False、serviceable 标注）；
  3. 识别「middle NIAH=0 且 evicted-PPL 上升」为**预期 tradeoff** 而非 bug；
  4. sanity 区（sink/end）也坏时反标为 potential_bug（证明逻辑不是无脑判 0 为正常）；
  5. clean 策略（全注意力）middle=1 → 不产生 tradeoff 告警。
"""
import pytest

from summarize_evict import build_rows, classify_anomalies, render


# ---- 样例 JSON 构造器（贴近真实落盘 schema，数值取真实实测） ----

def _ppl_doc(strategy, seqlen, clean, evicted):
    clean_cell = ({"ppl": clean, "ppl_mode": "clean"} if clean is not None
                  else {"ppl": None, "ppl_mode": "clean", "status": "unavailable"})
    return {
        "meta": {"strategy": strategy, "seqlen": seqlen},
        "scores": {str(seqlen): {
            "clean": clean_cell,
            "evicted_mask": {"ppl": evicted, "ppl_mode": "evicted_mask"},
        }},
        "status": "ppl_dual_done",
    }


def _niah_doc(strategy, data):
    """data: {context_len:int -> {pos:str -> accuracy:float|None}}"""
    return {
        "meta": {"strategy": strategy},
        "scores": {str(cl): {pos: {"accuracy": acc, "n": 1, "status": "ok"}
                             for pos, acc in positions.items()}
                   for cl, positions in data.items()},
        "status": "niah_done",
    }


class TestBuildRows:
    def test_ppl_row_from_sample(self):
        docs = [_ppl_doc("streamingllm", 2048, 7.907763955629807, 9.859876813195248)]
        rows = build_rows(docs, [])
        assert len(rows) == 1
        r = rows[0]
        assert r["strategy"] == "streamingllm"
        assert r["seqlen"] == 2048
        assert abs(r["clean_ppl"] - 7.9078) < 1e-3
        assert abs(r["evicted_ppl"] - 9.8599) < 1e-3
        assert abs(r["delta_pct"] - 24.68) < 0.1
        assert r["clean_comparable"] is True
        assert r["niah"] is None  # 2K 无 NIAH（NIAH 只测 8K/16K）

    def test_niah_merged_by_seqlen(self):
        docs = [_ppl_doc("streamingllm", 8192, 6.399950277760627, 8.540602560879393)]
        niah = [_niah_doc("streamingllm", {8192: {"sink": 1.0, "middle": 0.0, "end": 1.0}})]
        r = build_rows(docs, niah)[0]
        assert r["niah"] == {"sink": 1.0, "middle": 0.0, "end": 1.0}

    def test_supercapacity_clean_null(self):
        docs = [_ppl_doc("streamingllm", 16384, None, 7.332326761443773)]
        r = build_rows(docs, [])[0]
        assert r["clean_ppl"] is None
        assert r["clean_comparable"] is False
        assert r["delta_pct"] is None
        assert "超" in r["serviceable"]

    def test_clean_strategy_niah_only(self):
        """clean 无独立 PPL 文件：行仅由 niah_clean.json 产生，PPL 列空。"""
        niah = [_niah_doc("clean", {8192: {"sink": 1.0, "middle": 1.0, "end": 1.0}})]
        rows = build_rows([], niah)
        assert len(rows) == 1
        assert rows[0]["strategy"] == "clean"
        assert rows[0]["clean_ppl"] is None
        assert rows[0]["evicted_ppl"] is None
        assert rows[0]["niah"]["middle"] == 1.0

    def test_sorted_by_strategy_then_seqlen(self):
        docs = [_ppl_doc("streamingllm", 4096, 6.0, 7.7),
                _ppl_doc("streamingllm", 2048, 7.9, 9.8)]
        rows = build_rows(docs, [])
        assert [(r["strategy"], r["seqlen"]) for r in rows] == [
            ("streamingllm", 2048), ("streamingllm", 4096)]


class TestClassifyAnomalies:
    @staticmethod
    def _row(**kw):
        base = dict(strategy="streamingllm", seqlen=8192,
                    clean_ppl=6.399950277760627, evicted_ppl=8.540602560879393,
                    delta_pct=33.4, clean_comparable=True, clean_status="ok",
                    niah={"sink": 1.0, "middle": 0.0, "end": 1.0},
                    serviceable="物理内")
        base.update(kw)
        return base

    def test_middle_zero_and_ppl_rise_is_expected_tradeoff(self):
        kinds = [a["kind"] for a in classify_anomalies([self._row()])]
        assert "expected_tradeoff" in kinds
        assert "potential_bug" not in kinds

    def test_clean_middle_one_no_tradeoff(self):
        row = self._row(strategy="clean", evicted_ppl=None, delta_pct=None,
                        niah={"sink": 1.0, "middle": 1.0, "end": 1.0})
        kinds = [a["kind"] for a in classify_anomalies([row])]
        assert "expected_tradeoff" not in kinds
        assert "potential_bug" not in kinds

    def test_middle_zero_with_broken_sanity_flags_bug(self):
        row = self._row(niah={"sink": 0.0, "middle": 0.0, "end": 0.0})
        kinds = [a["kind"] for a in classify_anomalies([row])]
        assert "potential_bug" in kinds

    def test_supercapacity_flagged(self):
        row = self._row(seqlen=16384, clean_ppl=None, clean_status="unavailable",
                        delta_pct=None, clean_comparable=False,
                        serviceable="超物理容量（靠驱逐）",
                        niah={"sink": 1.0, "middle": 0.0, "end": 1.0})
        kinds = [a["kind"] for a in classify_anomalies([row])]
        assert "supercapacity_clean_unavailable" in kinds


class TestRender:
    def test_render_contains_table_and_conclusions(self):
        rows = [
            dict(strategy="streamingllm", seqlen=2048,
                 clean_ppl=7.907763955629807, evicted_ppl=9.859876813195248,
                 delta_pct=24.68, clean_comparable=True, clean_status="ok",
                 niah=None, serviceable="物理内"),
            dict(strategy="streamingllm", seqlen=16384,
                 clean_ppl=None, evicted_ppl=7.332326761443773,
                 delta_pct=None, clean_comparable=False, clean_status="unavailable",
                 niah={"sink": 1.0, "middle": 0.0, "end": 1.0},
                 serviceable="超物理容量（靠驱逐）"),
        ]
        md = render(rows, classify_anomalies(rows))
        assert "clean-PPL" in md and "evicted-PPL" in md and "NIAH" in md
        assert "反常点" in md and "结论" in md
        assert "超物理容量" in md  # 16K clean 列标注
        assert "预期 tradeoff" in md
