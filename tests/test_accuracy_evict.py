"""PPL 双口径评测的单测（TDD，不占 GPU）。

锁定 task-4-brief 的两个精确用例 + 安全关键约束：
  1. test_dual_schema：run_ppl_dual 返回 dict 恰含 clean/evicted_mask 两键，各含 ppl；
  2. test_meta_has_protocol：落盘 meta 含 strategy/ppl_mode/mbt/kv_dtype/sink_len/window_size；
  3. env 在创建每个引擎之前设置/清除（clean 清除驱逐 env，evicted 设置）；
  4. 两个引擎顺序创建、分别 close（避免显存叠加）；
  5. clean 引擎起不来（超物理容量）时记 ppl=None + note，evicted 仍正常 —— 绝不伪造数字；
  6. 运行结束后 env 还原。
"""
import accuracy_evict as ae


class _FakeEngine:
    """最小引擎替身：只记录 close 是否被调用。"""

    def __init__(self, tag):
        self.tag = tag
        self.closed = False

    def close(self):
        self.closed = True


class TestDualSchema:
    def test_dual_schema(self, monkeypatch):
        """brief Step 1：fake llm + monkeypatch compute_ppl，返回恰两键各含 ppl。"""
        engines = []

        def fake_llm():
            engines.append(_FakeEngine(f"e{len(engines)}"))
            return engines[-1]

        monkeypatch.setattr(
            ae, "compute_ppl",
            lambda llm, windows: {"ppl": 7.0, "total_nll": 1,
                                  "per_window": [{"window": 0, "ppl": 7.0}]},
        )
        monkeypatch.delenv(ae.ENV_SPEC, raising=False)

        result = ae.run_ppl_dual(fake_llm, [[1, 2, 3]])

        assert set(result.keys()) == {"clean", "evicted_mask"}
        assert "ppl" in result["clean"]
        assert "ppl" in result["evicted_mask"]
        # 两个引擎都创建、都关闭（顺序创建 + 分别 close）
        assert len(engines) == 2
        assert all(e.closed for e in engines)


class TestMetaProtocol:
    def test_meta_has_protocol(self):
        """brief Step 1：落盘 meta 含六个协议字段。"""
        meta = ae.build_meta(
            strategy="streamingllm", mbt=256, kv_dtype="int8_per_token_head",
            sink_len=32, window_size=256,
        )
        for key in ("strategy", "ppl_mode", "mbt", "kv_dtype", "sink_len",
                    "window_size"):
            assert key in meta, f"meta 缺字段 {key}"
        assert meta["strategy"] == "streamingllm"
        assert meta["mbt"] == 256
        assert meta["kv_dtype"] == "int8_per_token_head"
        assert meta["sink_len"] == 32
        assert meta["window_size"] == 256
        # ppl_mode 必须显式标注双口径，防跨协议比数字
        assert "clean" in meta["ppl_mode"] and "evicted" in meta["ppl_mode"]

    def test_make_dual_doc_labels_modes(self):
        meta = ae.build_meta(strategy="streamingllm", mbt=256,
                             kv_dtype="int8_per_token_head", sink_len=32,
                             window_size=256)
        dual = {"clean": {"ppl": 6.1}, "evicted_mask": {"ppl": 7.3}}
        doc = ae.make_dual_doc(2048, dual, meta)
        assert doc["meta"]["seqlen"] == 2048
        assert set(doc["scores"]["2048"].keys()) == {"clean", "evicted_mask"}
        assert doc["status"] == "ppl_dual_done"


class TestEngineEnvOrdering:
    def test_env_set_before_each_engine_creation(self, monkeypatch):
        """env 必须在创建每个 LLM 之前设置/清除 —— 引擎工厂被调用时读 env。"""
        seen = []

        def fake_llm():
            seen.append({
                "spec": __import__("os").environ.get(ae.ENV_SPEC),
                "sink": __import__("os").environ.get(ae.ENV_SINK_LEN),
                "window": __import__("os").environ.get(ae.ENV_WINDOW),
            })
            return _FakeEngine("e")

        monkeypatch.setattr(ae, "compute_ppl", lambda llm, windows: {"ppl": 1.0})
        # 预先污染 env：clean 必须清掉，证明清除发生在创建之前
        monkeypatch.setenv(ae.ENV_SPEC, "h2o")
        monkeypatch.setenv(ae.ENV_SINK_LEN, "999")
        monkeypatch.setenv(ae.ENV_WINDOW, "999")

        ae.run_ppl_dual(fake_llm, [[1]], strategy="streamingllm",
                        sink_len=32, window_size=256)

        assert len(seen) == 2
        # 第一个引擎（clean）：驱逐 env 全部清除
        assert seen[0]["spec"] is None
        assert seen[0]["sink"] is None
        assert seen[0]["window"] is None
        # 第二个引擎（evicted_mask）：驱逐 env 设置为正确值
        assert seen[1]["spec"] == "streamingllm"
        assert seen[1]["sink"] == "32"
        assert seen[1]["window"] == "256"

    def test_env_restored_after_run(self, monkeypatch):
        import os

        monkeypatch.setattr(ae, "compute_ppl", lambda llm, windows: {"ppl": 1.0})
        monkeypatch.setenv(ae.ENV_SPEC, "h2o")
        monkeypatch.setenv(ae.ENV_SINK_LEN, "111")
        monkeypatch.setenv(ae.ENV_WINDOW, "222")
        before = {k: os.environ.get(k) for k in ae.ENV_KEYS}

        ae.run_ppl_dual(lambda: _FakeEngine("e"), [[1]])

        after = {k: os.environ.get(k) for k in ae.ENV_KEYS}
        assert after == before


class TestCleanUnavailable:
    def test_clean_engine_failure_recorded_as_null(self, monkeypatch):
        """clean（超物理容量）起不来 → ppl=None + note；evicted 仍正常，不伪造。"""
        calls = {"n": 0}

        def fake_llm():
            calls["n"] += 1
            if calls["n"] == 1:  # 第一次 = clean 引擎，模拟 check_enough_kv_cache_memory 拒绝
                raise RuntimeError("check_enough_kv_cache_memory: max_model_len too large")
            return _FakeEngine("evicted")

        monkeypatch.setattr(ae, "compute_ppl", lambda llm, windows: {"ppl": 7.3323})

        result = ae.run_ppl_dual(fake_llm, [[1]])

        assert result["clean"]["ppl"] is None
        assert result["clean"]["status"] == "unavailable"
        assert result["clean"]["note"]  # 必须标注原因
        assert "check_enough_kv_cache_memory" in result["clean"]["error"]
        # evicted 不受影响，仍拿到真实分数
        assert result["evicted_mask"]["ppl"] == 7.3323
        assert calls["n"] == 2

    def test_unavailable_error_trace_is_recorded(self, monkeypatch):
        """clean 超容量被拒时，real check_enough_kv_cache_memory 文本进 error 字段。"""
        seen = {"n": 0}

        def fake_llm():
            seen["n"] += 1
            if seen["n"] == 1:
                raise RuntimeError(
                    "check_enough_kv_cache_memory: estimated maximum model length "
                    "is 10864 < 16392")
            return _FakeEngine("evicted")

        monkeypatch.setattr(ae, "compute_ppl", lambda llm, windows: {"ppl": 7.33})
        doc = ae.run_ppl_dual(fake_llm, [[1]])
        assert doc["clean"]["ppl"] is None
        assert "10864" in doc["clean"]["error"]
        assert "超物理容量" in doc["clean"]["note"]
