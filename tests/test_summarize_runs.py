"""汇总脚本纯逻辑单测：KV dtype → 每 token 字节 / 容量换算。

口径：Qwen2.5-7B-Instruct 有 28 层、4 个 KV head、head_dim=128，
每 token 的 KV = 层数 × 2(K,V) × KV头数 × head_dim × 每元素字节数。
fp16 = 56 KiB/token；8-bit = 28 KiB；4-bit = 14 KiB。
"""
import pytest

from summarize_runs import kv_bytes_per_token, capacity_tokens, kv_bits


class TestKvBits:
    def test_float16_is_16(self):
        assert kv_bits("float16") == 16
        assert kv_bits("auto") == 16

    def test_per_token_head_8bit(self):
        assert kv_bits("int8_per_token_head") == 8
        assert kv_bits("fp8_per_token_head") == 8
        assert kv_bits("fp8_e4m3") == 8

    def test_int4(self):
        assert kv_bits("int4_per_token_head") == 4

    def test_unknown_raises(self):
        with pytest.raises(ValueError):
            kv_bits("mystery")


class TestKvBytesPerToken:
    def test_float16_56kib(self):
        assert kv_bytes_per_token("float16") == 56 * 1024

    def test_8bit_28kib(self):
        assert kv_bytes_per_token("int8_per_token_head") == 28 * 1024

    def test_4bit_14kib(self):
        assert kv_bytes_per_token("int4_per_token_head") == 14 * 1024


class TestCapacityTokens:
    def test_matches_measured_int8(self):
        """实测 int8 0.30GiB → 10,869~11,221 tokens（vLLM 日志）。"""
        cap = capacity_tokens(322122547, "int8_per_token_head")
        assert 10800 <= cap <= 11300

    def test_float16_less_than_half_int8(self):
        f16 = capacity_tokens(322122547, "float16")
        i8 = capacity_tokens(322122547, "int8_per_token_head")
        assert f16 * 2 == i8
