"""矩阵 orchestrator 纯逻辑单测(TDD)：组合展开、命令构造、JIT 环境判断。不起引擎。"""
import pytest

from run_matrix_core import (expand_matrix, build_cmd, needs_jit_env,
                             DEFAULT_JIT_DTYPES)


class TestExpandMatrix:
    def test_cartesian_product_order(self):
        combos = expand_matrix(
            kv_dtypes=["auto", "float16"], seqlens=[2048, 8192], batches=[1, 8])
        assert len(combos) == 8
        assert combos[0] == {"kv_dtype": "auto", "seqlen": 2048, "batch": 1}
        assert combos[-1] == {"kv_dtype": "float16", "seqlen": 8192, "batch": 8}

    def test_empty_axis(self):
        assert expand_matrix([], [2048], [1]) == []


class TestNeedsJitEnv:
    def test_fp8_needs_jit(self):
        assert needs_jit_env("fp8_e4m3") is True
        assert needs_jit_env("fp8") is True

    def test_nonquant_no_jit(self):
        assert needs_jit_env("auto") is False
        assert needs_jit_env("float16") is False
        assert needs_jit_env("bfloat16") is False

    def test_int_needs_jit(self):
        assert needs_jit_env("int8_per_token_head") is True
        assert needs_jit_env("int4_per_token_head") is True


class TestBuildCmd:
    def _combo(self, **kw):
        base = dict(kv_dtype="auto", seqlen=2048, batch=1)
        base.update(kw)
        return base

    def test_cmd_has_core_args(self):
        cmd = build_cmd(model="Qwen/Qwen2.5-7B-Instruct-AWQ",
                        combo=self._combo(), out="runs/a.json",
                        gpu_memory_utilization=0.8, enforce_eager=True,
                        warmup=1, repeat=3, max_tokens=128)
        assert cmd[0].endswith("python")
        assert "--model" in cmd and "Qwen/Qwen2.5-7B-Instruct-AWQ" in cmd
        assert cmd[cmd.index("--kv-cache-dtype") + 1] == "auto"
        assert cmd[cmd.index("--seqlen") + 1] == "2048"
        assert cmd[cmd.index("--batch") + 1] == "1"
        assert cmd[cmd.index("--out") + 1] == "runs/a.json"
        assert "--enforce-eager" in cmd

    def test_no_eager_when_false(self):
        cmd = build_cmd(model="m", combo=self._combo(), out="o.json",
                        gpu_memory_utilization=0.8, enforce_eager=False,
                        warmup=1, repeat=3, max_tokens=8)
        assert "--enforce-eager" not in cmd

    def test_max_num_batched_tokens_forwarded(self):
        """152k 词表模型在 8GB 卡上须限制 profile logits 峰值。"""
        cmd = build_cmd(model="m", combo=self._combo(), out="o.json",
                        gpu_memory_utilization=0.82, enforce_eager=True,
                        warmup=1, repeat=3, max_tokens=16,
                        max_num_batched_tokens=512)
        assert cmd[cmd.index("--max-num-batched-tokens") + 1] == "512"

    def test_max_num_batched_tokens_absent_by_default(self):
        cmd = build_cmd(model="m", combo=self._combo(), out="o.json",
                        gpu_memory_utilization=0.8, enforce_eager=True,
                        warmup=1, repeat=3, max_tokens=8)
        assert "--max-num-batched-tokens" not in cmd

    def test_kv_cache_memory_bytes_forwarded(self):
        """8GB 卡 fp8 KV：显式 KV 池大小，避免 util 两难。"""
        cmd = build_cmd(model="m", combo=self._combo(), out="o.json",
                        gpu_memory_utilization=0.82, enforce_eager=True,
                        warmup=1, repeat=3, max_tokens=16,
                        kv_cache_memory_bytes=322122547)
        assert cmd[cmd.index("--kv-cache-memory-bytes") + 1] == "322122547"

    def test_kv_cache_memory_bytes_absent_by_default(self):
        cmd = build_cmd(model="m", combo=self._combo(), out="o.json",
                        gpu_memory_utilization=0.8, enforce_eager=True,
                        warmup=1, repeat=3, max_tokens=8)
        assert "--kv-cache-memory-bytes" not in cmd

    def test_attention_backend_forwarded(self):
        cmd = build_cmd(model="m", combo=self._combo(), out="o.json",
                        gpu_memory_utilization=0.82, enforce_eager=True,
                        warmup=1, repeat=3, max_tokens=8,
                        attention_backend="TRITON_ATTN")
        assert cmd[cmd.index("--attention-backend") + 1] == "TRITON_ATTN"
