"""精度矩阵编排纯逻辑单测(TDD)。不起引擎、不占 GPU。"""
import pytest

from run_accuracy_matrix_core import build_accuracy_cmd, collect_acc_files


class TestBuildAccuracyCmd:
    def test_cmd_has_dtype_and_seqlens(self):
        cmd = build_accuracy_cmd(
            model="Qwen/Qwen2.5-7B-Instruct-AWQ",
            kv_dtype="fp8_e4m3", seqlens=[2048, 8192, 32768],
            out="runs/acc_fp8.json", dtype="float16", seed=0,
            gpu_memory_utilization=0.8, enforce_eager=True,
            n_windows=4, max_text_chars=200000,
        )
        assert cmd[0].endswith("python")
        assert "accuracy.py" in cmd[-1] or any("accuracy.py" in x for x in cmd)
        assert cmd[cmd.index("--kv-cache-dtype") + 1] == "fp8_e4m3"
        assert cmd[cmd.index("--seqlens") + 1] == "2048,8192,32768"
        assert cmd[cmd.index("--out") + 1] == "runs/acc_fp8.json"
        assert cmd[cmd.index("--n-windows") + 1] == "4"
        assert "--enforce-eager" in cmd

    def test_no_eager_when_false(self):
        cmd = build_accuracy_cmd(
            model="m", kv_dtype="auto", seqlens=[256, 512],
            out="o.json", dtype="float16", seed=0,
            gpu_memory_utilization=0.5, enforce_eager=False,
            n_windows=1, max_text_chars=50000,
        )
        assert "--enforce-eager" not in cmd
        assert cmd[cmd.index("--seqlens") + 1] == "256,512"

    def test_max_num_batched_tokens_forwarded(self):
        cmd = build_accuracy_cmd(
            model="m", kv_dtype="auto", seqlens=[2048], out="o.json",
            dtype="float16", seed=0, gpu_memory_utilization=0.82,
            enforce_eager=True, n_windows=4, max_text_chars=200000,
            max_num_batched_tokens=512,
        )
        assert cmd[cmd.index("--max-num-batched-tokens") + 1] == "512"

    def test_kv_cache_memory_bytes_forwarded(self):
        cmd = build_accuracy_cmd(
            model="m", kv_dtype="fp8_e4m3", seqlens=[2048], out="o.json",
            dtype="float16", seed=0, gpu_memory_utilization=0.82,
            enforce_eager=True, n_windows=4, max_text_chars=200000,
            kv_cache_memory_bytes=322122547,
        )
        assert cmd[cmd.index("--kv-cache-memory-bytes") + 1] == "322122547"

    def test_attention_backend_forwarded(self):
        cmd = build_accuracy_cmd(
            model="m", kv_dtype="fp8_per_token_head", seqlens=[2048], out="o.json",
            dtype="float16", seed=0, gpu_memory_utilization=0.82,
            enforce_eager=True, n_windows=4, max_text_chars=200000,
            attention_backend="TRITON_ATTN",
        )
        assert cmd[cmd.index("--attention-backend") + 1] == "TRITON_ATTN"


class TestCollectAccFiles:
    def test_collects_json(self, tmp_path):
        for n in ["acc_auto.json", "acc_fp8.json", "notes.md"]:
            (tmp_path / n).write_text("{}")
        files = collect_acc_files(str(tmp_path))
        assert len(files) == 2
        assert all(f.endswith(".json") for f in files)

    def test_empty_dir(self, tmp_path):
        assert collect_acc_files(str(tmp_path)) == []


class TestJitEnv:
    """离线变量必须进子进程环境：wikitext 已缓存，但联网检查会让精度矩阵挂起 560s+。"""

    def test_forces_hf_offline(self, monkeypatch):
        from run_accuracy_matrix import jit_env
        for k in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
            monkeypatch.delenv(k, raising=False)
        env = jit_env()
        assert env["HF_HUB_OFFLINE"] == "1"
        assert env["HF_DATASETS_OFFLINE"] == "1"
        assert env["TRANSFORMERS_OFFLINE"] == "1"
        assert env["VLLM_USE_FLASHINFER_SAMPLER"] == "0"
