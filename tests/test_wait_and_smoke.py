"""下载完成判定纯逻辑单测(TDD)。"""
import pytest

from wait_and_smoke import parse_download_state, verify_files


class TestParseDownloadState:
    def test_done_marker(self):
        assert parse_download_state("...ALL_DONE /path/models/Qwen") == "done"

    def test_in_progress(self):
        assert parse_download_state("seg 100/239  45%  ...") == "downloading"

    def test_failed(self):
        assert parse_download_state("Traceback...\nALL_DONE" ) == "done"  # 以最终 marker 为准
        assert parse_download_state("retry seg ... failed") == "downloading"


class TestVerifyFiles:
    def test_all_present(self, tmp_path):
        (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"x" * 100)
        (tmp_path / "model-00002-of-00002.safetensors").write_bytes(b"y" * 50)
        (tmp_path / "config.json").write_text("{}")
        ok, msg = verify_files(str(tmp_path), expected_sizes={
            "model-00001-of-00002.safetensors": 100,
            "model-00002-of-00002.safetensors": 50,
        })
        assert ok is True
        assert msg == "ok"

    def test_missing_file(self, tmp_path):
        ok, msg = verify_files(str(tmp_path), expected_sizes={
            "model-00001-of-00002.safetensors": 100,
        })
        assert ok is False
        assert "missing" in msg
