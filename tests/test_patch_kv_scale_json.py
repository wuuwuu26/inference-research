"""静态 KV scale 注入 patch 的单测（不需要 GPU，只用已加载的 vLLM 模块）。

验证三件事：
  1. 未设 `VLLM_KV_SCALE_JSON` 时一个字节都不改——与上游行为一致，零影响；
  2. 设了且层命中：device buffer / host float / cpu buffer 四种表示全部更新
     （Triton 读 `_k_scale`，FlashInfer 读 `_k_scale_float`，AITER 读 `_k_scale_cpu`）；
  3. 设了但层未命中：保持 1.0（新模型/新层名不会炸）。

历史坑：第一版 patch 挂在 `kv_cache.py` 的「检查点无 scale」分支，但 AWQ +
CLI `--kv-cache-dtype fp8_e4m3` 根本不创建 `BaseKVCacheMethod`，那条分支不执行，
实测 PPL 与未标定逐位相同（286.10380785782627）。本测试锁定新的注入点
`Attention.process_weights_after_loading` → `_apply_kv_scale_json`。
"""
import json

import pytest
import torch


def _fn():
    try:
        from vllm.model_executor.layers.attention.attention import (
            _apply_kv_scale_json,
        )
    except ImportError:  # patch 未应用
        pytest.skip("patch_kv_scale_json.py 未应用")
    return _apply_kv_scale_json


class _FakeAttention(torch.nn.Module):
    """复刻 `set_default_quant_scales` 之后的字段状态。"""

    def __init__(self, name="model.layers.3.self_attn.attn"):
        super().__init__()
        self.layer_name = name
        self.register_buffer("_k_scale", torch.tensor(1.0))
        self.register_buffer("_v_scale", torch.tensor(1.0))
        self.register_buffer("_k_scale_cpu", torch.tensor(1.0))
        self.register_buffer("_v_scale_cpu", torch.tensor(1.0))
        self._k_scale_float = 1.0
        self._v_scale_float = 1.0


def _write(tmp_path, layers):
    p = tmp_path / "kv_scale.json"
    p.write_text(json.dumps({"layers": layers}))
    return str(p)


class TestApplyKvScaleJson:
    def test_no_env_leaves_layer_untouched(self, monkeypatch):
        monkeypatch.delenv("VLLM_KV_SCALE_JSON", raising=False)
        layer = _FakeAttention()
        _fn()(layer)
        assert layer._k_scale_float == 1.0
        assert layer._v_scale_float == 1.0
        assert float(layer._k_scale) == 1.0

    def test_injects_all_representations(self, monkeypatch, tmp_path):
        path = _write(tmp_path, {
            "model.layers.3.self_attn.attn": {"k_scale": 0.041, "v_scale": 0.013},
        })
        monkeypatch.setenv("VLLM_KV_SCALE_JSON", path)
        layer = _FakeAttention()
        _fn()(layer)
        assert layer._k_scale_float == pytest.approx(0.041)
        assert layer._v_scale_float == pytest.approx(0.013)
        assert float(layer._k_scale) == pytest.approx(0.041)
        assert float(layer._v_scale) == pytest.approx(0.013)
        assert float(layer._k_scale_cpu) == pytest.approx(0.041)
        assert float(layer._v_scale_cpu) == pytest.approx(0.013)

    def test_missing_layer_keeps_default(self, monkeypatch, tmp_path):
        path = _write(tmp_path, {
            "model.layers.0.self_attn.attn": {"k_scale": 0.5, "v_scale": 0.5},
        })
        monkeypatch.setenv("VLLM_KV_SCALE_JSON", path)
        layer = _FakeAttention("model.layers.99.self_attn.attn")
        _fn()(layer)
        assert layer._k_scale_float == 1.0
        assert float(layer._v_scale) == 1.0
