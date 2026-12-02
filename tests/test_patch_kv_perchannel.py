"""RED tests for scripts/patch_kv_perchannel.py (env-gated per-channel KV scale
kernel patch). No GPU needed.

The patch touches four vLLM site-package files. These tests verify, on TEMP
COPIES (never on the live vLLM install):

  (a) patched sources still parse (ast.parse) — every hunk is syntactically
      valid Python;
  (b) apply() is idempotent (2nd apply is a byte-for-byte no-op) and revert()
      restores the original bytes exactly;
  (c) env-OFF behavior is the scalar path, structurally: with
      VLLM_KV_PER_CHANNEL unset, the per-channel branches are NOT taken
      (no `tl.load(k_scale + cur_dim)` / `tl.load(tensor_scale + offs_d)`
      executed). We assert this by parsing the patched helper decisions.

These tests fail RED because scripts/patch_kv_perchannel.py does not exist yet.
"""
import ast
import importlib.util
import os
import shutil
import sys

import pytest

# repo root / scripts path (tests/ is imported with scripts/ on sys.path by
# conftest or via pytest.ini; be explicit so the test is runnable standalone)
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))


def _load_patch_module():
    spec = importlib.util.spec_from_file_location(
        "patch_kv_perchannel", os.path.join(REPO, "scripts", "patch_kv_perchannel.py")
    )
    assert spec is not None and spec.loader is not None, (
        "scripts/patch_kv_perchannel.py must exist"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def patch_mod():
    return _load_patch_module()


@pytest.fixture
def vllm_copy(tmp_path, patch_mod):
    """Copy PRISTINE vLLM sources into a temp tree keyed by module name.

    Prefer the ``.pch_bak`` backup when present so the test is independent of
    whether the live install is currently patched. This keeps apply/revert
    byte-exactness testable in both states.
    """
    files = {}
    for name in patch_mod.FILES:
        live = patch_mod.FILES[name]["path"]
        src = live + patch_mod.BAK_SUFFIX
        if not os.path.exists(src):
            src = live
        assert os.path.exists(src), f"vLLM source missing: {src}"
        dst = tmp_path / f"{name}.py"
        shutil.copy2(src, dst)
        files[name] = str(dst)
    return files, patch_mod


class TestPatchKvPerChannel:
    def test_patched_sources_parse(self, vllm_copy):
        files, mod = vllm_copy
        for name in mod.FILES:
            mod.apply(files[name])
            ast.parse(open(files[name], encoding="utf-8").read(), filename=name)

    def test_apply_is_idempotent(self, vllm_copy):
        files, mod = vllm_copy
        for name in mod.FILES:
            mod.apply(files[name])
            once = open(files[name], "rb").read()
            mod.apply(files[name])
            twice = open(files[name], "rb").read()
            assert once == twice, f"{name}: second apply changed bytes"

    def test_revert_is_byte_identical(self, vllm_copy):
        files, mod = vllm_copy
        for name in mod.FILES:
            original = open(files[name], "rb").read()
            mod.apply(files[name])
            assert open(files[name], "rb").read() != original, (
                f"{name}: apply did not change bytes"
            )
            mod.revert(files[name])
            assert open(files[name], "rb").read() == original, (
                f"{name}: revert did not restore original bytes"
            )

    def test_all_four_files_have_marker(self, vllm_copy):
        files, mod = vllm_copy
        for name in mod.FILES:
            mod.apply(files[name])
            assert mod.MARKER in open(files[name], encoding="utf-8").read(), (
                f"{name}: marker missing after apply"
            )

    def test_every_injection_hunk_actually_lands(self, vllm_copy):
        """Guard against silently-dropped hunks (e.g. a branch reusing `src`
        instead of chaining `out`).  Each expected marker string must appear
        in the patched file exactly once."""
        files, mod = vllm_copy
        expected = {
            "attn": ["def _apply_kv_scale_channel(layer):",
                     "_apply_kv_scale_channel(self)"],
            "write": ["PER_CHANNEL_KV: tl.constexpr,\n",
                      "tl.load(k_scale + cur_dim)",
                      "tl.load(v_scale + cur_dim)",
                      "per_channel_kv: bool = False",
                      "PER_CHANNEL_KV=per_channel_kv"],
            "read": ["DIM_AXIS: tl.constexpr = 0",
                     "tl.load(tensor_scale + offs_d",
                     "PER_CHANNEL_KV=PER_CHANNEL_KV",
                     "per_channel_kv: bool = False",
                     "PER_CHANNEL_KV=per_channel_kv"],
            "caller": ["def _kv_per_channel_active(layer, impl):",
                       "per_channel_kv = _kv_per_channel_active(layer, self)",
                       "per_channel_kv=per_channel_kv"],
        }
        for name, needles in expected.items():
            mod.apply(files[name])
            text = open(files[name], encoding="utf-8").read()
            for needle in needles:
                assert needle in text, f"{name}: missing injected hunk {needle!r}"

    def test_per_channel_kv_initialized_before_use(self, vllm_copy):
        """Regression: per_channel_kv must be initialized unconditionally at
        the top of TritonAttentionImpl.forward, else the per-token-head branch
        (which never assigns it) hits UnboundLocalError at the unified_attention
        call. This broke fp8_per_token_head after the per-channel patch."""
        files, mod = vllm_copy
        mod.apply(files["caller"])
        text = open(files["caller"], encoding="utf-8").read()
        # Find forward() and the unified_attention call kwarg; ensure an
        # unconditional init exists between them (outside any if/else).
        fwd = text.index("    def forward(", text.index("class TritonAttentionImpl"))
        init = text.find("per_channel_kv = False", fwd)
        use = text.find("per_channel_kv=per_channel_kv", fwd)
        assert init != -1, "forward() must init per_channel_kv = False unconditionally"
        assert use != -1, "unified_attention call must pass per_channel_kv"
        assert init < use, "init must precede the use"

    def test_env_off_is_scalar_path(self, vllm_copy, monkeypatch):
        """With the gate off, the helper must report 'not enabled' so callers
        keep the original scalar tl.load(k_scale) / tl.load(tensor_scale) path."""
        files, mod = vllm_copy
        monkeypatch.delenv("VLLM_KV_PER_CHANNEL", raising=False)
        assert mod.is_enabled() is False
        # The pure-logic scale chooser must return the SCALAR pointer itself
        # when the gate is off (not just any non-None object, and not the
        # per-channel vector).
        scalar = object()
        chosen = mod.choose_k_scale_ptr(enabled=False, scalar=scalar,
                                        per_channel=object())
        assert chosen is scalar

    def test_injected_helper_runs_with_gate_off(self, monkeypatch):
        """Import the patched vLLM attention module and call the injected
        helper with the gate off. Catches NameError (missing local imports)
        and any side effect on a real layer's scalar scale buffers."""
        import torch
        from vllm.model_executor.layers.attention.attention import (
            _apply_kv_scale_channel,
        )

        monkeypatch.delenv("VLLM_KV_PER_CHANNEL", raising=False)
        monkeypatch.delenv("VLLM_KV_SCALE_CH_JSON", raising=False)

        class Fake(torch.nn.Module):
            pass

        layer = Fake()
        layer.register_buffer("_k_scale", torch.tensor(1.0))
        layer._v_scale = torch.tensor(1.0)
        _apply_kv_scale_channel(layer)  # must not raise
        assert float(layer._k_scale) == 1.0
        assert not hasattr(layer, "_k_scale_ch")

    def test_injected_helper_registers_device_buffers(self, monkeypatch, tmp_path):
        """With the gate on, _k_scale_ch/_v_scale_ch are [head_size] buffers
        on the same device as the scalar _k_scale (Triton needs device ptrs)."""
        import json
        import torch
        from vllm.model_executor.layers.attention.attention import (
            _apply_kv_scale_channel,
        )

        payload = {"layers": {"L0": {
            "k_scale": [0.1, 0.2, 0.3, 0.4], "v_scale": [0.5, 0.6, 0.7, 0.8],
        }}}
        p = tmp_path / "ch3.json"
        p.write_text(json.dumps(payload))
        monkeypatch.setenv("VLLM_KV_PER_CHANNEL", "1")
        monkeypatch.setenv("VLLM_KV_SCALE_CH_JSON", str(p))
        monkeypatch.delenv("VLLM_KV_SCALE_CH_FACTOR", raising=False)

        class Fake(torch.nn.Module):
            layer_name = "L0"

        layer = Fake()
        layer.register_buffer("_k_scale", torch.tensor(1.0))
        layer.register_buffer("_v_scale", torch.tensor(1.0))
        _apply_kv_scale_channel(layer)
        assert hasattr(layer, "_k_scale_ch")
        assert layer._k_scale_ch.shape == (4,)
        assert layer._k_scale_ch.dtype == torch.float32
        assert layer._k_scale_ch.device == layer._k_scale.device
        assert layer._v_scale_ch.tolist() == pytest.approx([0.5, 0.6, 0.7, 0.8])

    def test_env_on_enables_per_channel(self, monkeypatch, patch_mod):
        monkeypatch.setenv("VLLM_KV_PER_CHANNEL", "1")
        assert patch_mod.is_enabled() is True

    def test_scale_factor_env_applies_to_loaded_scales(self, tmp_path, monkeypatch, patch_mod):
        """VLLM_KV_SCALE_CH_FACTOR multiplies per-channel scales (for the scan)."""
        import torch

        payload = {"layers": {
            "L0": {"k_scale": [0.1, 0.2], "v_scale": [0.3, 0.4]},
        }}
        p = tmp_path / "ch2.json"
        p.write_text(str(payload).replace("'", '"'))
        monkeypatch.setenv("VLLM_KV_SCALE_CH_JSON", str(p))
        monkeypatch.setenv("VLLM_KV_SCALE_CH_FACTOR", "0.35")
        patch_mod._CH_CACHE.clear()
        k, v = patch_mod.load_channel_scales("L0")
        assert k.tolist() == pytest.approx([0.035, 0.07])
        assert v.tolist() == pytest.approx([0.105, 0.14])
        monkeypatch.delenv("VLLM_KV_SCALE_CH_FACTOR")

    def test_per_channel_scale_json_roundtrip(self, tmp_path, monkeypatch, patch_mod):
        """Helper loads a [head_size] float32 vector for a layer from JSON."""
        import torch

        payload = {"layers": {
            "model.layers.0.self_attn.attn": {
                "k_scale": [0.1, 0.2, 0.3, 0.4],
                "v_scale": [0.5, 0.6, 0.7, 0.8],
            }
        }}
        p = tmp_path / "ch.json"
        p.write_text(str(payload).replace("'", '"'))
        monkeypatch.setenv("VLLM_KV_SCALE_CH_JSON", str(p))
        # cache keyed by path; clear between tests
        patch_mod._CH_CACHE.clear()
        k, v = patch_mod.load_channel_scales("model.layers.0.self_attn.attn")
        assert isinstance(k, torch.Tensor) and k.dtype == torch.float32
        assert k.tolist() == pytest.approx([0.1, 0.2, 0.3, 0.4])
        assert v.tolist() == pytest.approx([0.5, 0.6, 0.7, 0.8])
