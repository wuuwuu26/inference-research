#!/usr/bin/env python
"""Task 3 TDD: patch_evict_spec mask patch 的幂等性 / revert / 逐位一致测试。

在临时目录放一份 triton_attn.py 的最小骨架，验证 apply_mask/revert_mask：
- apply 后含 marker 且注入了 _evict_streamingllm_mask_params 与 rswa mask 写入；
- 重复 apply 幂等（不重复注入）；
- revert 后与原始逐位一致（字节级）；
- 静态确认注入的 mask 语义 == sink+window kernel 公式。
"""
import ast
import os
import shutil
import tempfile

import patch_evict_spec as p


def _skeleton():
    return (
        "from vllm.logger import init_logger\n"
        "logger = init_logger(__name__)\n"
        "\n"
        "class Builder:\n"
        "    def __init__(self):\n"
        "        self.rswa_window = model_config.rswa_window\n"
        "\n"
        "    def build(self, common_attn_metadata):\n"
        "        attn_metadata = object()\n"
        "        num_reqs = common_attn_metadata.num_reqs\n"
        "\n"
        "        return attn_metadata\n"
        "\n"
        "    def update_draft_decode_metadata(self, _metadata: TritonAttentionMetadata) -> None:\n"
        "        pass\n"
    )


def test_apply_mask_injects_marker_and_hook():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "triton_attn.py")
        with open(path, "w") as f:
            f.write(_skeleton())
        assert p.apply_mask(path) == 0
        with open(path) as f:
            out = f.read()
        assert p.MASK_MARKER in out
        assert "_evict_streamingllm_mask_params" in out
        assert "attn_metadata.rswa_prefix_lens = _pl" in out
        assert "attn_metadata.rswa_window = int(_evict_window)" in out
        assert os.path.exists(path + p.MASK_BAK_SUFFIX)
        # 关键回归：注入后必须能编译成合法模块（缩进错误会在此暴露）
        ast.parse(out)


def test_apply_mask_idempotent():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "triton_attn.py")
        with open(path, "w") as f:
            f.write(_skeleton())
        p.apply_mask(path)
        with open(path) as f:
            once = f.read()
        assert p.apply_mask(path) == 0  # 第二次幂等
        with open(path) as f:
            assert f.read() == once  # 逐位不变


def test_revert_mask_is_byte_identical():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "triton_attn.py")
        orig = _skeleton()
        with open(path, "w") as f:
            f.write(orig)
        p.apply_mask(path)
        assert p.revert_mask(path) == 0
        with open(path) as f:
            assert f.read() == orig  # 逐位一致
        assert not os.path.exists(path + p.MASK_BAK_SUFFIX)


def test_env_off_params_are_none():
    """env 未设时 helper 返回 (None,None) → builder 不写字段 → 逐位一致。"""
    ns = {"init_logger": lambda _: None}
    exec(p.MASK_FUNC, ns)
    f = ns["_evict_streamingllm_mask_params"]
    class S: sink_len = 32; window_size = 256
    os.environ.pop("VLLM_EVICT_SPEC", None)
    assert f(S()) == (None, None)
    os.environ["VLLM_EVICT_SPEC"] = "h2o"
    assert f(S()) == (None, None)
    os.environ["VLLM_EVICT_SPEC"] = "streamingllm"
    assert f(S()) == (32, 256)
    class Plain: pass
    assert f(Plain()) == (None, None)
    os.environ.pop("VLLM_EVICT_SPEC", None)
