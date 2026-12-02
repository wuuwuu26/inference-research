#!/usr/bin/env python
"""Idempotent, env-gated per-channel fp8 KV scale patch for vLLM 0.33.

判决实验（2026-11-25）：fp8_e4m3 KV 的 per-tensor scale 呈 U 型 PPL 曲线
（最优 absmax/448×0.35 → PPL 11，理论 ×1 → PPL 315）。本 patch 把 scale
改为「沿 head_dim 每维一个」（per-channel），验证单一 absmax 被离群维度
拉偏是不是根因。

Design:
  - env gate ``VLLM_KV_PER_CHANNEL=1``；未设时两条路径与上游逐位一致。
  - ``VLLM_KV_SCALE_CH_JSON`` 指向 kv_scale_per_channel.json（28 层，
    每层 k_scale/v_scale 为长度 head_size 的 float 列表）。
  - 新增 buffer ``_k_scale_ch`` / ``_v_scale_ch``（shape [head_size], float32）；
    不碰标量 ``_k_scale`` 路径。
  - 4 个注入点（一个脚本全做）：
      1. attention.py           — 注册/填充 per-channel buffer
      2. triton_reshape...py    — 写入 kernel 用 k_scale+cur_dim / v_scale+cur_dim
      3. triton_unified...py    — 读取 _cast_kv_tile 用 tensor_scale+offs_d
      4. triton_attn.py         — caller 按 gate 传向量指针 + constexpr flag
  - 每个文件独立 ``.pch_bak`` 备份；marker 幂等；``--revert`` 逐字节还原。

用法：
  python scripts/patch_kv_perchannel.py             # 应用
  python scripts/patch_kv_perchannel.py --revert    # 回滚
"""
import json
import os
import shutil
import sys

VLLM = os.path.expanduser(
    "~/miniconda3/envs/infer/lib/python3.12/site-packages/vllm"
)

# module name -> {path, backup suffix}.  Backup suffix is per-file so four
# independent .pch_bak files never clobber each other.
FILES = {
    "attn": {
        "path": os.path.join(VLLM, "model_executor/layers/attention/attention.py"),
        "bak": ".pch_bak",
    },
    "write": {
        "path": os.path.join(
            VLLM, "v1/attention/ops/triton_reshape_and_cache_flash.py"
        ),
        "bak": ".pch_bak",
    },
    "read": {
        "path": os.path.join(VLLM, "v1/attention/ops/triton_unified_attention.py"),
        "bak": ".pch_bak",
    },
    "caller": {
        "path": os.path.join(VLLM, "v1/attention/backends/triton_attn.py"),
        "bak": ".pch_bak",
    },
}

MARKER = "# [KV_PER_CHANNEL_PATCH]"
BAK_SUFFIX = ".pch_bak"
_CH_CACHE: dict = {}


# ---------------------------------------------------------------------------
# Canonical gate helpers (also the single reference the injected code mirrors).
# ---------------------------------------------------------------------------
def is_enabled():
    """Env gate on?  Controlled solely by VLLM_KV_PER_CHANNEL=1.

    The scale JSON (VLLM_KV_SCALE_CH_JSON) is a separate prerequisite enforced
    at load time (load_channel_scales / _apply_kv_scale_channel return None when
    absent), so the switch and the data source remain independently testable.
    """
    return os.environ.get("VLLM_KV_PER_CHANNEL", "") == "1"


def choose_k_scale_ptr(enabled, scalar, per_channel):
    """Return the scale pointer the kernel should read (testable decision)."""
    return per_channel if enabled else scalar


def load_channel_scales(layer_name):
    """Load (k_tensor, v_tensor) float32 [head_size] for a layer from JSON."""
    import torch

    path = os.environ.get("VLLM_KV_SCALE_CH_JSON", "")
    if not path:
        return None
    if path not in _CH_CACHE:
        with open(path, encoding="utf-8") as f:
            _CH_CACHE[path] = json.load(f).get("layers", {})
    entry = _CH_CACHE[path].get(layer_name or "")
    if not entry:
        return None
    factor = float(os.environ.get("VLLM_KV_SCALE_CH_FACTOR", "1.0"))
    return (
        torch.tensor(entry["k_scale"], dtype=torch.float32) * factor,
        torch.tensor(entry["v_scale"], dtype=torch.float32) * factor,
    )


# ---------------------------------------------------------------------------
# Injected snippets.  Every one starts with MARKER so apply()/revert() are
# trivial and byte-exact.
# ---------------------------------------------------------------------------

# --- 1. attention.py -------------------------------------------------------
ATTN_ANCHOR = "def _init_kv_cache_quant(\n"
ATTN_HELPER = '''# [KV_PER_CHANNEL_PATCH] begin
_CH_SCALE_CACHE: dict = {}


def _apply_kv_scale_channel(layer):
    """If VLLM_KV_PER_CHANNEL=1, register [head_size] per-dim scale buffers.

    Values come from $VLLM_KV_SCALE_CH_JSON keyed by ``layer.layer_name``.
    With the gate off this is a no-op and the scalar _k_scale path is intact.
    """
    import json
    import os

    if os.environ.get("VLLM_KV_PER_CHANNEL", "") != "1":
        return
    path = os.environ.get("VLLM_KV_SCALE_CH_JSON", "")
    if not path:
        return
    if path not in _CH_SCALE_CACHE:
        with open(path, encoding="utf-8") as f:
            _CH_SCALE_CACHE[path] = json.load(f).get("layers", {})
    entry = _CH_SCALE_CACHE[path].get(getattr(layer, "layer_name", "") or "")
    if not entry:
        return
    factor = float(os.environ.get("VLLM_KV_SCALE_CH_FACTOR", "1.0"))
    # Must live on the same device as the scalar scale: Triton cannot take a
    # pointer to a CPU tensor. process_weights_after_loading runs after the
    # module's .to(device), so newly registered buffers are CPU by default.
    device = layer._k_scale.device
    k = (torch.tensor(entry["k_scale"], dtype=torch.float32) * factor).to(device)
    v = (torch.tensor(entry["v_scale"], dtype=torch.float32) * factor).to(device)
    if hasattr(layer, "_k_scale_ch"):
        layer._k_scale_ch.copy_(k)
        layer._v_scale_ch.copy_(v)
    else:
        layer.register_buffer("_k_scale_ch", k)
        layer.register_buffer("_v_scale_ch", v)
    logger.info_once(
        "KV per-channel scale injected for %s (head_size=%d)",
        layer.layer_name, k.numel(),
    )
# [KV_PER_CHANNEL_PATCH] end


'''
ATTN_CALL_OLD = (
    "            # [KV_SCALE_JSON_PATCH] 静态标定 scale（未设环境变量时无操作）\n"
    "            _apply_kv_scale_json(self)\n"
)
ATTN_CALL_NEW = (
    "            # [KV_SCALE_JSON_PATCH] 静态标定 scale（未设环境变量时无操作）\n"
    "            _apply_kv_scale_json(self)\n"
    "            # [KV_PER_CHANNEL_PATCH] per-channel scale (env-gated no-op)\n"
    "            _apply_kv_scale_channel(self)\n"
)

# --- 2. write kernel: triton_reshape_and_cache_flash.py -------------------
W_KERNEL_START = "def reshape_and_cache_kernel_flash(\n"
W_KERNEL_END = "@triton.jit\ndef _reshape_cache_per_token_head(\n"
W_NEW_PARAM = "    FP8_KV_CACHE: tl.constexpr,\n"
W_NEW_PARAM_OUT = (
    "    FP8_KV_CACHE: tl.constexpr,\n"
    "    # [KV_PER_CHANNEL_PATCH] per-dim scale pointer (head_size floats);\n"
    "    # when False the original scalar tl.load(k_scale) path is taken.\n"
    "    # No default: all following kernel params are required constexprs.\n"
    "    PER_CHANNEL_KV: tl.constexpr,\n"
)
W_KEY_OLD = (
    "        key_tile = key_load if key_load.dtype.is_fp8() "
    "else key_load / tl.load(k_scale)\n"
)
W_KEY_NEW = (
    "        # [KV_PER_CHANNEL_PATCH] cur_dim is tile_pos % head_size, always\n"
    "        # in [0, head_size), so k_scale + cur_dim is always in-bounds.\n"
    "        key_scale = tl.load(k_scale + cur_dim) if PER_CHANNEL_KV "
    "else tl.load(k_scale)\n"
    "        key_tile = key_load if key_load.dtype.is_fp8() else key_load / key_scale\n"
)
W_VAL_OLD = "            value_tile = value_load / tl.load(v_scale)\n"
W_VAL_NEW = (
    "            # [KV_PER_CHANNEL_PATCH] per-dim scale for V\n"
    "            value_scale = tl.load(v_scale + cur_dim) if PER_CHANNEL_KV "
    "else tl.load(v_scale)\n"
    "            value_tile = value_load / value_scale\n"
)
W_WRAP_START = "def triton_reshape_and_cache_flash(\n"
W_WRAP_PARAM_OLD = "    v_scale: torch.Tensor,  # float32\n    interleaved_v_pack_factor: int = 0,"
W_WRAP_PARAM_NEW = (
    "    v_scale: torch.Tensor,  # float32\n"
    "    # [KV_PER_CHANNEL_PATCH] gate: v_scale/k_scale are [head_size] vectors\n"
    "    per_channel_kv: bool = False,\n"
    "    interleaved_v_pack_factor: int = 0,"
)
W_LAUNCH_OLD = "        v_scale=v_scale,\n        # strides\n"
W_LAUNCH_NEW = (
    "        v_scale=v_scale,\n"
    "        # [KV_PER_CHANNEL_PATCH]\n"
    "        PER_CHANNEL_KV=per_channel_kv,\n"
    "        # strides\n"
)

# --- 3. read kernel: triton_unified_attention.py --------------------------
R_CAST_OLD = '''@triton.jit
def _cast_kv_tile(data, Q, tensor_scale, KV_QUANT_MODE: tl.constexpr):
    """Cast a loaded KV tile to Q's dtype, dequantizing if needed.

    Modes handled inside the core kernel:

    - ``KV_QUANT_MODE == 0`` (NONE) and ``2`` (INT8 per-token-head) and
      ``3`` (FP8 per-token-head): plain cast.  Per-token-head modes apply
      their scales separately on S/P inside the loop.
    - ``KV_QUANT_MODE == 1`` (FP8 per-tensor): dequantize using the
      tensor-wide scale, unless Q is also FP8 and the caller folds the scales
      into the attention score and output accumulator.
    """
    if KV_QUANT_MODE == 1:
        if Q.dtype.is_fp8():
            return data.to(Q.dtype)
        return (data.to(tl.float32) * tl.load(tensor_scale)).to(Q.dtype)
    return data.to(Q.dtype)
'''
R_CAST_NEW = '''@triton.jit
def _cast_kv_tile(
    data, Q, tensor_scale, KV_QUANT_MODE: tl.constexpr,
    # [KV_PER_CHANNEL_PATCH] per-dim dequant. offs_d indexes head_dim;
    # DIM_AXIS=0 for K (HEAD_SIZE first), 1 for V (HEAD_SIZE last).
    offs_d=None, HEAD_SIZE: tl.constexpr = 0,
    DIM_AXIS: tl.constexpr = 0, PER_CHANNEL_KV: tl.constexpr = False,
):
    """Cast a loaded KV tile to Q's dtype, dequantizing if needed.

    Modes handled inside the core kernel:

    - ``KV_QUANT_MODE == 0`` (NONE) and ``2`` (INT8 per-token-head) and
      ``3`` (FP8 per-token-head): plain cast.  Per-token-head modes apply
      their scales separately on S/P inside the loop.
    - ``KV_QUANT_MODE == 1`` (FP8 per-tensor): dequantize using the
      tensor-wide scale, unless Q is also FP8 and the caller folds the scales
      into the attention score and output accumulator.
    """
    if KV_QUANT_MODE == 1:
        if Q.dtype.is_fp8():
            return data.to(Q.dtype)
        if PER_CHANNEL_KV:
            # [KV_PER_CHANNEL_PATCH] one scale per head_dim; mask padded dims
            s = tl.load(tensor_scale + offs_d, mask=offs_d < HEAD_SIZE, other=1.0)
            s = s[:, None] if DIM_AXIS == 0 else s[None, :]
            return (data.to(tl.float32) * s).to(Q.dtype)
        return (data.to(tl.float32) * tl.load(tensor_scale)).to(Q.dtype)
    return data.to(Q.dtype)
'''
R_KERNEL_PARAM_OLD = "    Q_IS_FP8: tl.constexpr = False,\n"
R_KERNEL_PARAM_NEW = (
    "    Q_IS_FP8: tl.constexpr = False,\n"
    "    # [KV_PER_CHANNEL_PATCH] per-dim KV dequant in _cast_kv_tile\n"
    "    PER_CHANNEL_KV: tl.constexpr = False,\n"
)
R_CALLS_OLD = (
    "        K = _cast_kv_tile(K_load, Q, k_scale, KV_QUANT_MODE)\n"
    "        V = _cast_kv_tile(V_load, Q, v_scale, KV_QUANT_MODE)\n"
)
R_CALLS_NEW = (
    "        # [KV_PER_CHANNEL_PATCH] pass dim axis for per-channel broadcast\n"
    "        K = _cast_kv_tile(K_load, Q, k_scale, KV_QUANT_MODE,\n"
    "                          offs_d=offs_d, HEAD_SIZE=HEAD_SIZE, DIM_AXIS=0,\n"
    "                          PER_CHANNEL_KV=PER_CHANNEL_KV)\n"
    "        V = _cast_kv_tile(V_load, Q, v_scale, KV_QUANT_MODE,\n"
    "                          offs_d=offs_d, HEAD_SIZE=HEAD_SIZE, DIM_AXIS=1,\n"
    "                          PER_CHANNEL_KV=PER_CHANNEL_KV)\n"
)
R_WRAP_PARAM_OLD = "    v_descale,\n    seq_threshold_3D=None,\n"
R_WRAP_PARAM_NEW = (
    "    v_descale,\n"
    "    # [KV_PER_CHANNEL_PATCH] per-dim KV dequant (fp8_e4m3 per-tensor mode)\n"
    "    per_channel_kv: bool = False,\n"
    "    seq_threshold_3D=None,\n"
)
R_LAUNCH_OLD = "        k_scale=k_descale,\n        v_scale=v_descale,\n"
R_LAUNCH_NEW = (
    "        k_scale=k_descale,\n"
    "        v_scale=v_descale,\n"
    "        # [KV_PER_CHANNEL_PATCH]\n"
    "        PER_CHANNEL_KV=per_channel_kv,\n"
)

# --- 4. caller: triton_attn.py -------------------------------------------
C_GATE_HELPER_ANCHOR = "logger = init_logger(__name__)\n"
C_GATE_HELPER = '''# [KV_PER_CHANNEL_PATCH] begin
def _kv_per_channel_active(layer, impl):
    """True iff the per-channel fp8 KV experiment is active for this layer."""
    import os as _os
    return (
        _os.environ.get("VLLM_KV_PER_CHANNEL", "") == "1"
        and impl._kv_quant_mode.name == "FP8_PER_TENSOR"
        and hasattr(layer, "_k_scale_ch")
        and hasattr(layer, "_v_scale_ch")
    )
# [KV_PER_CHANNEL_PATCH] end

'''
C_DESCALE_OLD = (
    "            k_descale = layer._k_scale.expand(descale_shape)\n"
    "            v_descale = layer._v_scale.expand(descale_shape)\n"
)
C_FWD_INIT_OLD = '''        """
        if output_block_scale is not None:
'''
C_FWD_INIT_NEW = '''        """
        # [KV_PER_CHANNEL_PATCH] unconditional default — the per-token-head
        # branch never assigns this, but the shared unified_attention call
        # below passes it. Without this, fp8_per_token_head hits UnboundLocalError.
        per_channel_kv = False
        if output_block_scale is not None:
'''
C_DESCALE_NEW = (
    "            # [KV_PER_CHANNEL_PATCH] per-dim scale -> vector pointer\n"
    "            per_channel_kv = _kv_per_channel_active(layer, self)\n"
    "            if per_channel_kv:\n"
    "                k_descale = layer._k_scale_ch\n"
    "                v_descale = layer._v_scale_ch\n"
    "            else:\n"
    "                k_descale = layer._k_scale.expand(descale_shape)\n"
    "                v_descale = layer._v_scale.expand(descale_shape)\n"
)
C_UA_CALL_OLD = "            v_descale=v_descale,\n            seq_threshold_3D=seq_threshold_3D,\n"
C_UA_CALL_NEW = (
    "            v_descale=v_descale,\n"
    "            # [KV_PER_CHANNEL_PATCH]\n"
    "            per_channel_kv=per_channel_kv,\n"
    "            seq_threshold_3D=seq_threshold_3D,\n"
)
C_WRITE_OLD = '''        triton_reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            self.kv_cache_dtype,
            layer._k_scale,
            layer._v_scale,
        )
'''
C_WRITE_NEW = '''        # [KV_PER_CHANNEL_PATCH] pass per-dim scale vector when enabled
        per_channel_kv = _kv_per_channel_active(layer, self)
        if per_channel_kv:
            _w_k_scale = layer._k_scale_ch
            _w_v_scale = layer._v_scale_ch
        else:
            _w_k_scale = layer._k_scale
            _w_v_scale = layer._v_scale
        triton_reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            self.kv_cache_dtype,
            _w_k_scale,
            _w_v_scale,
            per_channel_kv=per_channel_kv,
        )
'''


def _slice_replace(src, start, end, old, new, label):
    """Replace ``old``->``new`` exactly once, between start and end markers."""
    i = src.index(start)
    j = src.index(end, i)
    seg = src[i:j]
    if seg.count(old) != 1:
        raise RuntimeError(
            f"{label}: expected exactly one '{old[:60]!r}' in slice, "
            f"found {seg.count(old)}"
        )
    return src[:i] + seg.replace(old, new, 1) + src[j:]


def _transform(name, src):
    """Apply all injections for one file.  Returns patched source."""
    if name == "attn":
        if ATTN_CALL_OLD not in src:
            raise RuntimeError("attn: call anchor not found")
        out = src.replace(ATTN_ANCHOR, ATTN_HELPER + ATTN_ANCHOR, 1)
        out = out.replace(ATTN_CALL_OLD, ATTN_CALL_NEW, 1)
        return out

    if name == "write":
        out = _slice_replace(
            src, W_KERNEL_START, W_KERNEL_END, W_NEW_PARAM, W_NEW_PARAM_OUT,
            "write/kernel-param",
        )
        out = _slice_replace(
            out, W_KERNEL_START, W_KERNEL_END, W_KEY_OLD, W_KEY_NEW,
            "write/key",
        )
        out = _slice_replace(
            out, W_KERNEL_START, W_KERNEL_END, W_VAL_OLD, W_VAL_NEW,
            "write/value",
        )
        out = _slice_replace(
            out, W_WRAP_START, "@triton.jit\ndef reshape_and_cache_kernel_flash_diffkv(",
            W_WRAP_PARAM_OLD, W_WRAP_PARAM_NEW, "write/wrapper-param",
        )
        out = _slice_replace(
            out, W_WRAP_START, "@triton.jit\ndef reshape_and_cache_kernel_flash_diffkv(",
            W_LAUNCH_OLD, W_LAUNCH_NEW, "write/launch",
        )
        return out

    if name == "read":
        if R_CAST_OLD not in src:
            raise RuntimeError("read: _cast_kv_tile anchor not found")
        out = src.replace(R_CAST_OLD, R_CAST_NEW, 1)
        if out.count(R_KERNEL_PARAM_OLD) != 1:
            raise RuntimeError("read: Q_IS_FP8 anchor not unique")
        out = out.replace(R_KERNEL_PARAM_OLD, R_KERNEL_PARAM_NEW, 1)
        if out.count(R_CALLS_OLD) != 1:
            raise RuntimeError("read: _cast_kv_tile call sites not unique")
        out = out.replace(R_CALLS_OLD, R_CALLS_NEW, 1)
        if out.count(R_WRAP_PARAM_OLD) != 1:
            raise RuntimeError("read: wrapper param anchor not unique")
        out = out.replace(R_WRAP_PARAM_OLD, R_WRAP_PARAM_NEW, 1)
        if out.count(R_LAUNCH_OLD) != 1:
            raise RuntimeError("read: launch anchor not unique")
        out = out.replace(R_LAUNCH_OLD, R_LAUNCH_NEW, 1)
        return out

    if name == "caller":
        if out_count := src.count(C_GATE_HELPER_ANCHOR):
            if out_count != 1:
                raise RuntimeError("caller: logger anchor not unique")
        out = src.replace(C_GATE_HELPER_ANCHOR,
                          C_GATE_HELPER + C_GATE_HELPER_ANCHOR, 1)
        for label, old, new in (
            ("caller/fwd_init", C_FWD_INIT_OLD, C_FWD_INIT_NEW),
            ("caller/descale", C_DESCALE_OLD, C_DESCALE_NEW),
            ("caller/ua_call", C_UA_CALL_OLD, C_UA_CALL_NEW),
            ("caller/write", C_WRITE_OLD, C_WRITE_NEW),
        ):
            if out.count(old) != 1:
                raise RuntimeError(f"{label}: anchor not unique ({out.count(old)})")
            out = out.replace(old, new, 1)
        return out

    raise RuntimeError(f"unknown file key: {name}")


def _detect(src):
    """Identify which vLLM file this source is, by content (temp-copy safe)."""
    if "def _init_kv_cache_quant(" in src:
        return "attn"
    if "def reshape_and_cache_kernel_flash(" in src:
        return "write"
    if "def _cast_kv_tile(" in src:
        return "read"
    if "def do_kv_cache_update(" in src and "TritonAttentionImpl" in src:
        return "caller"
    return None


def apply(path):
    with open(path, encoding="utf-8") as f:
        src = f.read()
    if MARKER in src:
        print(f"already patched: {path}")
        return 0
    name = _detect(src)
    if name is None:
        print(f"cannot identify vLLM file: {path}", file=sys.stderr)
        return 1
    try:
        out = _transform(name, src)
    except (RuntimeError, ValueError) as e:
        print(f"patch failed for {name} ({path}): {e}", file=sys.stderr)
        return 1
    # independent backup per touched file
    bak = path + BAK_SUFFIX
    if not os.path.exists(bak):
        shutil.copy2(path, bak)
    with open(path, "w", encoding="utf-8") as f:
        f.write(out)
    print(f"patched[{name}]: {path}\n  backup: {bak}")
    return 0


def revert(path):
    bak = path + BAK_SUFFIX
    if not os.path.exists(bak):
        print(f"no backup to revert: {bak}", file=sys.stderr)
        return 1
    shutil.move(bak, path)
    print(f"reverted: {path}")
    return 0


def main():
    if "--revert" in sys.argv:
        rc = 0
        for info in FILES.values():
            rc |= revert(info["path"])
        return rc
    rc = 0
    for info in FILES.values():
        rc |= apply(info["path"])
    return rc


if __name__ == "__main__":
    sys.exit(main())
