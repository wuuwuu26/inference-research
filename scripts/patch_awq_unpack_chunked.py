#!/usr/bin/env python
"""幂等 patch：把 vLLM 0.33 的 AWQ 权重解包改为沿 K 维分块，降低峰值显存。

根因：_convert_awq_to_standard_format 一次性 `qw.unsqueeze(-1)>>shifts` 把
int32 权重膨胀 8×，最大 MLP 层峰值 ~613MB 连续显存；8GB 卡含桌面 UI 时
连续空闲不足导致 OOM（在 KV pool 分配之前）。分块后峰值 ~114MB。

做法：在 site-packages 的 auto_awq.py 中注入两个分块解包函数（qweight /
qzeros 各一），并替换 _convert_awq_to_standard_format 中的一次性解包片段。
保留 .chunk_unpack_bak 备份以便回滚。
幂等：重复运行检测到 marker 后直接跳过。

用法：python scripts/patch_awq_unpack_chunked.py [--revert]
"""
import os
import shutil
import sys

VLLM_AWQ = os.path.expanduser(
    "~/miniconda3/envs/infer/lib/python3.12/site-packages/"
    "vllm/model_executor/layers/quantization/auto_awq.py"
)
MARKER = "# [CHUNKED_UNPACK_PATCH]"

# 注入的两个分块解包函数。与 scripts/test_awq_unpack_chunked.py 中的
# unpack_qweight_chunked / unpack_qzeros 逐字一致（测试即验证此逻辑）。
CHUNK_FN = r'''# [CHUNKED_UNPACK_PATCH] begin
def _unpack_qweight_chunked(qw, size_bits, chunk_rows=512):
    """沿 K 维分块解包 qweight，峰值显存 ~613MB -> ~114MB，数值与原版等价。"""
    pack_factor = 32 // size_bits
    mask = (1 << size_bits) - 1
    device = qw.device
    reverse_order = torch.tensor(
        _REVERSE_AWQ_PACK_ORDER, dtype=torch.long, device=device
    )
    shifts = torch.arange(0, 32, size_bits, dtype=torch.int32, device=device)

    K, N_packed = qw.shape
    N = N_packed * pack_factor

    pieces = []
    for k0 in range(0, K, chunk_rows):
        k1 = min(k0 + chunk_rows, K)
        k1 = k0 + ((k1 - k0 + pack_factor - 1) // pack_factor) * pack_factor
        k1 = min(k1, K)
        qwc = qw[k0:k1]
        kc = qwc.shape[0]
        u = (qwc.unsqueeze(-1) >> shifts) & mask
        u = u[:, :, reverse_order].reshape(kc, N)
        u = u.reshape(kc // pack_factor, pack_factor, N)
        pieces.append(
            (u.to(torch.int32) << shifts[None, :, None]).sum(
                dim=1, dtype=torch.int32
            )
        )
    return torch.cat(pieces, dim=0)


def _unpack_qzeros(qz, size_bits):
    """解包 qzeros（G 很小，无需分块），数值与原版等价。"""
    pack_factor = 32 // size_bits
    mask = (1 << size_bits) - 1
    device = qz.device
    reverse_order = torch.tensor(
        _REVERSE_AWQ_PACK_ORDER, dtype=torch.long, device=device
    )
    shifts = torch.arange(0, 32, size_bits, dtype=torch.int32, device=device)

    G, N_packed = qz.shape
    N = N_packed * pack_factor
    uz = (qz.unsqueeze(-1) >> shifts) & mask
    uz = uz[:, :, reverse_order].reshape(G, N)
    uz = uz.T.reshape(N // pack_factor, pack_factor, G)
    return (uz.to(torch.int32) << shifts[None, :, None]).sum(
        dim=1, dtype=torch.int32
    )
# [CHUNKED_UNPACK_PATCH] end


'''

OLD_QW = '''    # Unpack int32 → individual values, fix AWQ ordering
    unpacked = (qw.unsqueeze(-1) >> shifts) & mask  # (K, N_packed, pack_factor)
    unpacked = unpacked[:, :, reverse_order]
    unpacked = unpacked.reshape(K, N)  # (K, N)

    # Repack along input dim (dim 0)
    unpacked = unpacked.reshape(K // pack_factor, pack_factor, N)
    new_qw = (unpacked.to(torch.int32) << shifts[None, :, None]).sum(
        dim=1, dtype=torch.int32
    )
'''
NEW_QW = '''    # [CHUNKED_UNPACK_PATCH] 分块解包，避免一次性 8x 膨胀 OOM
    new_qw = _unpack_qweight_chunked(qw, size_bits)
'''

OLD_ZP = '''    unpacked_zp = (qz.unsqueeze(-1) >> shifts) & mask  # (G, N_packed, pack_factor)
    unpacked_zp = unpacked_zp[:, :, reverse_order]
    unpacked_zp = unpacked_zp.reshape(G, N)  # (G, N) individual values

    # Transpose and repack along dim 0 (output dim)
    unpacked_zp = unpacked_zp.T  # (N, G)
    unpacked_zp = unpacked_zp.reshape(N // pack_factor, pack_factor, G)
    new_qz = (unpacked_zp.to(torch.int32) << shifts[None, :, None]).sum(
        dim=1, dtype=torch.int32
    )
'''
NEW_ZP = '''    # [CHUNKED_UNPACK_PATCH] 分块解包 qzeros
    new_qz = _unpack_qzeros(qz, size_bits)
'''


def patch():
    with open(VLLM_AWQ, "r", encoding="utf-8") as f:
        src = f.read()
    if MARKER in src:
        print("ALREADY PATCHED, skip:", VLLM_AWQ)
        return True

    if OLD_QW not in src or OLD_ZP not in src:
        print("ERROR: target snippets not found; vLLM version may differ.", file=sys.stderr)
        print("  OLD_QW found:", OLD_QW in src, " OLD_ZP found:", OLD_ZP in src, file=sys.stderr)
        return False

    bak = VLLM_AWQ + ".chunk_unpack_bak"
    if not os.path.exists(bak):
        shutil.copy2(VLLM_AWQ, bak)
        print("backup ->", bak)

    anchor = "def _convert_awq_to_standard_format(\n"
    if anchor not in src:
        print("ERROR: function anchor not found", file=sys.stderr)
        return False
    src = src.replace(anchor, CHUNK_FN + anchor, 1)
    src = src.replace(OLD_QW, NEW_QW, 1)
    src = src.replace(OLD_ZP, NEW_ZP, 1)

    with open(VLLM_AWQ, "w", encoding="utf-8") as f:
        f.write(src)
    print("PATCHED:", VLLM_AWQ)
    return True


def revert():
    bak = VLLM_AWQ + ".chunk_unpack_bak"
    if not os.path.exists(bak):
        print("no backup found, nothing to revert")
        return False
    shutil.copy2(bak, VLLM_AWQ)
    print("REVERTED from", bak)
    return True


if __name__ == "__main__":
    if "--revert" in sys.argv:
        sys.exit(0 if revert() else 1)
    sys.exit(0 if patch() else 1)
