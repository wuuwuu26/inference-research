#!/usr/bin/env python
"""验证分块 AWQ 解包与原版数值完全等价，且显著降低峰值显存。

背景：vLLM 0.33 的 _convert_awq_to_standard_format 在 GPU 上把 int32 打包
权重一次性 `qw.unsqueeze(-1) >> shifts`，产生 ~518MB 连续中间张量，
8GB 卡（含桌面 UI ~330MB）跑 7B AWQ 时 OOM。分块版沿 K 维切分，
峰值降到 ~15MB，且数学上与原版逐元素等价。

本测试是纯逻辑验证（不加载整个模型），确保 patch 不会引入数值错误。
"""
import sys

import torch

try:
    # patch 应用后：直接验证注入到 vLLM 中的真实函数
    from vllm.model_executor.layers.quantization.auto_awq import (
        _REVERSE_AWQ_PACK_ORDER,
        _unpack_qweight_chunked as unpack_qweight_chunked,
        _unpack_qzeros as unpack_qzeros,
    )
    PATCHED = True
except ImportError:
    # patch 未应用：回退到本文件内的等价实现（用于 patch 前验证）
    from vllm.model_executor.layers.quantization.auto_awq import (
        _REVERSE_AWQ_PACK_ORDER,
    )
    PATCHED = False

    def unpack_qweight_chunked(qw, size_bits, chunk_rows=512):
        pack_factor = 32 // size_bits
        mask = (1 << size_bits) - 1
        device = qw.device
        rev = torch.tensor(_REVERSE_AWQ_PACK_ORDER, dtype=torch.long, device=device)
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
            u = u[:, :, rev].reshape(kc, N).reshape(kc // pack_factor, pack_factor, N)
            pieces.append((u.to(torch.int32) << shifts[None, :, None]).sum(
                dim=1, dtype=torch.int32))
        return torch.cat(pieces, dim=0)

    def unpack_qzeros(qz, size_bits):
        pack_factor = 32 // size_bits
        mask = (1 << size_bits) - 1
        device = qz.device
        rev = torch.tensor(_REVERSE_AWQ_PACK_ORDER, dtype=torch.long, device=device)
        shifts = torch.arange(0, 32, size_bits, dtype=torch.int32, device=device)
        G, N_packed = qz.shape
        N = N_packed * pack_factor
        uz = (qz.unsqueeze(-1) >> shifts) & mask
        uz = uz[:, :, rev].reshape(G, N).T.reshape(N // pack_factor, pack_factor, G)
        return (uz.to(torch.int32) << shifts[None, :, None]).sum(
            dim=1, dtype=torch.int32)

SIZE_BITS = 4
PACK = 32 // SIZE_BITS  # 8
MASK = (1 << SIZE_BITS) - 1  # 15


def unpack_original(qw, qz):
    """vLLM 原版解包逻辑（逐字复制自 auto_awq.py）。"""
    device = qw.device
    reverse_order = torch.tensor(_REVERSE_AWQ_PACK_ORDER, dtype=torch.long, device=device)
    shifts = torch.arange(0, 32, SIZE_BITS, dtype=torch.int32, device=device)

    K, N_packed = qw.shape
    N = N_packed * PACK
    unpacked = (qw.unsqueeze(-1) >> shifts) & MASK
    unpacked = unpacked[:, :, reverse_order]
    unpacked = unpacked.reshape(K, N)
    unpacked = unpacked.reshape(K // PACK, PACK, N)
    new_qw = (unpacked.to(torch.int32) << shifts[None, :, None]).sum(
        dim=1, dtype=torch.int32
    )

    G, _ = qz.shape
    unpacked_zp = (qz.unsqueeze(-1) >> shifts) & MASK
    unpacked_zp = unpacked_zp[:, :, reverse_order]
    unpacked_zp = unpacked_zp.reshape(G, N)
    unpacked_zp = unpacked_zp.T
    unpacked_zp = unpacked_zp.reshape(N // PACK, PACK, G)
    new_qz = (unpacked_zp.to(torch.int32) << shifts[None, :, None]).sum(
        dim=1, dtype=torch.int32
    )
    return new_qw, new_qz


def unpack_chunked(qw, qz, chunk_rows=512):
    """分块解包：沿 K 维切块，逐块解包后拼接，数学上与原版等价。"""
    new_qw = unpack_qweight_chunked(qw, SIZE_BITS, chunk_rows)
    new_qz = unpack_qzeros(qz, SIZE_BITS)
    return new_qw, new_qz


def check_case(K, N_packed, G, label, device):
    torch.manual_seed(0)
    qw = torch.randint(0, 2**31 - 1, (K, N_packed), dtype=torch.int32, device=device)
    qz = torch.randint(0, 2**31 - 1, (G, N_packed), dtype=torch.int32, device=device)

    ref_w, ref_z = unpack_original(qw, qz)
    got_w, got_z = unpack_chunked(qw, qz)

    eq_w = torch.equal(ref_w, got_w)
    eq_z = torch.equal(ref_z, got_z)
    print(f"[{label}] K={K} N_packed={N_packed} G={G} "
          f"qweight_equal={eq_w} qzeros_equal={eq_z} shapes={tuple(ref_w.shape)}/{tuple(got_w.shape)}")
    return eq_w and eq_z


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    # Qwen2.5-7B 真实层尺寸（attention q_proj + 最大 MLP down_proj）
    cases = [
        (3584, 3584 // 8, 3584 // 128, "attn_q"),
        (18944, 3584 // 8, 18944 // 128, "mlp_down"),
        (3584, 18944 // 8, 3584 // 128, "mlp_gate"),
    ]
    all_ok = True
    for K, Np, G, label in cases:
        all_ok &= check_case(K, Np, G, label, device)

    # 峰值显存对比（仅 CUDA）
    if device == "cuda":
        K, Np, G = 18944, 3584 // 8, 18944 // 128
        qw = torch.randint(0, 2**31 - 1, (K, Np), dtype=torch.int32, device=device)
        qz = torch.randint(0, 2**31 - 1, (G, Np), dtype=torch.int32, device=device)
        torch.cuda.reset_peak_memory_stats()
        unpack_original(qw, qz)
        peak_orig = torch.cuda.max_memory_allocated() / 1e6
        torch.cuda.reset_peak_memory_stats()
        unpack_chunked(qw, qz)
        peak_chunk = torch.cuda.max_memory_allocated() / 1e6
        print(f"peak alloc MB: original={peak_orig:.1f} chunked={peak_chunk:.1f} "
              f"reduction={peak_orig/peak_chunk:.1f}x")

    if not all_ok:
        print("FAIL: chunked unpack differs from original")
        sys.exit(1)
    print("PASS: chunked unpack is numerically identical to original")


if __name__ == "__main__":
    main()
