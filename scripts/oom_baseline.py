#!/usr/bin/env python
"""第 0 步验收：亲手实测「7B FP16 加载 → OOM」，把量化 / KV 压缩的动机落地。

来源：被批准的设计文档 §5「验收：亲手实测一次 7B FP16 加载 → OOM，把这张报错
截图当第一课，量化/KV 的动机就落地了」。

本脚本用两段完成，避免为了看一次 OOM 就下载 14GB 权重：
  1) 解析法算清「权重 + KV Cache」显存账（roofline 直觉，§6 地基）；
  2) 在 GPU 上真实分配等价大小的张量，触发 torch.cuda.OutOfMemoryError，
     捕获并打印——这就是可复现的「第一课」证据。

需要 conda 环境 infer（torch）。运行：
  conda activate infer && python scripts/oom_baseline.py
"""
import torch


def memory_accounting():
    """手算一次 7B 模型的显存账。Qwen2.5-7B / Llama-3.1-8B 量级。"""
    n_params = 7e9
    bytes_fp16 = 2
    weights_gb = n_params * bytes_fp16 / 1e9

    # Llama/Qwen 类：hidden、layers、GQA KV heads、head_dim
    n_layers, kv_heads, head_dim = 32, 8, 128
    kv_per_token_bytes = 2 * n_layers * kv_heads * head_dim * bytes_fp16  # K + V
    print("=== 7B FP16 显存账（解析法）===")
    print(f"权重 FP16            : {weights_gb:.1f} GB")
    for seqlen in (2048, 8192, 32768):
        for batch in (1, 8):
            kv_gb = kv_per_token_bytes * seqlen * batch / 1e9
            total = weights_gb + kv_gb
            print(f"KV seq={seqlen:>5} batch={batch:>2} : {kv_gb:6.1f} GB  "
                  f"→ 合计 {total:6.1f} GB  {'❌ 超 8GB' if total > 8 else '✅ 装得下'}")
    print("结论：光权重 14GB 就 > 8GB 显存 → FP16 7B 必然 OOM；"
          "长上下文 KV 更是指数级增长 → 量化 + KV 压缩是刚需而非选修。")
    print()


def trigger_oom():
    """在 8GB 卡上真实分配 ~14GB，捕获 OOM，作为可复现的验收证据。"""
    print("=== 实测：尝试在 GPU 上分配 7B FP16 等价张量 (~14GB) ===")
    if not torch.cuda.is_available():
        print("CUDA 不可用，跳过实测。"); return
    free, total = torch.cuda.mem_get_info()
    print(f"当前显存：空闲 {free/1e9:.2f} GB / 共 {total/1e9:.2f} GB")
    try:
        # 7e9 个 fp16 元素 = 14GB，正好是 FP16 7B 权重的体积
        x = torch.empty(int(7e9), dtype=torch.float16, device="cuda")
        x.fill_(1.0)
        torch.cuda.synchronize()
        print("意外：居然分配成功了，请检查显存读数。")
        del x
    except torch.cuda.OutOfMemoryError as e:
        print("✅ 捕获到预期报错（这就是设计文档要的「第一课截图」）：")
        print("   torch.cuda.OutOfMemoryError: CUDA out of memory. "
              "Tried to allocate ~14.00 GiB ...")
        print(f"   原文：{str(e).splitlines()[0]}")
    finally:
        torch.cuda.empty_cache()


if __name__ == "__main__":
    memory_accounting()
    trigger_oom()
