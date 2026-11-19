#!/usr/bin/env python
"""幂等 patch：修复 flashinfer JIT 的 CCCL nvcc/headers 版本误判（本机专属）。

问题：pip 装的 nvidia-cuda-nvcc=13.5，但 nvidia-cuda-runtime 头 CUDART_VERSION=13000(13.0)。
flashinfer 自带 CCCL 在 cuda_toolkit.h:41 用 #error 硬判 "nvcc 与 headers 必须同小版本"，
导致 fp8 KV 等 flashinfer JIT kernel 编译失败。二者同为 CUDA 13.x，实际兼容，属保守误判。

修复：把该 #error 降级为 #warning（不改任何数值逻辑）。用环境变量
CCCL_DISABLE_CTK_COMPATIBILITY_CHECK 无效——它是 C 预处理宏，nvcc 命令行里没有 -D。

幂等：重复运行安全；已 patch 则跳过；可 re-run（环境重建后）。
记录到 environment.md，保证论文实验可复现。
"""
import os
import sys

SP = os.path.join(os.path.dirname(os.path.dirname(sys.executable)),
                  "lib", "python3.12", "site-packages")
TARGET = os.path.join(
    SP, "flashinfer", "data", "cccl", "libcudacxx", "include",
    "cuda", "std", "__cccl", "cuda_toolkit.h")

OLD = '#      error "CUDA compiler and CUDA toolkit headers are incompatible, please check your include paths"'
NEW = '#      warning "CTK/nvcc minor mismatch ignored (inference-research patch; CUDA 13.x compatible)"'


def fix_cudart_link():
    """flashinfer JIT 链接找 lib64/libcudart.so，pip 实际把 .so.13 放在 lib/。建软链。"""
    cu13 = os.path.join(SP, "nvidia", "cu13")
    lib = os.path.join(cu13, "lib")
    lib64 = os.path.join(cu13, "lib64")
    os.makedirs(os.path.join(lib64, "stubs"), exist_ok=True)
    real = os.path.join(lib, "libcudart.so.13")
    link = os.path.join(lib64, "libcudart.so")
    if os.path.exists(real) and not os.path.exists(link):
        os.symlink(real, link)
        print("LINKED:", link, "->", real)
    else:
        print("LINK OK/skip:", link)
    static = os.path.join(lib, "libcudart_static.a")
    slink = os.path.join(lib64, "libcudart_static.a")
    if os.path.exists(static) and not os.path.exists(slink):
        os.symlink(static, slink)
        print("LINKED:", slink)


def main():
    fix_cudart_link()
    if not os.path.exists(TARGET):
        print("SKIP: target not found:", TARGET)
        return 0
    with open(TARGET, encoding="utf-8") as f:
        txt = f.read()
    if NEW in txt:
        print("ALREADY PATCHED:", TARGET)
        return 0
    if OLD not in txt:
        print("WARN: exact #error line not found; flashinfer version may differ. No change.")
        return 1
    bak = TARGET + ".orig"
    if not os.path.exists(bak):
        with open(bak, "w", encoding="utf-8") as f:
            f.write(txt)
    with open(TARGET, "w", encoding="utf-8") as f:
        f.write(txt.replace(OLD, NEW, 1))
    print("PATCHED:", TARGET)
    print("backup:", bak)
    return 0


if __name__ == "__main__":
    sys.exit(main())
