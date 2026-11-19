#!/usr/bin/env python
"""下载守卫：等 AWQ 下完 → 校验权重 → 自动跑 7B 最小冒烟。

由 systemd-run --user 托管（transient unit），不受 harness 会话清理影响。
完成判定用「大文件是否合并落盘」这一可靠信号，不依赖日志 marker（日志走 journal）。
纯判定逻辑可单测。
"""
import os
import sys
import time

MODEL_DIR = os.path.expanduser("~/inference-research/models/Qwen2.5-7B-Instruct-AWQ")
# modelscope 报告的大小（MB，1e6）
EXPECTED = {
    "model-00001-of-00002.safetensors": 3996.4 * 1e6,
    "model-00002-of-00002.safetensors": 1574.4 * 1e6,
}
SIZE_TOL = 20 * 1024 * 1024  # 20MB 容差


def parse_download_state(log_text):
    """兼容旧接口：从日志文本判定状态（以 ALL_DONE 为准）。"""
    return "done" if "ALL_DONE" in log_text else "downloading"


def verify_files(model_dir, expected_sizes, tol=SIZE_TOL):
    """校验必需大文件存在且大小接近预期。返回 (ok, msg)。"""
    for name, want in expected_sizes.items():
        p = os.path.join(model_dir, name)
        if not os.path.exists(p):
            return False, f"missing {name}"
        got = os.path.getsize(p)
        if abs(got - want) > tol:
            return False, f"size mismatch {name}: {got:.0f} vs {want:.0f}"
    return True, "ok"


def wait_loop(timeout_s=10800, poll=30):
    """等两个大 safetensors 合并落盘且校验通过。返回 True/False。"""
    t0 = time.time()
    last_report = 0
    while time.time() - t0 < timeout_s:
        ok, msg = verify_files(MODEL_DIR, EXPECTED)
        if ok:
            # 再稳 2 秒确认无写入
            time.sleep(2)
            ok2, _ = verify_files(MODEL_DIR, EXPECTED)
            if ok2:
                print("DOWNLOAD_VERIFIED", MODEL_DIR, flush=True)
                return True
        if time.time() - last_report > 120:
            n_part = 0
            try:
                n_part = len([f for f in os.listdir(MODEL_DIR) if ".part" in f])
            except FileNotFoundError:
                pass
            print(f"waiting... {msg}; parts={n_part}", flush=True)
            last_report = time.time()
        time.sleep(poll)
    print("WAIT_TIMEOUT", flush=True)
    return False


def run_smoke():
    """下载校验后自动跑 7B 最小冒烟（保守显存，seqlen 2048, batch 1）。"""
    import subprocess
    home = os.path.expanduser("~")
    py = os.path.join(home, "miniconda3/envs/infer/bin/python")
    env = os.environ.copy()
    env["TMPDIR"] = os.path.join(home, ".pip-tmp")
    env["HF_HOME"] = os.path.join(home, "inference-research/.hf")
    env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    env["PYTHONPATH"] = os.path.join(home, "inference-research/scripts")
    cmd = [
        py, "-u", os.path.join(home, "inference-research/scripts/benchmark.py"),
        "--model", MODEL_DIR,
        "--seqlen", "2048", "--batch", "1", "--max-tokens", "16",
        "--repeat", "1", "--warmup", "0", "--dtype", "float16",
        "--kv-cache-dtype", "float16",
        # 152k 词表模型在 8GB 卡：profile logits 峰值 = batched_tokens×vocab×2，
        # 默认 2048 达 592MB 会 OOM；512 降到 148MB。util 0.82 稳定越过启动检查。
        "--max-num-batched-tokens", "512",
        "--gpu-memory-utilization", "0.82", "--enforce-eager",
        "--out", os.path.join(home, "inference-research/runs/qwen7b_first_smoke.json"),
    ]
    print("RUN_SMOKE:", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, env=env, cwd=os.path.join(home, "inference-research"))
    print("SMOKE_EXIT", p.returncode, flush=True)
    return p.returncode


def main():
    print("WAIT_AND_SMOKE start", flush=True)
    if wait_loop():
        rc = run_smoke()
        print("PIPELINE_DONE smoke_exit=", rc, flush=True)
        sys.exit(0 if rc == 0 else 1)
    else:
        print("PIPELINE_ABORT download not verified", flush=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
