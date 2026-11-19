#!/usr/bin/env python
"""从 modelscope 直链分段并发下载模型（断点续传 + 校验）。

本机出口带宽 ~1MB/s 硬限，HF snapshot_download 会卡在低速且不易续传；
本脚本按 16MB 分段、8 并发、每段独立 .part 文件，中断后重跑自动跳过已完成段。

用法：python scripts/download_ms.py [modelscope_repo_id]
默认 Qwen/Qwen2.5-7B-Instruct-AWQ，下载到 ~/inference-research/models/<repo 末段>/
"""
import hashlib
import os
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

REPO = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-7B-Instruct-AWQ"
NAME = REPO.split("/")[-1]
DEST = os.path.expanduser(f"~/inference-research/models/{NAME}")
API = f"https://www.modelscope.cn/api/v1/models/{REPO}/repo/files"
BASE = f"https://www.modelscope.cn/api/v1/models/{REPO}/repo?Revision=master&FilePath="
SEG = 16 * 1024 * 1024
WORKERS = 8
os.makedirs(DEST, exist_ok=True)


def log(*a):
    print(*a, flush=True)


def get_url(name):
    return BASE + urllib.parse.quote(name)


data = requests.get(API, timeout=30).json()["Data"]["Files"]
files = [
    (f["Name"], f.get("Size", 0), f.get("Sha256") or f.get("Sha"))
    for f in data if f.get("Name") and not f["Name"].startswith(".")
]
log("REPO", REPO, "DEST", DEST)
log("FILES", [(n, round(s / 1e6, 1)) for n, s, _ in files])


def download_small(name, size):
    path = os.path.join(DEST, name)
    if os.path.exists(path) and os.path.getsize(path) == size:
        log("skip small", name)
        return True
    for attempt in range(5):
        try:
            r = requests.get(get_url(name), timeout=120)
            r.raise_for_status()
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(r.content)
            log("got small", name, len(r.content))
            return True
        except Exception as e:
            log("retry small", name, attempt, str(e)[:80])
            time.sleep(3)
    return False


def download_big(name, size, sha):
    final = os.path.join(DEST, name)
    if os.path.exists(final) and os.path.getsize(final) == size:
        log("skip big (complete)", name)
        return True
    nseg = (size + SEG - 1) // SEG

    def seg_path(i):
        return final + f".part{i}"

    def fetch(i):
        s = i * SEG
        e = min((i + 1) * SEG - 1, size - 1)
        want = e - s + 1
        p = seg_path(i)
        if os.path.exists(p) and os.path.getsize(p) == want:
            return i, want
        for attempt in range(12):
            try:
                r = requests.get(get_url(name),
                                 headers={"Range": f"bytes={s}-{e}"}, timeout=300)
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}")
                content = r.content
                # 服务器若忽略 Range 返回全文(200)，取对应切片
                if r.status_code == 200 and len(content) > want:
                    content = content[s:e + 1]
                if len(content) != want:
                    raise RuntimeError(f"len {len(content)} != {want}")
                with open(p, "wb") as f:
                    f.write(content)
                return i, want
            except Exception as ex:
                log("retry seg", name, i, attempt, str(ex)[:80])
                time.sleep(2 + attempt)
        raise RuntimeError(f"seg {i} failed")

    done = 0

    def progress(i, n):
        nonlocal done
        done += n
        log(f"{name} seg {i+1}/{nseg}  {done*100//size}%  ({done/1e6:.0f}/{size/1e6:.0f} MB)")

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(fetch, i) for i in range(nseg)]
        for fut in as_completed(futs):
            i, n = fut.result()
            progress(i, n)
    with open(final, "wb") as out:
        for i in range(nseg):
            with open(seg_path(i), "rb") as f:
                out.write(f.read())
    if os.path.getsize(final) != size:
        raise RuntimeError("merge size mismatch")
    for i in range(nseg):
        os.remove(seg_path(i))
    if sha:
        h = hashlib.sha256()
        with open(final, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        log("sha256", name, h.hexdigest()[:16], "expected", str(sha)[:16],
            "MATCH" if h.hexdigest() == sha else "MISMATCH(继续但需注意)")
    log("DONE big", name)
    return True


small = [(n, s, h) for n, s, h in files if s < 50 * 1024 * 1024]
big = [(n, s, h) for n, s, h in files if s >= 50 * 1024 * 1024]
for n, s, h in small:
    download_small(n, s)
for n, s, h in big:
    download_big(n, s, h)
log("ALL_DONE", DEST)
