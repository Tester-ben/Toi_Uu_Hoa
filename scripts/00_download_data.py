"""Bước 0 – Tải dữ liệu thật Alibaba PAI GPU Trace 2020 (2 bảng cần dùng, ~95 MB) + kiểm tra SHA-256.

Nguồn chính thức: https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020
Bỏ qua nếu file đã tồn tại và đúng checksum.
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BASE = "https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2020GPUTraces/"
HDR = "https://raw.githubusercontent.com/alibaba/clusterdata/master/cluster-trace-gpu-v2020/data/"
FILES = {
    "pai_job_table.tar.gz": (BASE, "5aad7f7caac501136d14ed6a48e40546f825d7b0617a3a4f337e2348fe0a6cb0"),
    "pai_task_table.tar.gz": (BASE, "cd1d6dc3215d2a8607ccf6b6dd952b5db776df86926c73259fea7c1499ac40e5"),
    "pai_job_table.header": (HDR, "3ac33aefab9a4d81338794fa145fe280594a379444961a9c639f00181c508567"),
    "pai_task_table.header": (HDR, "978bbaabfc8695874c605c01c144b2977f611ceca73aeb72189988cdfbfb0a9c"),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (base, digest) in FILES.items():
        path = RAW / name
        if path.exists() and sha256(path) == digest:
            print("OK (đã có):", name)
            continue
        print("Đang tải", base + name, "...", flush=True)
        urllib.request.urlretrieve(base + name, path)
        if sha256(path) != digest:
            sys.exit(f"Checksum KHÔNG khớp: {name}")
        print("OK:", name, f"{path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
