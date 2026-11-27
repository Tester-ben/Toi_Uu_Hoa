"""Bước 11 (tùy chọn) – Kiểm chứng ĐỘC LẬP rằng dữ liệu dùng trong đồ án là dữ liệu thật và được xử lý đúng.

Không dùng lại hàm nào của scripts/01_prepare_data.py: đọc thẳng hai bảng gốc của Alibaba và đối chiếu từng job của
40 instance (data/processed/instances/*.csv):
  1. SHA-256 của file tải về khớp giá trị công bố trong README chính thức của Alibaba.
  2. Mọi job_id (12 ký tự đầu của job_name) có trong pai_job_table và không bị trùng tiền tố.
  3. r_j = thời điểm nộp (job.start_time) trừ thời điểm nộp sớm nhất của cửa sổ.
  4. p_j = max(task.end_time) − min(task.start_time);  g_j = Σ inst_num × plan_gpu (đơn vị %).
  5. Job và mọi task đều 'Terminated'; mọi task GPU cùng một loại GPU, đúng pool của instance.
  6. Cửa sổ bắt đầu lúc 09:00 (UTC+8) và năng lực G >= job lớn nhất.

Cần dữ liệu gốc: python scripts/00_download_data.py  (và scripts/01_prepare_data.py để giải nén).
Chạy: python scripts/11_verify_data.py
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
EXT = RAW / "extracted"
PROC = ROOT / "data" / "processed"
# Giá trị công bố tại https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020 (mục Checksum)
OFFICIAL = {
    "pai_job_table.tar.gz": "5aad7f7caac501136d14ed6a48e40546f825d7b0617a3a4f337e2348fe0a6cb0",
    "pai_task_table.tar.gz": "cd1d6dc3215d2a8607ccf6b6dd952b5db776df86926c73259fea7c1499ac40e5",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    for name, digest in OFFICIAL.items():
        if not (RAW / name).exists():
            sys.exit(f"Thiếu {RAW / name}: chạy scripts/00_download_data.py rồi scripts/01_prepare_data.py trước.")
        ok = sha256(RAW / name) == digest
        print(f"[1] SHA-256 {name}: {'khớp' if ok else 'KHÔNG khớp'} giá trị công bố")
        if not ok:
            return 1
    jobs = pd.read_csv(EXT / "pai_job_table.csv", header=None,
                       names="job_name,inst_id,user,status,start_time,end_time".split(","))
    tasks = pd.read_csv(EXT / "pai_task_table.csv", header=None,
                        names="job_name,task_name,inst_num,status,start_time,end_time,plan_cpu,plan_mem,plan_gpu,"
                              "gpu_type".split(","))
    jobs["pre"] = jobs.job_name.str[:12]
    dup = int(jobs.pre.duplicated().sum())
    print(f"[2] {len(jobs):,} job gốc, {len(tasks):,} task gốc; tiền tố 12 ký tự bị trùng: {dup}")
    man = pd.read_csv(PROC / "instances_manifest.csv").set_index("name")
    bad, n_jobs = [], 0
    for f in sorted((PROC / "instances").glob("*.csv")):
        name = f.stem
        inst = pd.read_csv(f)
        m = jobs[jobs.pre.isin(inst.job_id)].set_index("pre")
        if len(m) != len(inst):
            bad.append((name, "job_id không có trong trace"))
            continue
        t = tasks[tasks.job_name.isin(m.job_name)].copy()
        t["gp"] = t.inst_num.fillna(0) * t.plan_gpu.fillna(0)
        agg = t.groupby("job_name").agg(s=("start_time", "min"), e=("end_time", "max"), g=("gp", "sum"),
                                        types=("gpu_type", lambda x: frozenset(x.dropna())),
                                        st=("status", lambda x: frozenset(x)))
        mm = m.join(agg, on="job_name").loc[inst.job_id]
        sub = mm.start_time.to_numpy()
        pool = name.split("_")[1]
        checks = {
            "r": np.array_equal(sub - sub.min(), inst.r.to_numpy()),
            "p": np.array_equal((mm.e - mm.s).astype(np.int64).to_numpy(), inst.p.to_numpy()),
            "g": np.array_equal(np.rint(mm.g.to_numpy()).astype(np.int64), inst.g.to_numpy()),
            "trạng thái": bool((mm.status == "Terminated").all() and all(x == {"Terminated"} for x in mm.st)),
            "loại GPU": all(x == {pool} for x in mm.types),
            "cửa sổ từ 09:00 UTC+8": (int((sub.min() + 8 * 3600) // 86400) == int(man.loc[name, "local_day"])
                                     and 9.0 <= ((sub.min() + 8 * 3600) % 86400) / 3600
                                     and abs(((sub.min() + 8 * 3600) % 86400) / 3600
                                             - float(man.loc[name, "start_local_hour"])) < 1e-2),
            "G >= g_max": int(man.loc[name, "cap_pct"]) >= int(inst.g.max()),
        }
        n_jobs += len(inst)
        for k, v in checks.items():
            if not v:
                bad.append((name, k))
    print(f"[3–6] Đã đối chiếu {n_jobs:,} job của {len(list((PROC / 'instances').glob('*.csv')))} instance với trace gốc: "
          f"{'KHÔNG có sai lệch' if not bad else f'{len(bad)} sai lệch'}")
    for b in bad:
        print("   SAI:", b)
    return 0 if not bad and dup == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
