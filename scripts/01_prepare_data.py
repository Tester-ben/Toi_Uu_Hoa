"""Bước 1 – Chuẩn bị dữ liệu thật Alibaba PAI GPU Trace 2020.

Chức năng:
  1. Kiểm tra SHA-256 của file tải về (so với giá trị công bố trong README của Alibaba).
  2. Giải nén an toàn (chỉ lấy file .csv) nếu chưa giải nén.
  3. Làm sạch + gộp task -> job (vectorized), lưu data/processed/jobs_clean.csv.gz.
  4. Sinh các instance bài toán lập lịch (cửa sổ thời gian thật của trace) theo từng split:
     tune / test / scale / gen_T4 / gen_P100, lưu CSV + manifest.

Chạy:  python scripts/01_prepare_data.py            (mặc định dùng configs/data.json)
Tải dữ liệu (nếu chưa có):  python scripts/00_download_data.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gpusched.utils import setup_console  # noqa: E402

setup_console()

RAW = ROOT / "data" / "raw"
EXTRACTED = RAW / "extracted"
PROCESSED = ROOT / "data" / "processed"
INST_DIR = PROCESSED / "instances"

# SHA-256 công bố trong README chính thức (alibaba/clusterdata, cluster-trace-gpu-v2020)
SHA256 = {
    "pai_job_table.tar.gz": "5aad7f7caac501136d14ed6a48e40546f825d7b0617a3a4f337e2348fe0a6cb0",
    "pai_task_table.tar.gz": "cd1d6dc3215d2a8607ccf6b6dd952b5db776df86926c73259fea7c1499ac40e5",
    "pai_job_table.csv": "379ecb3becaba347f44a53bf7eb53e54b185221b2a0338a3f828828d269ba96c",
    "pai_task_table.csv": "6954802b457305f8a9e480ef97c40060baee59649fd3adc62c5a1e048aa058de",
}
JOB_COLS = "job_name,inst_id,user,status,start_time,end_time".split(",")
TASK_COLS = "job_name,task_name,inst_num,status,start_time,end_time,plan_cpu,plan_mem,plan_gpu,gpu_type".split(",")
UTC8 = 8 * 3600  # README: thời gian giữ nguyên giờ-trong-ngày theo UTC+8


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_and_extract() -> dict:
    report = {}
    for name in ["pai_job_table.tar.gz", "pai_task_table.tar.gz"]:
        path = RAW / name
        if not path.exists():
            raise FileNotFoundError(f"Thiếu {path}. Chạy scripts/00_download_data.py trước.")
        ok = sha256(path) == SHA256[name]
        report[name] = ok
        if not ok:
            raise ValueError(f"Checksum sai: {name}")
    EXTRACTED.mkdir(parents=True, exist_ok=True)
    for name in ["pai_job_table", "pai_task_table"]:
        csv = EXTRACTED / f"{name}.csv"
        if not csv.exists():
            with tarfile.open(RAW / f"{name}.tar.gz") as t:
                members = [m for m in t.getmembers()
                           if m.isfile() and m.name == f"{name}.csv"]
                t.extractall(EXTRACTED, members=members, filter="data")
        report[csv.name] = sha256(csv) == SHA256[csv.name]
        if not report[csv.name]:
            raise ValueError(f"Checksum sai sau giải nén: {csv.name}")
    return report


def clean_jobs() -> tuple[pd.DataFrame, dict]:
    jobs = pd.read_csv(EXTRACTED / "pai_job_table.csv", header=None, names=JOB_COLS)
    tasks = pd.read_csv(EXTRACTED / "pai_task_table.csv", header=None, names=TASK_COLS)
    funnel = {"jobs_raw": int(len(jobs)), "tasks_raw": int(len(tasks))}

    tasks["plan_gpu"] = tasks["plan_gpu"].fillna(0.0)
    tasks["gpu_pct"] = tasks["inst_num"].fillna(0.0) * tasks["plan_gpu"]
    tasks["is_term"] = (tasks["status"] == "Terminated").astype(np.int8)
    # mã hóa gpu_type để đếm số loại GPU khác nhau trong 1 job (vectorized)
    tasks["gpu_type"] = tasks["gpu_type"].astype("category")
    g = tasks.groupby("job_name", sort=False)
    agg = pd.DataFrame({
        "n_tasks": g.size(),
        "all_term": g["is_term"].min(),
        "gpu_pct": g["gpu_pct"].sum(),
        "t_start": g["start_time"].min(),
        "t_end": g["end_time"].max(),
        "n_types": g["gpu_type"].nunique(),
        "gpu_type": g["gpu_type"].first(),
    })
    df = agg.join(jobs.set_index("job_name")[["user", "status", "start_time"]], how="inner")
    df = df.rename(columns={"start_time": "submit"})
    funnel["jobs_with_tasks"] = int(len(df))

    df = df[df["status"] == "Terminated"]
    funnel["job_status_terminated"] = int(len(df))
    df = df[df["all_term"] == 1]
    funnel["all_tasks_terminated"] = int(len(df))
    df = df[df["gpu_pct"] > 0]
    funnel["gpu_jobs"] = int(len(df))
    df = df.dropna(subset=["t_start", "t_end", "submit"])
    df = df[(df["t_end"] > df["t_start"]) & (df["n_types"] == 1)]
    funnel["valid_time_single_gputype"] = int(len(df))

    out = pd.DataFrame({
        "job_id": df.index.str[:12],
        "user": df["user"].astype(str).str[:8],
        "gpu_type": df["gpu_type"].astype(str),
        "submit": df["submit"].astype(np.int64),
        "t_start": df["t_start"].astype(np.int64),
        "t_end": df["t_end"].astype(np.int64),
        "duration_s": (df["t_end"] - df["t_start"]).astype(np.int64),
        "gpu_pct": np.rint(df["gpu_pct"]).astype(np.int64),
        "n_tasks": df["n_tasks"].astype(np.int64),
    }).sort_values(["submit", "job_id"]).reset_index(drop=True)
    local = out["submit"] + UTC8
    out["local_day"] = (local // 86400).astype(np.int64)
    out["local_hour"] = ((local % 86400) / 3600.0).round(3)
    funnel["final_jobs"] = int(len(out))
    return out, funnel


def peak_usage_infinite(r: np.ndarray, p: np.ndarray, g: np.ndarray) -> int:
    """Mức dùng GPU đỉnh nếu mọi job chạy ngay khi đến (cụm vô hạn)."""
    times = np.concatenate([r, r + p])
    delta = np.concatenate([g, -g])
    order = np.lexsort((delta, times))
    return int(np.cumsum(delta[order]).max())


def build_instance(pool: pd.DataFrame, t0: int, n: int, kappa: float, max_g: int):
    sel = pool[(pool["submit"] >= t0) & (pool["gpu_pct"] <= max_g)].head(n)
    if len(sel) < n:
        return None
    r = (sel["submit"].to_numpy() - sel["submit"].to_numpy().min()).astype(np.int64)
    p = sel["duration_s"].to_numpy().astype(np.int64)
    g = sel["gpu_pct"].to_numpy().astype(np.int64)
    u_peak = peak_usage_infinite(r, p, g)
    # năng lực cụm = kappa * nhu cầu đỉnh, làm tròn lên bội số 1 GPU (=100 đơn vị), >= job lớn nhất
    cap = int(max(g.max(), 100 * np.ceil(kappa * u_peak / 100.0)))
    inst = pd.DataFrame({"job_id": sel["job_id"].to_numpy(), "r": r, "p": p, "g": g,
                         "user": sel["user"].to_numpy()})
    meta = {
        "t0_trace": int(sel["submit"].min()),
        "local_day": int(sel["local_day"].iloc[0]),
        "start_local_hour": float(sel["local_hour"].iloc[0]),
        "arrival_span_h": round(float(r.max()) / 3600, 3),
        "n": int(n),
        "kappa": kappa,
        "u_peak_pct": u_peak,
        "cap_pct": cap,
        "cap_gpus": cap / 100,
        "sum_gpu_hours": round(float((g * p).sum()) / 100 / 3600, 2),
        "median_p_s": float(np.median(p)),
        "max_g_pct": int(g.max()),
    }
    return inst, meta


def main():
    cfg = json.loads((ROOT / "configs" / "data.json").read_text(encoding="utf-8"))
    print("[1] Kiểm tra checksum & giải nén ...")
    checks = verify_and_extract()
    print("    ", checks)
    clean_path = PROCESSED / "jobs_clean.csv.gz"
    PROCESSED.mkdir(parents=True, exist_ok=True)
    if clean_path.exists() and not cfg.get("force_reclean", False):
        print("[2] Dùng lại", clean_path)
        jobs = pd.read_csv(clean_path)
        funnel = json.loads((PROCESSED / "data_summary.json").read_text(encoding="utf-8"))["funnel"]
    else:
        print("[2] Làm sạch & gộp task -> job (mất vài phút) ...")
        jobs, funnel = clean_jobs()
        jobs.to_csv(clean_path, index=False)
    print("    funnel:", funnel)

    rng = np.random.default_rng(cfg["seed"])
    INST_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    days_all = sorted(jobs["local_day"].unique())
    d0 = days_all[0]
    for split in cfg["splits"]:
        pool = jobs[jobs["gpu_type"] == split["gpu_type"]]
        lo, hi = split["day_range"]
        cand_days = [d for d in days_all if lo <= d - d0 <= hi]
        days = sorted(rng.choice(cand_days, size=split["n_instances"], replace=False).tolist())
        for n in split["n_jobs"]:
            for k, day in enumerate(days):
                t0 = int(day * 86400 + split["start_hour"] * 3600 - UTC8)
                res = build_instance(pool, t0, n, split["kappa"], split["max_g_pct"])
                if res is None:
                    print("   bỏ qua (không đủ job)", split["name"], day)
                    continue
                inst, meta = res
                name = f"{split['name']}_{split['gpu_type']}_n{n}_d{day - d0:02d}"
                inst.to_csv(INST_DIR / f"{name}.csv", index=False)
                manifest.append({"name": name, "split": split["name"], "gpu_type": split["gpu_type"],
                                 "trace_day": int(day - d0), **meta})
    man = pd.DataFrame(manifest)
    man.to_csv(PROCESSED / "instances_manifest.csv", index=False)
    print(man.groupby("split").size())
    print(man[["name", "n", "cap_gpus", "u_peak_pct", "arrival_span_h", "sum_gpu_hours"]].to_string())

    summary = {
        "source": "Alibaba PAI GPU cluster trace v2020 (cluster-trace-gpu-v2020)",
        "url": "https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020",
        "paper": "Weng et al., MLaaS in the Wild, NSDI'22",
        "checksums_ok": checks,
        "funnel": funnel,
        "by_gpu_type": jobs.groupby("gpu_type").agg(
            n_jobs=("job_id", "size"), median_duration_s=("duration_s", "median"),
            mean_gpus=("gpu_pct", lambda s: float(s.mean()) / 100),
            multi_gpu_frac=("gpu_pct", lambda s: float((s > 100).mean()))).round(4).to_dict(orient="index"),
        "trace_days": int(len(days_all)),
    }
    (PROCESSED / "data_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Xong. Manifest:", PROCESSED / "instances_manifest.csv")


if __name__ == "__main__":
    main()
