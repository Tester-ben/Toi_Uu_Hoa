"""Bước 3b – Baseline ONLINE tham lam cho mọi thí nghiệm (test, scale, T4/P100, robustness).

Vì sao cần bước này: các luật FIFO/SJF/SAF "+ backfill" ở bước 3 chạy qua bộ giải mã Serial SGS trên TOÀN BỘ
cửa sổ, tức là xếp hạng cả những job CHƯA ĐẾN và giữ chỗ GPU cho chúng (conservative backfilling offline).
Một bộ lập lịch thực tế chỉ xếp hạng các job ĐÃ ĐẾN. Bước này thêm phiên bản online của ba luật:

    tại mỗi thời điểm có job đến/kết thúc: duyệt các job đã đến theo thứ tự luật,
    chạy NGAY mọi job vừa với số GPU còn trống (backfill tham lam, không giữ chỗ).

(= parallel SGS chỉ trên các job đã đến -> lịch non-delay; xem core.online_list_schedule.)
Với thí nghiệm sai số dự báo, luật chỉ thấy p_hat để xếp ưu tiên nhưng job chạy với thời lượng thật,
nên đây là mô phỏng online đúng nghĩa. Các luật này tất định -> 1 lần chạy cho mỗi điều kiện
(riêng nhiễu: 1 lần cho mỗi seed của nhiễu, giống bước 6).

Kết quả: results/runs/online_baselines.csv (cột exp = main | scale | gen | noise | capacity),
được scripts/09_analysis.py gộp vào bảng/hình tương ứng.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gpusched.experiment import ONLINE, run_tasks  # noqa: E402
from gpusched.instance import instances_of  # noqa: E402
from gpusched.utils import RESULTS, setup_console  # noqa: E402

METHODS = sorted(ONLINE, key=["FIFO-online", "SJF-online", "SAF-online"].index)


def main():
    setup_console()
    cfg = json.loads((ROOT / "configs" / "experiments.json").read_text(encoding="utf-8"))
    rc = cfg["robustness"]
    tasks = []
    for exp, insts in [("main", instances_of("test")), ("scale", instances_of("scale")),
                       ("gen", instances_of("genT4") + instances_of("genP100"))]:
        for name in insts:
            for m in METHODS:
                tasks.append({"exp": exp, "instance": name, "method": m, "seed": 0})
    for name in instances_of("test"):
        for sigma in rc["sigmas"]:
            for s in range(rc["seeds"]):
                if sigma == 0 and s > 0:
                    continue  # không nhiễu -> tất định
                for m in METHODS:
                    tasks.append({"exp": "noise", "instance": name, "method": m, "seed": s, "sigma": sigma})
        for kappa in rc["kappas"]:
            for m in METHODS:
                tasks.append({"exp": "capacity", "instance": name, "method": m, "seed": 0, "kappa": kappa})
    print(f"Baseline online: {len(tasks)} lần chạy")
    df, _ = run_tasks(tasks, workers=cfg["workers"], desc="online")
    df = df.sort_values(["exp", "instance", "method", "seed"], kind="stable").reset_index(drop=True)
    df["run_id"] = range(len(df))
    assert bool(df["feasible"].all()), "Có lịch online không khả thi!"
    df.to_csv(RESULTS / "runs" / "online_baselines.csv", index=False)
    print(df.groupby(["exp", "method"]).avg_wait_h.mean().round(4).to_string())
    print("Xong.")


if __name__ == "__main__":
    main()
