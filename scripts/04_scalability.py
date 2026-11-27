"""Bước 4 – Khả năng mở rộng: n = 25, 50, 100, 200, 400 job (3 cửa sổ thật mỗi kích thước).

Ngân sách metaheuristic cố định 20.000 lần đánh giá cho mọi n -> thấy rõ chi phí/đánh giá tăng theo n
và chất lượng ở cùng ngân sách. CP-SAT 60s cho biết khi nào solver còn chứng minh được tối ưu.
Phần "cpsat_long": CP-SAT chạy lâu (mặc định 300 s × 8 luồng) trên các instance nhỏ (n <= 50) để có thêm
nghiệm được CHỨNG MINH tối ưu và cận dưới chặt hơn -> đo khoảng cách thật của GA/SA tới tối ưu.
Chạy: python scripts/04_scalability.py [all | meta | cpsat | cpsat_long]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gpusched.experiment import run_tasks  # noqa: E402
from gpusched.instance import instances_of  # noqa: E402
from gpusched.utils import RESULTS, env_info, save_json, setup_console  # noqa: E402


def main():
    setup_console()
    cfg = json.loads((ROOT / "configs" / "experiments.json").read_text(encoding="utf-8"))
    tuned = json.loads((ROOT / "configs" / "tuned.json").read_text(encoding="utf-8"))
    sc = cfg["scalability"]
    insts = instances_of("scale")
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    if part in ("all", "meta"):
        tasks = []
        for name in insts:
            for m in ["FIFO", "SJF", "SAF"]:
                tasks.append({"exp": "scale", "instance": name, "method": m, "seed": 0})
            for s in range(sc["seeds"]):
                base = {"exp": "scale", "instance": name, "seed": s, "budget": cfg["budget"],
                        "log_every": cfg["log_every"]}
                tasks.append({**base, "method": "RS", "keep_hist": False})
                tasks.append({**base, "method": "GA", "ga": tuned["GA"]})
                tasks.append({**base, "method": "SA", "sa": tuned["SA"]})
        # chạy instance lớn trước để cân tải
        tasks.sort(key=lambda t: -int(t["instance"].split("_n")[1].split("_")[0]))
        df, hist = run_tasks(tasks, workers=cfg["workers"], desc="scale")
        df.to_csv(RESULTS / "runs" / "scale_meta.csv", index=False)
        hist.to_csv(RESULTS / "convergence" / "scale_hist.csv.gz", index=False)
    if part in ("all", "cpsat"):
        tasks = [{"exp": "scale", "instance": name, "method": "CPSAT", "seed": 0, "variant": "CPSAT-60s",
                  "time_limit": sc["cpsat_time_limit"], "workers": sc["cpsat_workers"]} for name in insts]
        df, _ = run_tasks(tasks, workers=1, desc="scale-cpsat")
        df.to_csv(RESULTS / "runs" / "scale_cpsat.csv", index=False)
    if part in ("all", "cpsat_long"):
        small = [nm for nm in insts if int(nm.split("_n")[1].split("_")[0]) <= sc["cpsat_long_max_n"]]
        tasks = [{"exp": "scale", "instance": name, "method": "CPSAT", "seed": 0, "variant": "CPSAT-long",
                  "time_limit": sc["cpsat_long_time_limit"], "workers": sc["cpsat_workers"]} for name in small]
        df, _ = run_tasks(tasks, workers=1, desc="scale-cpsat-long")
        df.to_csv(RESULTS / "runs" / "scale_cpsat_long.csv", index=False)
        save_json(env_info(), RESULTS / "logs" / "04_scalability_cpsat_long_env.json")
        print(df[["instance", "cp_status", "avg_wait_h", "cp_bound_wait_h", "runtime_s"]].to_string())
    print("Xong.")


if __name__ == "__main__":
    main()
