"""Bước 3 – Thực nghiệm CHÍNH trên tập TEST (10 cửa sổ thật, ngày 21-67, pool V100, n=100).

Phương pháp:
  Baseline tất định : FIFO-strict (không backfill), FIFO (+backfill), SJF, SAF (+backfill)
  Metaheuristic     : RS, GA, SA  – cùng ngân sách 20.000 lần đánh giá, 20 seed
  Solver chính xác  : CP-SAT 60s (8 luồng, gợi ý = SAF)  và  CP-SAT "cùng thời gian" (1 luồng,
                      time limit = thời gian chạy trung vị của GA trên instance đó)
Kết quả: results/runs/main.csv, results/convergence/main_hist.csv.gz, main_cpsat_progress.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gpusched.experiment import run_tasks  # noqa: E402
from gpusched.instance import instances_of  # noqa: E402
from gpusched.utils import RESULTS, env_info, save_json, setup_console  # noqa: E402


def main():
    setup_console()
    cfg = json.loads((ROOT / "configs" / "experiments.json").read_text(encoding="utf-8"))
    tuned = json.loads((ROOT / "configs" / "tuned.json").read_text(encoding="utf-8"))
    mc = cfg["main"]
    insts = instances_of("test")
    only = sys.argv[1] if len(sys.argv) > 1 else "all"

    if only in ("all", "meta"):
        tasks = []
        for name in insts:
            for m in ["FIFO-strict", "FIFO", "SJF", "SAF"]:
                tasks.append({"exp": "main", "instance": name, "method": m, "seed": 0})
            for s in range(mc["seeds"]):
                base = {"exp": "main", "instance": name, "seed": s, "budget": cfg["budget"],
                        "log_every": cfg["log_every"]}
                tasks.append({**base, "method": "RS"})
                tasks.append({**base, "method": "GA", "ga": tuned["GA"]})
                tasks.append({**base, "method": "SA", "sa": tuned["SA"]})
        print(f"Main (meta): {len(tasks)} lần chạy")
        df, hist = run_tasks(tasks, workers=cfg["workers"], desc="main")
        df.to_csv(RESULTS / "runs" / "main_meta.csv", index=False)
        hist.to_csv(RESULTS / "convergence" / "main_hist.csv.gz", index=False)

    if only in ("all", "cpsat"):
        meta = pd.read_csv(RESULTS / "runs" / "main_meta.csv")
        ga_time = meta[meta.method == "GA"].groupby("instance")["runtime_s"].median()
        tasks = []
        for name in insts:
            tasks.append({"exp": "main", "instance": name, "method": "CPSAT", "seed": 0,
                          "time_limit": mc["cpsat_time_limit"], "workers": mc["cpsat_workers"],
                          "variant": "CPSAT-60s", "log_progress": True})
            tasks.append({"exp": "main", "instance": name, "method": "CPSAT", "seed": 0,
                          "time_limit": round(float(ga_time[name]), 3), "workers": 1,
                          "variant": "CPSAT-eqtime", "log_progress": False})
        print(f"Main (CP-SAT): {len(tasks)} lần chạy (tuần tự để đo thời gian công bằng)")
        df, _ = run_tasks(tasks, workers=1, desc="cpsat")
        prog = []
        for _, r in df.iterrows():
            if isinstance(r.get("cp_progress"), list):
                for t, o, b in r["cp_progress"]:
                    prog.append({"instance": r["instance"], "variant": r["variant"], "t_s": t,
                                 "obj_wait_h": o / 3600, "bound_wait_h": b / 3600})
        pd.DataFrame(prog).to_csv(RESULTS / "convergence" / "main_cpsat_progress.csv", index=False)
        df.drop(columns=["cp_progress"], errors="ignore").to_csv(RESULTS / "runs" / "main_cpsat.csv", index=False)

    save_json(env_info(), RESULTS / "logs" / "environment.json")
    print("Xong.")


if __name__ == "__main__":
    main()
