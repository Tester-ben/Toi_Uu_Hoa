"""Bước 5 – Tổng quát hóa: cùng quy trình, cùng tham số đã tinh chỉnh (trên V100) áp dụng cho
pool GPU khác của trace: T4 (job suy luận/ngắn, chia sẻ GPU) và P100 (job lớn). Không tinh chỉnh lại.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gpusched.experiment import run_tasks  # noqa: E402
from gpusched.instance import instances_of  # noqa: E402
from gpusched.utils import RESULTS, setup_console  # noqa: E402


def main():
    setup_console()
    cfg = json.loads((ROOT / "configs" / "experiments.json").read_text(encoding="utf-8"))
    tuned = json.loads((ROOT / "configs" / "tuned.json").read_text(encoding="utf-8"))
    gc = cfg["generalization"]
    insts = instances_of("genT4") + instances_of("genP100")
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    if part in ("all", "meta"):
        tasks = []
        for name in insts:
            for m in ["FIFO-strict", "FIFO", "SJF", "SAF"]:
                tasks.append({"exp": "gen", "instance": name, "method": m, "seed": 0})
            for s in range(gc["seeds"]):
                base = {"exp": "gen", "instance": name, "seed": s, "budget": cfg["budget"],
                        "log_every": cfg["log_every"]}
                tasks.append({**base, "method": "RS", "keep_hist": False})
                tasks.append({**base, "method": "GA", "ga": tuned["GA"]})
                tasks.append({**base, "method": "SA", "sa": tuned["SA"]})
        df, hist = run_tasks(tasks, workers=cfg["workers"], desc="gen")
        df.to_csv(RESULTS / "runs" / "gen_meta.csv", index=False)
        hist.to_csv(RESULTS / "convergence" / "gen_hist.csv.gz", index=False)
    if part in ("all", "cpsat"):
        tasks = [{"exp": "gen", "instance": name, "method": "CPSAT", "seed": 0, "variant": "CPSAT-60s",
                  "time_limit": gc["cpsat_time_limit"], "workers": gc["cpsat_workers"]} for name in insts]
        df, _ = run_tasks(tasks, workers=1, desc="gen-cpsat")
        df.to_csv(RESULTS / "runs" / "gen_cpsat.csv", index=False)
    print("Xong.")


if __name__ == "__main__":
    main()
