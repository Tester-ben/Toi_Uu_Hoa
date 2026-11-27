"""Bước 7 – Ablation & độ nhạy theo ngân sách (tập TEST).

Ablation (bỏ từng thành phần để kiểm tra cơ chế):
  GA-full | GA-noseed (quần thể đầu ngẫu nhiên) | GA-nocx (chỉ đột biến) | GA-noelite (elite=0)
  SA-full | SA-noseed (bắt đầu ngẫu nhiên)      | HC (SA với T0=0 = leo đồi thuần)
Ngân sách: GA, SA với 2.500 ... 40.000 lần đánh giá -> trả lời "tăng gấp đôi budget thì sao?".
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
    insts = instances_of("test")
    ga, sa = tuned["GA"], tuned["SA"]
    variants = {
        "GA-full": ("GA", {"ga": ga}),
        "GA-noseed": ("GA", {"ga": {**ga, "seeding": False}}),
        "GA-nocx": ("GA", {"ga": {**ga, "crossover": False}}),
        "GA-noelite": ("GA", {"ga": {**ga, "elite": 0}}),
        "SA-full": ("SA", {"sa": sa}),
        "SA-noseed": ("SA", {"sa": {**sa, "seeding": False}}),
        "HC (T0=0)": ("SA", {"sa": {**sa, "T0": 0.0}}),
    }
    tasks = []
    for name in insts:
        for s in range(cfg["ablation"]["seeds"]):
            for vname, (m, extra) in variants.items():
                tasks.append({"exp": "ablation", "instance": name, "method": m, "variant": vname, "seed": s,
                              "budget": cfg["budget"], "log_every": cfg["log_every"], **extra})
            for B in cfg["budget_sensitivity"]["budgets"]:
                for m, extra in (("GA", {"ga": ga}), ("SA", {"sa": sa})):
                    tasks.append({"exp": "budget", "instance": name, "method": m, "seed": s, "budget": B,
                                  "keep_hist": False, **extra})
    print(f"Ablation + budget: {len(tasks)} lần chạy")
    df, hist = run_tasks(tasks, workers=cfg["workers"], desc="ablation")
    df.to_csv(RESULTS / "runs" / "ablation_budget.csv", index=False)
    hist.to_csv(RESULTS / "convergence" / "ablation_hist.csv.gz", index=False)
    print("Xong.")


if __name__ == "__main__":
    main()
