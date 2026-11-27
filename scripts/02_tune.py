"""Bước 2 – Tinh chỉnh tham số GA & SA CHỈ trên tập TUNE (ngày 6-20 của trace).

Tiêu chí chọn: trung bình qua instance của (chờ TB của cấu hình / chờ TB của luật SAF) – càng nhỏ càng tốt.
Kết quả: results/runs/tune.csv, results/tables/tune_*.csv, configs/tuned.json
Tập TEST không được dùng ở bước này (tránh rò rỉ khi chọn tham số).
"""
from __future__ import annotations

import itertools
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
    tc = cfg["tuning"]
    insts = instances_of("tune")
    tasks = []
    for name in insts:
        tasks.append({"exp": "tune", "instance": name, "method": "SAF", "seed": 0, "keep_hist": False})
        for pop, pm in itertools.product(tc["ga_pop_size"], tc["ga_pm"]):
            for s in range(tc["seeds"]):
                tasks.append({"exp": "tune", "instance": name, "method": "GA", "seed": s, "budget": cfg["budget"],
                              "ga": {"pop_size": pop, "pm": pm}, "keep_hist": False})
        for T0, ins in itertools.product(tc["sa_T0"], tc["sa_insertion_frac"]):
            for s in range(tc["seeds"]):
                tasks.append({"exp": "tune", "instance": name, "method": "SA", "seed": s, "budget": cfg["budget"],
                              "sa": {"T0": T0, "insertion_frac": ins}, "keep_hist": False})
    print(f"Tuning: {len(insts)} instance, {len(tasks)} lần chạy")
    df, _ = run_tasks(tasks, workers=cfg["workers"], desc="tune")
    (RESULTS / "runs").mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / "runs" / "tune.csv", index=False)

    saf = df[df.method == "SAF"].set_index("instance")["avg_wait_h"]
    df = df[df.method != "SAF"].copy()
    df["ratio_vs_SAF"] = df["avg_wait_h"] / df["instance"].map(saf)
    tables = {}
    for meth, keys in (("GA", ["ga_pop_size", "ga_pm"]), ("SA", ["sa_T0", "sa_insertion_frac"])):
        sub = df[df.method == meth]
        per_inst = sub.groupby(keys + ["instance"])["ratio_vs_SAF"].mean().reset_index()
        tab = per_inst.groupby(keys)["ratio_vs_SAF"].agg(["mean", "std"]).reset_index()
        tab = tab.merge(sub.groupby(keys)["ratio_vs_SAF"].agg(seed_std="std").reset_index(), on=keys)
        tab = tab.merge(sub.groupby(keys)["runtime_s"].mean().rename("runtime_s").reset_index(), on=keys)
        tab = tab.sort_values("mean").reset_index(drop=True)
        tab.to_csv(RESULTS / "tables" / f"tune_{meth}.csv", index=False)
        tables[meth] = tab
        print(f"\n== {meth} (ratio chờ TB / SAF, nhỏ hơn là tốt hơn) ==")
        print(tab.round(4).to_string())

    best_ga = tables["GA"].iloc[0]
    best_sa = tables["SA"].iloc[0]
    tuned = {
        "GA": {"pop_size": int(best_ga["ga_pop_size"]), "pm": float(best_ga["ga_pm"])},
        "SA": {"T0": float(best_sa["sa_T0"]), "insertion_frac": float(best_sa["sa_insertion_frac"])},
        "_selected_on": "split=tune (ngày 6-20), tiêu chí = mean(chờ TB / chờ TB của SAF)",
    }
    (ROOT / "configs" / "tuned.json").write_text(json.dumps(tuned, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nCấu hình được chọn:", tuned)


if __name__ == "__main__":
    main()
