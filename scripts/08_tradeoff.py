"""Bước 8 – Trade-off HIỆU QUẢ (chờ TB) – CÔNG BẰNG (chờ tối đa) bằng phương pháp epsilon-constraint.

    min  W_avg(x)   s.t.  W_j(x) <= eps  với mọi j      (ràng buộc chống "bỏ đói" job lớn)

  - GA: xử lý ràng buộc bằng hàm phạt  f = W_avg + mu * mean(max(0, W_j - eps)), mu = 20.
  - CP-SAT: ràng buộc cứng (thu hẹp miền s_j <= r_j + eps) -> có thể chứng minh KHÔNG khả thi.
  - Điểm neo: CP-SAT min W_max (lịch công bằng nhất có thể) -> W*_max.
Lưới eps được NEO giữa hai đầu mút trên từng instance:
    eps(frac) = W*_max + frac * (W_max(SAF) - W*_max),   frac = 1.0 ... 0.0
nên mọi mức eps đều >= W*_max, tức đều khả thi (frac = 0 cho điểm "công bằng nhất, rồi hiệu quả nhất").
(Phiên bản cũ đặt eps = frac * W_max(SAF) nên 7/18 mức eps nhỏ hơn W*_max -> không khả thi, lãng phí điểm.)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gpusched.algorithms import evaluate_order, rule_order  # noqa: E402
from gpusched.experiment import run_tasks  # noqa: E402
from gpusched.instance import instances_of, load_instance  # noqa: E402
from gpusched.utils import RESULTS, env_info, save_json, setup_console  # noqa: E402


def main():
    setup_console()
    cfg = json.loads((ROOT / "configs" / "experiments.json").read_text(encoding="utf-8"))
    tuned = json.loads((ROOT / "configs" / "tuned.json").read_text(encoding="utf-8"))
    tc = cfg["tradeoff"]
    # chọn các instance mà SAF "bỏ đói" mạnh nhất (W_max lớn nhất) trong tập test
    cand = []
    for name in instances_of("test"):
        inst = load_instance(name)
        S, _ = evaluate_order(inst, rule_order(inst, "SAF"))
        cand.append((float((S - inst.r).max()), name))
    cand.sort(reverse=True)
    insts = [name for _, name in cand[: tc["n_instances"]]]
    print("Instance trade-off:", insts)

    # (1) điểm neo công bằng: CP-SAT cực tiểu chờ lớn nhất (chạy trước để đặt lưới eps)
    mm_tasks = [{"exp": "tradeoff", "instance": name, "method": "CPSAT", "seed": 0, "minimize": "max",
                 "time_limit": tc["cpsat_time_limit"], "workers": 8, "variant": "CPSAT-minmax", "hint": False}
                for name in insts]
    df0, _ = run_tasks(mm_tasks, workers=1, desc="tradeoff-minmax")
    wstar = {r.instance: int(round(r.max_wait_h * 3600)) for r in df0.itertuples()}
    print("W*_max (giờ):", {k: round(v / 3600, 3) for k, v in wstar.items()})

    meta_tasks, cp_tasks = [], []
    for name in insts:
        inst = load_instance(name)
        S, _ = evaluate_order(inst, rule_order(inst, "SAF"))
        wmax_saf = int((S - inst.r).max())
        for m in ["FIFO", "SJF", "SAF", "SAF-online"]:
            meta_tasks.append({"exp": "tradeoff", "instance": name, "method": m, "seed": 0, "keep_hist": False})
        for s in range(tc["seeds"]):
            meta_tasks.append({"exp": "tradeoff", "instance": name, "method": "GA", "seed": s,
                               "budget": cfg["budget"], "ga": tuned["GA"], "keep_hist": False,
                               "eps_frac": None})
        for frac in tc["eps_fracs"]:
            eps = int(round(wstar[name] + frac * max(0, wmax_saf - wstar[name])))
            for s in range(tc["seeds"]):
                meta_tasks.append({"exp": "tradeoff", "instance": name, "method": "GA", "seed": s,
                                   "budget": cfg["budget"], "ga": tuned["GA"], "keep_hist": False,
                                   "eps": eps, "mu": tc["mu"], "eps_frac": frac})
            cp_tasks.append({"exp": "tradeoff", "instance": name, "method": "CPSAT", "seed": 0, "eps": eps,
                             "eps_frac": frac, "time_limit": tc["cpsat_time_limit"], "workers": 8,
                             "variant": "CPSAT-eps"})
    df1, _ = run_tasks(meta_tasks, workers=cfg["workers"], desc="tradeoff-GA")
    df2, _ = run_tasks(cp_tasks, workers=1, desc="tradeoff-CPSAT")
    df = pd.concat([df1, df2, df0], ignore_index=True)
    df.to_csv(RESULTS / "runs" / "tradeoff.csv", index=False)
    save_json(env_info(), RESULTS / "logs" / "08_tradeoff_env.json")  # CP-SAT phụ thuộc phần cứng -> ghi lại máy chạy
    print(df.groupby(["instance", "method", "eps_frac"], dropna=False)[["avg_wait_h", "max_wait_h"]]
          .mean().round(3).to_string())
    print("Xong.")


if __name__ == "__main__":
    main()
