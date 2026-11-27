"""Bước 10 – Đo thời gian CHẠY TUẦN TỰ (1 tiến trình, máy rảnh) để báo cáo runtime công bằng.

  - Chi phí 1 lần giải mã SGS (micro-giây) theo n.
  - Thời gian 1 lần chạy GA / SA / RS (20.000 đánh giá) theo n (3 lần lặp, lấy trung vị).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gpusched.algorithms import (GAConfig, SAConfig, rule_order, run_ga,  # noqa: E402
                                 run_random_search, run_sa)
from gpusched.core import objective  # noqa: E402
from gpusched.experiment import warmup  # noqa: E402
from gpusched.instance import instances_of, load_instance  # noqa: E402
from gpusched.utils import RESULTS, env_info, setup_console  # noqa: E402


def main():
    setup_console()
    cfg = json.loads((ROOT / "configs" / "experiments.json").read_text(encoding="utf-8"))
    tuned = json.loads((ROOT / "configs" / "tuned.json").read_text(encoding="utf-8"))
    warmup()
    # làm nóng chính hàm objective được gọi trực tiếp (nạp cache JIT) để không tính vào phép đo
    _w = load_instance(instances_of("scale", 25)[0])
    for _ in range(50):
        objective(rule_order(_w, "SAF"), _w.r, _w.p, _w.g, _w.cap, False, -1.0, 0.0)
    rows = []
    for n in [25, 50, 100, 200, 400]:
        name = [x for x in instances_of("scale", n)][0]
        inst = load_instance(name)
        o = rule_order(inst, "SAF")
        reps = 3000 if n <= 100 else 600
        t = time.perf_counter()
        for _ in range(reps):
            objective(o, inst.r, inst.p, inst.g, inst.cap, False, -1.0, 0.0)
        dec_us = (time.perf_counter() - t) / reps * 1e6
        for meth in ["GA", "SA", "RS"]:
            ts = []
            for s in range(3):
                if meth == "GA":
                    res = run_ga(inst, GAConfig(**tuned["GA"]), cfg["budget"], s)
                elif meth == "SA":
                    res = run_sa(inst, SAConfig(**tuned["SA"]), cfg["budget"], s)
                else:
                    res = run_random_search(inst, cfg["budget"], s)
                ts.append(res.runtime_s)
            rows.append({"n": n, "instance": name, "method": meth, "decode_us": dec_us,
                         "runtime_s_median": float(np.median(ts)), "runtime_s_min": float(np.min(ts))})
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "tables" / "timing_sequential.csv", index=False)
    (RESULTS / "logs" / "timing_env.json").write_text(json.dumps(env_info(), indent=2), encoding="utf-8")
    print(df.to_string())


if __name__ == "__main__":
    main()
