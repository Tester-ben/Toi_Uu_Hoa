"""Demo nhanh bằng dòng lệnh (phương án OFFLINE dự phòng, ~30 giây).

    python demo/quick_demo.py                     # instance test mặc định
    python demo/quick_demo.py test_V100_n100_d28 60   # chọn instance và số GPU G

In bảng so sánh FIFO / SJF / SAF (+ backfill), SAF online / RS / GA / SA, kiểm tra ràng buộc và lưu hình
demo/demo_output.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gpusched import viz  # noqa: E402
from gpusched.algorithms import (GAConfig, SAConfig, evaluate_order, online_schedule, rule_order, run_ga,  # noqa: E402
                                 run_random_search, run_sa)
from gpusched.core import check_feasibility, schedule_metrics, usage_profile  # noqa: E402
from gpusched.instance import instances_of, load_instance  # noqa: E402
from gpusched.utils import setup_console  # noqa: E402


def main():
    setup_console()
    viz.setup()
    plt = viz.plt
    tuned = json.loads((ROOT / "configs" / "tuned.json").read_text(encoding="utf-8"))
    name = sys.argv[1] if len(sys.argv) > 1 else instances_of("test")[1]
    inst = load_instance(name)
    if len(sys.argv) > 2:
        inst = inst.with_cap(int(sys.argv[2]) * 100)
    budget = 10000
    print(f"Instance {name}: n={inst.n}, G={inst.cap / 100:.0f} GPU, nhu cầu đỉnh={inst.meta['u_peak_pct'] / 100:.0f} GPU")
    results, curves = {}, {}
    for rule in ["FIFO", "SJF", "SAF"]:
        results[rule] = evaluate_order(inst, rule_order(inst, rule))[0]
    results["SAF-onl"] = online_schedule(inst, "SAF")  # luật online: chỉ xếp các job đã đến
    for lab, fn in [("RS", lambda: run_random_search(inst, budget, 0)),
                    ("GA", lambda: run_ga(inst, GAConfig(**tuned["GA"]), budget, 0)),
                    ("SA", lambda: run_sa(inst, SAConfig(**tuned["SA"]), budget, 0))]:
        res = fn()
        results[lab] = evaluate_order(inst, res.best_order)[0]
        curves[lab] = res
    print(f"{'Phương pháp':<8}{'Chờ TB (phút)':>15}{'JCT TB (giờ)':>14}{'Chờ max (giờ)':>15}{'Khả thi':>9}{'Thời gian (s)':>15}")
    ref = (results["SAF"] - inst.r).mean()
    for k, S in results.items():
        met = schedule_metrics(S, inst.r, inst.p, inst.g, inst.cap)
        chk = check_feasibility(S, inst.r, inst.p, inst.g, inst.cap)
        rt = curves[k].runtime_s if k in curves else 0.0
        print(f"{k:<8}{met['avg_wait_h'] * 60:>15.2f}{met['avg_jct_h']:>14.3f}{met['max_wait_h']:>15.2f}"
              f"{str(chk['feasible']):>9}{rt:>15.2f}   ({(S - inst.r).mean() / ref:.2f}× SAF)")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    for k, res in curves.items():
        axes[0].plot(res.hist_evals, res.hist_best / 60, color=viz.COLOR[k], label=viz.LABEL[k])
    axes[0].axhline(ref / 60, color=viz.COLOR["SAF"], lw=0.9)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Số lần đánh giá")
    axes[0].set_ylabel("Chờ TB (phút)")
    axes[0].set_title("Hội tụ")
    axes[0].legend()
    for k in ["FIFO", "GA"]:
        t, u = usage_profile(results[k], inst.p, inst.g)
        axes[1].step(np.r_[0, t] / 3600, np.r_[0, u] / 100, where="post", color=viz.COLOR[k], label=viz.LABEL[k])
    axes[1].axhline(inst.cap / 100, color=viz.INK, lw=1)
    axes[1].set_xlim(0, np.percentile(results["FIFO"] + inst.p, 90) / 3600)
    axes[1].set_xlabel("Giờ")
    axes[1].set_ylabel("GPU đang dùng")
    axes[1].set_title("Hồ sơ dùng GPU (đường đen = G)")
    axes[1].legend()
    fig.tight_layout()
    out = ROOT / "demo" / "demo_output.png"
    viz.save(fig, out)
    print("Đã lưu", out)


if __name__ == "__main__":
    main()
