"""Bước 6 – Robustness trên tập TEST.

(a) Sai số dự báo thời lượng: bộ lập lịch chỉ thấy p_hat = p * exp(sigma*z), z~N(0,1);
    thứ tự ưu tiên tìm được trên p_hat rồi THỰC THI với thời lượng thật p.
    sigma = 0 (biết chính xác), 0.3, 0.6, 1.0 (sai số rất lớn, ~ x2.7 lần).
(b) Độ chặt của ràng buộc năng lực: G = kappa * nhu cầu đỉnh, kappa = 0.3 ... 0.9.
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
    rc = cfg["robustness"]
    insts = instances_of("test")
    tasks = []
    for name in insts:
        for sigma in rc["sigmas"]:
            for s in range(rc["seeds"]):
                base = {"exp": "noise", "instance": name, "seed": s, "sigma": sigma, "budget": cfg["budget"],
                        "keep_hist": False}
                for m in ["FIFO", "SJF", "SAF"]:
                    if sigma == 0 and s > 0:
                        continue  # tất định, không cần lặp
                    tasks.append({**base, "method": m})
                tasks.append({**base, "method": "GA", "ga": tuned["GA"]})
                tasks.append({**base, "method": "SA", "sa": tuned["SA"]})
        for kappa in rc["kappas"]:
            for s in range(rc["seeds"]):
                base = {"exp": "capacity", "instance": name, "seed": s, "kappa": kappa, "budget": cfg["budget"],
                        "keep_hist": False}
                if s == 0:
                    for m in ["FIFO", "SJF", "SAF"]:
                        tasks.append({**base, "method": m})
                tasks.append({**base, "method": "GA", "ga": tuned["GA"]})
                tasks.append({**base, "method": "SA", "sa": tuned["SA"]})
    print(f"Robustness: {len(tasks)} lần chạy")
    df, _ = run_tasks(tasks, workers=cfg["workers"], desc="robust")
    df.to_csv(RESULTS / "runs" / "robustness.csv", index=False)
    print("Xong.")


if __name__ == "__main__":
    main()
