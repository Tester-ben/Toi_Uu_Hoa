"""Bộ chạy thực nghiệm thống nhất (dùng chung cho mọi script).

Mỗi "task" là 1 lần chạy (instance, phương pháp, seed, cấu hình). Kết quả luôn được:
  1) giải mã lại với THỜI LƯỢNG THẬT p (kể cả khi bộ tối ưu chỉ thấy thời lượng ước lượng),
  2) kiểm tra ràng buộc bằng hàm độc lập check_feasibility,
  3) ghi đầy đủ chỉ số + lịch sử hội tụ (best-so-far theo số lần đánh giá).
"""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from .algorithms import (GAConfig, SAConfig, evaluate_order, online_schedule, rule_order, run_cpsat, run_ga,
                         run_random_search, run_sa)
from .core import check_feasibility, schedule_metrics
from .instance import load_instance

DETERMINISTIC = {"FIFO-strict", "FIFO", "SJF", "SAF"}
# Baseline online tham lam (không giữ chỗ, không biết job tương lai) – xem algorithms.online_schedule
ONLINE = {"FIFO-online", "SJF-online", "SAF-online"}


def noisy_durations(p: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    """Thời lượng ước lượng p_hat = p * exp(sigma * z), z ~ N(0,1) (sai số nhân, log-normal)."""
    if sigma <= 0:
        return p.copy()
    rng = np.random.default_rng(10_000 + seed)
    return np.maximum(1, np.rint(p * np.exp(sigma * rng.standard_normal(p.shape[0])))).astype(np.int64)


def run_one(task: dict) -> dict:
    t_wall = time.perf_counter()
    inst = load_instance(task["instance"])
    if task.get("kappa") is not None:
        cap = int(max(inst.g.max(), 100 * np.ceil(task["kappa"] * inst.meta["u_peak_pct"] / 100.0)))
        inst = inst.with_cap(cap)
    method = task["method"]
    seed = int(task.get("seed", 0))
    budget = int(task.get("budget", 20000))
    log_every = int(task.get("log_every", 100))
    eps = task.get("eps")
    mu = float(task.get("mu", 0.0))
    sigma = float(task.get("sigma", 0.0))
    p_true = inst.p
    p_est = noisy_durations(p_true, sigma, seed) if sigma > 0 else None
    inst_opt = inst.with_p(p_est) if p_est is not None else inst  # cái bộ tối ưu "nhìn thấy"

    hist = None
    extra = {}
    S_direct = None  # lịch đã có sẵn (không cần giải mã lại bằng SGS)
    t0 = time.perf_counter()
    if method in ONLINE:
        # ưu tiên theo p_est (nếu có nhiễu) nhưng thực thi với thời lượng thật -> mô phỏng online thật sự
        S_direct = online_schedule(inst, method.split("-")[0], p_est)
        runtime = time.perf_counter() - t0
        evals = 1
        strict = False
    elif method in DETERMINISTIC:
        rule = "FIFO" if method == "FIFO-strict" else method
        order = rule_order(inst, rule, p_est)
        strict = method == "FIFO-strict"
        runtime = time.perf_counter() - t0
        evals = 1
    elif method == "RS":
        res = run_random_search(inst_opt, budget, seed, log_every, eps, mu)
        order, runtime, evals, hist = res.best_order, res.runtime_s, res.evals, (res.hist_evals, res.hist_best)
        strict = False
    elif method == "GA":
        cfg = GAConfig(**task.get("ga", {}))
        res = run_ga(inst_opt, cfg, budget, seed, log_every, eps, mu, p_est=None)
        order, runtime, evals, hist = res.best_order, res.runtime_s, res.evals, (res.hist_evals, res.hist_best)
        strict = False
    elif method == "SA":
        cfg = SAConfig(**task.get("sa", {}))
        res = run_sa(inst_opt, cfg, budget, seed, log_every, eps, mu, p_est=None)
        order, runtime, evals, hist = res.best_order, res.runtime_s, res.evals, (res.hist_evals, res.hist_best)
        extra["accept_rate"] = res.extra.get("accept_rate")
        strict = False
    elif method == "CPSAT":
        hint = rule_order(inst_opt, "SAF") if task.get("hint", True) else None
        res = run_cpsat(inst_opt, float(task["time_limit"]), int(task.get("workers", 8)), seed, hint, eps,
                        log_progress=bool(task.get("log_progress", False)),
                        minimize=task.get("minimize", "sum"))
        runtime, evals = res["runtime_s"], 0
        extra.update({"cp_status": res["status"], "cp_bound_wait_h": res["bound_avg_wait_s"] / 3600,
                      "cp_obj_wait_h": res["avg_wait_s"] / 3600, "cp_workers": res["workers"],
                      "cp_time_limit": res["time_limit"]})
        if "bound_max_wait_s" in res:
            extra["cp_bound_max_wait_h"] = res["bound_max_wait_s"] / 3600
        if task.get("log_progress"):
            extra["cp_progress"] = res["progress"]
        if res["S"] is None:
            return {**_task_cols(task), "feasible": False, "runtime_s": runtime, **extra,
                    "wall_s": time.perf_counter() - t_wall}
        # thứ tự ưu tiên = thứ tự thời điểm bắt đầu của lịch CP-SAT
        order = np.lexsort((np.arange(inst.n), res["S"])).astype(np.int64)
        strict = False
    else:
        raise ValueError(method)

    # Đánh giá với thời lượng THẬT
    if S_direct is not None:
        S = S_direct
    elif method == "CPSAT" and p_est is None:
        S = res["S"]  # lịch CP-SAT dùng trực tiếp
    else:
        S, _ = evaluate_order(inst, order, strict)
    chk = check_feasibility(S, inst.r, p_true, inst.g, inst.cap)
    met = schedule_metrics(S, inst.r, p_true, inst.g, inst.cap)
    row = {**_task_cols(task), "n": inst.n, "cap_gpus": inst.cap / 100, "evals": evals, "runtime_s": runtime,
           **met, **chk, **extra, "wall_s": time.perf_counter() - t_wall}
    if eps is not None:
        row["eps_h"] = eps / 3600
        row["eps_satisfied"] = bool((S - inst.r).max() <= eps)
    if hist is not None and task.get("keep_hist", True):
        row["_hist_evals"] = hist[0].astype(np.int64)
        row["_hist_best_h"] = hist[1] / 3600
    return row


def _task_cols(task: dict) -> dict:
    keep = {k: v for k, v in task.items() if k not in ("ga", "sa", "keep_hist", "log_progress")}
    for k in ("ga", "sa"):
        if k in task:
            for kk, vv in task[k].items():
                keep[f"{k}_{kk}"] = vv
    return keep


def warmup() -> None:
    """Biên dịch trước các hàm Numba (ghi cache) trước khi mở nhiều tiến trình."""
    from .instance import Instance
    r = np.array([0, 1, 2], np.int64)
    p = np.array([5, 3, 2], np.int64)
    g = np.array([100, 50, 100], np.int64)
    inst = Instance("warm", r, p, g, 150, {"u_peak_pct": 250})
    run_ga(inst, GAConfig(pop_size=6, elite=1), 30, 0, 10)
    run_sa(inst, SAConfig(), 30, 0, 10)
    run_random_search(inst, 30, 0, 10)
    online_schedule(inst, "SAF")


def run_tasks(tasks: list[dict], workers: int = 6, desc: str = "") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chạy song song; trả về (bảng kết quả, bảng lịch sử hội tụ dạng long)."""
    warmup()
    rows = []
    t0 = time.perf_counter()
    if workers <= 1:
        for i, t in enumerate(tasks):
            rows.append(run_one(t))
            _progress(desc, i + 1, len(tasks), t0)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(run_one, t) for t in tasks]
            for i, f in enumerate(as_completed(futs)):
                rows.append(f.result())
                _progress(desc, i + 1, len(tasks), t0)
    hist_rows = []
    for k, r in enumerate(rows):
        r["run_id"] = k
        if "_hist_evals" in r:
            ev, hb = r.pop("_hist_evals"), r.pop("_hist_best_h")
            hist_rows.append(pd.DataFrame({"run_id": k, "instance": r["instance"], "method": r["method"],
                                           "seed": r.get("seed", 0), "evals": ev, "best_wait_h": hb}))
    df = pd.DataFrame(rows)
    hist = pd.concat(hist_rows, ignore_index=True) if hist_rows else pd.DataFrame()
    return df, hist


def _progress(desc, i, n, t0):
    if i == n or i % max(1, n // 20) == 0:
        el = time.perf_counter() - t0
        print(f"  [{desc}] {i}/{n}  ({el:.0f}s)", flush=True)
