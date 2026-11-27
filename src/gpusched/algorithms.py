"""Các phương pháp lập lịch: luật điều phối (baseline), Random Search, GA, SA, CP-SAT.

Mọi phương pháp metaheuristic dùng CHUNG bộ giải mã SGS và CHUNG ngân sách số lần đánh giá
hàm mục tiêu (evaluation budget) -> so sánh công bằng.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np

from .core import (eval_population, make_offspring, objective, online_list_schedule, sa_core, sgs_schedule)
from .instance import Instance

# ----------------------------------------------------------------------------------------
# 1) Baseline: luật điều phối (dispatching rules) -> hoán vị ưu tiên
# ----------------------------------------------------------------------------------------
RULES = ("FIFO", "SJF", "SAF")


def rule_order(inst: Instance, rule: str, p_est: np.ndarray | None = None) -> np.ndarray:
    """FIFO: theo thời điểm đến; SJF: thời lượng ngắn trước; SAF: diện tích GPU*thời lượng nhỏ trước.
    p_est: thời lượng ƯỚC LƯỢNG (dùng cho thí nghiệm robustness), mặc định = thời lượng thật."""
    p = inst.p if p_est is None else p_est
    idx = np.arange(inst.n)
    if rule == "FIFO":
        keys = (idx, inst.r)
    elif rule == "SJF":
        keys = (idx, inst.r, p)
    elif rule == "SAF":
        keys = (idx, inst.r, p * inst.g)
    else:
        raise ValueError(rule)
    return np.lexsort(keys).astype(np.int64)


def online_schedule(inst: Instance, rule: str, p_est: np.ndarray | None = None) -> np.ndarray:
    """Baseline ONLINE tham lam: luật `rule` chỉ xếp hạng các job ĐÃ ĐẾN; job nào vừa số GPU còn trống thì
    chạy ngay (không giữ chỗ, không biết job tương lai). p_est (nếu có) chỉ dùng để xếp ưu tiên SJF/SAF;
    job luôn chạy với thời lượng THẬT inst.p. Trả về mảng thời điểm bắt đầu S."""
    order = rule_order(inst, rule, p_est)
    return online_list_schedule(order, inst.r, inst.p, inst.g, inst.cap)


def evaluate_order(inst: Instance, order: np.ndarray, strict: bool = False):
    """Giải mã hoán vị -> lịch S và thời gian chờ trung bình (giây)."""
    S = sgs_schedule(order.astype(np.int64), inst.r, inst.p, inst.g, inst.cap, strict)
    return S, float((S - inst.r).mean())


# ----------------------------------------------------------------------------------------
# 2) Cấu hình
# ----------------------------------------------------------------------------------------
@dataclass
class GAConfig:
    pop_size: int = 50
    pc: float = 0.9
    pm: float = 0.3
    tournament: int = 3
    elite: int = 2
    seeding: bool = True          # đưa nghiệm FIFO/SJF/SAF vào quần thể đầu
    crossover: bool = True        # ablation: tắt lai ghép
    insertion_frac: float = 0.5   # tỉ lệ đột biến kiểu chèn (còn lại là swap)


@dataclass
class SAConfig:
    T0: float = 0.02              # nhiệt độ đầu (theo thay đổi TƯƠNG ĐỐI của f)
    T_end_ratio: float = 1e-3     # T_cuối = T0 * T_end_ratio (làm nguội hình học)
    seeding: bool = True          # bắt đầu từ nghiệm SAF thay vì ngẫu nhiên
    insertion_frac: float = 0.5


@dataclass
class RunResult:
    method: str
    best_obj: float               # thời gian chờ trung bình (giây) (+ phạt nếu có)
    best_order: np.ndarray
    hist_evals: np.ndarray        # các mốc số lần đánh giá
    hist_best: np.ndarray         # best-so-far tại các mốc
    evals: int
    runtime_s: float
    extra: dict


def _penalty_args(eps: float | None, mu: float):
    return (-1.0 if eps is None else float(eps)), float(mu)


# ----------------------------------------------------------------------------------------
# 3) Random Search
# ----------------------------------------------------------------------------------------
def run_random_search(inst: Instance, budget: int, seed: int, log_every: int = 100,
                      eps: float | None = None, mu: float = 0.0, chunk: int = 500) -> RunResult:
    e, m = _penalty_args(eps, mu)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    base = np.tile(np.arange(inst.n, dtype=np.int64), (chunk, 1))
    best, best_order = np.inf, None
    trace = []
    done = 0
    while done < budget:
        k = min(chunk, budget - done)
        pop = rng.permuted(base[:k], axis=1)
        f = eval_population(pop, inst.r, inst.p, inst.g, inst.cap, e, m)
        cm = np.minimum.accumulate(f)
        if cm[-1] < best:
            i = int(np.argmin(f))
            if f[i] < best:
                best, best_order = float(f[i]), pop[i].copy()
        trace.append(np.minimum(cm, trace[-1][-1] if trace else np.inf))
        done += k
    curve = np.concatenate(trace)
    evals = np.arange(log_every, budget + 1, log_every)
    return RunResult("RS", best, best_order, evals, curve[evals - 1], budget,
                     time.perf_counter() - t0, {})


# ----------------------------------------------------------------------------------------
# 4) Genetic Algorithm (hoán vị + OX + swap/insertion + tournament + elitism)
# ----------------------------------------------------------------------------------------
def _seed_orders(inst: Instance, p_est=None):
    return [rule_order(inst, r_, p_est) for r_ in RULES]


def run_ga(inst: Instance, cfg: GAConfig, budget: int, seed: int, log_every: int = 100,
           eps: float | None = None, mu: float = 0.0, p_est=None) -> RunResult:
    e, m = _penalty_args(eps, mu)
    rng = np.random.default_rng(seed)
    n, N = inst.n, cfg.pop_size
    t0 = time.perf_counter()
    pop = np.empty((N, n), np.int64)
    k0 = 0
    if cfg.seeding:
        for o in _seed_orders(inst, p_est):
            pop[k0] = o
            k0 += 1
    for i in range(k0, N):
        pop[i] = rng.permutation(n)
    fit = eval_population(pop, inst.r, inst.p, inst.g, inst.cap, e, m)
    evals = N
    best_i = int(np.argmin(fit))
    best, best_order = float(fit[best_i]), pop[best_i].copy()
    ev_pts, bs_pts = [evals], [best]
    n_off_full = N - cfg.elite
    while evals < budget:
        n_off = min(n_off_full, budget - evals)
        # chọn lọc tournament (2 cha mẹ cho mỗi con)
        cand = rng.integers(0, N, size=(n_off, 2, cfg.tournament))
        winners = np.take_along_axis(cand, np.argmin(fit[cand], axis=2)[..., None], axis=2)[..., 0]
        a = rng.integers(0, n, n_off)
        b = rng.integers(0, n, n_off)
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        do_cx = (rng.random(n_off) < cfg.pc) if cfg.crossover else np.zeros(n_off, np.bool_)
        do_mut = rng.random(n_off) < cfg.pm
        if not cfg.crossover:  # chỉ đột biến -> luôn đột biến để có thay đổi
            do_mut[:] = True
        mtype = (rng.random(n_off) < cfg.insertion_frac).astype(np.int64)
        mi = rng.integers(0, n, n_off)
        mk = rng.integers(0, n, n_off)
        off = make_offspring(pop, winners[:, 0].astype(np.int64), winners[:, 1].astype(np.int64),
                             lo.astype(np.int64), hi.astype(np.int64), do_cx, do_mut, mtype, mi, mk)
        f_off = eval_population(off, inst.r, inst.p, inst.g, inst.cap, e, m)
        evals += n_off
        elite_idx = np.argsort(fit, kind="stable")[: cfg.elite]
        pop = np.vstack([pop[elite_idx], off])
        fit = np.concatenate([fit[elite_idx], f_off])
        i = int(np.argmin(fit))
        if fit[i] < best:
            best, best_order = float(fit[i]), pop[i].copy()
        ev_pts.append(evals)
        bs_pts.append(best)
    grid = np.arange(log_every, budget + 1, log_every)
    ev_pts, bs_pts = np.asarray(ev_pts), np.asarray(bs_pts)
    idx = np.searchsorted(ev_pts, grid, side="right") - 1
    hist = np.where(idx >= 0, bs_pts[np.clip(idx, 0, None)], np.nan)
    return RunResult("GA", best, best_order, grid, hist, evals, time.perf_counter() - t0,
                     {"cfg": asdict(cfg)})


# ----------------------------------------------------------------------------------------
# 5) Simulated Annealing
# ----------------------------------------------------------------------------------------
def run_sa(inst: Instance, cfg: SAConfig, budget: int, seed: int, log_every: int = 100,
           eps: float | None = None, mu: float = 0.0, p_est=None) -> RunResult:
    e, m = _penalty_args(eps, mu)
    rng = np.random.default_rng(seed)
    n = inst.n
    t0 = time.perf_counter()
    if cfg.seeding:
        order0 = rule_order(inst, "SAF", p_est)
    else:
        order0 = rng.permutation(n).astype(np.int64)
    B = budget - 1  # 1 lần đánh giá cho nghiệm đầu
    mtype = (rng.random(B) < cfg.insertion_frac).astype(np.int64)
    mi = rng.integers(0, n, B)
    mk = (mi + 1 + rng.integers(0, n - 1, B)) % n  # luôn khác mi
    u = rng.random(B)
    alpha = cfg.T_end_ratio ** (1.0 / max(B, 1)) if cfg.T0 > 0 else 1.0
    best, f_best, hist, acc = sa_core(order0, inst.r, inst.p, inst.g, inst.cap, float(cfg.T0), float(alpha),
                                      mtype, mi, mk, u, log_every, e, m)
    # hist[k] là best sau (k+1)*log_every bước SA = (k+1)*log_every + 1 lần đánh giá
    grid = np.arange(log_every, budget + 1, log_every)
    hist_full = np.empty(grid.shape[0])
    hist_full[: hist.shape[0]] = hist
    if hist.shape[0] < grid.shape[0]:
        hist_full[hist.shape[0]:] = f_best
    return RunResult("SA", float(f_best), best, grid, hist_full, budget, time.perf_counter() - t0,
                     {"cfg": asdict(cfg), "accept_rate": acc / max(B, 1)})


# ----------------------------------------------------------------------------------------
# 6) CP-SAT (Google OR-Tools): mô hình chính xác với ràng buộc Cumulative
# ----------------------------------------------------------------------------------------
def run_cpsat(inst: Instance, time_limit: float, workers: int = 8, seed: int = 0,
              hint_order: np.ndarray | None = None, eps: float | None = None,
              log_progress: bool = False, minimize: str = "sum") -> dict:
    """minimize='sum': min tổng thời điểm bắt đầu (<=> min chờ TB);
    minimize='max': min thời gian chờ LỚN NHẤT (điểm neo công bằng của mặt Pareto)."""
    from ortools.sat.python import cp_model

    n = inst.n
    r, p, g = inst.r.astype(int), inst.p.astype(int), inst.g.astype(int)
    H = int(r.max() + p.sum())  # chân trời an toàn: lịch "active" tối ưu luôn kết thúc trước H
    model = cp_model.CpModel()
    starts, intervals = [], []
    for j in range(n):
        ub = H - p[j] if eps is None else min(H - p[j], r[j] + int(eps))
        s = model.NewIntVar(int(r[j]), int(ub), f"s{j}")
        starts.append(s)
        intervals.append(model.NewFixedSizeIntervalVar(s, int(p[j]), f"iv{j}"))
    model.AddCumulative(intervals, [int(x) for x in g], int(inst.cap))
    if minimize == "max":
        wmax = model.NewIntVar(0, H, "wmax")
        for j in range(n):
            model.Add(starts[j] - int(r[j]) <= wmax)
        model.Minimize(wmax)
    else:
        model.Minimize(sum(starts))
    if hint_order is not None:
        S_h = sgs_schedule(hint_order.astype(np.int64), inst.r, inst.p, inst.g, inst.cap, False)
        for j in range(n):
            model.AddHint(starts[j], int(S_h[j]))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_search_workers = int(workers)
    solver.parameters.random_seed = int(seed)

    progress = []
    t_start = time.perf_counter()

    class _CB(cp_model.CpSolverSolutionCallback):
        def on_solution_callback(self):
            progress.append((time.perf_counter() - t_start, self.ObjectiveValue(), self.BestObjectiveBound()))

    cb = _CB() if log_progress else None
    status = solver.Solve(model, cb) if cb else solver.Solve(model)
    rt = time.perf_counter() - t_start
    const = float(-r.sum())  # mục tiêu sum(S) -> chờ TB = (sum S - sum r)/n
    res = {"status": solver.StatusName(status), "runtime_s": rt, "time_limit": time_limit, "workers": workers}
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        S = np.array([solver.Value(s) for s in starts], np.int64)
        if minimize == "max":
            res.update({"S": S, "avg_wait_s": float((S - r).mean()), "bound_avg_wait_s": np.nan,
                        "max_wait_s": solver.ObjectiveValue(), "bound_max_wait_s": solver.BestObjectiveBound()})
            res["progress"] = []
            return res
        res.update({"S": S, "avg_wait_s": (solver.ObjectiveValue() + const) / n,
                    "bound_avg_wait_s": max(0.0, (solver.BestObjectiveBound() + const) / n)})
    else:
        res.update({"S": None, "avg_wait_s": np.nan, "bound_avg_wait_s": np.nan})
    res["progress"] = [(t, (o + const) / n, (b + const) / n) for t, o, b in progress]
    return res
