"""Kiểm thử tính đúng của lõi tối ưu (chạy: `python -m pytest tests` hoặc `python tests/test_correctness.py`).

1. Serial SGS (Numba) == một bản cài đặt "ngây thơ" viết độc lập, trên các instance ngẫu nhiên.
2. Mọi lịch SGS đều khả thi theo bộ kiểm tra độc lập check_feasibility.
3. Tính đầy đủ của biểu diễn hoán vị: trên instance nhỏ, tối ưu tìm bằng vét cạn mọi hoán vị qua SGS
   == tối ưu CP-SAT đã chứng minh (OPTIMAL)  -> tìm kiếm trên hoán vị không làm mất nghiệm tối ưu.
4. Lập lịch online (Numba) == mô phỏng sự kiện bằng hàng đợi ưu tiên viết độc lập.
"""
from __future__ import annotations

import heapq
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gpusched.algorithms import online_schedule, run_cpsat  # noqa: E402
from gpusched.core import check_feasibility, sgs_schedule  # noqa: E402
from gpusched.instance import Instance  # noqa: E402


def _random_instance(rng, n):
    r = np.sort(rng.integers(0, 20, n)).astype(np.int64)
    r -= r.min()
    p = rng.integers(1, 15, n).astype(np.int64)
    g = rng.choice([50, 100, 200, 400], n).astype(np.int64)
    cap = int(max(g.max(), rng.choice([200, 300, 400, 600])))
    return r, p, g, cap


def naive_sgs(order, r, p, g, cap):
    """Đặt từng job vào thời điểm sớm nhất t >= r_j (ứng viên: r_j hoặc thời điểm kết thúc của job đã đặt)."""
    placed, S = [], np.zeros(len(r), np.int64)
    for j in order:
        for t in sorted({int(r[j])} | {s + q for s, q, _ in placed if s + q >= r[j]}):
            pts = {t} | {s for s, q, _ in placed if t <= s < t + p[j]}
            if all(sum(w for s, q, w in placed if s <= x < s + q) + g[j] <= cap for x in pts):
                S[j] = t
                placed.append((t, int(p[j]), int(g[j])))
                break
    return S


def naive_online(r, p, g, cap, key):
    n = len(r)
    arr = sorted(range(n), key=lambda j: (r[j], j))
    S = np.full(n, -1, np.int64)
    running, waiting, used, ai, t = [], [], 0, 0, int(min(r))
    while (S < 0).any():
        while ai < n and r[arr[ai]] <= t:
            waiting.append(arr[ai])
            ai += 1
        while running and running[0][0] <= t:
            used -= g[heapq.heappop(running)[1]]
        rest = []
        for j in sorted(waiting, key=key):
            if used + g[j] <= cap:
                S[j], used = t, used + g[j]
                heapq.heappush(running, (t + p[j], j))
            else:
                rest.append(j)
        waiting = rest
        nxt = ([r[arr[ai]]] if ai < n else []) + ([running[0][0]] if running else [])
        if not nxt:
            break
        t = int(min(nxt))
    return S


def test_sgs_matches_naive_and_is_feasible():
    rng = np.random.default_rng(1)
    for _ in range(40):
        r, p, g, cap = _random_instance(rng, int(rng.integers(3, 9)))
        for _ in range(20):
            order = rng.permutation(len(r)).astype(np.int64)
            S = sgs_schedule(order, r, p, g, cap, False)
            assert np.array_equal(S, naive_sgs(order, r, p, g, cap))
            assert check_feasibility(S, r, p, g, cap)["feasible"]


def test_permutation_search_reaches_cpsat_optimum():
    rng = np.random.default_rng(2)
    for _ in range(15):
        r, p, g, cap = _random_instance(rng, int(rng.integers(4, 7)))
        best = min(int((sgs_schedule(np.array(o, np.int64), r, p, g, cap, False) - r).sum())
                   for o in itertools.permutations(range(len(r))))
        res = run_cpsat(Instance("t", r, p, g, cap, {}), 10, 4, 0)
        assert res["status"] == "OPTIMAL"
        assert int((res["S"] - r).sum()) == best


def test_online_matches_event_simulation():
    rng = np.random.default_rng(3)
    for _ in range(100):
        r, p, g, cap = _random_instance(rng, int(rng.integers(3, 30)))
        inst = Instance("t", r, p, g, cap, {})
        for rule, key in [("FIFO", lambda j: (r[j], j)), ("SJF", lambda j: (p[j], r[j], j)),
                          ("SAF", lambda j: (p[j] * g[j], r[j], j))]:
            S = online_schedule(inst, rule)
            assert check_feasibility(S, r, p, g, cap)["feasible"]
            assert np.array_equal(S, naive_online(r, p, g, cap, key))


if __name__ == "__main__":
    for fn in [test_sgs_matches_naive_and_is_feasible, test_permutation_search_reaches_cpsat_optimum,
               test_online_matches_event_simulation]:
        fn()
        print("OK:", fn.__name__)
