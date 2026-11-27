"""Lõi tính toán (Numba): bộ giải mã SGS, hàm mục tiêu, chỉ số và kiểm tra ràng buộc.

Mô hình (xem Chương 1-3 báo cáo):
  - n job, job j đến lúc r_j, chạy liên tục p_j giây, cần đồng thời g_j đơn vị GPU (100 = 1 GPU).
  - Cụm có năng lực G đơn vị GPU (pool đồng nhất).
  - Biến quyết định: thời điểm bắt đầu S_j. Mã hóa gián tiếp bằng hoán vị ưu tiên pi.
  - Bộ giải mã Serial SGS: lần lượt theo pi, đặt job j vào thời điểm sớm nhất t >= r_j sao cho
    trên [t, t+p_j) tổng GPU đang dùng + g_j <= G  (= conservative backfilling).
  - strict=True: thêm điều kiện S_{pi_k} >= S_{pi_{k-1}} (FIFO nghiêm ngặt, không backfill).
"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _find_seg(T, m, t):
    """Chỉ số k lớn nhất trong [0, m-1] có T[k] <= t (T tăng dần, T[0] <= t)."""
    lo = 0
    hi = m - 1
    while lo < hi:
        mid = (lo + hi + 1) >> 1
        if T[mid] <= t:
            lo = mid
        else:
            hi = mid - 1
    return lo


@njit(cache=True)
def _ensure_bp(T, U, m, x):
    """Đảm bảo có điểm gãy tại x trong hồ sơ tài nguyên; trả về (chỉ số của x, m mới)."""
    k = _find_seg(T, m, x)
    if T[k] == x:
        return k, m
    for i in range(m, k + 1, -1):
        T[i] = T[i - 1]
        U[i] = U[i - 1]
    T[k + 1] = x
    U[k + 1] = U[k]
    return k + 1, m + 1


@njit(cache=True)
def sgs_schedule(order, r, p, g, cap, strict):
    """Serial Schedule Generation Scheme. Trả về mảng S (thời điểm bắt đầu) theo chỉ số job."""
    n = order.shape[0]
    size = 2 * n + 2
    T = np.empty(size, np.int64)  # các điểm gãy của hồ sơ dùng GPU
    U = np.empty(size, np.int64)  # mức dùng trên [T[k], T[k+1])
    T[0] = 0
    U[0] = 0
    m = 1
    S = np.empty(n, np.int64)
    floor_t = 0
    for idx in range(n):
        j = order[idx]
        gj = g[j]
        pj = p[j]
        t = r[j]
        if strict and floor_t > t:
            t = floor_t
        k = _find_seg(T, m, t)
        while True:
            end = t + pj
            kk = k
            bad = -1
            while kk < m and T[kk] < end:
                if U[kk] + gj > cap:
                    bad = kk
                    break
                kk += 1
            if bad < 0:
                break
            k = bad + 1          # đoạn cuối luôn có U = 0 và g_j <= cap nên k < m
            t = T[k]
        S[j] = t
        if strict:
            floor_t = t
        k0, m = _ensure_bp(T, U, m, t)
        k1, m = _ensure_bp(T, U, m, t + pj)
        for q in range(k0, k1):
            U[q] += gj
    return S


@njit(cache=True)
def online_list_schedule(order, r, p, g, cap):
    """Lập lịch ONLINE tham lam (list scheduling / parallel SGS chỉ trên các job ĐÃ ĐẾN).

    Mô phỏng theo sự kiện: tại mỗi thời điểm t có job đến hoặc kết thúc, duyệt các job đã đến mà chưa chạy
    theo thứ tự ưu tiên `order` và khởi động NGAY mọi job vừa với số GPU còn trống (backfill tham lam,
    không giữ chỗ). Bộ lập lịch không biết job tương lai và không cần thời lượng để giữ chỗ; thời lượng
    (thật hoặc ước lượng) chỉ dùng để xếp ưu tiên. Lịch sinh ra là lịch non-delay.
    p ở đây là thời lượng THẬT (quyết định thời điểm job kết thúc và trả GPU)."""
    n = order.shape[0]
    S = np.full(n, -1, np.int64)
    t = r.min()
    started = 0
    while started < n:
        used = 0
        for j in range(n):
            if S[j] >= 0 and S[j] <= t < S[j] + p[j]:
                used += g[j]
        for k in range(n):
            j = order[k]
            if S[j] < 0 and r[j] <= t and used + g[j] <= cap:
                S[j] = t
                used += g[j]
                started += 1
        if started == n:
            break
        nxt = np.iinfo(np.int64).max
        for j in range(n):
            if S[j] < 0:
                if r[j] > t and r[j] < nxt:
                    nxt = r[j]
            else:
                e = S[j] + p[j]
                if e > t and e < nxt:
                    nxt = e
        t = nxt
    return S


@njit(cache=True)
def objective(order, r, p, g, cap, strict, eps, mu):
    """f = thời gian CHỜ trung bình W = (1/n) sum_j (S_j - r_j)  (giây)
          + mu * (1/n) sum_j max(0, W_j - eps)   (phạt ràng buộc chờ tối đa, nếu eps >= 0).
    Vì JCT_j = W_j + p_j và p_j cố định nên min W  <=>  min JCT trung bình."""
    S = sgs_schedule(order, r, p, g, cap, strict)
    n = order.shape[0]
    tot = 0.0
    pen = 0.0
    for j in range(n):
        w = S[j] - r[j]
        tot += w
        if eps >= 0 and w > eps:
            pen += w - eps
    return tot / n + mu * pen / n


@njit(cache=True)
def eval_population(pop, r, p, g, cap, eps, mu):
    out = np.empty(pop.shape[0])
    for i in range(pop.shape[0]):
        out[i] = objective(pop[i], r, p, g, cap, False, eps, mu)
    return out


# ----------------------------------------------------------------------------------------
# Toán tử GA (Numba) – nhận số ngẫu nhiên từ numpy.Generator để tái lập được theo seed
# ----------------------------------------------------------------------------------------
@njit(cache=True)
def ox_crossover(p1, p2, a, b, child, used):
    """Order Crossover (OX1): giữ đoạn [a, b] của p1, điền phần còn lại theo thứ tự của p2."""
    n = p1.shape[0]
    for i in range(n):
        used[i] = False
    for i in range(a, b + 1):
        child[i] = p1[i]
        used[p1[i]] = True
    pos = (b + 1) % n
    for k in range(n):
        gene = p2[(b + 1 + k) % n]
        if not used[gene]:
            child[pos] = gene
            used[gene] = True
            pos = (pos + 1) % n


@njit(cache=True)
def apply_move(perm, mtype, i, k):
    """mtype 0 = đổi chỗ (swap) i<->k ; mtype 1 = chèn (insertion): rút phần tử ở i chèn vào k."""
    if mtype == 0:
        tmp = perm[i]
        perm[i] = perm[k]
        perm[k] = tmp
    else:
        x = perm[i]
        if i < k:
            for q in range(i, k):
                perm[q] = perm[q + 1]
        else:
            for q in range(i, k, -1):
                perm[q] = perm[q - 1]
        perm[k] = x


@njit(cache=True)
def make_offspring(pop, pa, pb, a, b, do_cx, do_mut, mtype, mi, mk):
    m = pa.shape[0]
    n = pop.shape[1]
    out = np.empty((m, n), np.int64)
    used = np.empty(n, np.bool_)
    for i in range(m):
        if do_cx[i]:
            ox_crossover(pop[pa[i]], pop[pb[i]], a[i], b[i], out[i], used)
        else:
            out[i, :] = pop[pa[i]]
        if do_mut[i] and mi[i] != mk[i]:
            apply_move(out[i], mtype[i], mi[i], mk[i])
    return out


# ----------------------------------------------------------------------------------------
# Simulated Annealing (Numba)
# ----------------------------------------------------------------------------------------
@njit(cache=True)
def sa_core(order0, r, p, g, cap, T0, alpha, mtype, mi, mk, u, log_every, eps, mu):
    n = order0.shape[0]
    B = mtype.shape[0]
    cur = order0.copy()
    f_cur = objective(cur, r, p, g, cap, False, eps, mu)
    best = cur.copy()
    f_best = f_cur
    cand = np.empty(n, np.int64)
    n_log = B // log_every
    hist = np.empty(n_log, np.float64)
    T = T0
    accepted = 0
    for it in range(B):
        for q in range(n):
            cand[q] = cur[q]
        apply_move(cand, mtype[it], mi[it], mk[it])
        f_new = objective(cand, r, p, g, cap, False, eps, mu)
        d = (f_new - f_cur) / max(f_cur, 1.0)   # thay đổi tương đối (chặn dưới 1 giây)
        if d <= 0.0 or (T > 0.0 and u[it] < np.exp(-d / T)):
            for q in range(n):
                cur[q] = cand[q]
            f_cur = f_new
            accepted += 1
            if f_cur < f_best:
                f_best = f_cur
                for q in range(n):
                    best[q] = cur[q]
        T *= alpha
        if (it + 1) % log_every == 0:
            hist[(it + 1) // log_every - 1] = f_best
    return best, f_best, hist, accepted


# ----------------------------------------------------------------------------------------
# Chỉ số & kiểm tra ràng buộc (numpy thuần, ĐỘC LẬP với bộ giải mã để kiểm chứng nghiệm)
# ----------------------------------------------------------------------------------------
TAU_BSLD = 60  # ngưỡng (giây) cho bounded slowdown


def check_feasibility(S, r, p, g, cap) -> dict:
    S = np.asarray(S, np.int64)
    rel_viol = int(np.maximum(0, r - S).max())
    times = np.concatenate([S, S + p])
    delta = np.concatenate([g, -g])
    order = np.lexsort((delta, times))  # cùng thời điểm: kết thúc (âm) xử lý trước
    usage = np.cumsum(delta[order])
    peak = int(usage.max())
    cap_viol = max(0, peak - int(cap))
    return {"feasible": bool(rel_viol == 0 and cap_viol == 0), "release_violation": rel_viol,
            "capacity_violation": cap_viol, "peak_usage": peak}


def schedule_metrics(S, r, p, g, cap) -> dict:
    S = np.asarray(S, np.int64)
    C = S + p
    wait = S - r
    jct = C - r
    makespan = int(C.max())
    span = makespan - int(r.min())
    bsld = np.maximum(1.0, jct / np.maximum(p, TAU_BSLD))
    return {
        "avg_jct_h": float(jct.mean()) / 3600,
        "avg_wait_h": float(wait.mean()) / 3600,
        "p95_wait_h": float(np.percentile(wait, 95)) / 3600,
        "max_wait_h": float(wait.max()) / 3600,
        "makespan_h": makespan / 3600,
        "util": float((g * p).sum()) / (float(cap) * span),
        "avg_bsld": float(bsld.mean()),
        "zero_wait_frac": float((wait == 0).mean()),
    }


def usage_profile(S, p, g):
    """Hồ sơ dùng GPU theo thời gian (để vẽ & phân tích ràng buộc active)."""
    times = np.concatenate([S, S + p])
    delta = np.concatenate([g, -g])
    order = np.lexsort((delta, times))
    t = times[order]
    u = np.cumsum(delta[order])
    # gộp các sự kiện cùng thời điểm, giữ giá trị sau cùng
    last = np.r_[t[1:] != t[:-1], True]
    return t[last], u[last]
