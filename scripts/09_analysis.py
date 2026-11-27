"""Bước 9 – Phân tích: tạo TOÀN BỘ bảng (results/tables/*.csv) và hình (results/figures/*.png)
từ các file kết quả thô trong results/runs. Mọi số liệu trong báo cáo/slide đều sinh từ script này.

Chạy: python scripts/09_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gpusched import viz  # noqa: E402
from gpusched.algorithms import GAConfig, evaluate_order, rule_order, run_ga  # noqa: E402
from gpusched.core import usage_profile  # noqa: E402
from gpusched.instance import instances_of, load_instance  # noqa: E402
from gpusched.utils import DATA, RESULTS, save_json, setup_console  # noqa: E402

plt = viz.plt
RUNS, TAB, FIG = RESULTS / "runs", RESULTS / "tables", RESULTS / "figures"
SUMMARY: dict = {}


def mkey(df: pd.DataFrame) -> pd.Series:
    if "variant" not in df.columns:
        return df["method"]
    return pd.Series(np.where(df["method"] == "CPSAT", df["variant"], df["method"]), index=df.index)


def add_ratios(df: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Thêm ratio_saf = chờ TB / chờ TB của SAF (cùng instance [và cùng điều kiện 'by'])."""
    by = by or []
    keys = ["instance"] + by
    saf = df[df["mkey"] == "SAF"].groupby(keys)["avg_wait_h"].mean().rename("saf_wait_h")
    fifo = df[df["mkey"] == "FIFO"].groupby(keys)["avg_wait_h"].mean().rename("fifo_wait_h")
    safon = df[df["mkey"] == "SAF-online"].groupby(keys)["avg_wait_h"].mean().rename("safon_wait_h")
    out = df.join(saf, on=keys).join(fifo, on=keys).join(safon, on=keys)
    out["ratio_saf"] = out["avg_wait_h"] / out["saf_wait_h"]
    out["ratio_fifo"] = out["avg_wait_h"] / out["fifo_wait_h"]
    out["ratio_safon"] = out["avg_wait_h"] / out["safon_wait_h"].where(out["safon_wait_h"] > 0)
    return out


def _plain_log(ax):
    """Nhãn trục log dạng số thường (0.6, 1, 2, 50…) thay vì 6×10^-1. Trục hẹp (< 1 bậc) thì ghi mọi vạch phụ."""
    from matplotlib.ticker import FuncFormatter
    lo, hi = ax.get_ylim()
    keep = "123456789" if hi / max(lo, 1e-12) < 10 else "1235"
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if f"{v:g}".lstrip("0.")[:1] in keep else ""))


def load_online(exp: str) -> pd.DataFrame:
    """Baseline online tham lam (scripts/03b_online_baselines.py) của một thí nghiệm."""
    f = RUNS / "online_baselines.csv"
    if not f.exists():
        return pd.DataFrame()
    d = pd.read_csv(f)
    return d[d["exp"] == exp].copy()


def add_best_rule(df: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Thêm các dòng 'BEST-RULE' = luật điều phối tốt nhất CHỌN SAU theo từng instance (baseline mạnh nhất có
    thể của nhóm luật; trên thực tế không biết trước luật nào thắng nên đây là so sánh thận trọng)."""
    keys = ["instance"] + (by or [])
    rules = df[df["mkey"].isin(viz.RULES_ALL)]
    if rules.empty:
        return df
    best = rules.loc[rules.groupby(keys)["avg_wait_h"].idxmin()].copy()
    best["best_rule"] = best["mkey"]
    best["mkey"] = "BEST-RULE"
    best["method"] = "BEST-RULE"
    return pd.concat([df, best], ignore_index=True)


def fmt_pm(m, s, d=3):
    if pd.isna(s) or s == 0:
        return f"{m:.{d}f}"
    return f"{m:.{d}f} ± {s:.{d}f}"


# ----------------------------------------------------------------------------------------
# 0) Sơ đồ pipeline
# ----------------------------------------------------------------------------------------
def fig_pipeline():
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.6)
    boxes = [
        (0.1, "Dữ liệu thật\nAlibaba PAI 2020", "1.06 triệu job\nkiểm tra SHA-256", "#eef4fc"),
        (2.1, "Tiền xử lý\n& sinh instance", "lọc → gộp task→job\ncửa sổ thời gian thật", "#eef4fc"),
        (4.1, "Bộ tối ưu", "GA · SA · RS (hoán vị π)\nCP-SAT (biến S_j)", "#fff4e8"),
        (6.1, "Giải mã SGS\n& kiểm tra", "π → lịch S\nkiểm tra G, r_j độc lập", "#eefaf4"),
        (8.1, "Đánh giá\n& quyết định", "chờ TB, JCT, công bằng\nruntime, ổn định", "#f3f3f1"),
    ]
    for x, title, sub, fc in boxes:
        ax.add_patch(FancyBboxPatch((x, 0.35), 1.75, 1.9, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=fc, ec=viz.AXIS, lw=0.8))
        ax.text(x + 0.875, 1.75, title, ha="center", va="center", fontsize=9.5, weight="bold", color=viz.INK)
        ax.text(x + 0.875, 0.85, sub, ha="center", va="center", fontsize=8, color=viz.INK2)
    for x in [1.85, 3.85, 5.85, 7.85]:
        ax.add_patch(FancyArrowPatch((x, 1.3), (x + 0.25, 1.3), arrowstyle="-|>", mutation_scale=12,
                                     color=viz.MUTED, lw=1.2))
    ax.add_patch(FancyArrowPatch((6.95, 2.3), (4.95, 2.3), connectionstyle="arc3,rad=0.35", arrowstyle="-|>",
                                 mutation_scale=10, color=viz.COLOR["GA"], lw=1.0))
    ax.text(5.95, 2.55, "f(π) = chờ TB → phản hồi cho bộ tối ưu", ha="center", fontsize=7.5, color=viz.INK2)
    viz.save(fig, FIG / "F00_pipeline.png")


# ----------------------------------------------------------------------------------------
# 1) Tổng quan dữ liệu
# ----------------------------------------------------------------------------------------
def data_overview():
    summary = json.loads((DATA / "data_summary.json").read_text(encoding="utf-8"))
    funnel = summary["funnel"]
    labels = {
        "jobs_raw": "Job thô trong pai_job_table",
        "job_status_terminated": "Job trạng thái Terminated (hoàn thành)",
        "all_tasks_terminated": "…và mọi task đều Terminated",
        "gpu_jobs": "…và có yêu cầu GPU > 0",
        "valid_time_single_gputype": "…thời gian hợp lệ, 1 loại GPU",
        "final_jobs": "Job sạch dùng để sinh instance",
    }
    t1 = pd.DataFrame([{"Bước lọc": labels[k], "Số job": funnel[k],
                        "Tỉ lệ còn lại (%)": round(100 * funnel[k] / funnel["jobs_raw"], 1)}
                       for k in labels if k in funnel])
    t1.to_csv(TAB / "T01_data_funnel.csv", index=False)
    SUMMARY["funnel"] = funnel

    jobs = pd.read_csv(DATA / "jobs_clean.csv.gz", usecols=["gpu_type", "duration_s", "gpu_pct", "local_hour"])
    bytype = jobs.groupby("gpu_type").agg(
        so_job=("duration_s", "size"), trung_vi_thoi_luong_phut=("duration_s", lambda s: s.median() / 60),
        p90_thoi_luong_gio=("duration_s", lambda s: s.quantile(0.9) / 3600),
        gpu_tb=("gpu_pct", lambda s: s.mean() / 100), ti_le_nhieu_gpu=("gpu_pct", lambda s: (s > 100).mean()),
        gpu_gio=("gpu_pct", lambda s: 0)).reset_index()
    gh = jobs.assign(gh=jobs.gpu_pct / 100 * jobs.duration_s / 3600).groupby("gpu_type")["gh"].sum()
    bytype["gpu_gio"] = bytype["gpu_type"].map(gh).round(0)
    bytype = bytype.sort_values("so_job", ascending=False)
    bytype.round(3).to_csv(TAB / "T01b_by_gpu_type.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    ax = axes[0]
    for gt in ["V100", "T4", "P100"]:
        d = np.sort(jobs.loc[jobs.gpu_type == gt, "duration_s"].to_numpy() / 60)
        y = np.arange(1, len(d) + 1) / len(d)
        ax.plot(d, y, color=viz.GPU_COLOR[gt], label=f"{gt} ({len(d):,} job)")
    ax.set_xscale("log")
    ax.set_xlabel("Thời lượng chạy (phút, thang log)")
    ax.set_ylabel("Tỉ lệ tích lũy (ECDF)")
    ax.set_title("(a) Thời lượng job: phân bố đuôi dài")
    ax.legend(loc="lower right")
    ax = axes[1]
    bins = [0, 99, 100, 400, 800, 1600, 1e9]
    names = ["<1", "1", "2–4", "5–8", "9–16", ">16"]
    x = np.arange(len(names))
    w = 0.26
    for k, gt in enumerate(["V100", "T4", "P100"]):
        s = jobs.loc[jobs.gpu_type == gt, "gpu_pct"]
        share = pd.cut(s, bins=bins, labels=names, include_lowest=True).value_counts(normalize=True)[names]
        ax.bar(x + (k - 1) * (w + 0.02), share.to_numpy() * 100, width=w, color=viz.GPU_COLOR[gt], label=gt)
    ax.set_xticks(x, names)
    ax.set_xlabel("Số GPU yêu cầu của job")
    ax.set_ylabel("% số job")
    ax.set_title("(b) Nhu cầu GPU: nhiều job dùng chung (<1 GPU)")
    ax.legend()
    ax = axes[2]
    for gt in ["V100", "T4", "P100"]:
        h = np.floor(jobs.loc[jobs.gpu_type == gt, "local_hour"]).astype(int)
        share = h.value_counts(normalize=True).reindex(range(24), fill_value=0)
        ax.plot(share.index, share.to_numpy() * 100, color=viz.GPU_COLOR[gt], label=gt, marker="o", ms=3)
    ax.set_xlabel("Giờ trong ngày (UTC+8)")
    ax.set_ylabel("% job được nộp")
    ax.set_xticks(range(0, 24, 3))
    ax.set_title("(c) Nhịp nộp job theo giờ: tải dồn ban ngày")
    ax.legend()
    fig.tight_layout()
    viz.save(fig, FIG / "F01_data_overview.png")

    man = pd.read_csv(DATA / "instances_manifest.csv")
    man.to_csv(TAB / "T02_instances_all.csv", index=False)
    t2 = man[man.split.isin(["tune", "test"])][["name", "split", "trace_day", "n", "cap_gpus", "u_peak_pct",
                                                 "arrival_span_h", "sum_gpu_hours", "median_p_s", "max_g_pct"]]
    t2 = t2.assign(u_peak_gpus=t2.u_peak_pct / 100, median_p_min=(t2.median_p_s / 60).round(1),
                   max_g_gpus=t2.max_g_pct / 100).drop(columns=["u_peak_pct", "median_p_s", "max_g_pct"])
    t2.to_csv(TAB / "T02_instances_tune_test.csv", index=False)


# ----------------------------------------------------------------------------------------
# 2) Kết quả chính
# ----------------------------------------------------------------------------------------
def load_main() -> pd.DataFrame:
    meta = pd.read_csv(RUNS / "main_meta.csv")
    parts = [meta]
    if (RUNS / "main_cpsat.csv").exists():
        parts.append(pd.read_csv(RUNS / "main_cpsat.csv"))
    parts.append(load_online("main"))
    df = pd.concat(parts, ignore_index=True)
    df["mkey"] = mkey(df)
    df = add_best_rule(df)
    df = add_ratios(df)
    best = df[df["mkey"] == "BEST-RULE"].set_index("instance")["avg_wait_h"]
    df["ratio_best"] = df["avg_wait_h"] / df["instance"].map(best)
    return df


def main_results():
    df = load_main()
    best_known = df.groupby("instance")["avg_wait_h"].min().rename("best_known_h")
    df = df.join(best_known, on="instance")
    df["gap_best"] = (df["avg_wait_h"] - df["best_known_h"]) / df["best_known_h"]
    per = df.groupby(["mkey", "instance"]).agg(
        w=("avg_wait_h", "mean"), w_sd=("avg_wait_h", "std"), r=("ratio_saf", "mean"),
        r_fifo=("ratio_fifo", "mean"), r_on=("ratio_safon", "mean"), r_best=("ratio_best", "mean"), jct=("avg_jct_h", "mean"), p95=("p95_wait_h", "mean"),
        wmax=("max_wait_h", "mean"), mk=("makespan_h", "mean"), util=("util", "mean"),
        bsld=("avg_bsld", "mean"), rt=("runtime_s", "mean"), feas=("feasible", "mean"),
        gap=("gap_best", "mean"), runs=("avg_wait_h", "size")).reset_index()
    per["cv"] = per["w_sd"] / per["w"]
    # hạng trong số các phương pháp thật (không tính dòng BEST-RULE vì nó là bản sao của một luật)
    real = per.mkey != "BEST-RULE"
    per.loc[real, "rank"] = per[real].groupby("instance")["w"].rank(method="average")
    rows = []
    for m in viz.ORDER:
        s = per[per.mkey == m]
        if s.empty:
            continue
        runs = df[df.mkey == m]
        rows.append({
            "Phương pháp": viz.LABEL[m], "key": m,
            "Chờ TB (giờ)": s.w.mean(),
            "Chờ TB / SAF": s.r.mean(), "Chờ TB / SAF (std giữa instance)": s.r.std(),
            "Giảm chờ so với FIFO+BF (%)": 100 * (1 - s.r_fifo.mean()),
            "Giảm chờ so với SAF (%)": 100 * (1 - s.r.mean()),
            "Chờ TB / SAF online": s.r_on.mean(),
            "Giảm chờ so với SAF online (%)": 100 * (1 - s.r_on.mean()),
            "Chờ TB / luật tốt nhất": s.r_best.mean(),
            "Giảm chờ so với luật tốt nhất (%)": 100 * (1 - s.r_best.mean()),
            "JCT TB (giờ)": s.jct.mean(), "Chờ P95 (giờ)": s.p95.mean(), "Chờ max (giờ)": s.wmax.mean(),
            "Bounded slowdown TB": s.bsld.mean(), "Hiệu suất GPU": s.util.mean(),
            "CV giữa seed (%)": 100 * s.cv.mean() if s.runs.max() > 1 else 0.0,
            "Tỉ lệ best/worst seed": (runs.groupby("instance").avg_wait_h.max()
                                      / runs.groupby("instance").avg_wait_h.min()).mean(),
            "Gap tới best-known (%)": 100 * s.gap.mean(),
            "Hạng TB": s["rank"].mean(),
            "Thắng SAF (số instance)": int((s.set_index("instance").w < per[per.mkey == "SAF"]
                                            .set_index("instance").w).sum()),
            "Thắng SAF online (số instance)": int((s.set_index("instance").w < per[per.mkey == "SAF-online"]
                                                   .set_index("instance").w).sum()),
            "Thắng luật tốt nhất (số instance)": int((s.set_index("instance").w < per[per.mkey == "BEST-RULE"]
                                                      .set_index("instance").w).sum()),
            "Runtime TB (s)": s.rt.mean(), "Khả thi (%)": 100 * s.feas.mean(),
            "Số lần chạy": int(s.runs.sum()),
        })
    t3 = pd.DataFrame(rows)
    t3.to_csv(TAB / "T03_main_results.csv", index=False)
    print(t3.drop(columns=["key"]).round(3).to_string())

    # bảng theo instance
    piv = per.pivot(index="instance", columns="mkey", values="w")
    piv_sd = per.pivot(index="instance", columns="mkey", values="w_sd")
    t4 = pd.DataFrame(index=piv.index)
    for m in ["FIFO", "SJF", "SAF", "FIFO-online", "SJF-online", "SAF-online", "BEST-RULE", "RS", "GA", "SA",
              "CPSAT-eqtime", "CPSAT-60s"]:
        if m in piv:
            t4[viz.LABEL[m]] = [fmt_pm(a, b, 3) for a, b in zip(piv[m], piv_sd.get(m, piv[m] * np.nan))]
    cp = df[df.mkey == "CPSAT-60s"].set_index("instance")
    if not cp.empty:
        t4["Cận dưới CP-SAT (giờ)"] = cp["cp_bound_wait_h"].round(3)
        t4["Trạng thái CP-SAT"] = cp["cp_status"]
    t4["Best-known (giờ)"] = best_known.round(3)
    br = df[df.mkey == "BEST-RULE"].set_index("instance")["best_rule"]
    t4["Luật tốt nhất là"] = br.map(viz.LABEL)
    man = pd.read_csv(DATA / "instances_manifest.csv").set_index("name")
    t4.insert(0, "G (GPU)", man.loc[t4.index, "cap_gpus"])
    t4.to_csv(TAB / "T04_main_per_instance.csv")

    # kiểm định thống kê (Wilcoxon signed-rank trên trung bình theo instance, ghép cặp)
    tests = []
    pairs = [("GA", "SAF"), ("SA", "SAF"), ("RS", "SAF"), ("GA", "RS"), ("SA", "RS"), ("SA", "GA"),
             ("CPSAT-60s", "GA"), ("CPSAT-60s", "SA"), ("GA", "CPSAT-eqtime"),
             ("SAF-online", "SAF"), ("GA", "SAF-online"), ("SA", "SAF-online"), ("GA", "BEST-RULE"),
             ("SA", "BEST-RULE")]
    for a, b in pairs:
        if a not in piv or b not in piv:
            continue
        x, y = piv[a], piv[b]
        try:
            stat, pv = stats.wilcoxon(x, y, alternative="two-sided")
        except ValueError:
            stat, pv = np.nan, 1.0
        rel = (x - y) / y
        # Mann-Whitney theo từng instance (seed vs seed) nếu cả hai đều ngẫu nhiên
        n_sig_better = n_sig_worse = np.nan
        if a in ("GA", "SA", "RS") and b in ("GA", "SA", "RS"):
            n_sig_better = n_sig_worse = 0
            for inst in piv.index:
                xa = df[(df.mkey == a) & (df.instance == inst)].avg_wait_h
                xb = df[(df.mkey == b) & (df.instance == inst)].avg_wait_h
                _, p2 = stats.mannwhitneyu(xa, xb, alternative="two-sided")
                if p2 < 0.05:
                    if xa.median() < xb.median():
                        n_sig_better += 1
                    else:
                        n_sig_worse += 1
        tests.append({"So sánh (A vs B)": f"{viz.LABEL[a]} vs {viz.LABEL[b]}",
                      "Trung vị chênh lệch tương đối (A-B)/B (%)": 100 * np.median(rel),
                      "A tốt hơn ở (số instance /10)": int((x < y).sum()),
                      "p-value Wilcoxon": pv,
                      "Instance A tốt hơn có ý nghĩa (MWU p<0.05)": n_sig_better,
                      "Instance A kém hơn có ý nghĩa (MWU p<0.05)": n_sig_worse})
    t5 = pd.DataFrame(tests)
    m = len(t5)
    order = np.argsort(t5["p-value Wilcoxon"].to_numpy())
    holm = np.empty(m)
    running = 0.0
    for k, idx in enumerate(order):
        running = max(running, min(1.0, (m - k) * t5["p-value Wilcoxon"].iloc[idx]))
        holm[idx] = running
    t5["p-value (Holm)"] = holm
    t5.to_csv(TAB / "T05_stat_tests.csv", index=False)
    print(t5.round(4).to_string())

    SUMMARY["main"] = {r["key"]: {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                                  for k, v in r.items()} for r in rows}

    # ---- F03: dot plot tỉ lệ chờ / SAF (log) ----
    ms = [m for m in viz.ORDER if m in piv]
    fig, ax = plt.subplots(figsize=(7.2, 1.0 + 0.36 * len(ms)))
    for k, m in enumerate(ms):
        r = per[per.mkey == m].r
        ax.plot([r.min(), r.max()], [k, k], color=viz.COLOR[m], lw=1.4, alpha=0.7)
        ax.plot(r.mean(), k, "o", ms=8, color=viz.COLOR[m], mec="white", mew=1.5, zorder=3)
        ax.text(r.max() * 1.06, k, f"{r.mean():.2f}×", va="center", fontsize=8.5, color=viz.INK2,
                bbox={"fc": "white", "ec": "none", "pad": 0.6}, zorder=4)
    ax.axvline(1.0, color=viz.MUTED, lw=0.8)
    ax.set_xscale("log")
    ax.set_yticks(range(len(ms)), [viz.LABEL[m] for m in ms])
    ax.invert_yaxis()
    ax.set_xlabel("Thời gian chờ TB so với SAF + backfill (thang log; <1 là tốt hơn)")
    ax.set_title("Chất lượng nghiệm trên 10 cửa sổ test (chấm = TB, vạch = min–max giữa instance)")
    ax.grid(axis="y", visible=False)
    viz.save(fig, FIG / "F03_main_dotplot.png")

    # ---- F04: boxplot độ ổn định (mọi instance × seed) ----
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ms2 = [m for m in ["RS", "GA", "SA", "CPSAT-eqtime", "CPSAT-60s"] if m in piv]
    data = [df[df.mkey == m].ratio_saf.dropna().to_numpy() for m in ms2]
    bp = ax.boxplot(data, orientation="horizontal", widths=0.5, patch_artist=True, showfliers=True,
                    medianprops={"color": viz.INK, "lw": 1.4}, flierprops={"ms": 3, "mec": viz.MUTED})
    for patch, m in zip(bp["boxes"], ms2):
        patch.set(facecolor=viz.COLOR[m], alpha=0.25, edgecolor=viz.COLOR[m])
    ax.set_yticks(range(1, len(ms2) + 1), [viz.LABEL[m] for m in ms2])
    ax.invert_yaxis()
    ax.axvline(1.0, color=viz.MUTED, lw=0.8)
    ax.text(1.0, 0.45, " SAF", color=viz.INK2, fontsize=8, va="center")
    ax.set_xlabel("Chờ TB / chờ TB của SAF (mỗi điểm = 1 lần chạy; GA/SA/RS: 10 instance × 20 seed)")
    ax.set_title("Độ ổn định giữa các seed và instance")
    ax.grid(axis="y", visible=False)
    viz.save(fig, FIG / "F04_main_boxplot.png")

    # ---- F05: hội tụ ----
    hist = pd.read_csv(RESULTS / "convergence" / "main_hist.csv.gz")
    saf = df[df.mkey == "SAF"].set_index("instance").avg_wait_h
    hist["ratio"] = hist.best_wait_h / hist.instance.map(saf)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    ax = axes[0]
    for m in ["RS", "GA", "SA"]:
        h = hist[hist.method == m].groupby(["evals", "instance"]).ratio.mean().groupby("evals")
        mu = h.mean()
        ax.plot(mu.index, mu.values, color=viz.COLOR[m], label=viz.LABEL[m], lw=2)
        ax.text(mu.index[-1] * 1.08, mu.values[-1], f"{mu.values[-1]:.2f}", va="center", fontsize=8,
                color=viz.INK2)
    if "CPSAT-60s" in piv:
        cpr = per[per.mkey == "CPSAT-60s"].r.mean()
        ax.axhline(cpr, color=viz.INK, lw=1.0)
        ax.text(150, cpr, f" CP-SAT 60 s ({cpr:.2f})", va="bottom", fontsize=8, color=viz.INK)
    ax.axhline(1.0, color=viz.MUTED, lw=0.8)
    ax.text(150, 1.0, " SAF + backfill (1.00)", va="bottom", fontsize=8, color=viz.INK2)
    if "SAF-online" in piv:
        onr = per[per.mkey == "SAF-online"].r.mean()
        ax.axhline(onr, color=viz.COLOR["SAF-online"], lw=1.0, ls="--")
        ax.text(150, onr, f" SAF online ({onr:.2f})", va="bottom", fontsize=8, color=viz.COLOR["SAF-online"])
    ax.set_xscale("log")
    ax.set_xlabel("Số lần đánh giá hàm mục tiêu (thang log)")
    ax.set_ylabel("Best-so-far: chờ TB / SAF")
    ax.set_title("(a) Hội tụ: trung bình 10 instance × 20 seed")
    ax.set_xlim(right=hist.evals.max() * 1.6)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.93))
    ax = axes[1]
    inst0 = per[per.mkey == "SAF"].sort_values("w").instance.iloc[len(piv) // 2]
    for m in ["RS", "GA", "SA"]:
        h = hist[(hist.method == m) & (hist.instance == inst0)].groupby("evals").best_wait_h
        mu, sd = h.mean(), h.std()
        ax.plot(mu.index, mu.values * 60, color=viz.COLOR[m], label=viz.LABEL[m])
        ax.fill_between(mu.index, (mu - sd).values * 60, (mu + sd).values * 60, color=viz.COLOR[m], alpha=0.15, lw=0)
    ax.axhline(saf[inst0] * 60, color=viz.MUTED, lw=0.8)
    ax.text(150, saf[inst0] * 60, " SAF", va="bottom", fontsize=8, color=viz.INK2)
    ax.set_xscale("log")
    ax.set_xlabel("Số lần đánh giá (thang log)")
    ax.set_ylabel("Best-so-far chờ TB (phút)")
    ax.set_title(f"(b) Một instance ({inst0}); dải = ±1 std qua 20 seed")
    ax.legend(loc="upper right")
    fig.tight_layout()
    viz.save(fig, FIG / "F05_convergence.png")

    # số đánh giá để vượt SAF và để đạt 1% của kết quả cuối
    thr = []
    rs_final = df[df.mkey == "RS"].groupby("instance").avg_wait_h.mean()
    for (m, inst, seed), g in hist.groupby(["method", "instance", "seed"]):
        g = g.sort_values("evals")
        final = g.best_wait_h.iloc[-1]
        tgt5 = g[g.best_wait_h <= 1.05 * best_known[inst]].evals
        tgt_rs = g[g.best_wait_h <= rs_final[inst]].evals
        within = g[g.best_wait_h <= final * 1.01].evals
        thr.append({"method": m, "instance": inst, "seed": seed,
                    "evals_to_5pct_best": tgt5.iloc[0] if len(tgt5) else np.nan,
                    "evals_to_RS_final": tgt_rs.iloc[0] if len(tgt_rs) else np.nan,
                    "evals_to_within_1pct_final": within.iloc[0]})
    thr = pd.DataFrame(thr)
    t_thr = thr.groupby("method").agg(
        ti_le_dat_5pct_best=("evals_to_5pct_best", lambda s: s.notna().mean()),
        evals_dat_5pct_best_trung_vi=("evals_to_5pct_best", "median"),
        evals_bang_RS_20k_trung_vi=("evals_to_RS_final", "median"),
        evals_on_dinh_1pct_trung_vi=("evals_to_within_1pct_final", "median")).reset_index()
    t_thr.to_csv(TAB / "T03b_convergence_thresholds.csv", index=False)
    print(t_thr.to_string())
    SUMMARY["convergence"] = t_thr.set_index("method").to_dict(orient="index")

    # ---- F06: CP-SAT anytime ----
    pf = RESULTS / "convergence" / "main_cpsat_progress.csv"
    if pf.exists():
        prog = pd.read_csv(pf)
        insts = list(piv.index[:3])
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.1), sharey=False)
        for ax, inst in zip(axes, insts):
            g = prog[(prog.instance == inst) & (prog.variant == "CPSAT-60s")].sort_values("t_s")
            if g.empty:
                continue
            tt = np.r_[g.t_s.to_numpy(), 60.0]
            ax.step(tt, np.r_[g.obj_wait_h.to_numpy(), g.obj_wait_h.iloc[-1]] * 60, where="post", color=viz.INK,
                    label="CP-SAT: nghiệm tốt nhất")
            ax.step(tt, np.r_[g.bound_wait_h.to_numpy(), g.bound_wait_h.iloc[-1]] * 60, where="post",
                    color=viz.MUTED, label="CP-SAT: cận dưới")
            ga_m = per[(per.mkey == "GA") & (per.instance == inst)].w.iloc[0] * 60
            ax.axhline(ga_m, color=viz.COLOR["GA"], lw=1.2, label="GA (TB 20 seed)")
            ax.axhline(saf[inst] * 60, color=viz.COLOR["SAF"], lw=0.8, label="SAF")
            ax.set_xscale("log")
            ax.set_xlabel("Thời gian (s, log)")
            ax.set_title(inst.replace("test_", ""), fontsize=9)
        axes[0].set_ylabel("Chờ TB (phút)")
        hs, ls = axes[0].get_legend_handles_labels()
        fig.suptitle("CP-SAT theo thời gian: nghiệm tốt nhất (đen) và cận dưới (xám)", x=0.01, ha="left",
                     fontsize=10.5, weight="bold")
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        fig.legend(hs, ls, loc="lower center", ncol=4, fontsize=8.5)
        viz.save(fig, FIG / "F06_cpsat_anytime.png")
    return df, per


# ----------------------------------------------------------------------------------------
# 3) Diễn giải nghiệm: hồ sơ GPU + timeline job
# ----------------------------------------------------------------------------------------
def interpret_solution():
    tuned = json.loads((ROOT / "configs" / "tuned.json").read_text(encoding="utf-8"))
    name = instances_of("test")[1]
    inst = load_instance(name)
    S_fifo, w_fifo = evaluate_order(inst, rule_order(inst, "FIFO"))
    S_saf, w_saf = evaluate_order(inst, rule_order(inst, "SAF"))
    res = run_ga(inst, GAConfig(**tuned["GA"]), 20000, seed=0)
    S_ga, w_ga = evaluate_order(inst, res.best_order)
    horizon = float(np.percentile(np.r_[S_fifo + inst.p, S_ga + inst.p], 90)) / 3600
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True)
    for ax, (lab, S, w, col) in zip(axes, [("SAF + backfill", S_saf, w_saf, viz.COLOR["SAF"]),
                                           ("GA", S_ga, w_ga, viz.COLOR["GA"])]):
        t, u = usage_profile(S, inst.p, inst.g)
        tt = np.r_[0, t] / 3600
        uu = np.r_[0, u] / 100
        ax.fill_between(tt, uu, step="post", color=col, alpha=0.18, lw=0)
        ax.step(tt, uu, where="post", color=col, lw=1.2)
        ax.axhline(inst.cap / 100, color=viz.INK, lw=1.0)
        ax.text(horizon, inst.cap / 100, f" G = {inst.cap / 100:.0f} GPU", va="bottom", ha="right", fontsize=8,
                color=viz.INK)
        # khoảng thời gian ràng buộc năng lực "gần chặt" (>= 95% G)
        dt = np.diff(np.r_[t, t[-1]])
        tight = float(dt[u >= 0.95 * inst.cap].sum()) / 3600
        ax.set_ylabel("GPU đang dùng")
        ax.set_title(f"{lab}: chờ TB = {w / 60:.1f} phút; thời gian dùng ≥95% G: {tight:.1f} giờ", fontsize=9.5)
        ax.set_xlim(0, horizon)
    axes[-1].set_xlabel("Thời gian từ đầu cửa sổ (giờ)")
    fig.tight_layout()
    viz.save(fig, FIG / "F07_usage_profile.png")

    # timeline: chờ (xám mảnh) + chạy (thanh màu); sắp theo thời điểm đến
    order = np.argsort(inst.r, kind="stable")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    for ax, (lab, S, col) in zip(axes, [("SAF + backfill", S_saf, viz.COLOR["SAF"]), ("GA", S_ga, viz.COLOR["GA"])]):
        for y, j in enumerate(order):
            r, s, e = inst.r[j] / 3600, S[j] / 3600, (S[j] + inst.p[j]) / 3600
            if s > r:
                ax.plot([r, s], [y, y], color="#d03b3b", lw=1.0, alpha=0.8)
            ax.plot([s, e], [y, y], color=col, lw=2.2, solid_capstyle="butt")
        ax.set_xlim(0, horizon)
        ax.invert_yaxis()
        ax.set_xlabel("Thời gian (giờ)")
        wait = (S - inst.r)
        ax.set_title(f"{lab}: {int((wait > 0).sum())} job phải chờ; chờ max {wait.max() / 3600:.1f} giờ", fontsize=9.5)
        ax.grid(axis="y", visible=False)
    axes[0].set_ylabel("Job (sắp theo thời điểm đến)")
    axes[1].plot([], [], color="#d03b3b", lw=1.2, label="đoạn chờ trong hàng đợi")
    axes[1].plot([], [], color=viz.COLOR["GA"], lw=2.2, label="đoạn đang chạy")
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    viz.save(fig, FIG / "F08_job_timeline.png")
    act = {"instance": name, "cap_gpus": inst.cap / 100, "wait_fifo_min": w_fifo / 60, "wait_saf_min": w_saf / 60,
           "wait_ga_min": w_ga / 60,
           "jobs_waiting_ga": int(((S_ga - inst.r) > 0).sum()), "jobs_waiting_saf": int(((S_saf - inst.r) > 0).sum()),
           "release_active_ga": int(((S_ga - inst.r) == 0).sum())}
    SUMMARY["interpret"] = act
    print(act)


# ----------------------------------------------------------------------------------------
# 4) Mở rộng
# ----------------------------------------------------------------------------------------
def scalability():
    f = RUNS / "scale_meta.csv"
    if not f.exists():
        return
    df = pd.read_csv(f)
    if (RUNS / "scale_cpsat.csv").exists():
        df = pd.concat([df, pd.read_csv(RUNS / "scale_cpsat.csv")], ignore_index=True)
    df = pd.concat([df, load_online("scale")], ignore_index=True)
    df["mkey"] = mkey(df)
    df = add_ratios(df)
    t = df.groupby(["n", "mkey"]).agg(ratio_saf=("ratio_saf", "mean"), ratio_sd=("ratio_saf", "std"),
                                      ratio_safon=("ratio_safon", "mean"),
                                      wait_h=("avg_wait_h", "mean"), runtime_s=("runtime_s", "mean"),
                                      feasible=("feasible", "mean")).reset_index()
    if "cp_bound_wait_h" in df:
        cp = df[df.mkey == "CPSAT-60s"].copy()
        cp["gap"] = (cp.cp_obj_wait_h - cp.cp_bound_wait_h) / cp.cp_obj_wait_h
        cpt = cp.groupby("n").agg(cp_gap=("gap", "mean"), cp_optimal=("cp_status", lambda s: (s == "OPTIMAL").sum()),
                                  cp_runtime=("runtime_s", "mean")).reset_index()
        cpt.to_csv(TAB / "T06b_scalability_cpsat.csv", index=False)
        print(cpt.to_string())
        SUMMARY["scal_cpsat"] = cpt.to_dict(orient="records")
    t.to_csv(TAB / "T06_scalability.csv", index=False)
    print(t.round(3).to_string())
    SUMMARY["scalability"] = t.round(4).to_dict(orient="records")
    cpsat_long(df)
    timing = TAB / "timing_sequential.csv"
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    ax = axes[0]
    if timing.exists():
        tm = pd.read_csv(timing)
        for m in ["GA", "SA", "RS"]:
            s = tm[tm.method == m]
            ax.plot(s.n, s.runtime_s_median, "o-", color=viz.COLOR[m], label=viz.LABEL[m], ms=5)
        d = tm.groupby("n").decode_us.first()
        ax.plot(d.index, d.values * 20000 / 1e6, color=viz.MUTED, lw=1.0, label="20,000 × chi phí giải mã")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([25, 50, 100, 200, 400], ["25", "50", "100", "200", "400"])
    ax.set_xlabel("Số job n (thang log)")
    ax.set_ylabel("Thời gian 1 lần chạy (s, log)")
    ax.set_title("(a) Runtime tăng ~ n² (chạy tuần tự, 1 lõi)")
    _plain_log(ax)
    ax.legend()
    ax = axes[1]
    for m in ["SAF-online", "RS", "GA", "SA", "CPSAT-60s"]:
        s = t[t.mkey == m]
        if s.empty:
            continue
        ax.plot(s.n, s.ratio_saf, "o--" if m == "SAF-online" else "o-", color=viz.COLOR[m], label=viz.LABEL[m],
                ms=5)
    ax.axhline(1.0, color=viz.MUTED, lw=0.8)
    ax.text(25, 1.0, "SAF", va="bottom", fontsize=8, color=viz.INK2)
    ax.set_xscale("log", base=2)
    ax.set_xticks([25, 50, 100, 200, 400], ["25", "50", "100", "200", "400"])
    ax.set_xlabel("Số job n (thang log)")
    ax.set_ylabel("Chờ TB / SAF")
    ax.set_title("(b) Chất lượng ở ngân sách cố định 20,000 đánh giá")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.35 * (hi - lo))  # chừa chỗ cho chú giải phía trên các đường
    ax.legend(loc="upper center", ncol=3, fontsize=8)
    fig.tight_layout()
    viz.save(fig, FIG / "F09_scalability.png")


def cpsat_long(scale_df: pd.DataFrame):
    """CP-SAT chạy lâu trên instance nhỏ (n <= 50): số instance chứng minh tối ưu, cận dưới, và khoảng cách
    thật của GA/SA tới tối ưu (hoặc tới cận dưới nếu chưa chứng minh được)."""
    f = RUNS / "scale_cpsat_long.csv"
    if not f.exists():
        return
    cl = pd.read_csv(f)
    rows = []
    for r in cl.itertuples():
        d = scale_df[scale_df.instance == r.instance]
        sa = d[d.mkey == "SA"].avg_wait_h
        ga = d[d.mkey == "GA"].avg_wait_h
        cp60 = d[d.mkey == "CPSAT-60s"].avg_wait_h
        best_meta = min(sa.min(), ga.min())
        ub = min(r.avg_wait_h, best_meta)  # nghiệm tốt nhất biết được (cận trên)
        lb = r.cp_bound_wait_h
        opt = r.cp_status == "OPTIMAL"
        rows.append({
            "instance": r.instance, "n": int(r.n), "cp_status": r.cp_status, "time_limit_s": r.cp_time_limit,
            "cp_long_wait_h": r.avg_wait_h, "cp_long_bound_h": lb,
            "cp_long_gap_pct": 100 * (r.avg_wait_h - lb) / r.avg_wait_h if r.avg_wait_h > 0 else 0.0,
            "cp60_wait_h": float(cp60.iloc[0]) if len(cp60) else np.nan,
            "sa_mean_h": sa.mean(), "ga_mean_h": ga.mean(),
            # max(0, ·) và làm tròn: loại nhiễu dấu phẩy động (~1e-14) khi SA trùng đúng nghiệm tốt nhất
            "sa_gap_to_best_pct": max(0.0, round(100 * (sa.mean() - ub) / ub, 9)) if ub > 0 else 0.0,
            "sa_gap_to_bound_pct": max(0.0, round(100 * (sa.mean() - lb) / sa.mean(), 9)) if sa.mean() > 0 else 0.0,
            "sa_hit_opt": float(np.mean(np.abs(sa.to_numpy() - r.avg_wait_h) < 1e-9)) if opt else np.nan,
            "ga_hit_opt": float(np.mean(np.abs(ga.to_numpy() - r.avg_wait_h) < 1e-9)) if opt else np.nan,
        })
    t = pd.DataFrame(rows).sort_values(["n", "instance"])
    t.to_csv(TAB / "T06c_cpsat_long.csv", index=False)
    print(t.round(4).to_string())
    SUMMARY["cpsat_long"] = t.round(5).to_dict(orient="records")


# ----------------------------------------------------------------------------------------
# 5) Tổng quát hóa
# ----------------------------------------------------------------------------------------
def generalization(main_df):
    f = RUNS / "gen_meta.csv"
    if not f.exists():
        return
    df = pd.read_csv(f)
    if (RUNS / "gen_cpsat.csv").exists():
        df = pd.concat([df, pd.read_csv(RUNS / "gen_cpsat.csv")], ignore_index=True)
    df = pd.concat([df, load_online("gen")], ignore_index=True)
    df["mkey"] = mkey(df)
    df = add_ratios(df)
    df["pool"] = df.instance.str.split("_").str[1]
    m2 = main_df.copy()
    m2["pool"] = "V100 (test)"
    allp = pd.concat([m2, df], ignore_index=True)
    per = allp.groupby(["pool", "mkey", "instance"]).ratio_saf.mean().reset_index()
    t = per.groupby(["pool", "mkey"]).ratio_saf.agg(["mean", "std", "min", "max"]).reset_index()
    fifo = allp.groupby(["pool", "mkey", "instance"]).ratio_fifo.mean().groupby(["pool", "mkey"]).mean()
    t["giam_so_voi_FIFO_pct"] = 100 * (1 - t.set_index(["pool", "mkey"]).index.map(fifo))
    on = allp.groupby(["pool", "mkey", "instance"]).ratio_safon.mean().groupby(["pool", "mkey"]).mean()
    t["ratio_safon"] = t.set_index(["pool", "mkey"]).index.map(on)
    # số instance mà phương pháp tốt hơn MỌI luật (offline SGS + online) của cùng instance
    rule_min = allp[allp.mkey.isin(viz.RULES_ALL)].groupby("instance").avg_wait_h.min()
    wins = allp.groupby(["pool", "mkey", "instance"]).avg_wait_h.mean().reset_index()
    wins["win"] = wins.avg_wait_h < wins.instance.map(rule_min) - 1e-12
    wins["tie"] = (wins.avg_wait_h - wins.instance.map(rule_min)).abs() <= 1e-12
    t["thang_moi_luat"] = t.set_index(["pool", "mkey"]).index.map(wins.groupby(["pool", "mkey"]).win.sum())
    t["hoa_luat_tot_nhat"] = t.set_index(["pool", "mkey"]).index.map(wins.groupby(["pool", "mkey"]).tie.sum())
    t["so_instance"] = t.set_index(["pool", "mkey"]).index.map(wins.groupby(["pool", "mkey"]).size())
    t.to_csv(TAB / "T07_generalization.csv", index=False)
    print(t.round(3).to_string())
    SUMMARY["generalization"] = t.round(4).to_dict(orient="records")
    pools = ["V100 (test)", "T4", "P100"]
    ms = ["SJF", "SAF-online", "RS", "GA", "SA", "CPSAT-60s"]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    w = 0.14
    for k, m in enumerate(ms):
        for i, pool in enumerate(pools):
            s = t[(t.pool == pool) & (t.mkey == m)]
            if s.empty:
                continue
            x = i + (k - (len(ms) - 1) / 2) * w
            ax.plot([x, x], [s["min"].iloc[0], s["max"].iloc[0]], color=viz.COLOR[m], lw=1.2, alpha=0.7)
            lab_m = "CP-SAT (60 s V100 / 30 s T4, P100)" if m == "CPSAT-60s" else viz.LABEL[m]
            ax.plot(x, s["mean"].iloc[0], "o", ms=7, color=viz.COLOR[m], mec="white", mew=1.2,
                    label=lab_m if i == 0 else None)
    ax.axhline(1.0, color=viz.MUTED, lw=0.8)
    ax.text(-0.45, 1.0, "SAF", va="bottom", fontsize=8, color=viz.INK2)
    ax.set_yscale("log")
    ax.set_xticks(range(len(pools)), ["V100 (huấn luyện)", "T4 (suy luận, chia sẻ GPU)", "P100"])
    ax.set_ylabel("Chờ TB / SAF (log)")
    ax.set_title("Tổng quát hóa sang pool GPU khác (tham số giữ nguyên từ V100)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.grid(axis="x", visible=False)
    viz.save(fig, FIG / "F10_generalization.png")


# ----------------------------------------------------------------------------------------
# 6) Robustness
# ----------------------------------------------------------------------------------------
def robustness():
    f = RUNS / "robustness.csv"
    if not f.exists():
        return
    df = pd.concat([pd.read_csv(f), load_online("noise"), load_online("capacity")], ignore_index=True)
    df["mkey"] = df["method"]
    # (a) nhiễu thời lượng: chuẩn hóa theo SAF biết chính xác (sigma=0) của cùng instance
    nz = df[df.exp == "noise"].copy()
    ref = nz[(nz.method == "SAF") & (nz.sigma == 0)].set_index("instance").avg_wait_h
    nz["ratio_oracle_saf"] = nz.avg_wait_h / nz.instance.map(ref)
    ta = nz.groupby(["sigma", "method", "instance"]).ratio_oracle_saf.mean().groupby(["sigma", "method"]) \
        .agg(["mean", "std"]).reset_index()
    ta.to_csv(TAB / "T08a_robust_noise.csv", index=False)
    print(ta.round(3).to_string())
    SUMMARY["noise"] = ta.round(4).to_dict(orient="records")
    # (b) năng lực
    cpd = df[df.exp == "capacity"].copy()
    cpd = add_ratios(cpd, by=["kappa"])
    tb = cpd.groupby(["kappa", "method", "instance"]).agg(w=("avg_wait_h", "mean"), r=("ratio_saf", "mean"),
                                                          rf=("ratio_fifo", "mean"), ro=("ratio_safon", "mean")) \
        .groupby(["kappa", "method"]) \
        .agg(wait_h=("w", "mean"), ratio_saf=("r", "mean"), ratio_saf_sd=("r", "std"), ratio_fifo=("rf", "mean"),
             ratio_safon=("ro", "mean")).reset_index()
    # số instance (/10) mà phương pháp tốt hơn SAF online ở cùng kappa
    wk = cpd.groupby(["kappa", "method", "instance"]).avg_wait_h.mean().unstack("method")
    if "SAF-online" in wk:
        win = {m: wk[m].lt(wk["SAF-online"] - 1e-12).groupby(level="kappa").sum() for m in wk.columns}
        tb["thang_SAF_online"] = [int(win[m].get(k, 0)) for k, m in zip(tb.kappa, tb.method)]
    tb.to_csv(TAB / "T08b_robust_capacity.csv", index=False)
    print(tb.round(3).to_string())
    SUMMARY["capacity"] = tb.round(4).to_dict(orient="records")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    ax = axes[0]
    for m in ["FIFO", "SJF", "SAF", "SAF-online", "GA", "SA"]:
        s = ta[ta.method == m]
        ax.plot(s.sigma, s["mean"], "o--" if m == "SAF-online" else "o-", color=viz.COLOR[m], label=viz.LABEL[m],
                ms=5)
    ax.axhline(1.0, color=viz.MUTED, lw=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("σ của sai số dự báo thời lượng (p̂ = p·exp(σz), z ~ N(0,1))")
    ax.set_ylabel("Chờ TB / SAF biết chính xác (log)")
    ax.set_title("(a) Sai số dự báo thời lượng làm giảm lợi ích")
    _plain_log(ax)
    ax = axes[1]
    for m in ["FIFO", "SJF", "SAF", "SAF-online", "GA", "SA"]:
        s = tb[tb.method == m]
        ax.plot(s.kappa, s.wait_h * 60, "o--" if m == "SAF-online" else "o-", color=viz.COLOR[m],
                label=viz.LABEL[m], ms=5)
    ax.set_yscale("log")
    ax.set_xlabel("κ = năng lực cụm G / nhu cầu đỉnh (ràng buộc càng chặt khi κ nhỏ)")
    ax.set_ylabel("Chờ TB (phút, log)")
    ax.set_title("(b) Độ chặt của ràng buộc năng lực GPU")
    _plain_log(ax)
    hs, ls = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(hs, ls, loc="lower center", ncol=len(ls), fontsize=8.5)
    viz.save(fig, FIG / "F11_robustness.png")


# ----------------------------------------------------------------------------------------
# 7) Độ nhạy tham số (từ tập tune)
# ----------------------------------------------------------------------------------------
def sensitivity():
    ga = pd.read_csv(TAB / "tune_GA.csv")
    sa = pd.read_csv(TAB / "tune_SA.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [3, 4]})
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue_seq", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    for ax, d, rk, ck, title in [(axes[0], ga, "ga_pop_size", "ga_pm", "GA: kích thước quần thể × xác suất đột biến"),
                                 (axes[1], sa, "sa_insertion_frac", "sa_T0", "SA: tỉ lệ phép chèn × nhiệt độ đầu T0")]:
        piv = d.pivot(index=rk, columns=ck, values="mean")
        vmin, vmax = min(ga["mean"].min(), sa["mean"].min()), max(ga["mean"].max(), sa["mean"].max())
        im = ax.imshow(piv.to_numpy(), cmap=cmap.reversed(), vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(piv.shape[1]), [str(c) for c in piv.columns])
        ax.set_yticks(range(piv.shape[0]), [str(c) for c in piv.index])
        ax.set_xlabel(ck.replace("ga_", "").replace("sa_", ""))
        ax.set_ylabel(rk.replace("ga_", "").replace("sa_", ""))
        ax.grid(False)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.to_numpy()[i, j]
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8.5,
                        color="white" if (v - vmin) / (vmax - vmin + 1e-12) < 0.45 else viz.INK)
        ax.set_title(title, fontsize=9.5)
    fig.colorbar(im, ax=axes, shrink=0.85, label="Chờ TB / SAF (tập tune; nhỏ = tốt)")
    viz.save(fig, FIG / "F12_sensitivity.png")
    SUMMARY["tuning"] = {"GA_range": [float(ga["mean"].min()), float(ga["mean"].max())],
                         "SA_range": [float(sa["mean"].min()), float(sa["mean"].max())]}


# ----------------------------------------------------------------------------------------
# 8) Ablation + ngân sách
# ----------------------------------------------------------------------------------------
def ablation_budget(main_df):
    f = RUNS / "ablation_budget.csv"
    if not f.exists():
        return
    df = pd.read_csv(f)
    saf = main_df[main_df.mkey == "SAF"].set_index("instance").avg_wait_h
    df["ratio_saf"] = df.avg_wait_h / df.instance.map(saf)
    ab = df[df.exp == "ablation"]
    per = ab.groupby(["variant", "instance"]).ratio_saf.mean().reset_index()
    t = per.groupby("variant").ratio_saf.agg(["mean", "std"]).reset_index()
    seedcv = ab.groupby(["variant", "instance"]).avg_wait_h.agg(lambda s: s.std() / s.mean()).groupby("variant").mean()
    t["cv_seed_pct"] = 100 * t.variant.map(seedcv)
    full = per[per.variant == "GA-full"].set_index("instance").ratio_saf
    fullsa = per[per.variant == "SA-full"].set_index("instance").ratio_saf
    pv = []
    for v in t.variant:
        ref = full if v.startswith("GA") else fullsa
        x = per[per.variant == v].set_index("instance").ratio_saf
        if v in ("GA-full", "SA-full"):
            pv.append(np.nan)
        else:
            pv.append(stats.wilcoxon(x.loc[ref.index], ref).pvalue)
    t["p_vs_full"] = pv
    order = ["GA-full", "GA-noseed", "GA-nocx", "GA-noelite", "SA-full", "SA-noseed", "HC (T0=0)"]
    t = t.set_index("variant").loc[[o for o in order if o in set(t.variant)]].reset_index()
    t.to_csv(TAB / "T09_ablation.csv", index=False)
    print(t.round(4).to_string())
    SUMMARY["ablation"] = t.round(4).to_dict(orient="records")

    bd = df[df.exp == "budget"]
    tb = bd.groupby(["method", "budget", "instance"]).ratio_saf.mean().groupby(["method", "budget"]) \
        .agg(["mean", "std"]).reset_index()
    rt = bd.groupby(["method", "budget"]).runtime_s.mean().rename("runtime_s").reset_index()
    tb = tb.merge(rt, on=["method", "budget"])
    tb.to_csv(TAB / "T10_budget.csv", index=False)
    print(tb.round(4).to_string())
    SUMMARY["budget"] = tb.round(4).to_dict(orient="records")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), gridspec_kw={"width_ratios": [5, 4]})
    ax = axes[0]
    labels = {"GA-full": "GA đầy đủ", "GA-noseed": "GA – bỏ khởi tạo bằng luật", "GA-nocx": "GA – bỏ lai ghép (OX)",
              "GA-noelite": "GA – bỏ elitism", "SA-full": "SA đầy đủ", "SA-noseed": "SA – khởi tạo ngẫu nhiên",
              "HC (T0=0)": "SA – bỏ ủ nhiệt (leo đồi, T0=0)"}
    for k, row in t.iterrows():
        col = viz.COLOR["GA"] if row.variant.startswith("GA") else viz.COLOR["SA"]
        x = per[per.variant == row.variant].ratio_saf
        ax.plot([x.min(), x.max()], [k, k], color=col, lw=1.2, alpha=0.6)
        ax.plot(row["mean"], k, "o", ms=7, color=col, mec="white", mew=1.2)
        ax.text(x.max() * 1.02, k, f"{row['mean']:.3f}", va="center", fontsize=8, color=viz.INK2)
    ax.set_yticks(range(len(t)), [labels.get(v, v) for v in t.variant])
    ax.invert_yaxis()
    ax.set_xlabel("Chờ TB / SAF (chấm = TB 10 instance; vạch = min–max)")
    ax.set_title("(a) Ablation: bỏ từng thành phần")
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    for m in ["GA", "SA"]:
        s = tb[tb.method == m]
        ax.plot(s.budget, s["mean"], "o-", color=viz.COLOR[m], label=viz.LABEL[m], ms=5)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(tb.budget.unique()), [f"{int(b / 1000) if b >= 1000 else b}k".replace("2k", "2.5k")
                                               if b != 2500 else "2.5k" for b in sorted(tb.budget.unique())])
    ax.set_xlabel("Ngân sách (số lần đánh giá, log2)")
    ax.set_ylabel("Chờ TB / SAF")
    ax.set_title("(b) Tăng ngân sách: lợi ích giảm dần")
    ax.legend()
    fig.tight_layout()
    viz.save(fig, FIG / "F13_ablation_budget.png")


# ----------------------------------------------------------------------------------------
# 9) Trade-off epsilon-constraint
# ----------------------------------------------------------------------------------------
def tradeoff():
    f = RUNS / "tradeoff.csv"
    if not f.exists():
        return
    df = pd.read_csv(f)
    df["mkey"] = mkey(df)
    insts = list(dict.fromkeys(df.instance))
    rows = []
    fig, axes = plt.subplots(1, len(insts), figsize=(4.0 * len(insts), 3.6))
    axes = np.atleast_1d(axes)
    for ax, inst in zip(axes, insts):
        d = df[df.instance == inst]
        for m in [m_ for m_ in ["FIFO", "SJF", "SAF", "SAF-online"] if (d.mkey == m_).any()]:
            s = d[d.mkey == m].iloc[0]
            ax.plot(s.max_wait_h, s.avg_wait_h * 60, "s", ms=7, color=viz.COLOR[m], mec="white")
            ax.annotate("SAF onl." if m == "SAF-online" else viz.LABEL[m].split(" ")[0],
                        (s.max_wait_h, s.avg_wait_h * 60), xytext=(4, -12) if m == "SAF-online" else (4, 4),
                        textcoords="offset points", fontsize=8, color=viz.INK2)
            rows.append({"instance": inst, "method": m, "eps_frac": np.nan, "avg_wait_h": s.avg_wait_h,
                         "max_wait_h": s.max_wait_h, "feasible_rate": 1.0})
        ga = d[d.mkey == "GA"].copy()
        ga["eps_frac"] = ga["eps_frac"].fillna(9.9)
        gm = ga.groupby("eps_frac").agg(avg=("avg_wait_h", "mean"), mx=("max_wait_h", "mean"),
                                        sat=("eps_satisfied", lambda s: s.fillna(True).astype(bool).mean())) \
            .reset_index().sort_values("mx")
        okm = gm.sat >= 0.5
        ax.plot(gm.mx[okm], gm.avg[okm] * 60, "o", color=viz.COLOR["GA"], ms=6, mec="white",
                label="GA + hàm phạt (TB 10 seed)")
        ax.plot(gm.mx[~okm], gm.avg[~okm] * 60, "o", ms=6, mfc="white", mec=viz.COLOR["GA"], mew=1.3,
                label="GA không thỏa ε (rỗng)")
        # mặt Pareto ước lượng từ mọi nghiệm khả thi tìm được
        pts = [(r.max_wait_h, r.avg_wait_h) for r in d.itertuples()
               if r.mkey in ("FIFO", "SJF", "SAF", "SAF-online", "CPSAT-minmax") or
               (r.mkey == "CPSAT-eps" and r.cp_status in ("OPTIMAL", "FEASIBLE"))]
        pts += [(r.mx, r.avg) for r in gm[okm].itertuples()]
        pts = sorted({(round(float(x), 6), round(float(y), 6)) for x, y in pts if np.isfinite(x) and np.isfinite(y)})
        front, best = [], np.inf
        for x, y in pts:
            if y < best:
                front.append((x, y))
                best = y
        ax.step([q[0] for q in front], [60 * q[1] for q in front], where="post", color=viz.MUTED, lw=1.0, zorder=0,
                label="mặt Pareto ước lượng")
        for _, rr in gm.iterrows():
            rows.append({"instance": inst, "method": "GA", "eps_frac": rr.eps_frac if rr.eps_frac != 9.9 else np.nan,
                         "avg_wait_h": rr.avg, "max_wait_h": rr.mx, "feasible_rate": rr.sat})
        cp = d[(d.mkey == "CPSAT-eps")].sort_values("eps_frac", ascending=False)
        ok = cp[cp.cp_status.isin(["OPTIMAL", "FEASIBLE"])]
        ax.plot(ok.max_wait_h, ok.avg_wait_h * 60, "D", color=viz.INK, ms=5, label="CP-SAT + ràng buộc cứng")
        for _, rr in cp.iterrows():
            rows.append({"instance": inst, "method": "CPSAT-eps", "eps_frac": rr.eps_frac,
                         "avg_wait_h": rr.get("avg_wait_h", np.nan), "max_wait_h": rr.get("max_wait_h", np.nan),
                         "feasible_rate": float(rr.cp_status in ("OPTIMAL", "FEASIBLE")), "status": rr.cp_status,
                         "eps_h": rr.get("eps_h", np.nan)})
        mm = d[d.mkey == "CPSAT-minmax"]
        if not mm.empty and mm.cp_status.iloc[0] in ("OPTIMAL", "FEASIBLE"):
            s = mm.iloc[0]
            ax.plot(s.max_wait_h, s.avg_wait_h * 60, "*", color=viz.INK, ms=12, label="CP-SAT min chờ-max")
            rows.append({"instance": inst, "method": "CPSAT-minmax", "eps_frac": np.nan, "avg_wait_h": s.avg_wait_h,
                         "max_wait_h": s.max_wait_h, "feasible_rate": 1.0, "status": s.cp_status})
        ax.set_yscale("log")
        _plain_log(ax)
        ax.set_xlabel("Thời gian chờ lớn nhất (giờ) – công bằng")
        ax.set_title(inst.replace("test_", ""), fontsize=9.5)
    axes[0].set_ylabel("Chờ TB (phút, log) – hiệu quả")
    hs, ls = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in ls:
                hs.append(h)
                ls.append(l)
    fig.suptitle("Trade-off hiệu quả – công bằng (ε-constraint): đi về góc dưới-trái là tốt", x=0.01, ha="left",
                 fontsize=10.5, weight="bold")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.legend(hs, ls, loc="lower center", ncol=len(ls), fontsize=8)
    viz.save(fig, FIG / "F14_tradeoff.png")
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "T11_tradeoff.csv", index=False)
    print(t.round(3).to_string())
    SUMMARY["tradeoff"] = t.round(4).to_dict(orient="records")


def main():
    setup_console()
    viz.setup()
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    fig_pipeline()
    data_overview()
    main_df, _ = main_results()
    interpret_solution()
    scalability()
    generalization(main_df)
    robustness()
    sensitivity()
    ablation_budget(main_df)
    tradeoff()
    save_json(SUMMARY, RESULTS / "summary.json")
    print("Đã ghi bảng vào", TAB, "và hình vào", FIG)


if __name__ == "__main__":
    main()
