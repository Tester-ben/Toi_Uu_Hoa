"""DEMO (Streamlit) – Lập lịch job AI trên cụm GPU dùng chung.

Chạy:   .venv\\Scripts\\streamlit run demo/app.py
Không cần Internet: dùng instance đã sinh sẵn trong data/processed/instances.

Luồng demo (3–5 phút):
  1. Chọn cửa sổ dữ liệu thật + số GPU của cụm (ràng buộc năng lực G).
  2. Chạy baseline (FIFO/SJF/SAF) và bộ tối ưu (GA/SA/RS) với ngân sách tùy chọn.
  3. Xem bảng chỉ số, đường hội tụ, hồ sơ dùng GPU (ràng buộc active) và timeline job.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gpusched import viz  # noqa: E402
from gpusched.algorithms import (GAConfig, SAConfig, evaluate_order, online_schedule, rule_order, run_cpsat, run_ga,  # noqa: E402
                                 run_random_search, run_sa)
from gpusched.core import check_feasibility, schedule_metrics, usage_profile  # noqa: E402
from gpusched.instance import load_instance, manifest  # noqa: E402

viz.setup()
plt = viz.plt
st.set_page_config(page_title="Tối ưu lập lịch GPU", layout="wide")

TUNED = json.loads((ROOT / "configs" / "tuned.json").read_text(encoding="utf-8"))


@st.cache_data
def get_manifest():
    return manifest()


st.title("Tối ưu hóa lập lịch job huấn luyện AI trên cụm GPU dùng chung")
st.caption("Dữ liệu thật: Alibaba PAI GPU Cluster Trace 2020 · Mục tiêu: min thời gian chờ trung bình · "
           "Ràng buộc: năng lực GPU G, thời điểm đến r_j, chạy liền mạch (gang, không ngắt)")

man = get_manifest()
with st.sidebar:
    st.header("1. Bài toán")
    split = st.selectbox("Tập instance", ["test", "tune", "scale", "genT4", "genP100"], index=0)
    names = man[man.split == split].name.tolist()
    name = st.selectbox("Cửa sổ dữ liệu thật", names, index=min(1, len(names) - 1))
    inst = load_instance(name)
    g_default = int(inst.cap / 100)
    G = st.slider("Năng lực cụm G (GPU) – ràng buộc", min_value=int(np.ceil(inst.g.max() / 100)),
                  max_value=int(max(g_default * 2, inst.meta["u_peak_pct"] / 100)), value=g_default)
    inst = inst.with_cap(G * 100)
    st.header("2. Phương pháp")
    methods = st.multiselect("Chạy", ["FIFO (không backfill)", "FIFO + backfill", "SJF + backfill",
                                      "SAF + backfill", "FIFO online", "SJF online", "SAF online",
                                      "Random Search", "GA", "SA", "CP-SAT"],
                             default=["FIFO + backfill", "SAF + backfill", "SAF online", "Random Search", "GA", "SA"],
                             help="Luật 'online' chỉ xếp các job đã đến và chạy ngay job vừa GPU trống (như bộ lập "
                                  "lịch thật); luật '+ backfill' xếp cả cửa sổ qua bộ giải mã SGS.")
    budget = st.select_slider("Ngân sách (số lần đánh giá)", options=[1000, 2500, 5000, 10000, 20000, 40000],
                              value=10000)
    seed = st.number_input("Seed", 0, 999, 0)
    cp_time = st.slider("Giới hạn thời gian CP-SAT (s)", 5, 60, 10)
    run = st.button("▶ Chạy tối ưu", type="primary")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Số job n", inst.n)
c2.metric("Năng lực G", f"{inst.cap / 100:.0f} GPU")
c3.metric("Nhu cầu đỉnh nếu không xếp hàng", f"{inst.meta['u_peak_pct'] / 100:.0f} GPU")
c4.metric("Tổng GPU-giờ", f"{(inst.g * inst.p).sum() / 100 / 3600:,.0f}".replace(",", " "))  # 2 415, không phải 2,415

if run:
    rows, curves, sched = [], {}, {}
    prog = st.progress(0.0, text="Đang chạy…")
    for k, m in enumerate(methods):
        if m.startswith("FIFO (không"):
            S, _ = evaluate_order(inst, rule_order(inst, "FIFO"), strict=True)
            rt = 0.0
        elif m in ("FIFO + backfill", "SJF + backfill", "SAF + backfill"):
            S, _ = evaluate_order(inst, rule_order(inst, m.split(" ")[0]))
            rt = 0.0
        elif m in ("FIFO online", "SJF online", "SAF online"):
            S = online_schedule(inst, m.split(" ")[0])
            rt = 0.0
        elif m == "Random Search":
            res = run_random_search(inst, budget, int(seed))
            S, _ = evaluate_order(inst, res.best_order)
            rt, curves[m] = res.runtime_s, (res.hist_evals, res.hist_best)
        elif m == "GA":
            res = run_ga(inst, GAConfig(**TUNED["GA"]), budget, int(seed))
            S, _ = evaluate_order(inst, res.best_order)
            rt, curves[m] = res.runtime_s, (res.hist_evals, res.hist_best)
        elif m == "SA":
            res = run_sa(inst, SAConfig(**TUNED["SA"]), budget, int(seed))
            S, _ = evaluate_order(inst, res.best_order)
            rt, curves[m] = res.runtime_s, (res.hist_evals, res.hist_best)
        else:
            res = run_cpsat(inst, float(cp_time), 8, int(seed), rule_order(inst, "SAF"))
            if res["S"] is None:
                st.warning(f"CP-SAT không tìm được nghiệm trong {cp_time}s")
                continue
            S, rt = res["S"], res["runtime_s"]
        chk = check_feasibility(S, inst.r, inst.p, inst.g, inst.cap)
        met = schedule_metrics(S, inst.r, inst.p, inst.g, inst.cap)
        rows.append({"Phương pháp": m, "Chờ TB (phút)": met["avg_wait_h"] * 60, "JCT TB (giờ)": met["avg_jct_h"],
                     "Chờ max (giờ)": met["max_wait_h"], "Job không phải chờ (%)": 100 * met["zero_wait_frac"],
                     "Khả thi": "✔" if chk["feasible"] else "✘", "GPU đỉnh": chk["peak_usage"] / 100,
                     "Thời gian chạy (s)": rt})
        sched[m] = S
        prog.progress((k + 1) / max(1, len(methods)), text=f"Xong {m}")
    prog.empty()
    st.session_state["demo_res"] = {"key": (name, G), "rows": rows, "curves": curves, "sched": sched}

res_state = st.session_state.get("demo_res")
if res_state and res_state["key"] == (name, G):
    rows, curves, sched = res_state["rows"], res_state["curves"], res_state["sched"]
    res_df = pd.DataFrame(rows)
    if "SAF + backfill" in res_df["Phương pháp"].values:
        ref = res_df.set_index("Phương pháp").loc["SAF + backfill", "Chờ TB (phút)"]
        res_df["So với SAF"] = res_df["Chờ TB (phút)"] / ref
    st.subheader("Kết quả (mọi nghiệm đều được kiểm tra ràng buộc độc lập)")
    # Mỗi cột một định dạng riêng: tránh kiểu "66.000 %" / "146.000 GPU" mà người đọc Việt dễ hiểu thành hàng nghìn
    fmt = {"Chờ TB (phút)": "{:.1f}", "JCT TB (giờ)": "{:.2f}", "Chờ max (giờ)": "{:.2f}",
           "Job không phải chờ (%)": "{:.0f}%", "GPU đỉnh": lambda x: f"{x:g}", "Thời gian chạy (s)": "{:.2f}",
           "So với SAF": "{:.2f}×"}
    st.dataframe(res_df.style.format({k: v for k, v in fmt.items() if k in res_df.columns}),
                 width="stretch", hide_index=True)
    st.caption("Cách đọc: **Chờ TB** = thời gian trung bình một job phải xếp hàng trước khi được chạy (mục tiêu: càng "
               "nhỏ càng tốt) · **JCT** = chờ + chạy · **Chờ max** = job phải chờ lâu nhất · **Khả thi ✔** = lịch không "
               "lúc nào dùng quá G GPU, không chạy job trước khi job được nộp, mỗi job chạy liền mạch trên đủ GPU · "
               "**GPU đỉnh** = số GPU dùng nhiều nhất cùng lúc (≤ G) · **So với SAF** < 1 nghĩa là tốt hơn luật SAF + "
               "backfill · số thập phân dùng dấu chấm (24.3 phút = hai mươi tư phút rưỡi, không phải hai mươi tư nghìn).")

    colA, colB = st.columns(2)
    with colA:
        st.markdown("**Hội tụ (best-so-far)**")
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        key = {"Random Search": "RS", "GA": "GA", "SA": "SA"}
        for m, (ev, hb) in curves.items():
            ax.plot(ev, hb / 60, color=viz.COLOR[key[m]], label=m)
        for m in ("SAF + backfill",):
            if m in sched:
                ax.axhline((sched[m] - inst.r).mean() / 60, color=viz.COLOR["SAF"], lw=0.9)
                ax.text(ax.get_xlim()[0] if curves else 0, (sched[m] - inst.r).mean() / 60, " SAF", va="bottom",
                        fontsize=8, color=viz.INK2)
        ax.set_xscale("log")
        ax.set_xlabel("Số lần đánh giá")
        ax.set_ylabel("Chờ TB (phút)")
        if curves:
            ax.legend()
        st.pyplot(fig)
        plt.close(fig)
    with colB:
        st.markdown("**Hồ sơ dùng GPU – ràng buộc năng lực G có active không?**")
        show = st.selectbox("Lịch hiển thị", list(sched.keys()), index=len(sched) - 1) if sched else None
        if show:
            S = sched[show]
            t, u = usage_profile(S, inst.p, inst.g)
            fig, ax = plt.subplots(figsize=(5.5, 3.2))
            ax.step(np.r_[0, t] / 3600, np.r_[0, u] / 100, where="post", color=viz.COLOR["GA"])
            ax.axhline(inst.cap / 100, color=viz.INK, lw=1)
            ax.set_xlim(0, np.percentile(S + inst.p, 90) / 3600)
            ax.set_xlabel("Giờ")
            ax.set_ylabel("GPU đang dùng")
            st.pyplot(fig)
            plt.close(fig)
    st.markdown("**Timeline job (đỏ = chờ, màu = chạy) – job sắp theo thời điểm đến**")
    if sched:
        sel = st.multiselect("So sánh", list(sched.keys()), default=list(sched.keys())[-2:])
        if sel:
            fig, axes = plt.subplots(1, len(sel), figsize=(5.5 * len(sel), 4.5), sharey=True, squeeze=False)
            order = np.argsort(inst.r, kind="stable")
            hor = max(np.percentile(sched[m] + inst.p, 90) for m in sel) / 3600
            for ax, m in zip(axes[0], sel):
                S = sched[m]
                for y, j in enumerate(order):
                    if S[j] > inst.r[j]:
                        ax.plot([inst.r[j] / 3600, S[j] / 3600], [y, y], color="#d03b3b", lw=1)
                    ax.plot([S[j] / 3600, (S[j] + inst.p[j]) / 3600], [y, y], color=viz.COLOR["GA"], lw=2)
                ax.set_xlim(0, hor)
                ax.invert_yaxis()
                ax.set_title(f"{m}: chờ TB {(S - inst.r).mean() / 60:.1f} phút", fontsize=9)
                ax.set_xlabel("Giờ")
            st.pyplot(fig)
            plt.close(fig)
else:
    st.info("Chọn cửa sổ dữ liệu, năng lực G và phương pháp ở thanh bên trái rồi bấm **Chạy tối ưu**. "
            "Gợi ý demo: giảm G để thấy ràng buộc chặt hơn, khoảng cách giữa FIFO và GA/SA tăng lên.")
    st.dataframe(pd.DataFrame({"r_j (giờ)": inst.r / 3600, "p_j (giờ)": inst.p / 3600, "g_j (GPU)": inst.g / 100})
                 .head(15).style.format({"r_j (giờ)": "{:.2f}", "p_j (giờ)": "{:.2f}", "g_j (GPU)": lambda x: f"{x:g}"}),
                 width="stretch")
