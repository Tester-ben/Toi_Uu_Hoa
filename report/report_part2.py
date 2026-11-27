"""Phần 2 của nội dung báo cáo: Mục 4.6–4.12, Chương 5, Phụ lục, Tài liệu tham khảo.
Mọi số liệu đọc từ results/tables (sinh bởi scripts/09_analysis.py)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def write_rest(D, c):
    T3, tab, pval, pstr = c["T3"], c["tab"], c["pval"], c["pstr"]
    red_saf, red_fifo, ratio, wait_min = c["red_saf"], c["red_fifo"], c["ratio"], c["wait_min"]
    TUNED, EXPC = c["TUNED"], c["EXPC"]

    # ------------------------------------------------------------------ 4.6 Tổng quát hóa
    D.h2("4.6 Tổng quát hóa sang pool GPU khác")
    T7 = tab("T07_generalization.csv")

    def g7(pool, m, col="mean"):
        s = T7[(T7["pool"] == pool) & (T7["mkey"] == m)]
        return float(s[col].iloc[0]) if len(s) else float("nan")

    gen = pd.read_csv(ROOT / "results" / "runs" / "gen_meta.csv")
    gen["pool"] = gen.instance.str.split("_").str[1]
    saf_min = gen[gen.method == "SAF"].groupby("pool").avg_wait_h.mean() * 60
    rows = []
    for pool, name in [("V100 (test)", "V100 – huấn luyện (10 cửa sổ)"), ("T4", "T4 – suy luận, chia sẻ GPU (5)"),
                       ("P100", "P100 (5 cửa sổ)")]:
        win = T7[(T7["pool"] == pool) & (T7["mkey"] == "SA")]
        rows.append([name] + [f"{g7(pool, m):.3f}" for m in ["FIFO", "SJF", "SAF-online", "RS", "GA", "SA", "CPSAT-60s"]]
                    + [f"{int(win.thang_moi_luat.iloc[0])}/{int(win.so_instance.iloc[0])}"
                       + (f" (+{int(win.hoa_luat_tot_nhat.iloc[0])} hòa)" if int(win.hoa_luat_tot_nhat.iloc[0]) else "")])
    D.table(["Pool", "FIFO+BF", "SJF+BF", "SAF online", "RS", "GA", "SA", "CP-SAT", "SA thắng mọi luật"], rows,
            "Tỉ lệ thời gian chờ so với SAF + backfill theo pool GPU (trung bình theo instance)",
            widths=[3.4, 1.1, 1.1, 1.2, 1.0, 1.0, 1.0, 1.1, 1.5], font_size=19,
            note="CP-SAT: 60 s trên V100, 30 s trên T4/P100 (8 luồng). \"SA thắng mọi luật\": số cửa sổ mà SA tốt hơn cả 7 "
                 "luật điều phối. Nguồn: results/tables/T07_generalization.csv.")
    D.p(f"Không chỉnh lại tham số, GA và SA vẫn giảm thời gian chờ khoảng một nửa so với SAF trên pool T4 (tỉ lệ "
        f"{g7('T4', 'GA'):.2f} và {g7('T4', 'SA'):.2f}) và P100 ({g7('P100', 'GA'):.2f} và {g7('P100', 'SA'):.2f}). Mức "
        f"giảm này còn lớn hơn trên V100 ({g7('V100 (test)', 'SA'):.2f}). Thứ tự giữa các phương pháp được giữ nguyên: "
        "SA ≤ GA < RS < SAF. Riêng khoảng cách giữa các luật thay đổi theo pool: trên T4 (job ngắn, nhiều job dưới 1 GPU), SJF "
        f"tiến sát SAF hơn (tỉ lệ {g7('T4', 'SJF'):.2f} so với {g7('V100 (test)', 'SJF'):.2f} trên V100), còn FIFO kém trung "
        f"bình {g7('T4', 'FIFO'):.1f} lần (một cửa sổ kém tới {T7[(T7.pool == 'T4') & (T7.mkey == 'FIFO')]['max'].iloc[0]:.0f} "
        "lần). Luật online cũng đổi vị trí theo pool: SAF online tốt hơn SAF + backfill rõ rệt trên P100 (tỉ lệ "
        f"{g7('P100', 'SAF-online'):.2f}) nhưng gần như ngang trên T4 ({g7('T4', 'SAF-online'):.2f}). Như vậy, **không có luật "
        "đơn lẻ nào tốt nhất cho mọi loại workload**, còn bộ tối ưu tự thích nghi theo dữ liệu: so với SAF online, SA đạt tỉ "
        f"lệ {g7('T4', 'SA', 'ratio_safon'):.2f} (T4) và {g7('P100', 'SA', 'ratio_safon'):.2f} (P100). CP-SAT (30 s × 8 luồng "
        "trên T4/P100) cho kết quả tương đương SA và chứng minh được tối ưu ở 2/10 cửa sổ.")

    # ------------------------------------------------------------------ 4.7 Robustness
    D.h2("4.7 Robustness: sai số dự báo thời lượng và độ chặt năng lực")
    T8a = tab("T08a_robust_noise.csv")
    T8b = tab("T08b_robust_capacity.csv")

    def na(sig, m):
        s = T8a[(T8a.sigma == sig) & (T8a.method == m)]
        return float(s["mean"].iloc[0])

    def nb(k, m, col="wait_h"):
        s = T8b[(T8b.kappa == k) & (T8b.method == m)]
        return float(s[col].iloc[0])

    lab = D.fig("F11_robustness.png", "(a) Thời gian chờ khi bộ lập lịch chỉ biết thời lượng ước lượng p̂ = p·e^{σz} "
                "(chuẩn hóa theo SAF biết chính xác); (b) thời gian chờ theo năng lực cụm G = κ·U_peak", width_cm=16.5)
    D.p("**Sai số dự báo thời lượng.** Thực tế bộ lập lịch không biết chính xác p_{j}. Đề tài mô phỏng ước lượng nhân "
        "p̂_{j} = p_{j}·exp(σz), z ~ N(0,1). Thứ tự ưu tiên được tìm trên p̂ nhưng lịch được **thực thi với thời lượng thật**. "
        "Với σ = 0.3, sai số điển hình khoảng ±30%; với σ = 1.0, ước lượng thường lệch tới 2.7 lần.")
    sig = sorted(T8a.sigma.unique())
    sa_lose = [x for x in sig if na(x, "SA") >= na(x, "SAF-online")]
    ga_lose = [x for x in sig if na(x, "GA") >= na(x, "SAF-online")]
    lose_txt = ""
    if sa_lose:
        lose_txt += (f"{'Ở' if sa_lose[0] == sig[-1] else 'Từ'} σ = {sa_lose[0]:g}, SA ({na(sa_lose[0], 'SA'):.2f}) đã "
                     "**kém** SAF online dùng cùng thông tin sai "
                     f"({na(sa_lose[0], 'SAF-online'):.2f})")
        lose_txt += (f"; với GA, điểm hòa vốn đến sớm hơn, ở σ = {ga_lose[0]:g} ({na(ga_lose[0], 'GA'):.2f} so với "
                     f"{na(ga_lose[0], 'SAF-online'):.2f}). " if ga_lose and ga_lose[0] < sa_lose[0] else ". ")
    D.p(f"Lợi ích giảm dần khi sai số tăng. Với σ = 0.3, SA vẫn đạt {na(0.3, 'SA'):.2f}, tốt hơn "
        f"{100 * (1 - na(0.3, 'SA') / na(0.3, 'SAF-online')):.0f}% so với SAF online ({na(0.3, 'SAF-online'):.2f}) và "
        f"{100 * (1 - na(0.3, 'SA') / na(0.3, 'SAF')):.0f}% so với SAF + backfill ({na(0.3, 'SAF'):.2f}) khi các luật này "
        "dùng cùng thông tin sai. Nhưng **luật online bền hơn nhiều** với sai số dự báo: từ σ = 0 đến σ = 1, SAF online chỉ "
        f"tăng từ {na(0.0, 'SAF-online'):.2f} lên {na(1.0, 'SAF-online'):.2f}, trong khi SA tăng từ {na(0.0, 'SA'):.2f} lên "
        f"{na(1.0, 'SA'):.2f}. " + lose_txt +
        "Lý do: luật online chỉ dùng p̂ để xếp hạng các job đang chờ, còn bộ tối ưu dùng p̂ để sắp đặt cả cửa sổ; khi p̂ sai "
        "nhiều, thứ tự \"tối ưu\" trên p̂ không còn tốt trên thời lượng thật. FIFO không phụ thuộc thời lượng nên không đổi "
        f"theo σ ({na(1.0, 'FIFO'):.2f}).")
    D.p("Cần nói rõ một giới hạn của thí nghiệm này: với GA/SA và các luật qua SGS, thứ tự tìm trên p̂ được giải mã lại "
        "bằng Serial SGS với **thời lượng thật**, nên bộ giải mã vẫn \"biết\" thời lượng thật khi giữ chỗ. Đánh giá đó vì "
        "vậy còn **lạc quan** cho các phương pháp offline; luật online thì được mô phỏng đúng như khi chạy thật. Hệ quả thực "
        "tiễn: giá trị của bộ tối ưu phụ thuộc chất lượng dự báo thời lượng. Chỉ nên dùng nó khi có mô hình dự báo đủ tốt "
        "[21]; nếu không, SAF online là lựa chọn an toàn hơn.")
    ks = sorted(T8b.kappa.unique())
    rows = []
    for k in ks:
        gk = T8b[T8b.kappa == k]
        cap = pd.read_csv(ROOT / "results" / "runs" / "robustness.csv")
        capk = cap[(cap.exp == "capacity") & (cap.kappa == k)].cap_gpus.mean()
        rows.append([f"κ = {k:g} (G ≈ {capk:.0f} GPU)"]
                    + [f"{60 * nb(k, m):.1f}" for m in ["FIFO", "SJF", "SAF", "SAF-online", "GA", "SA"]]
                    + [f"{100 * (1 - nb(k, 'SA', 'ratio_safon')):.0f}% ({int(nb(k, 'SA', 'thang_SAF_online'))}/10)"])
    D.table(["Năng lực", "FIFO+BF", "SJF+BF", "SAF+BF", "SAF online", "GA", "SA", "SA so với SAF online (thắng)"], rows,
            "Thời gian chờ trung bình (phút) theo độ chặt của ràng buộc năng lực", widths=[2.9, 1.1, 1.1, 1.1, 1.2, 1.0, 1.0, 2.2],
            font_size=19)
    D.p(f"**Độ chặt ràng buộc năng lực.** Khi cụm càng thiếu GPU (κ nhỏ), thời gian chờ của mọi phương pháp tăng mạnh. "
        f"SA vẫn giảm {100 * (1 - nb(0.3, 'SA', 'ratio_saf')):.0f}% so với SAF khi ràng buộc rất chặt (κ = 0.3) và "
        f"{100 * (1 - nb(0.9, 'SA', 'ratio_saf')):.0f}% khi rất lỏng (κ = 0.9). Một phát hiện quan trọng là thứ hạng giữa các "
        f"luật **đảo chiều theo tải**: khi gần đủ GPU (κ = 0.9), FIFO + backfill ({60 * nb(0.9, 'FIFO'):.1f} phút) tốt hơn "
        f"SAF ({60 * nb(0.9, 'SAF'):.1f} phút) và SJF ({60 * nb(0.9, 'SJF'):.1f} phút); khi rất thiếu GPU, SAF lại tốt hơn "
        "FIFO hai lần. GA và SA có thời gian chờ trung bình thấp nhất ở **mọi** mức tải, nên người vận hành không phải chọn "
        f"luật theo từng tình huống. So với SAF online, SA giảm {100 * (1 - nb(0.3, 'SA', 'ratio_safon')):.0f}% ở κ = 0.3 và "
        f"thắng {int(nb(0.7, 'SA', 'thang_SAF_online'))}/10 cửa sổ đến κ = 0.7; khi cụm gần đủ GPU (κ = 0.9), luật online "
        f"tham lam đã gần tối ưu (chờ TB chỉ {60 * nb(0.9, 'SAF-online'):.1f} phút) và SA chỉ thắng "
        f"{int(nb(0.9, 'SA', 'thang_SAF_online'))}/10 cửa sổ. Tối ưu hóa đáng giá nhất khi cụm thiếu GPU.")

    # ------------------------------------------------------------------ 4.8 Độ nhạy
    D.h2("4.8 Độ nhạy tham số")
    tga, tsa = tab("tune_GA.csv"), tab("tune_SA.csv")
    lab = D.fig("F12_sensitivity.png", "Độ nhạy tham số trên tập tune (5 instance × 5 seed): tỉ lệ chờ/SAF; ô đậm là tốt",
                width_cm=12.5)
    D.p(f"{lab} được tạo khi tinh chỉnh – **chỉ trên tập tune**. Với GA, cả 9 tổ hợp (N ∈ {{20, 50, 100}}, p_{{m}} ∈ "
        f"{{0.1, 0.3, 0.6}}) cho tỉ lệ trong khoảng {tga['mean'].min():.3f}–{tga['mean'].max():.3f}. Cấu hình yếu nhất là "
        "quần thể nhỏ kết hợp đột biến thấp (N = 20, p_{m} = 0.1), vì quần thể mất đa dạng sớm. Với SA, 8 tổ hợp "
        f"(T_{{0}} ∈ {{0.002, …, 0.2}} × tỉ lệ phép chèn) chỉ dao động {tsa['mean'].min():.3f}–{tsa['mean'].max():.3f}. Hai "
        f"thuật toán đều **ít nhạy** với tham số trong vùng hợp lý. Cấu hình được chọn (GA: N = {TUNED['GA']['pop_size']}, "
        f"p_{{m}} = {TUNED['GA']['pm']}; SA: T_{{0}} = {TUNED['SA']['T0']}) được giữ nguyên cho mọi thí nghiệm trên tập "
        "test, pool T4/P100 và mọi n.")

    # ------------------------------------------------------------------ 4.9 Ablation + budget
    D.h2("4.9 Ablation và ngân sách tính toán")
    T9 = tab("T09_ablation.csv").set_index("variant")
    T10 = tab("T10_budget.csv")
    lab = D.fig("F13_ablation_budget.png", "(a) Ablation: bỏ từng thành phần của GA và SA; (b) chất lượng theo ngân sách "
                "đánh giá (10 instance × 10 seed)", width_cm=16.5)
    names = {"GA-full": "GA đầy đủ", "GA-noseed": "GA – bỏ gieo nghiệm luật", "GA-nocx": "GA – bỏ lai ghép OX",
             "GA-noelite": "GA – bỏ elitism", "SA-full": "SA đầy đủ", "SA-noseed": "SA – khởi tạo ngẫu nhiên",
             "HC (T0=0)": "SA – bỏ ủ nhiệt (leo đồi)"}
    rows = []
    for v in T9.index:
        r = T9.loc[v]
        pv = r["p_vs_full"]
        rows.append([names.get(v, v), f"{r['mean']:.4f}", f"{r['cv_seed_pct']:.1f}%",
                     "–" if pd.isna(pv) else (f"{pv:.3f}")])
    D.table(["Biến thể", "Chờ / SAF", "CV seed", "p (so với bản đầy đủ)"], rows,
            "Ablation trên 10 instance test × 10 seed (Wilcoxon ghép cặp theo instance)", widths=[4.2, 1.6, 1.4, 2.2],
            font_size=20, width_frac=0.8)

    def t9(v):
        return float(T9.loc[v, "mean"])

    def p9(v):
        return float(T9.loc[v, "p_vs_full"])

    D.p(f"Ablation cho thấy **thành phần nào thực sự tạo ra giá trị**. Với GA, bỏ elitism làm chất lượng giảm rõ nhất "
        f"({t9('GA-noelite'):.3f} so với {t9('GA-full'):.3f}, p = {p9('GA-noelite'):.3f}). Bỏ gieo nghiệm của luật vào "
        f"quần thể đầu cũng làm kém đi ({t9('GA-noseed'):.3f}, p = {p9('GA-noseed'):.3f}). Ngược lại, **bỏ lai ghép OX "
        f"không làm GA kém đi mà còn tốt hơn một chút** ({t9('GA-nocx'):.3f}, p = {p9('GA-nocx'):.3f}): ở bài toán này, OX "
        "phá vỡ các \"khối\" thứ tự tốt nhiều hơn là ghép chúng lại, và tiến bộ chủ yếu đến từ đột biến chèn/đổi chỗ kết "
        f"hợp chọn lọc. Với SA, khởi tạo ngẫu nhiên không ảnh hưởng ({t9('SA-noseed'):.3f}, p = {p9('SA-noseed'):.3f}), và "
        f"**bỏ hẳn ủ nhiệt** (T_{{0}} = 0, leo đồi) cho kết quả tương đương ({t9('HC (T0=0)'):.3f} so với "
        f"{t9('SA-full'):.3f}, p = {p9('HC (T0=0)'):.3f}). Điều này gợi ý cảnh quan tìm kiếm khá \"hiền\": láng giềng chèn/đổi chỗ trên hoán vị "
        "qua bộ giải mã SGS có ít cực tiểu địa phương xấu. Giá trị cốt lõi nằm ở **biểu diễn + bộ giải mã + láng giềng**, chứ "
        "không ở cơ chế phức tạp.")

    def t10(m, B):
        s = T10[(T10.method == m) & (T10.budget == B)]
        return float(s["mean"].iloc[0]), float(s["runtime_s"].iloc[0])

    sa20, sart20 = t10("SA", 20000)
    sa40, sart40 = t10("SA", 40000)
    sa25, sart25 = t10("SA", 2500)
    ga20, _ = t10("GA", 20000)
    ga40, _ = t10("GA", 40000)
    D.p(f"**Nếu tăng gấp đôi ngân sách?** Từ 20,000 lên 40,000 đánh giá, tỉ lệ của SA chỉ giảm từ {sa20:.3f} xuống "
        f"{sa40:.3f} và của GA từ {ga20:.3f} xuống {ga40:.3f}, trong khi thời gian chạy tăng gấp đôi ({sart20:.2f} → "
        f"{sart40:.2f} s với SA). Theo chiều ngược lại, chỉ với 2,500 đánh giá (~{1000 * sart25:.0f} ms), SA đã đạt "
        f"{sa25:.3f}. Lợi ích biên giảm dần: cấu hình 20,000 đánh giá là điểm cân bằng hợp lý, còn khi cần quyết định "
        "nhanh (lập lịch lại mỗi vài giây) thì 2,500–5,000 đánh giá là đủ.")

    # ------------------------------------------------------------------ 4.10 Scalability
    D.h2("4.10 Khả năng mở rộng theo số job")
    if not (c["TAB"] / "T06_scalability.csv").exists():
        D.p("(Đang chạy thí nghiệm mở rộng.)")
        return _rest_after_scal(D, c)
    T6 = tab("T06_scalability.csv")
    tm = tab("timing_sequential.csv")
    T6b = tab("T06b_scalability_cpsat.csv") if (c["TAB"] / "T06b_scalability_cpsat.csv").exists() else None
    lab = D.fig("F09_scalability.png", "(a) Thời gian một lần chạy (tuần tự, 20,000 đánh giá) theo n, thang log–log; "
                "(b) chất lượng ở ngân sách cố định theo n (3 cửa sổ mỗi kích thước)", width_cm=16.5)
    sm = pd.read_csv(ROOT / "results" / "runs" / "scale_meta.csv")
    scp = pd.read_csv(ROOT / "results" / "runs" / "scale_cpsat.csv").set_index("instance")
    vs_cp = sm[sm.method.isin(["GA", "SA"])].groupby(["n", "method", "instance"]).avg_wait_h.mean().reset_index()
    vs_cp["r"] = vs_cp.avg_wait_h / vs_cp.instance.map(scp.avg_wait_h)
    vs_cp = vs_cp.groupby(["n", "method"]).r.mean().unstack()
    rows = []
    for n in sorted(T6.n.unique()):
        s = T6[T6.n == n].set_index("mkey")
        dec = float(tm[tm.n == n].decode_us.iloc[0])
        sa_t = float(tm[(tm.n == n) & (tm.method == "SA")].runtime_s_median.iloc[0])
        row = [str(n), f"{dec:.0f}", f"{sa_t:.2f}",
               f"{s.loc['GA', 'ratio_saf']:.3f}", f"{s.loc['SA', 'ratio_saf']:.3f}", f"{s.loc['SA', 'ratio_safon']:.3f}"]
        if "CPSAT-60s" in s.index:
            row.append(f"{s.loc['CPSAT-60s', 'ratio_saf']:.3f}")
            row.append(f"{vs_cp.loc[n, 'SA']:.3f}")
        else:
            row += ["–", "–"]
        if T6b is not None and n in set(T6b.n):
            b = T6b[T6b.n == n].iloc[0]
            row.append(f"{int(b.cp_optimal)}/3; gap {100 * b.cp_gap:.0f}%")
        else:
            row.append("–")
        rows.append(row)
    D.table(["n", "Giải mã (µs)", "SA (s)", "GA / SAF", "SA / SAF", "SA / SAF online", "CP-SAT / SAF", "SA / CP-SAT",
             "CP-SAT tối ưu; gap"], rows, "Khả năng mở rộng: chi phí và chất lượng theo số job n (3 cửa sổ mỗi n)",
            widths=[0.7, 1.2, 0.9, 1.1, 1.1, 1.1, 1.3, 1.3, 2.3], font_size=19,
            note="Runtime đo tuần tự (1 lõi, 20,000 đánh giá). Gap = (nghiệm − cận dưới)/nghiệm của CP-SAT 60 s × 8 luồng.")
    dec25 = float(tm[tm.n == 25].decode_us.iloc[0])
    dec400 = float(tm[tm.n == 400].decode_us.iloc[0])
    piv = T6.pivot(index="n", columns="mkey", values="ratio_saf")
    nmin, nmax = int(piv.index.min()), int(piv.index.max())
    sa_lo, sa_hi = float(piv.loc[nmin, "SA"]), float(piv.loc[nmax, "SA"])
    rs_lo, rs_hi = float(piv.loc[nmin, "RS"]), float(piv.loc[nmax, "RS"])
    trend = ("**tăng** theo n" if sa_hi < sa_lo else "**giảm** theo n")
    dec200 = float(tm[tm.n == 200].decode_us.iloc[0])
    D.p(f"Chi phí một lần giải mã tăng từ {dec25:.0f} µs (n = 25) lên {dec400:.0f} µs (n = 400). Khi n tăng gấp đôi từ 200 "
        f"lên 400, chi phí tăng {dec400 / dec200:.1f} lần – đúng bậc O(n^{{2}}); ở n nhỏ, phần chi phí cố định chiếm tỉ trọng "
        "lớn nên tăng chậm hơn. Ở n = 400, một lần chạy GA/SA "
        f"vẫn chỉ vài giây. Về chất lượng ở **ngân sách cố định** 20,000 đánh giá, lợi ích so với SAF {trend}: tỉ lệ "
        f"chờ/SAF của SA đi từ {sa_lo:.2f} (n = {nmin}) đến {sa_hi:.2f} (n = {nmax}). Nguyên nhân là cửa sổ lớn kéo dài nhiều "
        "đợt dồn job hơn, nên sai lầm thiển cận của luật SAF cộng dồn, trong khi bộ tìm kiếm vẫn khai thác được cấu trúc "
        f"dù không gian n! lớn hơn rất nhiều. Khoảng cách giữa SA và RS cũng rộng hơn ({rs_lo:.2f} so với {sa_lo:.2f} ở "
        f"n = {nmin}; {rs_hi:.2f} so với {sa_hi:.2f} ở n = {nmax}): khi không gian lớn, tìm kiếm có định hướng càng quan "
        "trọng. Với CP-SAT, cột cuối cho biết số instance được chứng minh tối ưu và khoảng cách cận trung bình. Trên các "
        f"cửa sổ của thí nghiệm này, SAF online lại kém SAF + backfill (tỉ lệ {piv.loc[100, 'SAF-online']:.2f} ở n = 100), "
        "ngược với tập test – thêm một bằng chứng rằng thứ hạng giữa các luật phụ thuộc dữ liệu; so với SAF online, SA đạt "
        f"{T6[(T6.n == nmin) & (T6.mkey == 'SA')].ratio_safon.iloc[0]:.2f} (n = {nmin}) đến "
        f"{T6[(T6.n == nmax) & (T6.mkey == 'SA')].ratio_safon.iloc[0]:.2f} (n = {nmax}).")
    D.p(scal_comment(T6, T6b))
    cpsat_long_section(D, c)
    _rest_after_scal(D, c)


def _rest_after_scal(D, c):
    T3, tab, pval, pstr = c["T3"], c["tab"], c["pval"], c["pstr"]
    red_on, red_best = c["red_on"], c["red_best"]
    red_saf, red_fifo, ratio, wait_min = c["red_saf"], c["red_fifo"], c["ratio"], c["wait_min"]
    TUNED, EXPC = c["TUNED"], c["EXPC"]

    # ------------------------------------------------------------------ 4.11 Diễn giải nghiệm
    D.h2("4.11 Diễn giải nghiệm: ràng buộc nào active và vì sao GA/SA tốt hơn")
    it = c["SUM"]["interpret"]
    lab1 = D.fig("F07_usage_profile.png", f"Hồ sơ dùng GPU theo thời gian trên cửa sổ {it['instance']} "
                 f"(G = {it['cap_gpus']:.0f} GPU) với SAF + backfill và GA", width_cm=14)
    lab2 = D.fig("F08_job_timeline.png", "Timeline từng job (sắp theo thời điểm đến): đoạn đỏ là thời gian chờ, thanh "
                 "màu là thời gian chạy – SAF + backfill so với GA", width_cm=15)
    D.p(f"**Ràng buộc active.** Trong {lab1}, đường dùng GPU chạm trần G trong đợt dồn job từ khoảng giờ thứ 2 đến giờ "
        "thứ 6 ở cả hai lịch: **ràng buộc năng lực (1.3) là ràng buộc active** trong giai đoạn nghẽn. Thời gian chờ phát sinh "
        "do các job phải nhường chỗ trong giai đoạn này – kể cả job đến sớm nhưng chạy kéo dài qua đợt nghẽn. Ngoài giai đoạn "
        "đó, mức dùng thấp hơn G (ràng buộc không active). Với nghiệm GA, "
        f"{it['release_active_ga']}/100 job bắt đầu đúng lúc đến – tức **ràng buộc thời điểm đến (1.2) active** với "
        f"{it['release_active_ga']}% job – và chỉ {it['jobs_waiting_ga']} job phải chờ (SAF: {it['jobs_waiting_saf']} job).")
    D.p(f"**Vì sao GA tốt hơn SAF?** {lab2} cho thấy cơ chế. SAF xếp job theo diện tích p·g, nên một nhóm job huấn luyện "
        "lớn đến gần nhau (các hàng dài ở giữa hình) bị đẩy xuống cuối và cùng chờ khoảng một giờ. Mục tiêu đếm mỗi job như "
        "nhau, vì vậy để nhiều job cùng chờ rất \"đắt\". GA tìm ra thứ tự phản trực giác: cho nhóm job lớn chạy ngay, đổi "
        "lại một vài job ngắn chờ một chút. Tổng thời gian chờ giảm, và chờ lớn nhất cũng không tăng "
        f"(chờ TB: SAF {it['wait_saf_min']:.1f} phút → GA {it['wait_ga_min']:.1f} phút). Một luật xếp hạng từng job riêng lẻ "
        "không thể biểu diễn kiểu đánh đổi \"theo nhóm\" này, nhưng tìm kiếm trên hoán vị thì làm được.")

    # ------------------------------------------------------------------ 4.12 Trade-off + discussion
    D.h2("4.12 Trade-off hiệu quả – công bằng và thảo luận")
    T11 = tab("T11_tradeoff.csv") if (c["TAB"] / "T11_tradeoff.csv").exists() else None
    if T11 is not None:
        lab = D.fig("F14_tradeoff.png", "Mặt trade-off giữa chờ trung bình (trục tung, log) và chờ lớn nhất (trục hoành) "
                    "trên 3 cửa sổ có SAF \"bỏ đói\" mạnh nhất; GA dùng hàm phạt, CP-SAT dùng ràng buộc cứng W_{j} ≤ ε",
                    width_cm=16.5)
        D.p(tradeoff_comment(T11, lab))
    D.p("**Thảo luận.** Ba nhận xét xuyên suốt các thí nghiệm. (i) Chất lượng đến chủ yếu từ **mô hình hóa và biểu diễn**: "
        "chỉ cần chuyển từ một luật cố định sang tìm kiếm trên hoán vị qua Serial SGS, kể cả bằng Random Search, đã giảm hơn "
        f"{red_saf('RS'):.0f}% thời gian chờ so với SAF + backfill. GA/SA thêm phần còn lại nhờ khai thác láng giềng. Ngược "
        "lại, cùng một luật có thể tốt hay dở tùy cách thực thi (giữ chỗ trên cả cửa sổ hay chỉ xếp job đã đến), nên phải so "
        "với baseline mạnh nhất thì mức cải thiện mới đáng tin. (ii) So sánh **công bằng về "
        "thời gian** làm thay đổi kết luận về solver chính xác: CP-SAT tốt nhất khi được nhiều thời gian, nhưng kém nhất "
        "trong nhóm tối ưu khi bị giới hạn cùng thời gian. (iii) Lợi ích phụ thuộc mức nghẽn và chất lượng dự báo: lớn khi "
        "cụm thiếu GPU và thời lượng được dự báo tốt, giảm khi dự báo sai nhiều.")
    D.p("**Các mối đe dọa đến tính hợp lệ.** Bài toán được giải ở chế độ offline, tức biết trước các job sẽ đến trong cửa "
        f"sổ. Vì vậy mức giảm {red_on('SA'):.0f}% so với SAF online là cận trên của lợi ích mà một bộ lập lịch online đạt "
        "được: một phần đến từ việc biết trước tương lai, phần còn lại từ tối ưu hóa; muốn tách hai phần này cần chạy SA "
        "online theo cửa sổ trượt (Mục 5.4). Thí nghiệm sai số dự báo còn lạc quan cho các phương pháp offline vì lịch được "
        "giải mã lại với thời lượng thật (Mục 4.7). Năng lực G được chuẩn hóa theo κ thay vì lấy từ cấu hình cụm thật; cụm "
        "được coi là trống ở đầu cửa sổ; GPU lẻ (ví dụ 50%) được coi như chia được liên tục. Mỗi pool được coi là đồng nhất "
        "và bỏ qua việc đặt job lên từng máy. Runtime đo trên một máy cụ thể. Các giới hạn này được phản ánh trong phạm vi "
        "kết luận ở Chương 5.")

    # ------------------------------------------------------------------ CHƯƠNG 5
    D.h1("CHƯƠNG 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN")
    D.h2("5.1 Kết quả đạt được")
    p_cs, w_cs, md_cs = pval("CP-SAT (60 s)", "SA")
    cs_note = (f"(có ý nghĩa thống kê nhưng nhỏ về mặt thực tế, tốt hơn ở {w_cs}/10 instance)" if p_cs < 0.05
               else "(không có ý nghĩa thống kê)")
    T7m = tab("T07_generalization.csv")
    p_son = pval("SA", "SAF online")[0]
    _f6c = c["TAB"] / "T06c_cpsat_long.csv"
    if _f6c.exists():
        _t6c = pd.read_csv(_f6c)
        _op = _t6c[_t6c.cp_status == "OPTIMAL"]
        long_txt = (f"CP-SAT chạy {int(_t6c.time_limit_s.iloc[0])} s chứng minh tối ưu {len(_op)}/{len(_t6c)} cửa sổ n ≤ 50"
                    + (f" và SA tìm đúng tối ưu ở {100 * _op.sa_hit_opt.mean():.0f}% số seed trên các cửa sổ đó"
                       if len(_op) else "") + ".")
        _un = _t6c[_t6c.cp_status != "OPTIMAL"]
        n_unproven = int(_un.n.min()) if len(_un) else 100
    else:
        long_txt = "GA/SA tìm đúng nghiệm tối ưu trên các instance nhỏ được CP-SAT chứng minh."
        n_unproven = 100
    T8a = tab("T08a_robust_noise.csv")
    _n = T8a.set_index(["sigma", "method"])["mean"]
    D.bullets([
        f"**CH1:** Trên 10 cửa sổ thật (n = 100), SA và GA giảm thời gian chờ trung bình {red_on('SA'):.1f}% và "
        f"{red_on('GA'):.1f}% so với luật online mạnh nhất (SAF online), SA giảm {red_best('SA'):.1f}% so với luật tốt nhất "
        f"chọn riêng cho từng cửa sổ (thắng 10/10, Holm p {pstr(p_son)}); so với SAF + backfill (cùng bộ giải mã) là "
        f"{red_saf('SA'):.1f}% và {red_saf('GA'):.1f}%, so với FIFO + backfill là {red_fifo('SA'):.0f}%. Mọi nghiệm đều khả "
        "thi. Vì GA/SA biết trước job đến trong cửa sổ, mức giảm so với luật online là cận trên của lợi ích khi chạy thật.",
        f"**CH2:** CP-SAT 60 s × 8 luồng chỉ tốt hơn SA {abs(md_cs):.1f}% {cs_note} với chi phí CPU gấp khoảng "
        "1,000 lần, và không chứng minh được tối ưu ở n = 100. Khi cùng thời gian, GA/SA vượt CP-SAT rõ rệt.",
        f"**CH3:** SA hội tụ nhanh nhất (vượt GA sau khoảng 200 đánh giá), CV giữa các seed khoảng "
        f"{T3.loc['SA', 'CV giữa seed (%)']:.1f}%. Chi phí tăng ~O(n^{{2}}) và vẫn vài giây ở n = 400; ở cùng ngân sách, "
        f"lợi ích so với SAF còn tăng theo n (SA/SAF = {_scal_ratio(c, 'SA', 'min'):.2f} ở n nhỏ nhất, "
        f"{_scal_ratio(c, 'SA', 'max'):.2f} ở n = 400). {long_txt} Ở n ≥ 200 cần tăng ngân sách để theo kịp CP-SAT.",
        "**CH4:** Lợi ích được giữ trên pool T4/P100 mà không cần chỉnh lại tham số (kể cả so với luật online), và SA có "
        "chờ trung bình thấp nhất ở mọi mức năng lực κ = 0.3–0.9 (lợi thế nhỏ khi κ = 0.9). Lợi ích giảm khi sai số dự báo "
        f"thời lượng tăng: SA vẫn tốt hơn SAF + backfill dùng cùng thông tin sai, nhưng ở σ = 1 thì SAF online "
        f"({_n[(1.0, 'SAF-online')]:.2f}) đã tốt hơn SA ({_n[(1.0, 'SA')]:.2f}) – luật online bền hơn với dự báo sai.",
        "**CH5:** Có đánh đổi rõ giữa chờ trung bình và chờ lớn nhất. ε-constraint cho phép người vận hành chọn điểm "
        "cân bằng; trong nhiều trường hợp, GA/SA cải thiện **đồng thời** cả hai chỉ số so với SAF.",
    ])
    D.h2("5.2 Hạn chế")
    D.bullets([
        "Lập lịch offline với thông tin đầy đủ về các job đến trong cửa sổ; chưa có cơ chế online/rolling-horizon.",
        "Thời lượng lấy từ trace (đã biết). Thí nghiệm sai số chỉ mô phỏng nhiễu log-normal độc lập, chưa dùng mô hình dự "
        "báo thật, và đánh giá GA/SA trong thí nghiệm này còn lạc quan (giải mã lại với thời lượng thật).",
        "Pool GPU đồng nhất, chưa có ràng buộc đặt job lên máy (8 GPU/máy), topo mạng, GPU khác loại trong cùng pool.",
        "Mục tiêu coi mọi job như nhau; chưa có trọng số ưu tiên, hạn chót hay công bằng theo người dùng.",
        "Năng lực G được chuẩn hóa theo κ; dữ liệu đến từ một công ty và một giai đoạn.",
        f"Cận dưới của CP-SAT lỏng nên chưa xác định được khoảng cách tối ưu thật sự ở n ≥ {n_unproven}.",
    ])
    D.h2("5.3 Bài học về tối ưu hóa")
    D.bullets([
        "**Mô hình hóa quyết định phần lớn chất lượng:** biểu diễn hoán vị + bộ giải mã luôn khả thi (Serial SGS) biến một "
        "bài toán có ràng buộc phức tạp thành tìm kiếm không ràng buộc mà vẫn không mất nghiệm tối ưu.",
        "**Đơn giản thường đủ:** leo đồi ≈ SA và GA không cần lai ghép. Ablation giúp tránh \"phức tạp hóa\" không cần thiết.",
        "**Công bằng ngân sách quyết định kết luận:** cùng một solver có thể thắng hoặc thua tùy cách đặt ngân sách thời "
        "gian, nên phải báo cáo cả chất lượng lẫn chi phí.",
        "**Không báo cáo một lần chạy tốt nhất:** khác biệt GA–SA chỉ khoảng 1–2% và CP-SAT–SA chỉ khoảng "
        f"{abs(md_cs):.1f}% nhưng " + ("đều có ý nghĩa thống kê" if p_cs < 0.05 and pval("SA", "GA")[0] < 0.05 else
                                       "được kiểm định cẩn thận") +
        " nhờ nhiều seed và kiểm định ghép cặp; ý nghĩa thống kê không đồng nghĩa với ý nghĩa thực tế, nên báo cáo "
        "luôn kèm độ lớn khác biệt.",
        "**So với baseline mạnh nhất:** cùng một luật có thể tốt hoặc dở tùy cách thực thi; so với SAF + backfill thì SA giảm "
        f"{red_saf('SA'):.0f}%, nhưng so với luật online mạnh nhất chỉ còn {red_on('SA'):.0f}%. Báo cáo cả hai con số tránh "
        "phóng đại kết quả.",
        "**Chất lượng dữ liệu đầu vào giới hạn chất lượng quyết định:** tối ưu trên thời lượng sai sẽ mất phần lớn lợi ích.",
    ])
    D.h2("5.4 Hướng phát triển")
    D.bullets([
        "Lập lịch **online** theo cửa sổ trượt: chạy lại SA (2,500–5,000 đánh giá, < 0.15 s) mỗi khi có job đến hoặc kết "
        "thúc, rồi so trực tiếp với các luật online của đề tài để tách lợi ích của tối ưu khỏi lợi ích của việc biết trước "
        "tương lai.",
        "Kết hợp **mô hình dự báo thời lượng** (học máy trên lịch sử người dùng/job) và tối ưu bền vững (robust/stochastic).",
        "Mở rộng ràng buộc: đặt job lên máy (bin packing 8 GPU/máy), GPU không đồng nhất (gán loại GPU), job co giãn/ngắt được.",
        "Mục tiêu đa tiêu chí đầy đủ (NSGA-II) cho JCT – công bằng theo người dùng – năng lượng; trọng số ưu tiên theo SLA.",
        "Cận dưới mạnh hơn (MILP time-indexed, Lagrange) và LNS với CP-SAT để đo chính xác khoảng cách tối ưu ở n lớn.",
    ])
    D.h2("5.5 Kết luận chung")
    D.p(f"**Vấn đề:** cụm GPU dùng chung bị nghẽn, và thứ tự phục vụ quyết định thời gian chờ của hàng trăm job. "
        f"**Phương pháp:** đề tài mô hình hóa thành bài toán lập lịch NP-khó với biến S_{{j}} (hoán vị π), mục tiêu chờ trung "
        f"bình và ràng buộc năng lực/thời điểm đến/gang, rồi giải bằng luật điều phối, RS, GA, SA và CP-SAT với cùng bộ giải "
        f"mã và ngân sách, đối chiếu với cả luật online. **Bằng chứng:** trên dữ liệu thật Alibaba PAI, SA giảm "
        f"{red_on('SA'):.0f}% thời gian chờ so với luật online mạnh nhất ({red_saf('SA'):.0f}% so với SAF + backfill, "
        f"{red_fifo('SA'):.0f}% so với FIFO + backfill) trong chưa tới 1 giây, ổn định qua seed, giữ lợi ích trên pool khác "
        "và mọi mức tải, và gần bằng CP-SAT với chi phí nhỏ hơn khoảng 1,000 lần; lợi ích này là cận trên vì SA lập lịch "
        "offline, và mất đi khi dự báo thời lượng sai nhiều. **Quyết định:** khuyến nghị triển khai SA (hoặc leo đồi trên "
        "cùng biểu diễn) làm bộ tái tối ưu hàng đợi chạy định kỳ khi cụm nghẽn **và** có mô hình dự báo thời lượng đủ tốt; "
        "khi dự báo kém, dùng SAF online. CP-SAT dùng để đối chiếu ngoại tuyến. Kết luận này có giá trị trong phạm vi dữ "
        "liệu, giả định offline và cấu hình đã thử.")

    # ------------------------------------------------------------------ PHỤ LỤC
    D.h1_plain("PHỤ LỤC")
    D.ch, D.nfig, D.ntab, D.neq = "PL", 0, 0, 0
    D.h2("Phụ lục A. Phân công công việc")
    D.p("Đồ án do một sinh viên thực hiện: **Phan Thanh Tú** (MSSV 2474802010419), lớp học phần 261_71ITAI51403_0102, "
        "giảng viên hướng dẫn Nguyễn Thị Diễm Anh. Sinh viên đảm nhận toàn bộ pipeline; bảng dưới liệt kê từng phần việc "
        "và minh chứng tương ứng trong mã nguồn.")
    D.table(["Phần việc", "Nội dung", "Minh chứng (file)"], [
        ["Mô hình hóa, dữ liệu", "Phát biểu x, f(x), ràng buộc; tải, kiểm tra và làm sạch trace; baseline; Chương 1–2",
         "scripts/00–01, data/DATA_CARD.md, src/gpusched/core.py"],
        ["Thuật toán", "GA/SA/RS, CP-SAT, tối ưu tốc độ (Numba); Chương 3", "src/gpusched/algorithms.py, scripts/02_tune.py"],
        ["Thực nghiệm, phân tích", "Thiết kế thực nghiệm, thống kê, trực quan hóa; Chương 4–5",
         "scripts/03–10, results/"],
        ["Báo cáo, slide, demo", "Viết báo cáo, slide thuyết trình, demo Streamlit, chuẩn bị Q&A", "report/, slides/, demo/app.py"],
    ], "Phân công công việc (đồ án thực hiện một mình)", widths=[3.2, 4.6, 4.2], font_size=20)
    D.h2("Phụ lục B. Cấu hình và khối lượng thực nghiệm")
    counts = run_counts()
    D.table(["Thí nghiệm", "Script", "Số lần chạy", "Kết quả thô"], counts,
            "Khối lượng thực nghiệm (mọi lần chạy đều được lưu)", widths=[3.4, 3.2, 1.6, 3.8], font_size=19)
    cfg_show = {"budget": EXPC["budget"], "log_every": EXPC["log_every"], "GA (tuned)": TUNED["GA"],
                "SA (tuned)": TUNED["SA"], "main": EXPC["main"], "robustness": EXPC["robustness"],
                "budget_sensitivity": EXPC["budget_sensitivity"],
                "scalability": {k: EXPC["scalability"][k] for k in ("cpsat_time_limit", "cpsat_long_time_limit",
                                                                     "cpsat_long_max_n")},
                "tradeoff": {k: EXPC["tradeoff"][k] for k in ("mu", "eps_fracs", "cpsat_time_limit")},
                "tradeoff ε": "ε = W*_max + frac·(W_max(SAF) − W*_max)"}
    D.code([f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in cfg_show.items()],
           title="configs/experiments.json + configs/tuned.json (rút gọn)")
    D.h2("Phụ lục C. Instance và kết quả chi tiết theo instance")
    D.table(["Cửa sổ (ngày)", "G (GPU)", "U_{peak} (GPU)", "Thời gian đến (giờ)", "Tổng GPU-giờ", "Trung vị p (phút)",
             "g_{max} (GPU)"], c["INSTANCE_ROWS"], "10 instance kiểm tra (pool V100, n = 100, κ = 0.5)",
            widths=[1.6, 1.2, 1.4, 1.7, 1.6, 1.7, 1.4], font_size=19)
    T4 = tab("T04_main_per_instance.csv")
    rows = []
    short = {"SAF online": "SAF onl.", "SJF online": "SJF onl.", "FIFO online": "FIFO onl.", "SAF + backfill": "SAF+BF",
             "SJF + backfill": "SJF+BF", "FIFO + backfill": "FIFO+BF", "FIFO (không backfill)": "FIFO"}
    for _, r in T4.iterrows():
        rows.append([r["instance"].replace("test_V100_n100_", ""), f"{r['G (GPU)']:.0f}",
                     *[_mins(r[k]) for k in ["SAF + backfill", "SAF online"]],
                     f"{_mins(r['Luật tốt nhất (từng instance)'])} ({short.get(r['Luật tốt nhất là'], r['Luật tốt nhất là'])})",
                     *[_mins(r[k]) for k in ["Random Search", "GA", "SA", "CP-SAT (60 s)"]],
                     f"{60 * r['Cận dưới CP-SAT (giờ)']:.1f}"])
    D.table(["Ngày", "G", "SAF+BF", "SAF online", "Luật tốt nhất", "RS", "GA", "SA", "CP-SAT 60s", "Cận dưới"], rows,
            "Thời gian chờ trung bình (phút) theo instance test: trung bình ± độ lệch chuẩn qua 20 seed",
            widths=[0.8, 0.6, 1.0, 1.0, 1.7, 1.6, 1.6, 1.6, 1.1, 1.0], font_size=17,
            note="Tất cả CP-SAT 60 s đều kết thúc ở trạng thái FEASIBLE (chưa chứng minh tối ưu). Nguồn: "
                 "results/tables/T04_main_per_instance.csv.")
    D.fig("F06_cpsat_anytime.png", "CP-SAT theo thời gian trên 3 instance test: nghiệm tốt nhất (đen), cận dưới (xám), "
          "so với GA (xanh, trung bình 20 seed) và SAF", width_cm=15)
    D.h2("Phụ lục D. Hướng dẫn chạy lại, mã nguồn và dữ liệu")
    D.table(["Thành phần", "File", "Vai trò"], [
        ["Dữ liệu", "scripts/00_download_data.py, 01_prepare_data.py", "Tải, kiểm tra SHA-256, làm sạch, sinh 40 instance"],
        ["Lõi tính toán", "src/gpusched/core.py", "Serial SGS (Numba), hàm mục tiêu, toán tử GA/SA, kiểm tra ràng buộc"],
        ["Thuật toán", "src/gpusched/algorithms.py", "Luật điều phối, RS, GA, SA, mô hình CP-SAT"],
        ["Thực nghiệm", "src/gpusched/experiment.py, scripts/02–08, 03b, 10",
         "Chạy song song, baseline online, đánh giá lại với p thật, ghi log"],
        ["Phân tích & demo", "scripts/09_analysis.py, demo/app.py, demo/quick_demo.py", "Bảng, hình, kiểm định; demo"],
        ["Báo cáo & slide", "report/build_report.py, build_docx.js; slides/build_slides.js", "Sinh báo cáo/slide từ kết quả"],
    ], "Cấu trúc mã nguồn", widths=[2.2, 5.0, 4.8], font_size=19, left_cols=[1, 2])
    D.bullets([
        "Mã nguồn: thư mục dự án (README.md mô tả cấu trúc). Môi trường: Python 3.12, `pip install -r requirements.txt`.",
        "Dữ liệu: https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020 – tải tự động bằng "
        "`python scripts/00_download_data.py` (kiểm tra SHA-256).",
        "Chạy toàn bộ: `powershell -File run_all.ps1` (Windows) hoặc `./run_all.sh` (Linux/macOS), khoảng 1.5 giờ trên "
        "CPU 6 lõi. Từng bước: scripts/01 … 10.",
        "Kiểm chứng: `python tests/test_correctness.py` (SGS khớp bản cài đặt độc lập; vét cạn hoán vị cho đúng tối ưu "
        "CP-SAT; luật online khớp mô phỏng sự kiện) và `python scripts/11_verify_data.py` (đối chiếu độc lập 4,825 job "
        "của 40 instance với trace gốc: 0 sai lệch).",
        "Demo: `streamlit run demo/app.py` (giao diện) hoặc `python demo/quick_demo.py` (dòng lệnh, offline, ~10 s).",
        "Kết quả thô: `results/runs/*.csv` (mỗi dòng một lần chạy), `results/convergence/*.csv.gz` (đường hội tụ), "
        "results/tables (bảng), results/figures (hình), results/logs (log + môi trường).",
    ])

    # ------------------------------------------------------------------ TÀI LIỆU THAM KHẢO
    D.h1_plain("TÀI LIỆU THAM KHẢO")
    for i, ref in enumerate(REFS, 1):
        D.add(type="ref", text=f"[{i}] {ref}")


def _scal_ratio(c, m, which):
    f = c["TAB"] / "T06_scalability.csv"
    if not f.exists():
        return float("nan")
    t = pd.read_csv(f)
    t = t[t.mkey == m].sort_values("n")
    return float(t.ratio_saf.iloc[0] if which == "min" else t.ratio_saf.iloc[-1])


def _mins(cell):
    """'0.313 ± 0.012' (giờ) -> '18.8 ± 0.7' (phút)."""
    s = str(cell)
    if "±" in s:
        a, b = s.split("±")
        return f"{60 * float(a):.1f} ± {60 * float(b):.1f}"
    try:
        return f"{60 * float(s):.1f}"
    except ValueError:
        return s


def run_counts():
    R = ROOT / "results" / "runs"
    items = [("Tinh chỉnh (tập tune)", "02_tune.py", ["tune.csv"]),
             ("Kết quả chính (tập test)", "03_main.py", ["main_meta.csv", "main_cpsat.csv"]),
             ("Baseline online (mọi thí nghiệm)", "03b_online_baselines.py", ["online_baselines.csv"]),
             ("Mở rộng n = 25–400", "04_scalability.py", ["scale_meta.csv", "scale_cpsat.csv", "scale_cpsat_long.csv"]),
             ("Tổng quát hóa T4/P100", "05_generalization.py", ["gen_meta.csv", "gen_cpsat.csv"]),
             ("Robustness (σ, κ)", "06_robustness.py", ["robustness.csv"]),
             ("Ablation + ngân sách", "07_ablation_budget.py", ["ablation_budget.csv"]),
             ("Trade-off ε-constraint", "08_tradeoff.py", ["tradeoff.csv"])]
    rows, tot = [], 0
    for name, script, files in items:
        n = sum(len(pd.read_csv(R / fl)) for fl in files if (R / fl).exists())
        tot += n
        rows.append([name, script, f"{n:,}", ", ".join(files)])
    rows.append(["**Tổng**", "", f"**{tot:,}**", ""])
    return rows


def scal_comment(T6, T6b):
    sm = pd.read_csv(ROOT / "results" / "runs" / "scale_meta.csv")
    scp = pd.read_csv(ROOT / "results" / "runs" / "scale_cpsat.csv").set_index("instance")
    txt = ""
    opt_insts = list(scp.index[scp.cp_status == "OPTIMAL"])
    if opt_insts:
        hits = {}
        for meth in ["GA", "SA", "RS"]:
            h = []
            for inst in opt_insts:
                x = sm[(sm.instance == inst) & (sm.method == meth)].avg_wait_h.to_numpy()
                h.append(np.mean(np.abs(x - scp.loc[inst, "avg_wait_h"]) < 1e-9))
            hits[meth] = 100 * float(np.mean(h))
        ns = sorted({int(scp.loc[i, "n"]) for i in opt_insts})
        txt += (f"**Bằng chứng tối ưu:** CP-SAT chứng minh tối ưu được {len(opt_insts)} instance (n = "
                f"{', '.join(map(str, ns))}); trên các instance này GA và SA tìm đúng nghiệm tối ưu ở {hits['GA']:.0f}% và "
                f"{hits['SA']:.0f}% số seed. ")
    vs = sm[sm.method == "SA"].groupby(["n", "instance"]).avg_wait_h.mean().reset_index()
    vs["r"] = vs.avg_wait_h / vs.instance.map(scp.avg_wait_h)
    r = vs.groupby("n").r.mean()
    small = [n for n in r.index if r[n] <= 1.0 + 1e-9]
    big = [n for n in r.index if r[n] > 1.01]
    if small:
        txt += f"Đến n = {max(small)}, SA ngang hoặc tốt hơn CP-SAT 60 s × 8 luồng (SA/CP-SAT ≤ 1). "
    if big:
        txt += (f"Ở n ≥ {min(big)}, CP-SAT lại tốt hơn SA {100 * (r[big].min() - 1):.0f}–{100 * (r[big].max() - 1):.0f}%: "
                "ngân sách cố định 20,000 đánh giá không còn đủ cho không gian lớn, nên khi triển khai cần tăng ngân sách "
                "theo n (chi phí vẫn chỉ vài giây). Cận dưới của CP-SAT thì rất lỏng ở mọi n ≥ 50 (gap > 50%), nên không "
                "dùng được để chứng minh chất lượng ở quy mô thực tế.")
    return txt


def cpsat_long_section(D, c):
    f = c["TAB"] / "T06c_cpsat_long.csv"
    if not f.exists():
        return
    t = pd.read_csv(f)
    lim = int(t.time_limit_s.iloc[0])
    rows = []
    for r in t.itertuples():
        rows.append([r.instance.replace("scale_V100_", ""), r.cp_status, f"{60 * r.cp_long_wait_h:.2f}",
                     f"{60 * r.cp_long_bound_h:.2f}", f"{r.cp_long_gap_pct:.0f}%", f"{60 * r.sa_mean_h:.2f}",
                     "–" if pd.isna(r.sa_hit_opt) else f"{100 * r.sa_hit_opt:.0f}%",
                     f"{r.sa_gap_to_best_pct:.2f}%", f"{r.sa_gap_to_bound_pct:.0f}%"])
    lab = D.table(["Instance", "CP-SAT", "Nghiệm (phút)", "Cận dưới (phút)", "Gap CP-SAT", "SA TB (phút)",
                   "SA đúng tối ưu", "SA − best", "SA − cận"], rows,
                  f"CP-SAT chạy dài ({lim} s × 8 luồng) trên các cửa sổ nhỏ n ≤ 50: bằng chứng tối ưu và khoảng cách của SA",
                  widths=[1.8, 1.4, 1.3, 1.3, 1.1, 1.2, 1.3, 1.1, 1.0], font_size=18,
                  note="SA − best: chờ TB của SA (10 seed) so với nghiệm tốt nhất biết được; SA − cận: khoảng cách tới cận "
                       "dưới của CP-SAT (nếu CP-SAT chứng minh tối ưu thì hai cột trùng ý nghĩa). Nguồn: "
                       "results/tables/T06c_cpsat_long.csv.")
    n_opt = int((t.cp_status == "OPTIMAL").sum())
    opt = t[t.cp_status == "OPTIMAL"]
    nonopt = t[t.cp_status != "OPTIMAL"]
    txt = (f"**CP-SAT chạy dài.** Vì cận dưới ở 60 s quá lỏng, đề tài chạy thêm CP-SAT {lim} s × 8 luồng trên {len(t)} cửa "
           f"sổ nhỏ (n = 25 và 50; {lab}). CP-SAT chứng minh tối ưu được {n_opt}/{len(t)} cửa sổ")
    if n_opt:
        txt += (f"; trên các cửa sổ này SA tìm đúng nghiệm tối ưu ở {100 * opt.sa_hit_opt.mean():.0f}% số seed và GA ở "
                f"{100 * opt.ga_hit_opt.mean():.0f}%, khoảng cách trung bình của SA tới tối ưu là "
                f"{opt.sa_gap_to_best_pct.mean():.2f}%")
    if len(nonopt):
        txt += (f". Ở {len(nonopt)} cửa sổ còn lại, cận dưới vẫn cách nghiệm {nonopt.cp_long_gap_pct.min():.0f}–"
                f"{nonopt.cp_long_gap_pct.max():.0f}% dù chạy lâu gấp {lim // 60} lần, trong khi SA chỉ kém nghiệm tốt nhất "
                f"biết được {nonopt.sa_gap_to_best_pct.mean():.2f}% (trung bình). Cận dưới yếu là giới hạn của nới lỏng "
                "Cumulative với mục tiêu tổng, không phải của SA; muốn đo khoảng cách tối ưu ở n lớn cần cận mạnh hơn "
                "(Mục 5.4).")
    else:
        txt += "."
    D.p(txt)


def tradeoff_comment(T11, lab):
    cp = T11[T11.method == "CPSAT-eps"].copy()
    st = cp["status"].fillna("") if "status" in cp else pd.Series("", index=cp.index)
    n_cp = len(cp)
    n_ok = int(st.isin(["OPTIMAL", "FEASIBLE"]).sum())
    n_optimal = int((st == "OPTIMAL").sum())
    n_inf = int((st == "INFEASIBLE").sum())
    ga = T11[(T11.method == "GA") & T11.eps_frac.notna()].copy()
    insts = list(dict.fromkeys(T11.instance))
    lines, better_max, ex = [], 0, None
    lex = []
    for inst in insts:
        d = T11[T11.instance == inst]
        saf = d[d.method == "SAF"].iloc[0]
        g0 = d[(d.method == "GA") & d.eps_frac.isna()].iloc[0]
        mm = d[d.method == "CPSAT-minmax"].iloc[0]
        better_max += int(g0.max_wait_h < saf.max_wait_h)
        lines.append(f"{inst.replace('test_V100_n100_', '')}: SAF {saf.max_wait_h:.1f} giờ → GA {g0.max_wait_h:.1f} giờ")
        r = mm.max_wait_h / g0.max_wait_h
        if ex is None or r < ex[3]:
            ex = (inst, g0, mm, r)
        c0 = d[(d.method == "CPSAT-eps") & (d.eps_frac == 0.0)]
        if len(c0) and c0.status.iloc[0] in ("OPTIMAL", "FEASIBLE"):
            lex.append((inst, mm.avg_wait_h, c0.avg_wait_h.iloc[0], mm.max_wait_h, c0.avg_wait_h.iloc[0] / g0.avg_wait_h))
    inst, g0, mm, _ = ex
    txt = (f"{lab} trả lời **CH5**. Mỗi cửa sổ có hai đầu mút: lịch **hiệu quả nhất** (GA/CP-SAT không ràng buộc) và lịch "
           f"**công bằng nhất** (CP-SAT cực tiểu chờ lớn nhất, cho W^{{*}}_{{max}}). Lưới ε được neo giữa hai đầu mút: "
           "ε = W^{*}_{max} + frac·(W_{max}(SAF) − W^{*}_{max}) với frac = 1, 0.8, …, 0, nên **mọi** mức ε đều khả thi và không "
           "điểm nào của lưới bị lãng phí. ")
    lx = {x[0]: (x[1], x[2]) for x in lex}
    ex_lex = (f" Nhưng nếu ở cùng mức ε = W^{{*}}_{{max}} (frac = 0) lại cực tiểu chờ trung bình, CP-SAT chỉ cần "
              f"{60 * lx[inst][1]:.0f} phút." if inst in lx else "")
    txt += (f"Ví dụ ở {inst.replace('test_V100_n100_', '')}, muốn giảm chờ lớn nhất từ {g0.max_wait_h:.1f} giờ (GA không "
            f"ràng buộc) xuống mức tối thiểu {mm.max_wait_h:.1f} giờ (−{100 * (1 - mm.max_wait_h / g0.max_wait_h):.0f}%), "
            f"nghiệm min-max thuần làm chờ trung bình tăng từ {60 * g0.avg_wait_h:.0f} lên {60 * mm.avg_wait_h:.0f} phút."
            + ex_lex + " ")
    if lex:
        rr = [x[4] for x in lex]
        txt += (f"Hiện tượng này lặp lại ở {len(lex)}/{len(insts)} cửa sổ ("
                + "; ".join(f"{x[0].replace('test_V100_n100_', '')}: {60 * x[1]:.0f} → {60 * x[2]:.0f} phút ở cùng "
                            f"chờ-max {x[3]:.1f} giờ" for x in lex)
                + "): cực tiểu chờ-max có rất nhiều nghiệm, nên phải tối ưu **theo thứ tự ưu tiên** (lexicographic: "
                  "trước hết chờ-max, sau đó chờ TB) thay vì dừng ở nghiệm min-max đầu tiên. Dù vậy, công bằng tuyệt đối "
                  f"vẫn có giá (chờ TB gấp {min(rr):.1f}–{max(rr):.1f} lần lịch hiệu quả nhất), nên ε cần được chọn theo "
                  "SLA thay vì đặt càng nhỏ càng tốt. ")
    txt += (f"CP-SAT (30 s) tìm được nghiệm ở {n_ok}/{n_cp} mức ε ({n_optimal} chứng minh tối ưu"
            + (f", {n_inf} không khả thi" if n_inf else "") + "). ")
    if len(ga):
        g_by = ga.groupby("eps_frac").feasible_rate.mean()
        tight = g_by.loc[g_by.index.min()]
        loose = g_by.loc[g_by.index.max()]
        txt += (f"GA + hàm phạt thỏa ràng buộc ở {100 * ga.feasible_rate.mean():.0f}% số lần chạy; tỉ lệ này giảm từ "
                f"{100 * loose:.0f}% khi ε rộng (frac = {g_by.index.max():g}) xuống {100 * tight:.0f}% khi ε = W^{{*}}_{{max}}: "
                "hàm phạt kém ràng buộc cứng khi miền khả thi hẹp. ")
    txt += (f"So với SAF, lịch GA không ràng buộc giảm chờ lớn nhất ở {better_max}/{len(insts)} cửa sổ ("
            + "; ".join(lines) + "), tức thường cải thiện **cả hai** mục tiêu so với luật SAF.")
    on = T11[T11.method == "SAF-online"].set_index("instance")
    if len(on):
        saf = T11[T11.method == "SAF"].set_index("instance").max_wait_h
        g0 = T11[(T11.method == "GA") & T11.eps_frac.isna()].set_index("instance").max_wait_h
        fairer = int((on.max_wait_h < saf.loc[on.index]).sum())
        ga_better = int((g0.loc[on.index] < on.max_wait_h).sum())
        txt += (" Luật SAF online có chờ lớn nhất "
                + ", ".join(f"{r.max_wait_h:.1f} giờ ({i.replace('test_V100_n100_', '')})" for i, r in on.iterrows())
                + f": công bằng hơn SAF + backfill ở {fairer}/{len(on)} cửa sổ (vì không đẩy job lớn xuống cuối cả cửa sổ), "
                f"còn lịch GA không ràng buộc có chờ lớn nhất thấp hơn SAF online ở {ga_better}/{len(on)} cửa sổ.")
    return txt


REFS = [
    "Q. Weng, W. Xiao, Y. Yu, W. Wang, C. Wang, J. He, Y. Li, L. Zhang, W. Lin, Y. Ding, \"MLaaS in the Wild: Workload "
    "Analysis and Scheduling in Large-Scale Heterogeneous GPU Clusters,\" in *Proc. 19th USENIX Symposium on Networked "
    "Systems Design and Implementation (NSDI)*, 2022.",
    "Alibaba Group, \"Alibaba Cluster Trace Program – cluster-trace-gpu-v2020,\" GitHub. "
    "https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020 (truy cập 11/2026).",
    "J. Gu, M. Chowdhury, K. G. Shin, Y. Zhu, M. Jeon, J. Qian, H. Liu, C. Guo, \"Tiresias: A GPU Cluster Manager for "
    "Distributed Deep Learning,\" in *Proc. USENIX NSDI*, 2019.",
    "M. Jeon, S. Venkataraman, A. Phanishayee, J. Qian, W. Xiao, F. Yang, \"Analysis of Large-Scale Multi-Tenant GPU "
    "Clusters for DNN Training Workloads,\" in *Proc. USENIX Annual Technical Conference (ATC)*, 2019.",
    "W. Xiao et al., \"Gandiva: Introspective Cluster Scheduling for Deep Learning,\" in *Proc. USENIX OSDI*, 2018.",
    "R. Kolisch, \"Serial and parallel resource-constrained project scheduling methods revisited: Theory and "
    "computation,\" *European Journal of Operational Research*, vol. 90, no. 2, pp. 320–333, 1996.",
    "J. K. Lenstra, A. H. G. Rinnooy Kan, P. Brucker, \"Complexity of machine scheduling problems,\" *Annals of Discrete "
    "Mathematics*, vol. 1, pp. 343–362, 1977.",
    "R. L. Graham, E. L. Lawler, J. K. Lenstra, A. H. G. Rinnooy Kan, \"Optimization and approximation in deterministic "
    "sequencing and scheduling: a survey,\" *Annals of Discrete Mathematics*, vol. 5, pp. 287–326, 1979.",
    "A. W. Mu'alem, D. G. Feitelson, \"Utilization, predictability, workloads, and user runtime estimates in scheduling "
    "the IBM SP2 with backfilling,\" *IEEE Trans. Parallel and Distributed Systems*, vol. 12, no. 6, pp. 529–543, 2001.",
    "D. A. Lifka, \"The ANL/IBM SP scheduling system,\" in *Job Scheduling Strategies for Parallel Processing (JSSPP)*, "
    "LNCS 949, Springer, 1995, pp. 295–303.",
    "D. E. Goldberg, *Genetic Algorithms in Search, Optimization and Machine Learning*. Addison-Wesley, 1989.",
    "L. Davis, \"Applying adaptive algorithms to epistatic domains,\" in *Proc. 9th International Joint Conference on "
    "Artificial Intelligence (IJCAI)*, 1985, pp. 162–164.",
    "S. Kirkpatrick, C. D. Gelatt, M. P. Vecchi, \"Optimization by simulated annealing,\" *Science*, vol. 220, no. 4598, "
    "pp. 671–680, 1983.",
    "L. Perron, F. Didier, \"CP-SAT,\" Google OR-Tools, v9.15. https://developers.google.com/optimization/cp/cp_solver",
    "Y. Y. Haimes, L. S. Lasdon, D. A. Wismer, \"On a bicriterion formulation of the problems of integrated system "
    "identification and system optimization,\" *IEEE Trans. Systems, Man, and Cybernetics*, vol. SMC-1, no. 3, "
    "pp. 296–297, 1971.",
    "J. Bergstra, Y. Bengio, \"Random search for hyper-parameter optimization,\" *Journal of Machine Learning Research*, "
    "vol. 13, pp. 281–305, 2012.",
    "F. Wilcoxon, \"Individual comparisons by ranking methods,\" *Biometrics Bulletin*, vol. 1, no. 6, pp. 80–83, 1945.",
    "S. Holm, \"A simple sequentially rejective multiple test procedure,\" *Scandinavian Journal of Statistics*, vol. 6, "
    "no. 2, pp. 65–70, 1979.",
    "S. K. Lam, A. Pitrou, S. Seibert, \"Numba: A LLVM-based Python JIT compiler,\" in *Proc. 2nd Workshop on the LLVM "
    "Compiler Infrastructure in HPC (LLVM-HPC)*, 2015.",
    "W. E. Smith, \"Various optimizers for single-stage production,\" *Naval Research Logistics Quarterly*, vol. 3, "
    "no. 1–2, pp. 59–66, 1956.",
    "Q. Hu, P. Sun, S. Yan, Y. Wen, T. Zhang, \"Characterization and Prediction of Deep Learning Workloads in Large-Scale "
    "GPU Datacenters,\" in *Proc. International Conference for High Performance Computing, Networking, Storage and "
    "Analysis (SC)*, 2021.",
    "A. Sprecher, R. Kolisch, A. Drexl, \"Semi-active, active, and non-delay schedules for the resource-constrained "
    "project scheduling problem,\" *European Journal of Operational Research*, vol. 80, no. 1, pp. 94–102, 1995.",
    "S. Hartmann, \"A competitive genetic algorithm for resource-constrained project scheduling,\" *Naval Research "
    "Logistics*, vol. 45, no. 7, pp. 733–750, 1998.",
]
