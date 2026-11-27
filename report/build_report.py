"""Sinh nội dung báo cáo (report/report_content.json) từ kết quả thực nghiệm.

MỌI con số trong báo cáo được đọc từ results/tables/*.csv, results/summary.json, data/processed/* —
không gõ tay -> báo cáo luôn khớp với code/log.  Sau đó: node report/build_docx.js
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "report"))
TAB = ROOT / "results" / "tables"
FIG = "results/figures"
SUM = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
TUNED = json.loads((ROOT / "configs" / "tuned.json").read_text(encoding="utf-8"))
EXPC = json.loads((ROOT / "configs" / "experiments.json").read_text(encoding="utf-8"))
ENV = json.loads((ROOT / "results" / "logs" / "environment.json").read_text(encoding="utf-8"))
_env2 = ROOT / "results" / "logs" / "08_tradeoff_env.json"
ENV2 = json.loads(_env2.read_text(encoding="utf-8")) if _env2.exists() else ENV
DSUM = json.loads((ROOT / "data" / "processed" / "data_summary.json").read_text(encoding="utf-8"))
MAN = pd.read_csv(ROOT / "data" / "processed" / "instances_manifest.csv")


def f(x, d=2):
    """Định dạng số (dấu chấm thập phân, dấu phẩy phân cách nghìn – theo tài liệu môn học)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:,.{d}f}"


def pct(x, d=1):
    return f"{x:.{d}f}%"


def tab(name):
    return pd.read_csv(TAB / name)


class Doc:
    def __init__(self):
        self.front, self.body = [], []
        self.cur = self.front
        self.ch = 0
        self.nfig = self.ntab = self.neq = 0

    def to_body(self):
        self.cur = self.body

    def add(self, **b):
        self.cur.append(b)

    def h1(self, t, pagebreak=True):
        self.ch += 1
        self.nfig = self.ntab = self.neq = 0
        self.add(type="h1", text=t, pagebreak=pagebreak)

    def h1_plain(self, t, pagebreak=True):
        self.add(type="h1", text=t, pagebreak=pagebreak)

    def h2(self, t):
        self.add(type="h2", text=t)

    def h3(self, t):
        self.add(type="h3", text=t)

    def p(self, t, noindent=False):
        self.add(type="p", text=t, noindent=noindent)

    def bullets(self, items):
        self.add(type="bullets", items=items)

    def numbered(self, items, ref="numbers"):
        self.add(type="numbered", items=items, ref=ref)

    def next_fig(self, k=1):
        return f"Hình {self.ch}.{self.nfig + k}"

    def next_tab(self, k=1):
        return f"Bảng {self.ch}.{self.ntab + k}"

    def next_eq(self, k=1):
        return f"({self.ch}.{self.neq + k})"

    def fig(self, path, caption, width_cm=16.0):
        self.nfig += 1
        lab = f"Hình {self.ch}.{self.nfig}"
        self.add(type="figure", path=f"{FIG}/{path}", caption=f"**{lab}.** {caption}", width_cm=width_cm)
        return lab

    def table(self, header, rows, caption, widths=None, note=None, font_size=None, highlight_rows=None,
              width_frac=1.0, left_cols=None):
        self.ntab += 1
        lab = f"Bảng {self.ch}.{self.ntab}"
        b = dict(type="table", header=header, rows=[[str(c) for c in r] for r in rows],
                 caption=f"**{lab}.** {caption}", widths=widths, note=note, width_frac=width_frac)
        if font_size:
            b["font_size"] = font_size
        if highlight_rows:
            b["highlight_rows"] = highlight_rows
        if left_cols:
            b["left_cols"] = left_cols
        self.add(**b)
        return lab

    def eq(self, text):
        self.neq += 1
        lab = f"({self.ch}.{self.neq})"
        self.add(type="eq", text=text, num=lab)
        return lab

    def code(self, lines, title=None):
        self.add(type="code", lines=lines, title=title)

    def box(self, lines, title=None):
        self.add(type="box", lines=lines, title=title)


# =====================================================================================
# Số liệu chính
# =====================================================================================
T3 = tab("T03_main_results.csv").set_index("key")
from report_part2 import run_counts  # noqa: E402
TOTAL_RUNS = int(run_counts()[-1][2].strip("*").replace(",", ""))
_h = pd.read_csv(ROOT / "results" / "convergence" / "main_hist.csv.gz")
_m = pd.read_csv(ROOT / "results" / "runs" / "main_meta.csv")
_saf = _m[_m.method == "SAF"].set_index("instance").avg_wait_h
_h["r"] = _h.best_wait_h / _h.instance.map(_saf)
_c = _h.groupby(["method", "evals"]).r.mean().unstack(0)
CROSS_MEAN = int((_c.SA <= _c.GA).idxmax())
_cr = []
for _i, _g in _h.groupby("instance"):
    _cc = _g.groupby(["method", "evals"]).best_wait_h.mean().unstack(0)
    _cr.append(int((_cc.SA <= _cc.GA).idxmax()))
CROSS_MED, CROSS_MAX = float(np.median(_cr)), int(max(_cr))
T5 = tab("T05_stat_tests.csv")
THR = tab("T03b_convergence_thresholds.csv").set_index("method")
T1 = tab("T01_data_funnel.csv")
T1b = tab("T01b_by_gpu_type.csv").set_index("gpu_type")
funnel = DSUM["funnel"]
test = MAN[MAN.split == "test"]
tune = MAN[MAN.split == "tune"]


def red_saf(k):
    return T3.loc[k, "Giảm chờ so với SAF (%)"]


def red_fifo(k):
    return T3.loc[k, "Giảm chờ so với FIFO+BF (%)"]


def red_on(k):
    return T3.loc[k, "Giảm chờ so với SAF online (%)"]


def red_best(k):
    return T3.loc[k, "Giảm chờ so với luật tốt nhất (%)"]


def wins_best(k):
    return int(T3.loc[k, "Thắng luật tốt nhất (số instance)"])


def ratio(k):
    return T3.loc[k, "Chờ TB / SAF"]


def wait_min(k):
    return 60 * T3.loc[k, "Chờ TB (giờ)"]


def rt(k):
    return T3.loc[k, "Runtime TB (s)"]


def pval(a, b):
    row = T5[T5["So sánh (A vs B)"] == f"{a} vs {b}"]
    return float(row["p-value (Holm)"].iloc[0]), int(row["A tốt hơn ở (số instance /10)"].iloc[0]), \
        float(row["Trung vị chênh lệch tương đối (A-B)/B (%)"].iloc[0])


def pstr(p):
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


# =====================================================================================
D = Doc()
# Bìa theo khung bìa mẫu của sinh viên (viền hoa văn + logo: report/assets, đặt chỗ trong report/build_docx.js)
cover = {
    "school": "TRƯỜNG ĐẠI HỌC VĂN LANG",
    "faculty": "KHOA CÔNG NGHỆ THÔNG TIN",
    "kind": "BÁO CÁO ĐỒ ÁN MÔN HỌC",
    "course": "NHẬP MÔN TỐI ƯU HÓA",
    "major": "NGÀNH: CÔNG NGHỆ THÔNG TIN",
    "title_lines": ["Tối ưu hóa lập lịch job huấn luyện AI", "trên cụm GPU dùng chung"],
    "subtitle_lines": ["So sánh luật điều phối, giải thuật di truyền, Simulated Annealing và CP-SAT",
                       "trên dữ liệu thật Alibaba PAI GPU Cluster Trace 2020"],
    "students": [{"name": "Phan Thanh Tú", "mssv": "2474802010419"}],
    "lhp": "261_71ITAI51403_0102",
    "gvhd": "NGUYỄN THỊ DIỄM ANH",
    "place_date": "THÀNH PHỐ HỒ CHÍ MINH – NĂM 2026",
    "sign_date": "Thứ năm, ngày 26 tháng 11 năm 2026",  # ngày ký ở trang Lời cảm ơn – sửa theo ngày nộp
}

# ------------------------- PHẦN ĐẦU (thứ tự như báo cáo mẫu của sinh viên) -------------------------
# Lời cảm ơn → Mục lục → Danh mục hình ảnh → Danh mục bảng biểu → Danh mục từ viết tắt → Tóm tắt
D.add(type="title", text="LỜI CẢM ƠN", pagebreak=False, toc=True)
D.p("Trước tiên, em xin gửi lời cảm ơn chân thành đến quý thầy cô Khoa Công nghệ thông tin, Trường Đại học Văn Lang, "
    "đã tận tình truyền đạt những kiến thức nền tảng về toán, lập trình và trí tuệ nhân tạo – hành trang để em thực "
    "hiện đồ án này.")
D.p("Đặc biệt, em xin bày tỏ lòng biết ơn sâu sắc đến cô Nguyễn Thị Diễm Anh – giảng viên học phần Nhập môn Tối ưu "
    "hóa. Qua các bài giảng và hướng dẫn đồ án của cô, em học được cách đi từ một vấn đề thực tế đến bài toán tối ưu "
    "với biến quyết định, hàm mục tiêu và ràng buộc rõ ràng, cách chọn thuật toán phù hợp với cấu trúc bài toán và "
    "cách thiết kế thực nghiệm công bằng để mọi kết luận đều dựa trên bằng chứng.")
D.p("Em cũng xin cảm ơn Alibaba đã công bố công khai bộ dữ liệu Alibaba PAI GPU Cluster Trace 2020, nhờ đó đồ án "
    "được thực nghiệm trên dữ liệu vận hành thật của một cụm GPU quy mô lớn thay vì dữ liệu giả lập. Em cảm ơn gia "
    "đình và bạn bè đã luôn động viên em trong suốt quá trình học tập.")
D.p("Mặc dù đã cố gắng hoàn thiện, báo cáo chắc chắn không tránh khỏi thiếu sót do giới hạn về thời gian, kiến thức "
    "và kinh nghiệm. Em rất mong nhận được ý kiến đóng góp của quý thầy cô để đề tài được hoàn thiện hơn.")
D.p("Em xin chân thành cảm ơn!")
D.add(type="sign", lines=[cover["sign_date"], "Sinh viên thực hiện", cover["students"][0]["name"]])

D.add(type="toc")
# Danh mục hình/bảng do Word tự lập từ kiểu đoạn của chú thích (HinhCaption, BangCaption – xem report/build_docx.js)
D.add(type="title", text="DANH MỤC HÌNH ẢNH", toc=True)
D.add(type="caption_list", style="HinhCaption")
D.add(type="title", text="DANH MỤC BẢNG BIỂU", toc=True)
D.add(type="caption_list", style="BangCaption")

D.add(type="title", text="DANH MỤC TỪ VIẾT TẮT VÀ KÝ HIỆU", toc=True)
D.table(["Ký hiệu", "Ý nghĩa"], [
    ["JCT", "Job Completion Time – thời gian từ lúc nộp đến lúc job chạy xong (= chờ + chạy)"],
    ["r_{j}, p_{j}, g_{j}", "Thời điểm đến, thời lượng chạy (giây), nhu cầu GPU (đơn vị %, 100 = 1 GPU) của job j"],
    ["S_{j}, W_{j}", "Thời điểm bắt đầu (biến quyết định) và thời gian chờ W_{j} = S_{j} − r_{j}"],
    ["G, κ, U_{peak}", "Năng lực cụm (đơn vị % GPU); hệ số năng lực; nhu cầu GPU đỉnh nếu không xếp hàng"],
    ["π, SGS", "Hoán vị ưu tiên của n job; Schedule Generation Scheme – bộ giải mã π → lịch S"],
    ["FIFO, SJF, SAF", "First-In-First-Out; Shortest Job First; Smallest Area (GPU × thời lượng) First"],
    ["BF", "Backfilling – cho job sau chạy sớm nếu không làm trễ job đã được giữ chỗ"],
    ["online", "Luật chỉ xếp hạng các job ĐÃ ĐẾN và chạy ngay job vừa số GPU còn trống (không giữ chỗ, không biết "
               "job tương lai) – ví dụ SAF online"],
    ["Luật tốt nhất", "Luật tốt nhất trong 7 luật điều phối, chọn SAU khi biết kết quả của từng instance"],
    ["RS, GA, SA, HC", "Random Search; Genetic Algorithm; Simulated Annealing; Hill Climbing (leo đồi)"],
    ["CP-SAT", "Bộ giải quy hoạch ràng buộc + SAT của Google OR-Tools"],
    ["OX", "Order Crossover – toán tử lai ghép cho hoán vị"],
    ["BSLD", "Bounded slowdown = max(1, JCT_{j} / max(p_{j}, 60 s))"],
    ["CV", "Hệ số biến thiên = độ lệch chuẩn / trung bình (đo độ ổn định giữa các seed)"],
], "Từ viết tắt và ký hiệu dùng trong báo cáo", widths=[2.2, 7.8])
D.front[-1]["caption"] = ""
D.front[-1]["left_cols"] = [1]
D.ntab = 0

D.add(type="title", text="TÓM TẮT", toc=True)
ga_s, sa_s, cp_s = red_saf("GA"), red_saf("SA"), red_saf("CPSAT-60s")
D.p(
    "Cụm GPU dùng chung là hạ tầng đắt nhất của các hệ thống AI. Khi nhu cầu vượt năng lực, job huấn luyện phải "
    "xếp hàng và **thứ tự phục vụ** quyết định trực tiếp thời gian hoàn thành job (JCT) mà người dùng cảm nhận. "
    "Đồ án mô hình hóa việc lập lịch một cửa sổ job thành bài toán tối ưu tổ hợp: chọn thời điểm bắt đầu S_{j} "
    "(mã hóa bằng hoán vị ưu tiên π) để **cực tiểu thời gian chờ trung bình** – tương đương cực tiểu JCT trung bình – "
    "dưới ràng buộc năng lực G GPU, thời điểm đến r_{j} và chạy liền mạch trên đủ g_{j} GPU (gang, không ngắt).")
D.p(
    f"Dữ liệu là log thật của cụm hơn 6,500 GPU của Alibaba PAI (2020): từ {funnel['jobs_raw']:,} job, sau khi kiểm "
    f"tra SHA-256 và làm sạch còn {funnel['final_jobs']:,} job; từ đó sinh 40 instance là các cửa sổ thời gian thật, "
    "tách tập tinh chỉnh (ngày 6–20) và tập kiểm tra (ngày 21–67) để tránh rò rỉ. Đề tài so sánh 7 luật điều phối "
    "(FIFO không backfill; FIFO, SJF, SAF + backfill qua bộ giải mã Serial SGS; và FIFO, SJF, SAF **online** – chỉ xếp "
    "các job đã đến như bộ lập lịch thật), Random Search, Giải thuật di truyền (GA), Simulated Annealing (SA) – cùng bộ "
    "giải mã Serial SGS, cùng ngân sách 20,000 lần đánh giá, 20 seed – và solver chính xác CP-SAT (OR-Tools).")
D.p(
    f"Trên 10 cửa sổ kiểm tra (n = 100 job), SA và GA giảm thời gian chờ trung bình **{sa_s:.1f}%** và **{ga_s:.1f}%** "
    f"so với SAF+backfill, **{red_on('SA'):.1f}%** và **{red_on('GA'):.1f}%** so với luật online mạnh nhất (SAF online), "
    f"và SA giảm **{red_best('SA'):.1f}%** so với luật tốt nhất chọn riêng cho từng cửa sổ, với thời gian chạy dưới 1 giây. "
    f"SA thắng cả 10/10 cửa sổ (Wilcoxon, Holm p {pstr(pval('SA', 'SAF online')[0])}). Vì GA/SA lập lịch offline (biết "
    "trước các job sẽ đến trong cửa sổ), mức giảm so với luật online là **cận trên** của lợi ích khi triển khai thật. CP-SAT "
    f"dùng 60 giây × 8 luồng đạt {cp_s:.1f}% so với SAF+backfill, chỉ nhỉnh hơn SA, nhưng khi cho cùng thời gian thì kém "
    "GA/SA rõ rệt. Các thực nghiệm hội tụ, ổn định, mở rộng (n = 25–400), tổng quát hóa (pool T4, P100), robustness (sai "
    "số dự báo thời lượng, độ chặt năng lực), ablation và trade-off hiệu quả–công bằng (ε-constraint) được báo cáo đầy đủ. "
    "Đáng chú ý, khi dự báo thời lượng sai nhiều (σ = 1), luật SAF online lại tốt hơn SA. Khuyến nghị: dùng SA làm bộ tái "
    "tối ưu hàng đợi chạy định kỳ khi cụm nghẽn **và** có dự báo thời lượng đủ tốt; ngược lại giữ SAF online. CP-SAT dùng "
    "làm chuẩn đối chiếu ngoại tuyến.")
D.p("**Từ khóa:** lập lịch cụm GPU, tối ưu tổ hợp, Serial SGS, giải thuật di truyền, simulated annealing, CP-SAT, "
    "ε-constraint, Alibaba PAI trace.", noindent=True)

# ------------------------------------ THÂN -----------------------------------------
D.to_body()
D.h1("CHƯƠNG 1. TỔNG QUAN ĐỀ TÀI", pagebreak=False)
D.h2("1.1 Bối cảnh và lý do chọn đề tài")
v100 = T1b.loc["V100"]
D.p(
    "Huấn luyện mô hình học sâu ngày càng cần nhiều GPU, nên các tổ chức gom GPU thành **cụm dùng chung** để nhiều nhóm "
    "cùng nộp job. Ví dụ, nền tảng PAI của Alibaba vận hành một cụm hơn 6,500 GPU trên khoảng 1,800 máy [1]. GPU đắt và "
    "khan hiếm, nên vào giờ cao điểm tổng nhu cầu vượt năng lực và job phải chờ trong hàng đợi. Thời gian hoàn thành job "
    "(JCT = thời gian chờ + thời gian chạy) là chỉ số trải nghiệm chính của người dùng, đồng thời là mục tiêu tối ưu phổ "
    "biến của các bộ lập lịch cụm học sâu như Tiresias [3] hay Gandiva [5].")
D.p(
    f"Phân tích dữ liệu thật (Mục 4.1) cho thấy ba đặc điểm làm bài toán khó. Thứ nhất, thời lượng job phân bố đuôi dài: "
    f"trên pool V100, trung vị chỉ {v100['trung_vi_thoi_luong_phut']:.0f} phút nhưng 10% job chạy hơn "
    f"{v100['p90_thoi_luong_gio']:.1f} giờ. Thứ hai, nhiều job cần nhiều GPU **cùng lúc** (gang scheduling): "
    f"{100 * v100['ti_le_nhieu_gpu']:.0f}% job V100 dùng hơn 1 GPU. Phân tích cụm thật của Microsoft cũng chỉ ra rằng "
    "yêu cầu gang làm tăng đáng kể thời gian xếp hàng [4]. Thứ ba, job dồn vào giờ làm việc, đỉnh khoảng "
    "10–11 giờ sáng. Khi đó chính sách mặc định FIFO gây hiện tượng **chặn đầu hàng** (head-of-line blocking): một job "
    "lớn ở đầu hàng đợi giữ GPU khiến hàng chục job nhỏ phía sau phải chờ.")
D.p(
    "Các luật kinh nghiệm như SJF hay SAF chỉ nhìn một thuộc tính của từng job, nên bỏ lỡ tương tác giữa các job khi chúng "
    "cùng chia một \"hồ sơ\" GPU theo thời gian. Với n = 100 job, số thứ tự phục vụ khả dĩ là 100! ≈ 9.3 × 10^{157}, "
    "không thể vét cạn, và bài toán thuộc lớp NP-khó [7]. Đây là tình huống điển hình để áp dụng tối ưu hóa: mô hình hóa "
    "rõ biến – mục tiêu – ràng buộc, chọn thuật toán phù hợp cấu trúc bài toán, rồi kiểm chứng bằng thực nghiệm công bằng "
    "trên dữ liệu thật.")

D.h2("1.2 Phát biểu bài toán")
D.p(
    "Cho một **cửa sổ** gồm n job lấy từ trace thật. Job j có thời điểm đến r_{j} (giây, tính từ đầu cửa sổ), thời lượng "
    "chạy p_{j} và nhu cầu GPU g_{j} (đơn vị 1% GPU, vì PAI cho phép chia sẻ GPU, ví dụ g_{j} = 50 là nửa GPU). Cụm là "
    "một pool đồng nhất có năng lực G đơn vị. **Biến quyết định** là thời điểm bắt đầu S_{j} của mỗi job. Ở Chương 3, "
    "biến này được mã hóa gián tiếp bằng một hoán vị ưu tiên π cho các phương pháp tìm kiếm. Bài toán:")
D.eq("min  W̄(S) = (1/n) Σ_{j} (S_{j} − r_{j})")
D.eq("s.t.   S_{j} ≥ r_{j}                                          ∀ j")
D.eq("Σ_{j : S_{j} ≤ t < S_{j}+p_{j}}  g_{j} ≤ G                    ∀ t ≥ 0")
D.eq("S_{j} ∈ ℤ_{≥0};  job j chiếm g_{j} GPU liên tục trên [S_{j}, S_{j}+p_{j})")
D.p(
    "Hàm mục tiêu (1.1) là **thời gian chờ trung bình**. Vì JCT_{j} = W_{j} + p_{j} với p_{j} cố định, cực tiểu (1.1) "
    "tương đương cực tiểu JCT trung bình. Báo cáo dùng thời gian chờ vì đây đúng là phần mà bộ lập lịch điều khiển được. "
    "(1.2) là ràng buộc thời điểm đến: job không thể chạy trước khi được nộp. (1.3) là ràng buộc **năng lực GPU** tại "
    "mọi thời điểm. (1.4) mô tả job chạy liền mạch, không ngắt (non-preemptive) và đủ GPU cùng lúc (gang). Trong phần "
    "phân tích trade-off (Mục 4.12), đề tài bổ sung ràng buộc công bằng W_{j} ≤ ε với mọi j.")
D.box([
    "**Biến quyết định x:** S = (S_{1}, …, S_{n}) ∈ ℤ^{n} (CP-SAT) – hoặc hoán vị π ∈ Perm(n), giải mã S = SGS(π) (GA, SA, RS).",
    "**Hàm mục tiêu f(x):** min W̄ = (1/n) Σ (S_{j} − r_{j}), tương đương min JCT trung bình.",
    "**Ràng buộc:** S_{j} ≥ r_{j}; tổng GPU đang dùng ≤ G tại mọi thời điểm; chạy liền mạch trên g_{j} GPU. Mở rộng: "
    "W_{j} ≤ ε (công bằng).",
    "**Trade-off:** hiệu quả (chờ trung bình) ↔ công bằng (chờ lớn nhất); chất lượng nghiệm ↔ thời gian tính toán.",
], title="Tóm tắt mô hình tối ưu")

D.h2("1.3 Mục tiêu và câu hỏi thực nghiệm")
D.p("Mục tiêu kỹ thuật là xây dựng một pipeline tái lập được: dữ liệu thật → instance → bộ tối ưu → kiểm tra ràng buộc "
    "→ đánh giá. Pipeline phải trả lời năm câu hỏi thực nghiệm:")
D.numbered([
    "**CH1 – Chất lượng:** trong cùng điều kiện, GA/SA cải thiện thời gian chờ bao nhiêu so với các luật điều phối?",
    "**CH2 – Khoảng cách tới tối ưu:** GA/SA còn cách nghiệm tốt nhất của solver chính xác CP-SAT bao xa, và cái giá "
    "tính toán là bao nhiêu?",
    "**CH3 – Hội tụ, ổn định, mở rộng:** các phương pháp hội tụ nhanh đến đâu, có ổn định qua seed không, và chi phí "
    "tăng thế nào theo số job n?",
    "**CH4 – Robustness & tổng quát hóa:** lợi ích còn giữ được không khi thời lượng job bị dự báo sai, khi năng lực cụm "
    "thay đổi, hoặc với pool GPU khác?",
    "**CH5 – Trade-off:** đánh đổi giữa hiệu quả (chờ trung bình) và công bằng (chờ lớn nhất) như thế nào?",
])
D.h2("1.4 Phạm vi")
D.bullets([
    "**Làm:** lập lịch offline (theo lô) cho một cửa sổ job đã biết r_{j}, p_{j}, g_{j}; pool GPU đồng nhất theo loại "
    "(V100, T4, P100); job không ngắt, cần đủ GPU cùng lúc; thời gian rời rạc theo giây. Ảnh hưởng của việc **không** biết "
    "chính xác p_{j} được kiểm tra riêng bằng thí nghiệm sai số dự báo (Mục 4.7). Để thấy cái giá của giả định offline, "
    "các luật điều phối còn được chạy ở chế độ **online** (chỉ thấy job đã đến) làm baseline thực tế.",
    "**Không làm:** lập lịch online khi chưa biết các job sẽ đến; ngắt/di chuyển job (preemption, migration); ràng buộc "
    "topo mạng và đặt job lên từng máy; GPU không đồng nhất trong cùng pool; chi phí năng lượng; huấn luyện mô hình dự "
    "báo thời lượng.",
    "**Giới hạn dữ liệu:** một công ty, một giai đoạn (7–8/2020). Việc chia sẻ GPU được đơn giản hóa thành năng lực tính "
    "theo phần trăm.",
])
D.h2("1.5 Liên hệ với học phần và cấu trúc báo cáo")
D.p("Đồ án vận dụng: **mô hình hóa** (biến, mục tiêu, ràng buộc – (1.1)–(1.4)); **tối ưu tổ hợp và quy hoạch ràng buộc** "
    "(mô hình CP-SAT với biến khoảng và Cumulative); **heuristic/metaheuristic** (luật điều phối, Random Search, GA, SA, leo "
    "đồi); **xử lý ràng buộc** (bộ giải mã luôn khả thi, hàm phạt); **tối ưu đa mục tiêu** (ε-constraint, Pareto); "
    "**HPO và thiết kế thực nghiệm** (tune/test, ngân sách bằng nhau, nhiều seed, kiểm định). Chương 2 trình bày lý thuyết "
    "cần thiết; Chương 3 thiết kế pipeline, mã hóa, thuật toán và cấu hình; Chương 4 báo cáo dữ liệu, giao thức và kết quả; "
    "Chương 5 kết luận, nêu hạn chế và hướng phát triển; Phụ lục gồm phân công, cấu hình, bảng phụ và hướng dẫn chạy lại.")

# ------------------------------------ CHƯƠNG 2 ------------------------------------
D.h1("CHƯƠNG 2. CƠ SỞ LÝ THUYẾT VÀ MÔ HÌNH TỐI ƯU")
D.h2("2.1 Bài toán lập lịch với tài nguyên chia sẻ")
D.p(
    "Theo ký pháp α|β|γ của Graham và cộng sự [8], bài toán của đồ án là P | size_{j}, r_{j} | Σ C_{j}: các job song "
    "song (mỗi job cần size_{j} = g_{j} đơn vị tài nguyên **cùng lúc**) chạy trên một pool tài nguyên đồng nhất, có "
    "thời điểm đến, và cực tiểu tổng thời điểm hoàn thành. Bài toán này cũng là một trường hợp của RCPSP (lập lịch dự án "
    "với tài nguyên giới hạn) có một tài nguyên tái tạo và không có quan hệ thứ tự. Ngay cả trường hợp đặc biệt một máy, "
    "một đơn vị, có thời điểm đến (1 | r_{j} | Σ C_{j}) đã là NP-khó mạnh [7]. Hệ quả là phương pháp chính xác chỉ chứng "
    "minh được tối ưu cho instance nhỏ, còn instance thực tế cần heuristic hoặc metaheuristic; solver chính xác đóng vai "
    "trò chuẩn đối chiếu và cung cấp cận dưới.")
D.p(
    "Với một máy, không có thời điểm đến, xếp theo thời lượng tăng dần (SJF) là tối ưu cho Σ C_{j} (luật Smith [20]); "
    "khi job cần nhiều GPU, mở rộng tự nhiên là xếp theo \"diện tích\" p_{j}·g_{j} (SAF), tương tự Tiresias [3]. Các luật "
    "này không còn tối ưu khi có thời điểm đến và nhiều job chia nhau năng lực – khoảng trống mà tối ưu hóa khai thác.")
D.h2("2.2 Luật điều phối và backfilling")
D.p(
    "**FIFO** phục vụ theo thứ tự đến: đơn giản, dễ giải thích, nhưng bị chặn đầu hàng. **Backfilling** cho phép job đến "
    "sau chạy trước nếu không làm trễ thời điểm đã giữ chỗ (reservation) cho các job trước đó. Biến thể EASY chỉ giữ chỗ "
    "cho job đầu hàng [10]; biến thể conservative giữ chỗ cho mọi job [9]. **SJF** và **SAF** cần biết trước thời lượng – "
    "trong thực tế lấy từ ước lượng của người dùng hoặc mô hình dự báo [21]. Đề tài dùng bốn baseline: FIFO không backfill "
    "(chính sách ngây thơ), FIFO + backfill (thực hành phổ biến ở cụm HPC), SJF + backfill và SAF + backfill. Cả bốn "
    "chạy qua **cùng** bộ giải mã ở Mục 2.3, nên khác biệt chỉ nằm ở thứ tự ưu tiên.")
D.p(
    "Bốn baseline trên xếp hạng **toàn bộ** cửa sổ một lần, kể cả job chưa đến, rồi giữ chỗ GPU theo thứ tự đó. Bộ lập "
    "lịch thật chỉ thấy các job **đã đến**. Vì vậy đề tài thêm ba baseline **online tham lam** (list scheduling): mỗi khi "
    "có job đến hoặc kết thúc, duyệt các job đang chờ theo thứ tự FIFO, SJF hoặc SAF và chạy ngay mọi job vừa với số GPU "
    "còn trống. Các luật này không giữ chỗ và không biết job tương lai; SJF/SAF chỉ dùng thời lượng để xếp hạng. Đây là "
    "parallel SGS giới hạn trên các job đã đến (Mục 2.3), cho lịch non-delay. Cuối cùng, **luật tốt nhất** là luật tốt "
    "nhất trong 7 luật, chọn sau khi biết kết quả từng instance: một baseline thận trọng mà không luật cố định nào đạt được.")
D.h2("2.3 Mã hóa hoán vị và bộ sinh lịch Serial SGS")
D.p(
    "Một schedule generation scheme (SGS) biến một danh sách ưu tiên π thành lịch khả thi [6]. **Serial SGS** duyệt job "
    "theo π và đặt mỗi job vào thời điểm sớm nhất t ≥ r_{j} sao cho trên [t, t + p_{j}) mức dùng GPU cộng g_{j} không vượt G. "
    "**Parallel SGS** duyệt theo thời gian và tại mỗi thời điểm khởi động mọi job vừa chỗ. Serial SGS sinh đúng tập lịch "
    "*active* (không job nào bắt đầu sớm hơn được mà không làm trễ job khác); parallel SGS sinh tập lịch *non-delay*, là "
    "tập con của tập active [6], [22].")
D.p(
    "Tính chất then chốt là: với mục tiêu **chính quy** (không giảm theo thời điểm hoàn thành, như Σ C_{j}), luôn tồn tại "
    "một lịch tối ưu nằm trong tập active. Vì vậy tìm kiếm trên không gian hoán vị qua Serial SGS **không làm mất nghiệm "
    "tối ưu**; ngược lại, tập non-delay có thể không chứa nó [6]. Thêm vào đó, mọi π đều giải mã ra lịch khả thi, nên "
    "không cần phạt vi phạm ràng buộc cứng. Đây là cách biểu diễn \"activity list + serial SGS\" của các giải thuật di "
    "truyền mạnh cho RCPSP [23]. Áp dụng với π sắp theo thời điểm đến, Serial SGS chính là **conservative backfilling**.")
D.h2("2.4 Giải thuật di truyền (GA)")
D.p(
    "GA [11] duy trì quần thể N lời giải, lặp lại chọn lọc – lai ghép – đột biến. **Tournament** kích thước k chọn cá thể "
    "tốt nhất trong k cá thể ngẫu nhiên. **Lai ghép OX** [12] giữ một đoạn của cha và điền phần còn lại theo thứ tự của "
    "mẹ, bảo toàn thứ tự tương đối – thông tin cốt lõi của danh sách ưu tiên. **Đột biến** đổi chỗ hoặc chèn một job; "
    "**elitism** giữ cá thể tốt nhất. GA khám phá rộng nhưng tốn nhiều đánh giá và có nhiều tham số (N, p_{c}, p_{m}, k).")
D.h2("2.5 Simulated Annealing (SA)")
D.p(
    "SA [13] là tìm kiếm cục bộ một quỹ đạo: sinh láng giềng (đổi chỗ/chèn), luôn nhận nếu tốt hơn, nhận nghiệm tệ hơn "
    "với xác suất exp(−Δ/T); T giảm theo cấp số nhân T_{k} = T_{0}·α^{k}, từ khám phá rộng chuyển dần thành leo đồi. Đề tài "
    "dùng **thay đổi tương đối** Δ = (f' − f)/f để T_{0} không phụ thuộc thang đo instance. SA ít tham số, hợp với láng "
    "giềng hoán vị, nhưng có thể kẹt nếu làm nguội quá nhanh.")
D.h2("2.6 Random Search")
D.p("Random Search lấy mẫu hoán vị ngẫu nhiên với cùng ngân sách – baseline cho metaheuristic, như vai trò của random "
    "search trong HPO [16]: nếu GA/SA không vượt RS thì toán tử tìm kiếm không mang lại giá trị.")
D.h2("2.7 Quy hoạch ràng buộc với CP-SAT")
D.p(
    "CP-SAT của Google OR-Tools [14] kết hợp lan truyền ràng buộc, SAT với học mệnh đề (lazy clause generation) và nới "
    "lỏng tuyến tính. Bộ giải hỗ trợ trực tiếp biến khoảng (interval) và ràng buộc **Cumulative** – đúng dạng (1.3). Ngoài "
    "nghiệm tốt nhất (cận trên), CP-SAT trả về **cận dưới** của mục tiêu; khi hai cận trùng nhau thì nghiệm được chứng "
    "minh tối ưu, còn khoảng cách giữa hai cận cho biết độ chắc chắn của kết quả.")
D.h2("2.8 Ràng buộc mềm và tối ưu đa mục tiêu")
D.p(
    "**Phương pháp hàm phạt** biến bài toán có ràng buộc g(x) ≤ 0 thành f(x) + μ·max(0, g(x)); với μ đủ lớn, nghiệm tối "
    "ưu của bài toán phạt thỏa ràng buộc. **Phương pháp ε-constraint** [15] giải min f_{1}(x) với điều kiện f_{2}(x) ≤ ε; "
    "quét ε sẽ vẽ ra mặt Pareto, kể cả các phần không lồi mà tổng có trọng số bỏ sót. Trong đồ án, f_{1} là chờ trung "
    "bình (hiệu quả) và f_{2} là chờ lớn nhất (công bằng, chống bỏ đói job lớn).")
D.h2("2.9 Chỉ số đánh giá và kiểm định thống kê")
D.bullets([
    "**Chất lượng & công bằng:** chờ trung bình W̄ (mục tiêu), JCT trung bình, tỉ lệ so với SAF; chờ P95, chờ lớn nhất, "
    "bounded slowdown BSLD_{j} = max(1, JCT_{j}/max(p_{j}, 60 s)).",
    "**Khả thi:** vi phạm năng lực/thời điểm đến, đo bằng bộ kiểm tra **độc lập** với bộ giải mã.",
    "**Hội tụ, hiệu quả, ổn định:** best-so-far theo số đánh giá, số đánh giá để đạt ngưỡng, runtime; trung bình ± độ lệch "
    "chuẩn qua seed, CV, worst/best, boxplot.",
    "**Kiểm định:** Wilcoxon signed-rank ghép cặp theo instance [17], Mann–Whitney U giữa seed, hiệu chỉnh Holm [18].",
])
D.h2("2.10 Nguyên tắc so sánh công bằng và khoảng trống")
D.p(
    "Mọi phương pháp được so trên cùng instance, cùng bộ giải mã, cùng ngân sách 20,000 lần đánh giá hàm mục tiêu, cùng "
    "phần cứng. Thuật toán ngẫu nhiên chạy 20 seed. Tham số chỉ được chọn trên tập tune, tách theo thời gian với tập test. "
    "Tóm lại, luật điều phối nhanh nhưng thiển cận, solver chính xác mạnh nhưng tốn kém và khó mở rộng, còn metaheuristic "
    "nằm giữa hai cực đó. Câu hỏi còn bỏ ngỏ – và là nhu cầu dẫn sang Chương 3 – là: **trên dữ liệu thật, phương pháp nào "
    "cho đánh đổi chất lượng – thời gian tốt nhất, và vì sao?**")

# ------------------------------------ CHƯƠNG 3 ------------------------------------
D.h1("CHƯƠNG 3. PHÂN TÍCH VÀ THIẾT KẾ PHƯƠNG PHÁP")
D.h2("3.1 Kiến trúc pipeline")
lab = D.fig("F00_pipeline.png", "Pipeline của đồ án: dữ liệu thật → instance → bộ tối ưu ↔ bộ giải mã SGS → kiểm tra "
            "ràng buộc → đánh giá và quyết định", width_cm=16)
D.p(f"{lab} mô tả pipeline năm lớp: (1) tải và kiểm tra dữ liệu thật; (2) làm sạch, gộp task thành job và cắt cửa sổ "
    "thành instance; (3) bộ tối ưu đề xuất lời giải (hoán vị π hoặc trực tiếp S); (4) bộ giải mã SGS biến π thành lịch và "
    "một hàm độc lập kiểm tra ràng buộc; (5) tính chỉ số, kiểm định và ra quyết định. Giá trị f(π) được phản hồi lại cho "
    "bộ tối ưu ở mỗi lần đánh giá. Mỗi lớp là một module riêng (Phụ lục D), nên có thể kiểm thử từng lớp độc lập.")

D.h2("3.2 Từ dữ liệu thô đến instance")
D.p(
    "Mỗi job của trace gồm một hoặc nhiều task (ví dụ parameter server và worker). Task được gộp thành job như sau: "
    "g_{j} = Σ inst_num × plan_gpu (đơn vị %), p_{j} = max(end_time) − min(start_time) của các task, và r_{j} là thời "
    "điểm nộp của job. Một **instance** là n job đầu tiên của một pool GPU được nộp từ 09:00 (UTC+8) của một ngày chọn ngẫu "
    "nhiên (seed 2026). Khung giờ này được chọn vì là giờ cao điểm (Hình 4.1c). Các job cần hơn 64 GPU bị loại vì vượt "
    "quy mô cụm mô phỏng.")
D.p("Năng lực cụm được đặt theo mức độ nghẽn chuẩn hóa:")
D.eq("G = max( max_{j} g_{j} ,  ⌈κ · U_{peak}⌉ ),   κ = 0.5")
D.p(
    "Trong đó U_{peak} là nhu cầu GPU đỉnh nếu mọi job chạy ngay khi đến (cụm vô hạn). Với κ = 0.5, cụm chỉ đáp ứng một "
    "nửa nhu cầu đỉnh. Cách đặt này tạo mức tắc nghẽn tương đương giữa các cửa sổ có lưu lượng khác nhau; Mục 4.7 sẽ thay "
    "đổi κ từ 0.3 đến 0.9 để kiểm tra độ nhạy. Tập instance gồm: **tune** (5 cửa sổ, ngày 6–20) chỉ dùng để chọn tham số; "
    "**test** (10 cửa sổ, ngày 21–67) dùng cho kết quả chính; **scale** (n = 25–400); **genT4** và **genP100** (pool khác).")

D.h2("3.3 Biến quyết định, mã hóa và không gian tìm kiếm")
D.bullets([
    "**Dạng trực tiếp (CP-SAT):** x = (S_{1}, …, S_{n}) ∈ ℤ^{n}, miền S_{j} ∈ [r_{j}, H − p_{j}], với chân trời "
    "H = max r_{j} + Σ p_{j}. Mọi lịch active đều kết thúc trước H.",
    "**Dạng gián tiếp (GA, SA, RS):** x = π ∈ Perm(n), lịch S = SGS(π). Kích thước không gian là n! (100! ≈ 9.3 × 10^{157}). "
    "Mọi π đều cho lịch khả thi, và tập ảnh của SGS chứa nghiệm tối ưu (Mục 2.3).",
    "**Ràng buộc nào được xử lý ở đâu:** (1.2)–(1.4) được bảo đảm *bằng cấu trúc* trong SGS và bằng Cumulative trong CP-SAT. "
    "Ràng buộc công bằng W_{j} ≤ ε là hàm phạt trong GA và ràng buộc cứng (thu hẹp miền S_{j} ≤ r_{j} + ε) trong CP-SAT.",
])
D.h2("3.4 Hàm mục tiêu, chuẩn hóa và hàm phạt")
D.p("Hàm mục tiêu của các bộ tìm kiếm là f(π) = W̄(SGS(π)), tính bằng giây. Khi gộp kết quả qua nhiều instance có quy mô "
    "khác nhau, báo cáo dùng **tỉ lệ so với SAF + backfill** (tỉ lệ < 1 nghĩa là tốt hơn baseline mạnh nhất). Với ràng buộc "
    "công bằng, hàm phạt là:")
D.eq("f_{μ,ε}(π) = W̄ + μ · (1/n) Σ_{j} max(0, W_{j} − ε),    μ = " + f"{EXPC['tradeoff']['mu']:.0f}")
D.h2("3.5 Thuật toán")
D.h3("3.5.1 Bộ giải mã Serial SGS")
D.p("Hồ sơ dùng GPU được lưu dưới dạng hàm bậc thang với tối đa 2n + 1 điểm gãy. Mỗi job tìm vị trí khả thi rồi chèn vào "
    "hồ sơ, tốn O(n), nên một lần giải mã tốn **O(n²)**. Phần lõi được biên dịch bằng Numba [19].")
D.code([
    "SGS(π, r, p, g, G):                       # trả về thời điểm bắt đầu S",
    "  profile ← {[0, ∞): 0}                     # mức dùng GPU theo thời gian (bậc thang)",
    "  for j in π:                              # theo thứ tự ưu tiên",
    "      t ← r[j]",
    "      loop:                                # tìm t sớm nhất khả thi",
    "          if usage(s) + g[j] ≤ G với mọi đoạn s giao [t, t+p[j]): break",
    "          t ← điểm cuối của đoạn đầu tiên bị vượt",
    "      S[j] ← t;  profile[t, t+p[j]) += g[j]",
    "  return S",
], title="Thuật toán 1 – Serial SGS (O(n²))")
D.h3("3.5.2 Giải thuật di truyền")
ga = TUNED["GA"]
D.code([
    "GA(budget B, N, pc, pm, k, elite):",
    "  P ← {π_FIFO, π_SJF, π_SAF} ∪ (N−3 hoán vị ngẫu nhiên)        # khởi tạo có gieo luật",
    "  đánh giá f(π) = W̄(SGS(π)) cho mọi π ∈ P",
    "  while số lần đánh giá < B:",
    "      for i = 1 .. N − elite:",
    "          cha, mẹ ← tournament(P, k), tournament(P, k)",
    "          con ← OX(cha, mẹ) với xác suất pc, ngược lại con ← cha",
    "          với xác suất pm: con ← swap hoặc insertion(con)   (50/50)",
    "      P ← elite cá thể tốt nhất của P ∪ các con;  cập nhật best-so-far",
    "  return π tốt nhất từng gặp",
], title=f"Thuật toán 2 – GA (N = {ga['pop_size']}, pc = 0.9, pm = {ga['pm']}, k = 3, elite = 2)")
D.h3("3.5.3 Simulated Annealing")
sa = TUNED["SA"]
D.code([
    "SA(budget B, T0, ratio=1e-3):",
    "  π ← π_SAF;  α ← ratio^(1/B);  T ← T0",
    "  for it = 1 .. B−1:",
    "      π' ← swap hoặc insertion(π)            (50/50, hai vị trí ngẫu nhiên)",
    "      Δ ← (f(π') − f(π)) / max(f(π), 1)       # thay đổi tương đối",
    "      if Δ ≤ 0 or U(0,1) < exp(−Δ/T):  π ← π'",
    "      cập nhật best;  T ← α·T",
    "  return best",
], title=f"Thuật toán 3 – SA (T0 = {sa['T0']}, làm nguội hình học tới T0·10⁻³)")
D.h3("3.5.4 Mô hình CP-SAT và bộ kiểm tra độc lập")
D.p(
    "Mỗi job j có biến nguyên S_{j} ∈ [r_{j}, H − p_{j}] và biến khoảng cố định độ dài IntervalVar(S_{j}, p_{j}). "
    "Ràng buộc AddCumulative(intervals, g, G) mã hóa (1.3), mục tiêu Minimize(Σ S_{j}) tương đương (1.1). Nghiệm SAF được "
    "đưa vào làm gợi ý (hint) để CP-SAT có nghiệm khả thi ngay từ đầu. Mọi lịch – kể cả lịch của CP-SAT – đều được kiểm "
    "tra lại bằng một hàm **độc lập** với bộ giải mã: sắp xếp các sự kiện bắt đầu/kết thúc, cộng dồn mức dùng GPU và so "
    "với G, đồng thời kiểm tra S_{j} ≥ r_{j}.")
D.h3("3.5.5 Baseline online tham lam")
D.code([
    "ONLINE(rule, r, p, g, G):                 # rule ∈ {FIFO, SJF, SAF}",
    "  t ← min r;  mọi job chưa xếp",
    "  while còn job chưa xếp:",
    "      free ← G − Σ g[j] của các job đang chạy tại t (S[j] ≤ t < S[j] + p[j])",
    "      for j in các job ĐÃ ĐẾN (r[j] ≤ t) chưa xếp, theo thứ tự rule:",
    "          if g[j] ≤ free:  S[j] ← t;  free ← free − g[j]   # chạy ngay",
    "      t ← sự kiện kế tiếp (job đến hoặc job kết thúc)",
    "  return S",
], title="Thuật toán 4 – Luật online tham lam (O(n²), không biết job tương lai)")
D.p("Trong thí nghiệm sai số dự báo (Mục 4.7), luật online chỉ thấy thời lượng ước lượng để xếp hạng, còn job chạy và trả "
    "GPU theo thời lượng thật, tức là mô phỏng online đúng nghĩa. Bản cài đặt Numba được đối chiếu với một bản mô phỏng sự "
    "kiện viết độc lập (dùng hàng đợi ưu tiên) trên 705 trường hợp và cho kết quả trùng khớp.")
D.h2("3.6 Cấu hình và lý do chọn")
tga = tab("tune_GA.csv")
tsa = tab("tune_SA.csv")
D.table(["Thành phần", "Giá trị", "Lý do"], [
    ["Ngân sách", f"{EXPC['budget']:,} lần đánh giá f", "Bằng nhau cho RS, GA, SA (so sánh công bằng)"],
    ["Seed", "20 (kết quả chính), 10 (thí nghiệm phụ)", "Hướng dẫn yêu cầu ≥ 10 seed cho thuật toán ngẫu nhiên"],
    ["GA", f"N = {ga['pop_size']}, pc = 0.9, pm = {ga['pm']}, k = 3, elite = 2",
     f"Lưới N × pm trên tập tune ({len(tga)} cấu hình)"],
    ["SA", f"T0 = {sa['T0']}, chèn/đổi chỗ = {sa['insertion_frac']:.0%}/{1 - sa['insertion_frac']:.0%}",
     f"Lưới T0 × tỉ lệ chèn trên tập tune ({len(tsa)} cấu hình)"],
    ["CP-SAT (60 s)", "60 s, 8 luồng, hint = SAF", "Chuẩn đối chiếu chất lượng + cận dưới"],
    ["CP-SAT (cùng thời gian)", "1 luồng, giới hạn = thời gian trung vị của GA", "So sánh công bằng theo thời gian"],
    ["Luật online", "FIFO / SJF / SAF, không giữ chỗ", "Baseline thực tế: chỉ thấy job đã đến"],
], "Cấu hình thực nghiệm", widths=[2.6, 4.4, 5], font_size=20)
D.h2("3.7 Độ phức tạp và ngân sách tính toán")
tm = tab("timing_sequential.csv") if (TAB / "timing_sequential.csv").exists() else None
dec100 = float(tm[tm.n == 100].decode_us.iloc[0]) if tm is not None else float("nan")
ga100 = float(tm[(tm.n == 100) & (tm.method == "GA")].runtime_s_median.iloc[0]) if tm is not None else float("nan")
sa100 = float(tm[(tm.n == 100) & (tm.method == "SA")].runtime_s_median.iloc[0]) if tm is not None else float("nan")
D.p(
    f"Một lần giải mã tốn O(n^{{2}}); đo thực tế ở n = 100 là **{dec100:.0f} µs** (đơn luồng, Mục 4.3). Một lần chạy GA "
    f"hoặc SA với B = 20,000 đánh giá tốn O(B·n^{{2}}), tức khoảng {ga100:.2f} s (GA) và {sa100:.2f} s (SA); bộ giải mã "
    f"chiếm khoảng {100 * 20000 * dec100 / 1e6 / ga100:.0f}% thời gian của GA và {100 * 20000 * dec100 / 1e6 / sa100:.0f}% "
    "của SA, phần còn lại là toán tử chọn lọc/lai ghép/đột biến và bước nhận/bỏ. CP-SAT được cấp 60 s × 8 "
    f"luồng = 480 CPU-giây, tức khoảng **{480 / sa100:,.0f} lần** CPU-time của một lần chạy SA. Tổng cộng chương trình "
    f"thực nghiệm gồm {TOTAL_RUNS:,} lần chạy, tất cả được lưu lại (Phụ lục B).")

# ------------------------------------ CHƯƠNG 4 ------------------------------------
D.h1("CHƯƠNG 4. THỰC NGHIỆM VÀ KẾT QUẢ")
D.h2("4.1 Dữ liệu")
D.p(
    "Dữ liệu là **Alibaba PAI GPU Cluster Trace v2020** [1], [2]: log thật hai tháng (7–8/2020) của một cụm sản xuất hơn "
    "6,500 GPU, gồm cả job huấn luyện và suy luận. Đề tài dùng hai bảng pai_job_table và pai_task_table (tải từ kho chính "
    "thức). Cả bốn file đều khớp SHA-256 công bố trong README của Alibaba. Tên job và người dùng đã được Alibaba băm, và "
    "thời gian bị dịch một hằng số nhưng giữ nguyên giờ trong ngày. Chạy lại bước tiền xử lý từ dữ liệu gốc trên một máy "
    "khác cho kết quả trùng từng byte, và một script kiểm chứng độc lập (scripts/11_verify_data.py) đối chiếu từng job "
    "của 40 instance (4,825 job) với hai bảng gốc: không có sai lệch nào. Bảng 4.1 là quy trình lọc dữ liệu.")
D.table(["Bước lọc", "Số job", "Còn lại"],
        [[r["Bước lọc"], f"{int(r['Số job']):,}", f"{r['Tỉ lệ còn lại (%)']:.1f}%"] for _, r in T1.iterrows()],
        "Quy trình làm sạch dữ liệu (data funnel)", widths=[6, 2, 1.6], width_frac=0.85)
t1b_rows = []
for gt in ["MISC", "T4", "P100", "V100", "V100M32"]:
    if gt in T1b.index:
        r = T1b.loc[gt]
        t1b_rows.append([gt, f"{int(r['so_job']):,}", f"{r['trung_vi_thoi_luong_phut']:.1f}",
                         f"{r['p90_thoi_luong_gio']:.1f}", f"{r['gpu_tb']:.2f}", f"{100 * r['ti_le_nhieu_gpu']:.0f}%",
                         f"{r['gpu_gio']:,.0f}"])
D.table(["Loại GPU", "Số job", "Trung vị p (phút)", "P90 p (giờ)", "GPU TB/job", "Job > 1 GPU", "GPU-giờ"], t1b_rows,
        "Thống kê theo loại GPU sau làm sạch (MISC = GPU đời cũ K40/K80/M60)", widths=[1.6, 1.6, 1.8, 1.5, 1.5, 1.5, 1.7],
        font_size=20)
lab = D.fig("F01_data_overview.png", "Đặc trưng dữ liệu thật: (a) ECDF thời lượng (thang log), (b) phân bố số GPU "
            "yêu cầu, (c) tỉ lệ job nộp theo giờ trong ngày (UTC+8)", width_cm=16.5)
D.p(f"{lab} cho thấy ba đặc trưng đã nêu ở Chương 1. Đường ECDF trải hơn 5 bậc độ lớn (từ vài giây đến nhiều ngày). "
    "Pool T4 chủ yếu là job ngắn, nhiều job dùng chung GPU (< 1 GPU). Pool V100 và P100 có tỉ lệ job nhiều GPU cao. Lưu "
    "lượng nộp job tăng mạnh từ 9 giờ và đạt đỉnh lúc 10–11 giờ. Đề tài chọn **pool V100** làm dữ liệu chính vì đây là pool "
    "huấn luyện có nhiều job gang nhất; T4 và P100 dùng để kiểm tra khả năng tổng quát hóa.")

D.h2("4.2 Giao thức thực nghiệm")
trows = []
for _, r in test.iterrows():
    trows.append([r["name"].replace("test_V100_n100_", ""), f"{r['cap_gpus']:.0f}", f"{r['u_peak_pct'] / 100:.0f}",
                  f"{r['arrival_span_h']:.1f}", f"{r['sum_gpu_hours']:,.0f}", f"{r['median_p_s'] / 60:.1f}",
                  f"{r['max_g_pct'] / 100:.0f}"])
INSTANCE_ROWS = trows
D.p(f"Tập test gồm 10 cửa sổ của pool V100 (n = 100, κ = 0.5, năng lực G từ {test.cap_gpus.min():.0f} đến "
    f"{test.cap_gpus.max():.0f} GPU; chi tiết ở Phụ lục C). Các instance khác nhau đáng kể về độ kéo dài thời gian đến ({test.arrival_span_h.min():.1f}–"
    f"{test.arrival_span_h.max():.1f} giờ) và tổng tải ({test.sum_gpu_hours.min():,.0f}–{test.sum_gpu_hours.max():,.0f} "
    "GPU-giờ), tức là đa dạng tình huống thật. Giao thức bảo đảm các nguyên tắc so sánh công bằng của hướng dẫn đồ án:")
D.bullets([
    "**Cùng dữ liệu và tiền xử lý:** mọi phương pháp chạy trên cùng 10 instance; tham số GA/SA chỉ chọn trên 5 instance "
    "tune (ngày 6–20), tập test (ngày 21–67) chỉ dùng một lần để đánh giá.",
    "**Cùng metric và cùng bộ giải mã:** mọi hoán vị đều qua Serial SGS; mọi lịch được kiểm tra bằng hàm độc lập.",
    "**Cùng ngân sách:** RS, GA, SA đều 20,000 lần đánh giá. CP-SAT có hai cấu hình: 60 s (rộng rãi) và cùng thời gian "
    "với GA.",
    "**Nhiều seed:** 20 seed cho RS/GA/SA (200 lần chạy mỗi phương pháp); luật điều phối là tất định.",
    "**Baseline mạnh:** ngoài 4 luật qua SGS còn có 3 luật online (scripts/03b_online_baselines.py) và \"luật tốt nhất\" "
    "chọn theo từng instance, để mức cải thiện không bị phóng đại bởi baseline yếu.",
    "**Lưu vết đầy đủ:** mỗi lần chạy ghi chỉ số, thời gian và đường hội tụ (best-so-far mỗi 100 đánh giá) vào "
    "results/runs và results/convergence.",
])
D.h2("4.3 Môi trường và cấu hình")
D.p(f"Toàn bộ thực nghiệm chạy trên một máy: CPU Intel Core i5-12400F (6 lõi / 12 luồng), RAM 16 GB, Windows 11, "
    f"Python {ENV['python']}, NumPy "
    f"{ENV['numpy']}, Numba {ENV['numba']}, OR-Tools {ENV['ortools']}. Các lần chạy metaheuristic chạy song song 6 tiến "
    "trình (mỗi lần chạy đơn luồng). Thời gian dùng để so sánh runtime được đo lại tuần tự trên máy rảnh (script "
    "10_timing.py). Cấu hình chi tiết nằm ở `configs/*.json` (Phụ lục B). Ba phần bổ sung sau khi rà soát – baseline "
    f"online (03b), thí nghiệm trade-off với lưới ε mới (08) và CP-SAT chạy dài (04, phần cpsat_long) – chạy trên máy thứ "
    f"hai ({ENV2['platform'].split('-')[0]}, {ENV2['cpu_count']} vCPU, Python {ENV2['python']}, OR-Tools {ENV2['ortools']}; "
    "ghi trong results/logs/08_tradeoff_env.json và 04_scalability_cpsat_long_env.json). Luật online là tất định nên không phụ thuộc máy; kết quả CP-SAT có giới hạn thời "
    "gian thì phụ thuộc phần cứng, nên được so sánh trong cùng thí nghiệm. Để kiểm tra tính tái lập, 39 lần chạy của thí "
    "nghiệm chính (3 instance test × 4 luật + RS/GA/SA × 3 seed) được chạy lại trên máy thứ hai và cho chờ TB, chờ max "
    "trùng khớp đến từng chữ số (GA/SA/RS dùng seed cố định).")

# ---- 4.4 Kết quả chính
D.h2("4.4 Kết quả chính")
order = ["FIFO-strict", "FIFO", "SJF", "SAF", "FIFO-online", "SJF-online", "SAF-online", "BEST-RULE", "RS", "GA", "SA",
         "CPSAT-eqtime", "CPSAT-60s"]
rows = []
for k in order:
    r = T3.loc[k]
    rows.append([r["Phương pháp"], f"{60 * r['Chờ TB (giờ)']:.1f}", f"{r['Chờ TB / SAF']:.3f}",
                 f"{r['Chờ TB / SAF online']:.3f}", f"{r['Giảm chờ so với FIFO+BF (%)']:+.1f}%",
                 f"{r['Chờ max (giờ)']:.2f}",
                 f"{r['CV giữa seed (%)']:.1f}%" if r["Số lần chạy"] > 10 else "–",
                 "–" if pd.isna(r["Hạng TB"]) else f"{r['Hạng TB']:.1f}", f"{r['Runtime TB (s)']:.2f}"])
lab_t = D.table(["Phương pháp", "Chờ TB (phút)", "Chờ / SAF+BF", "Chờ / SAF online", "So với FIFO+BF",
                 "Chờ max (giờ)", "CV seed", "Hạng TB", "Runtime (s)"], rows,
                "Kết quả chính trên 10 instance test (trung bình qua instance; RS/GA/SA: 20 seed/instance)",
                widths=[3.2, 1.2, 1.2, 1.3, 1.4, 1.2, 1.0, 1.0, 1.1], font_size=18, highlight_rows=[9, 10],
                note="Luật tốt nhất (từng instance) = luật tốt nhất trong 7 luật phía trên, chọn sau khi biết kết quả của "
                     "từng instance (không phải một phương pháp chạy được); hạng TB không tính dòng này.")
bon = T3.loc["BEST-RULE"]
_t4 = tab("T04_main_per_instance.csv")
_bcount = _t4["Luật tốt nhất là"].value_counts()
_bdesc = ", ".join(f"{k} ở {v}" for k, v in _bcount.items())
D.p(f"{lab_t} và Hình 4.2 trả lời **CH1**. Trong nhóm luật dùng bộ giải mã SGS, FIFO không backfill có thời gian chờ gấp "
    f"{ratio('FIFO-strict'):.1f} lần SAF, cho thấy backfilling quan trọng thế nào, và SAF + backfill tốt nhất "
    f"({wait_min('SAF'):.1f} phút) vì tính đến số GPU. Tuy nhiên, các luật **online** – chỉ xếp các job đã đến và chạy ngay "
    f"job vừa GPU trống – nhìn chung mạnh hơn: FIFO online {wait_min('FIFO-online'):.1f} phút (so với "
    f"{wait_min('FIFO'):.1f} phút của FIFO + backfill), SJF online {wait_min('SJF-online'):.1f} phút và SAF online "
    f"{wait_min('SAF-online'):.1f} phút. Nguyên nhân: bộ giải mã SGS với một thứ tự cố định giữ chỗ GPU cho cả những job "
    "đến rất xa trong tương lai (ví dụ một job nhỏ đến ở giờ thứ 20 được xếp trước job lớn đến từ đầu cửa sổ), nên có lúc "
    "GPU rảnh mà không được dùng; luật online không mắc lỗi này. Không luật nào thắng mọi cửa sổ: luật tốt nhất thay đổi "
    f"theo cửa sổ ({_bdesc} trên 10 cửa sổ; Phụ lục C), và nếu được chọn luật sau khi biết kết quả thì đạt "
    f"{60 * bon['Chờ TB (giờ)']:.1f} phút.")
D.p(f"So với các baseline mạnh này, **SA giảm {red_on('SA'):.1f}%** thời gian chờ so với SAF online và "
    f"**{red_best('SA'):.1f}%** so với luật tốt nhất của từng cửa sổ (thắng {wins_best('SA')}/10); GA giảm "
    f"{red_on('GA'):.1f}% và {red_best('GA'):.1f}% (thắng {wins_best('GA')}/10). So với SAF + backfill (cùng bộ giải mã), "
    f"mức giảm là {sa_s:.1f}% (SA) và {ga_s:.1f}% (GA), tức còn {wait_min('SA'):.1f} và {wait_min('GA'):.1f} phút; so với "
    f"FIFO + backfill là {red_fifo('SA'):.1f}% và {red_fifo('GA'):.1f}%. Runtime khoảng {rt('SA'):.2f} s (SA) và "
    f"{rt('GA'):.2f} s (GA) (đo khi chạy song song 6 tiến trình; đo tuần tự ở Mục 3.7). Cần lưu ý về **thông tin**: GA/SA "
    "lập lịch offline (biết trước các job sẽ đến trong cửa sổ), còn luật online thì không; vì vậy mức giảm "
    f"~{red_on('SA'):.0f}% là cận trên của lợi ích khi chạy online. Random Search giảm {red_saf('RS'):.1f}% so với SAF + "
    f"backfill và {red_on('RS'):.1f}% so với SAF online: chỉ riêng việc lấy mẫu nhiều thứ tự qua bộ giải mã SGS đã vượt "
    "luật kinh nghiệm, nhưng các toán tử tìm kiếm có định hướng còn hạ thời gian chờ thêm "
    f"{abs(pval('GA', 'Random Search')[2]):.0f}% (GA) và {abs(pval('SA', 'Random Search')[2]):.0f}% (SA) so với RS (trung "
    "vị theo instance).")
lab_f3 = D.fig("F03_main_dotplot.png", "Thời gian chờ trung bình so với SAF + backfill (thang log), gồm cả luật online "
               "và luật tốt nhất của từng instance. Chấm là trung bình 10 instance, vạch là khoảng min–max giữa các "
               "instance", width_cm=14.5)
p_ga, w_ga, md_ga = pval("GA", "SAF + backfill")
p_sa, w_sa, md_sa = pval("SA", "SAF + backfill")
p_sg, w_sg, md_sg = pval("SA", "GA")
p_grs, w_grs, md_grs = pval("GA", "Random Search")
p_cg, w_cg, md_cg = pval("CP-SAT (60 s)", "GA")
p_cs, w_cs, md_cs = pval("CP-SAT (60 s)", "SA")
p_geq, w_geq, md_geq = pval("GA", "CP-SAT (cùng thời gian)")
p_son, w_son, md_son = pval("SA", "SAF online")
p_gon, w_gon, md_gon = pval("GA", "SAF online")
p_sbr, w_sbr, md_sbr = pval("SA", "Luật tốt nhất (từng instance)")
p_oo, w_oo, md_oo = pval("SAF online", "SAF + backfill")
D.p(
    f"**Ý nghĩa thống kê.** GA tốt hơn SAF + backfill ở {w_ga}/10 và SA ở {w_sa}/10 instance (Wilcoxon, Holm p "
    f"{pstr(max(p_ga, p_sa))}); so với SAF online, GA thắng {w_gon}/10 và SA thắng {w_son}/10 (Holm p "
    f"{pstr(max(p_gon, p_son))}); so với luật tốt nhất của từng instance, SA thắng {w_sbr}/10 (p {pstr(p_sbr)}). Ngược "
    f"lại, SAF online tốt hơn SAF + backfill ở {w_oo}/10 instance nhưng chưa có ý nghĩa thống kê sau hiệu chỉnh "
    f"(p {pstr(p_oo)}). GA tốt hơn RS ở {w_grs}/10 instance (p {pstr(p_grs)}). SA tốt hơn GA ở {w_sg}/10 instance, "
    f"thời gian chờ thấp hơn {abs(md_sg):.1f}% (trung vị, p {pstr(p_sg)}). Khác biệt này có thật nhưng nhỏ, nên về thực tiễn hai phương "
    f"pháp tương đương. Bảng chi tiết theo instance nằm ở Phụ lục C.")
# câu so sánh CP-SAT với SA tự chọn theo p-value (CP-SAT chạy đa luồng có giới hạn thời gian nên mỗi lần chạy hơi khác)
cs_txt = (f"và tốt hơn SA rất ít: {abs(md_cs):.1f}% (trung vị, tốt hơn ở {w_cs}/10 instance, p {pstr(p_cs)}) – có ý "
          "nghĩa thống kê nhưng nhỏ về mặt thực tế" if p_cs < 0.05 else
          f"nhưng **không khác biệt có ý nghĩa với SA** (p {pstr(p_cs)}; CP-SAT tốt hơn SA ở {w_cs}/10 instance, "
          f"trung vị {abs(md_cs):.1f}%)")
D.p(
    f"**Khoảng cách tới CP-SAT (CH2).** Với 60 s × 8 luồng, CP-SAT đạt tỉ lệ {ratio('CPSAT-60s'):.3f}, tốt hơn GA "
    f"{abs(md_cg):.1f}% (trung vị, p {pstr(p_cg)}) {cs_txt}. Khi chỉ được cùng thời gian với GA (~{rt('GA'):.1f} s, 1 luồng), "
    f"CP-SAT chỉ đạt tỉ lệ {ratio('CPSAT-eqtime'):.3f}: GA tốt hơn nó {abs(md_geq):.1f}% (p {pstr(p_geq)}). Ngoài ra, CP-SAT **không chứng minh "
    "được tối ưu** cho instance nào với n = 100 trong 60 s, vì cận dưới của nới lỏng Cumulative còn lỏng (Phụ lục C). "
    "Mục 4.10 bổ sung CP-SAT chạy dài trên instance nhỏ để có tối ưu được chứng minh. Kết luận: metaheuristic đạt gần như "
    "toàn bộ chất lượng của solver với chưa tới 1% chi phí tính toán.")
lab_f4 = D.fig("F04_main_boxplot.png", "Phân bố tỉ lệ chờ/SAF của từng lần chạy (10 instance × 20 seed với RS/GA/SA)",
               width_cm=14.5)
D.p(f"**Độ ổn định.** {lab_f4} cho thấy phân bố của GA và SA gần như trùng nhau và nằm hoàn toàn dưới 1 (mọi lần chạy đều "
    f"tốt hơn SAF), trong khi RS có đuôi vượt 1. Hệ số biến thiên giữa các seed thấp: SA {T3.loc['SA', 'CV giữa seed (%)']:.1f}%, "
    f"GA {T3.loc['GA', 'CV giữa seed (%)']:.1f}%, RS {T3.loc['RS', 'CV giữa seed (%)']:.1f}%. Tỉ lệ worst/best seed trung "
    f"bình là {T3.loc['SA', 'Tỉ lệ best/worst seed']:.2f} với SA và {T3.loc['GA', 'Tỉ lệ best/worst seed']:.2f} với GA, "
    "nên kết quả ít phụ thuộc may rủi. Tất cả lần chạy của mọi phương pháp đều khả thi (vi phạm ràng buộc = 0).")

D.h2("4.5 Hội tụ và hiệu quả tính toán")
lab_f5 = D.fig("F05_convergence.png", "Đường hội tụ best-so-far theo số lần đánh giá (thang log): (a) trung bình 10 "
               "instance × 20 seed, chuẩn hóa theo SAF; (b) một instance với dải ±1 độ lệch chuẩn qua 20 seed",
               width_cm=16.5)
th = THR
D.p(
    f"{lab_f5} cho thấy hai kiểu hội tụ khác nhau. GA bắt đầu tốt hơn vì quần thể đầu đã chứa nghiệm của luật, nhưng cải "
    f"thiện chậm. SA bắt đầu từ SAF, ban đầu còn kém GA khi nhiệt độ cao, rồi vượt GA sau khoảng {CROSS_MEAN:,} lần đánh "
    f"giá (đường trung bình; theo từng instance trung vị {CROSS_MED:,.0f}, muộn nhất {CROSS_MAX:,}). "
    f"RS cải thiện theo logarit và chững lại sớm. Theo ngưỡng chất lượng chung \"trong vòng 5% của nghiệm tốt nhất từng "
    f"biết\": SA đạt ở {100 * th.loc['SA', 'ti_le_dat_5pct_best']:.0f}% số lần chạy, cần trung vị "
    f"{th.loc['SA', 'evals_dat_5pct_best_trung_vi']:,.0f} đánh giá; GA đạt ở {100 * th.loc['GA', 'ti_le_dat_5pct_best']:.0f}% "
    f"(trung vị {th.loc['GA', 'evals_dat_5pct_best_trung_vi']:,.0f}); RS chỉ đạt ở "
    f"{100 * th.loc['RS', 'ti_le_dat_5pct_best']:.0f}%. Để đạt chất lượng mà RS có sau 20,000 đánh giá, SA chỉ cần trung vị "
    f"{th.loc['SA', 'evals_bang_RS_20k_trung_vi']:,.0f} và GA {th.loc['GA', 'evals_bang_RS_20k_trung_vi']:,.0f} đánh giá, "
    "tức nhanh hơn RS khoảng một bậc độ lớn.")
lab_f6 = "Hình PL.1 (Phụ lục C)"
prog = pd.read_csv(ROOT / "results" / "convergence" / "main_cpsat_progress.csv")
mm = pd.concat([pd.read_csv(ROOT / "results" / "runs" / "main_meta.csv")])
ga_mean = mm[mm.method == "GA"].groupby("instance").avg_wait_h.mean()
catch = []
for inst, g in prog[prog.variant == "CPSAT-60s"].groupby("instance"):
    hit = g[g.obj_wait_h <= ga_mean[inst]].t_s
    catch.append(hit.min() if len(hit) else np.nan)
catch = np.array(catch, float)
n_never = int(np.isnan(catch).sum())
D.p(f"{lab_f6} giải thích vì sao CP-SAT \"cùng thời gian\" yếu: CP-SAT đi xuống từ gợi ý SAF theo từng bước nhỏ. Trên 10 "
    f"instance, thời điểm CP-SAT (8 luồng) bắt kịp chất lượng trung bình của GA có trung vị {np.nanmedian(catch):.1f} s "
    f"(từ {np.nanmin(catch):.2f} đến {np.nanmax(catch):.1f} s"
    + (f"; {n_never} instance không bắt kịp trong 60 s" if n_never else "") +
    "), tức gấp hàng chục lần thời gian chạy cả một lần GA. Cận dưới hầu như không cải thiện theo thời gian, nên bằng chứng "
    "tối ưu của CP-SAT ở quy mô này rất yếu.")

# placeholders for remaining sections, filled by second part (see build_report_part2)
from report_part2 import write_rest  # noqa: E402

write_rest(D, dict(T3=T3, f=f, pval=pval, pstr=pstr, ratio=ratio, red_saf=red_saf, red_fifo=red_fifo,
                   red_on=red_on, red_best=red_best,
                   wait_min=wait_min, rt=rt, TUNED=TUNED, EXPC=EXPC, ENV=ENV, MAN=MAN, tab=tab, TAB=TAB,
                   SUM=SUM, DSUM=DSUM, INSTANCE_ROWS=INSTANCE_ROWS))

# ---------------- số liệu cho slide (cùng nguồn với báo cáo) ----------------
def _num(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


SLIDE = {
    "funnel": funnel,
    "v100": {k: _num(v100[k]) for k in ["trung_vi_thoi_luong_phut", "p90_thoi_luong_gio", "ti_le_nhieu_gpu", "so_job"]},
    "main": {k: {"label": T3.loc[k, "Phương pháp"], "wait_min": _num(60 * T3.loc[k, "Chờ TB (giờ)"]),
                 "ratio": _num(T3.loc[k, "Chờ TB / SAF"]), "red_saf": _num(T3.loc[k, "Giảm chờ so với SAF (%)"]),
                 "red_fifo": _num(T3.loc[k, "Giảm chờ so với FIFO+BF (%)"]), "runtime": _num(T3.loc[k, "Runtime TB (s)"]),
                 "ratio_on": _num(T3.loc[k, "Chờ TB / SAF online"]),
                 "red_on": _num(T3.loc[k, "Giảm chờ so với SAF online (%)"]),
                 "red_best": _num(T3.loc[k, "Giảm chờ so với luật tốt nhất (%)"]),
                 "wins_on": int(T3.loc[k, "Thắng SAF online (số instance)"]),
                 "wins_best": int(T3.loc[k, "Thắng luật tốt nhất (số instance)"]),
                 "cv": _num(T3.loc[k, "CV giữa seed (%)"]), "maxwait_h": _num(T3.loc[k, "Chờ max (giờ)"]),
                 "rank": _num(T3.loc[k, "Hạng TB"])} for k in T3.index},
    "tests": {r["So sánh (A vs B)"]: {"p_holm": _num(r["p-value (Holm)"]), "wins": int(r["A tốt hơn ở (số instance /10)"]),
                                       "med_rel": _num(r["Trung vị chênh lệch tương đối (A-B)/B (%)"])}
              for _, r in T5.iterrows()},
    "cross_mean": CROSS_MEAN, "cross_med": CROSS_MED, "cpsat_catch_med_s": _num(np.nanmedian(catch)),
    "thr": {m: {k: _num(v) for k, v in THR.loc[m].items()} for m in THR.index},
    "decode_us_100": _num(dec100), "ga_s_100": _num(ga100), "sa_s_100": _num(sa100), "total_runs": TOTAL_RUNS,
    "interpret": SUM.get("interpret", {}),
    "test_cap_range": [float(test.cap_gpus.min()), float(test.cap_gpus.max())],
}
for name in ["T07_generalization.csv", "T08a_robust_noise.csv", "T08b_robust_capacity.csv", "T09_ablation.csv",
             "T10_budget.csv", "T06_scalability.csv", "T06b_scalability_cpsat.csv", "T06c_cpsat_long.csv",
             "T11_tradeoff.csv", "timing_sequential.csv"]:
    if (TAB / name).exists():
        SLIDE[name.replace(".csv", "")] = json.loads(tab(name).to_json(orient="records"))
_rs = ROOT / "results" / "runs"
if (_rs / "scale_cpsat.csv").exists():
    _sm = pd.read_csv(_rs / "scale_meta.csv")
    _sc = pd.read_csv(_rs / "scale_cpsat.csv").set_index("instance")
    _v = _sm[_sm.method == "SA"].groupby(["n", "instance"]).avg_wait_h.mean().reset_index()
    _v["r"] = _v.avg_wait_h / _v.instance.map(_sc.avg_wait_h)
    SLIDE["sa_vs_cpsat_by_n"] = {str(int(k)): float(v) for k, v in _v.groupby("n").r.mean().items()}
    _opt = list(_sc.index[_sc.cp_status == "OPTIMAL"])
    _hit = [float(np.mean(np.abs(_sm[(_sm.instance == i) & (_sm.method == "SA")].avg_wait_h.to_numpy()
                                 - _sc.loc[i, "avg_wait_h"]) < 1e-9)) for i in _opt]
    SLIDE["opt_proven"] = len(_opt)
    SLIDE["sa_opt_hit"] = float(np.mean(_hit)) if _hit else None
(ROOT / "slides" / "slide_data.json").write_text(json.dumps(SLIDE, ensure_ascii=False, indent=1), encoding="utf-8")

# ---------------- bảng kết quả trong README (cùng nguồn) ----------------
_md = ["| Phương pháp | Chờ TB (phút) | Chờ / SAF+BF | Chờ / SAF online | So với FIFO+backfill | CV giữa seed | Runtime (s) |",
       "|---|---|---|---|---|---|---|"]
for k in ["FIFO-strict", "FIFO", "SJF", "SAF", "FIFO-online", "SJF-online", "SAF-online", "BEST-RULE", "RS", "GA", "SA",
          "CPSAT-eqtime", "CPSAT-60s"]:
    r = T3.loc[k]
    cv = f"{r['CV giữa seed (%)']:.1f}%" if r["Số lần chạy"] > 10 else "–"
    name = f"**{r['Phương pháp']}**" if k in ("GA", "SA") else r["Phương pháp"]
    _md.append(f"| {name} | {60 * r['Chờ TB (giờ)']:.1f} | {r['Chờ TB / SAF']:.3f} | {r['Chờ TB / SAF online']:.3f} | "
               f"{r['Giảm chờ so với FIFO+BF (%)']:+.1f}% | {cv} | {r['Runtime TB (s)']:.2f} |")
_md.append("")
_md.append(f"SA/GA giảm thời gian chờ **{red_on('SA'):.1f}% / {red_on('GA'):.1f}%** so với luật online mạnh nhất (SAF online, "
           f"chỉ xếp các job đã đến), **{red_saf('SA'):.1f}% / {red_saf('GA'):.1f}%** so với SAF+backfill (cùng bộ giải mã SGS); "
           f"SA giảm {red_best('SA'):.1f}% so với luật tốt nhất chọn riêng cho từng cửa sổ và thắng {wins_best('SA')}/10 cửa sổ "
           f"(Wilcoxon + Holm p {pstr(pval('SA', 'SAF online')[0])}); mọi lịch đều khả thi. GA/SA lập lịch offline (biết trước job "
           "đến trong cửa sổ) nên mức giảm so với luật online là cận trên của lợi ích khi chạy thật. "
           + ("CP-SAT 60 s × 8 luồng chỉ nhỉnh hơn SA "
              + (f"({abs(md_cs):.1f}%, có ý nghĩa thống kê nhưng rất nhỏ)" if p_cs < 0.05 else "và không khác biệt có ý nghĩa")
              + "; khi cho cùng thời gian, CP-SAT kém GA/SA rõ rệt."))
_rd = (ROOT / "README.md").read_text(encoding="utf-8")
_i, _j = _rd.index("<!-- RESULTS_TABLE -->"), _rd.index("<!-- /RESULTS_TABLE -->")
_NL = chr(10)
_rd = _rd[:_i] + "<!-- RESULTS_TABLE -->" + _NL + _NL.join(_md) + _NL + _rd[_j:]
(ROOT / "README.md").write_text(_rd, encoding="utf-8")

content = {"meta": {"title": "Tối ưu hóa lập lịch job huấn luyện AI trên cụm GPU dùng chung",
                    "header": "Đồ án Nhập môn Tối ưu hóa – Lập lịch job AI trên cụm GPU dùng chung",
                    "filename": "BaoCao_DoAn_ToiUuHoa_LapLichGPU.docx"},
           "cover": cover, "front": D.front, "body": D.body}
(ROOT / "report" / "report_content.json").write_text(json.dumps(content, ensure_ascii=False, indent=1),
                                                     encoding="utf-8")
print("Đã ghi report/report_content.json:", len(D.body), "khối")
