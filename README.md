# Tối ưu hóa lập lịch job huấn luyện AI trên cụm GPU dùng chung

Đồ án môn **Nhập môn Tối ưu hóa** (Khoa CNTT – Trường Đại học Văn Lang).
Problem → Formulation → Algorithm → Experiment → Evidence → Decision, trên **dữ liệu thật Alibaba PAI GPU Cluster Trace 2020**.

## 1. Bài toán (tóm tắt)

| | |
|---|---|
| **Biến quyết định x** | thời điểm bắt đầu `S_j` của mỗi job (CP-SAT) – hoặc hoán vị ưu tiên `π`, giải mã `S = SGS(π)` (GA, SA, RS) |
| **Mục tiêu f(x)** | `min W̄ = (1/n) Σ (S_j − r_j)` – thời gian chờ trung bình (≡ min JCT trung bình) |
| **Ràng buộc** | `S_j ≥ r_j`; tổng GPU đang dùng ≤ `G` tại mọi thời điểm; job chạy liền mạch trên đủ `g_j` GPU (gang, không ngắt) |
| **Trade-off** | chờ trung bình ↔ chờ lớn nhất (ε-constraint `W_j ≤ ε`); chất lượng ↔ thời gian tính |
| **Phương pháp** | Baseline: FIFO, FIFO+backfill, SJF+backfill, SAF+backfill (qua bộ giải mã SGS) · FIFO/SJF/SAF **online** (chỉ xếp job đã đến, như bộ lập lịch thật) · Tối ưu: Random Search, GA, Simulated Annealing, CP-SAT (OR-Tools) |

## 2. Kết quả chính (10 cửa sổ test, n = 100 job, 20 seed)

Xem `results/tables/T03_main_results.csv` và báo cáo. Số liệu được tạo tự động bởi `scripts/09_analysis.py`.

<!-- RESULTS_TABLE -->
| Phương pháp | Chờ TB (phút) | Chờ / SAF+BF | Chờ / SAF online | So với FIFO+backfill | CV giữa seed | Runtime (s) |
|---|---|---|---|---|---|---|
| FIFO (không backfill) | 146.5 | 8.965 | 10.804 | -649.8% | – | 0.00 |
| FIFO + backfill | 45.3 | 1.947 | 2.285 | +0.0% | – | 0.00 |
| SJF + backfill | 38.0 | 1.668 | 2.105 | -10.9% | – | 0.00 |
| SAF + backfill | 22.5 | 1.000 | 1.221 | +30.8% | – | 0.00 |
| FIFO online | 28.7 | 1.175 | 1.339 | +24.4% | – | 0.00 |
| SJF online | 20.4 | 0.878 | 1.009 | +42.6% | – | 0.00 |
| SAF online | 20.2 | 0.867 | 1.000 | +43.1% | – | 0.00 |
| Luật tốt nhất (từng instance) | 19.2 | 0.829 | 0.970 | +44.9% | – | 0.00 |
| Random Search | 16.8 | 0.730 | 0.849 | +48.8% | 3.1% | 0.72 |
| **GA** | 13.1 | 0.604 | 0.716 | +56.2% | 3.8% | 0.69 |
| **SA** | 12.7 | 0.592 | 0.702 | +57.0% | 2.6% | 0.52 |
| CP-SAT (cùng thời gian) | 20.4 | 0.855 | 1.018 | +41.0% | – | 0.69 |
| CP-SAT (60 s) | 12.6 | 0.580 | 0.689 | +57.6% | – | 60.43 |

SA/GA giảm thời gian chờ **29.8% / 28.4%** so với luật online mạnh nhất (SAF online, chỉ xếp các job đã đến), **40.8% / 39.6%** so với SAF+backfill (cùng bộ giải mã SGS); SA giảm 27.9% so với luật tốt nhất chọn riêng cho từng cửa sổ và thắng 10/10 cửa sổ (Wilcoxon + Holm p = 0.027); mọi lịch đều khả thi. GA/SA lập lịch offline (biết trước job đến trong cửa sổ) nên mức giảm so với luật online là cận trên của lợi ích khi chạy thật. CP-SAT 60 s × 8 luồng chỉ nhỉnh hơn SA (0.6%, có ý nghĩa thống kê nhưng rất nhỏ); khi cho cùng thời gian, CP-SAT kém GA/SA rõ rệt.
<!-- /RESULTS_TABLE -->

## 3. Đối chiếu sản phẩm phải nộp (mục 12 của hướng dẫn)

| Sản phẩm yêu cầu | File trong dự án |
|---|---|
| 01 báo cáo PDF/Word (5 chương + phụ lục + tài liệu tham khảo) | `report/BaoCao_DoAn_ToiUuHoa_LapLichGPU.docx` và `.pdf` |
| Source code chạy được + README | `src/`, `scripts/`, `README.md`, `requirements.txt`, `run_all.ps1` (Windows), `run_all.sh` (Linux/macOS) |
| Dữ liệu / link dữ liệu (nguồn, phiên bản, preprocessing) | `data/DATA_CARD.md`, `data/processed/`, `scripts/00–01`, kiểm chứng độc lập `scripts/11_verify_data.py` |
| File kết quả CSV/JSON/log từng run | `results/runs/*.csv`, `results/convergence/`, `results/logs/`, `results/summary.json` |
| Slide 12–18 trang | `slides/Slide_DoAn_ToiUuHoa_LapLichGPU.pptx` và `.pdf` (17 slide, có speaker notes) |
| Demo 3–5 phút thể hiện phần tối ưu | `demo/app.py` (Streamlit), `demo/quick_demo.py` (dự phòng offline) |
| Phân công + minh chứng (đồ án làm 1 mình) | `docs/PhanCong_Nhom.md`, Phụ lục A của báo cáo; kịch bản thuyết trình & Q&A: `docs/KichBan_ThuyetTrinh_va_QA.md` |

> **Sinh viên thực hiện:** Phan Thanh Tú – MSSV 2474802010419 – LHP 261_71ITAI51403_0102 – GVHD Nguyễn Thị Diễm Anh
> (đã điền ở bìa báo cáo, slide 1, Phụ lục A và `docs/PhanCong_Nhom.md`). Bìa báo cáo dùng khung bìa mẫu
> (viền hoa văn + logo Văn Lang trong `report/assets/`); muốn sửa chữ trên bìa thì sửa biến `cover` trong
> `report/build_report.py` rồi sinh lại báo cáo theo mục 6.

## 4. Cấu trúc thư mục

```
Toi_Uu_hoa/
├── README.md, requirements.txt, run_all.ps1 (Windows), run_all.sh (Linux/macOS)
├── configs/            data.json (sinh instance), experiments.json (ngân sách, seed…), tuned.json (tham số GA/SA đã chỉnh)
├── data/
│   ├── DATA_CARD.md    nguồn, phiên bản, checksum, tiền xử lý
│   ├── raw/            file tải về (không cần nộp; tải lại bằng scripts/00)
│   └── processed/      jobs_clean.csv.gz, instances/*.csv (40 instance), instances_manifest.csv
├── src/gpusched/       core.py (Serial SGS + lập lịch online – Numba, toán tử GA/SA, kiểm tra ràng buộc), algorithms.py (luật, RS, GA, SA, CP-SAT),
│                       experiment.py (chạy song song + đánh giá lại), instance.py, viz.py, utils.py
├── scripts/            00_download_data → 01_prepare_data → 02_tune → 03_main → 03b_online_baselines → 04_scalability
│                       → 05_generalization → 06_robustness → 07_ablation_budget → 08_tradeoff → 09_analysis → 10_timing
│                       (11_verify_data: kiểm chứng độc lập dữ liệu với trace gốc)
├── tests/              test_correctness.py: SGS = bản cài đặt độc lập, vét cạn hoán vị = tối ưu CP-SAT, luật online
├── results/
│   ├── runs/           mỗi dòng = 1 lần chạy (chỉ số, runtime, khả thi, cấu hình, seed)
│   ├── convergence/    đường hội tụ best-so-far (mỗi 100 lần đánh giá), tiến trình CP-SAT
│   ├── tables/         bảng dùng trong báo cáo (T01…T11, T06c = CP-SAT chạy dài)
│   ├── figures/        hình F00…F14
│   └── logs/           log từng bước + environment.json (+ *_env.json của các bước chạy trên máy thứ hai)
├── demo/               app.py (Streamlit), quick_demo.py (dòng lệnh, offline)
├── report/             BaoCao_DoAn_ToiUuHoa_LapLichGPU.docx/.pdf + script sinh báo cáo; assets/ = khung bìa + logo
├── slides/             Slide_DoAn_ToiUuHoa_LapLichGPU.pptx/.pdf + script sinh slide
└── docs/PhanCong_Nhom.md   bảng phân công + câu hỏi tự kiểm tra trước khi bảo vệ
```

## 5. Cài đặt

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux/macOS:

```bash
python3.12 -m venv .venv
```

```bash
.venv/bin/python -m pip install -r requirements.txt
```

## 6. Chạy lại

Toàn bộ pipeline (~1.5 giờ trên CPU 6 lõi, gồm 30 phút CP-SAT chạy dài; tải ~95 MB dữ liệu):

```powershell
powershell -ExecutionPolicy Bypass -File run_all.ps1
```

Linux/macOS:

```bash
./run_all.sh
```

Từng bước (ví dụ):

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\00_download_data.py
.\.venv\Scripts\python.exe -X utf8 scripts\01_prepare_data.py
.\.venv\Scripts\python.exe -X utf8 scripts\03_main.py meta
.\.venv\Scripts\python.exe -X utf8 scripts\03b_online_baselines.py
.\.venv\Scripts\python.exe -X utf8 scripts\09_analysis.py
```

Trên Linux/macOS thay `.\.venv\Scripts\python.exe` bằng `.venv/bin/python` và `\` bằng `/`, ví dụ:

```bash
.venv/bin/python -X utf8 scripts/03b_online_baselines.py
```

**Sau mỗi lần chạy lại thực nghiệm** (ví dụ sau `run_all.ps1`), phải sinh lại báo cáo và slide để số liệu khớp log
(cần Node.js; Word/PowerPoint để xuất PDF). Chạy lần lượt:

```powershell
.\.venv\Scripts\python.exe -X utf8 report\build_report.py
```

```powershell
node report\build_docx.js
```

```powershell
powershell -ExecutionPolicy Bypass -File report\docx_to_pdf.ps1 report\BaoCao_DoAn_ToiUuHoa_LapLichGPU.docx
```

```powershell
node slides\build_slides.js
```

```powershell
powershell -ExecutionPolicy Bypass -File slides\pptx_to_pdf.ps1 slides\Slide_DoAn_ToiUuHoa_LapLichGPU.pptx
```

Trên Linux/macOS (cần LibreOffice để xuất PDF):

```bash
.venv/bin/python -X utf8 report/build_report.py && node report/build_docx.js && NODE_PATH=slides/node_modules node slides/build_slides.js
```

```bash
/usr/bin/python3 report/docx_to_pdf_libreoffice.py report/BaoCao_DoAn_ToiUuHoa_LapLichGPU.docx slides/Slide_DoAn_ToiUuHoa_LapLichGPU.pptx
```

(Script này cập nhật Mục lục/Danh mục hình–bảng rồi xuất PDF bằng LibreOffice; thêm
`--keep-cover-from report/BaoCao_DoAn_ToiUuHoa_LapLichGPU.pdf` để giữ trang bìa của bản PDF do Word xuất trước đó,
vì bìa được canh toạ độ theo Word.)

(`report/` và `slides/` cần `npm ci` một lần trong mỗi thư mục (cài đúng phiên bản trong package-lock.json).
Lưu ý: các lệnh này ghi đè file .docx/.pptx – nếu đã sửa tay (điền tên, MSSV…) thì phải điền lại.)

## 7. Demo (3–5 phút, không cần Internet)

```powershell
.\.venv\Scripts\streamlit.exe run demo\app.py
```

Chọn cửa sổ dữ liệu thật và năng lực `G` → chọn phương pháp → **Chạy tối ưu** → xem bảng chỉ số (có kiểm tra khả thi),
đường hội tụ, hồ sơ dùng GPU (ràng buộc năng lực active) và timeline từng job.
Phương án dự phòng (dòng lệnh, ~10 giây):

```powershell
.\.venv\Scripts\python.exe -X utf8 demo\quick_demo.py
```

## 8. Tính công bằng & tái lập

- Tham số GA/SA chỉ chọn trên tập **tune** (ngày 6–20); tập **test** (ngày 21–67) chỉ dùng để đánh giá cuối.
- Cùng bộ giải mã Serial SGS, cùng ngân sách 20,000 lần đánh giá, cùng máy; 20 seed (kết quả chính), 10 seed (thí nghiệm phụ).
- Mọi lịch được kiểm tra bằng hàm `check_feasibility` độc lập với bộ giải mã (vi phạm = 0 ở mọi lần chạy).
- So với **baseline mạnh nhất**: ngoài 4 luật qua bộ giải mã SGS còn có 3 luật online (`scripts/03b_online_baselines.py`)
  và "luật tốt nhất" chọn sau theo từng cửa sổ. GA/SA lập lịch offline (biết trước job đến trong cửa sổ), nên mức giảm
  so với luật online là **cận trên** của lợi ích khi chạy thật.
- Seed cố định ở mọi bước (`numpy.random.default_rng(seed)`); môi trường ghi ở `results/logs/environment.json`.

## 9. Kiểm chứng

Kiểm thử tính đúng của lõi tối ưu (vài giây, không cần dữ liệu gốc):

```bash
python tests/test_correctness.py
```

Kiểm chứng dữ liệu thật với trace gốc (cần chạy `scripts/00_download_data.py` và `01_prepare_data.py` trước):

```bash
python scripts/11_verify_data.py
```

## 10. Dữ liệu

Alibaba PAI GPU Cluster Trace v2020 – https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020
(Q. Weng et al., *MLaaS in the Wild*, USENIX NSDI 2022). Chi tiết: `data/DATA_CARD.md`.
