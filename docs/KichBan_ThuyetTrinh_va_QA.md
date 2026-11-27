# Kịch bản thuyết trình (12–15 phút) + Demo (3–5 phút) + Chuẩn bị Q&A

> Số liệu lấy từ `results/tables/` (sinh bởi `scripts/09_analysis.py`). Nếu chạy lại thực nghiệm, cập nhật lại theo bảng mới.

## 1. Phân bổ thời gian theo slide (theo mục 19 của hướng dẫn)

Đồ án làm một mình: Phan Thanh Tú trình bày toàn bộ các phần dưới đây.

| Thời lượng | Slide | Nội dung cần nói |
|---|---|---|
| 1 phút | 1–3 | Cụm GPU đắt, job xếp hàng; 3 đặc điểm dữ liệu thật (đuôi dài, gang, giờ cao điểm); dữ liệu Alibaba PAI, SHA-256, tách tune/test theo thời gian |
| 2 phút | 4–5 | x = S_j hoặc π; f = chờ TB (≡ JCT TB); ràng buộc r_j, năng lực G, gang; vì sao Serial SGS luôn khả thi và không mất tối ưu |
| 2 phút | 6 | 4 baseline qua SGS + 3 luật online (chỉ xếp job đã đến) + RS, GA, SA, CP-SAT; tham số chính và lý do |
| 2 phút | 7 | 6 nguyên tắc so sánh công bằng: cùng instance/decoder/ngân sách, 20 seed, Wilcoxon + Holm, kiểm tra nghiệm độc lập |
| 3–4 phút | 8–15 | Kết quả chính → ổn định → hội tụ/CP-SAT → diễn giải nghiệm → robustness/tổng quát → ablation → mở rộng → trade-off |
| 1–2 phút | 16 | Bằng chứng → quyết định → hạn chế → hướng phát triển |
| 3–5 phút | 17 + demo | Chạy `demo/app.py` |

## 2. Kịch bản demo (phải thể hiện phần TỐI ƯU)

1. Mở app: `.\.venv\Scripts\streamlit.exe run demo\app.py` (đã mở sẵn trước giờ thuyết trình).
2. Chọn tập `test`, cửa sổ `test_V100_n100_d28` (G = 93 GPU). Giải thích: đây là 100 job thật nộp từ 9h sáng.
3. Chọn FIFO + backfill, SAF + backfill, SAF online, Random Search, GA, SA; ngân sách 10,000 → **Chạy tối ưu**.
4. Đọc bảng: chờ TB FIFO ≈ 60 phút → SAF ≈ 27 phút (SAF online ≈ 36 phút ở cửa sổ này) → GA/SA ≈ 15–16 phút; cột
   "Khả thi" đều ✔ (kiểm tra độc lập). Nhấn mạnh: không có luật nào luôn thắng (trên 10 cửa sổ test, SAF online
   thường tốt hơn SAF + backfill, nhưng ở cửa sổ d28 này thì ngược lại).
5. Chỉ đường hội tụ: SA vượt GA sau vài trăm lần đánh giá; RS chững lại.
6. Hồ sơ GPU: đường chạm trần G trong giờ 2–6 → **ràng buộc năng lực active**.
7. Timeline: SAF đẩy nhóm job lớn xuống cuối (đoạn đỏ dài), GA cho chúng chạy ngay → giải thích vì sao nghiệm tốt.
8. Kéo thanh G xuống (ví dụ 70 GPU) → chạy lại → khoảng cách FIFO ↔ GA/SA tăng (ràng buộc chặt hơn).
9. (Tùy chọn) bật CP-SAT 10 s để so sánh: tốt gần bằng SA nhưng tốn hơn hàng chục lần thời gian.
10. Phương án dự phòng không giao diện: `.\.venv\Scripts\python.exe -X utf8 demo\quick_demo.py` (~10 s).

## 3. Câu hỏi giảng viên có thể hỏi (mục 34 của hướng dẫn) – gợi ý trả lời

**Vì sao chọn objective "chờ trung bình" mà không phải metric khác?**
JCT trung bình là KPI chuẩn của bộ lập lịch cụm DL (Tiresias, Gandiva). Vì JCT_j = W_j + p_j với p_j cố định, min chờ TB ≡ min JCT TB,
nhưng chờ TB phản ánh đúng phần bộ lập lịch điều khiển được. Công bằng (chờ max) được xét riêng bằng ε-constraint (Mục 4.12) thay vì gộp
trọng số tùy ý.

**Baseline SAF + backfill của bạn có "biết trước" job tương lai không? Có phải baseline yếu nên tối ưu mới thắng nhiều?**
Đúng là 4 luật "+ backfill" chạy qua bộ giải mã SGS trên cả cửa sổ, nên xếp hạng cả job chưa đến và giữ chỗ cho chúng.
Vì vậy em thêm 3 luật **online** (`scripts/03b_online_baselines.py`): chỉ xếp các job đã đến, chạy ngay job vừa GPU
trống, không giữ chỗ. Chúng mạnh hơn: FIFO online 28.7 phút (so với 45.3 của FIFO + backfill), SAF online 20.2 phút
(so với 22.5). So với baseline mạnh nhất này, SA vẫn giảm **29.8%** (thắng 10/10, Holm p = 0.027), và giảm 27.9% so
với luật tốt nhất chọn riêng cho từng cửa sổ. Con số 40.8% chỉ đúng khi so với SAF + backfill. Vì SA biết trước job đến
trong cửa sổ, ~30% là **cận trên** của lợi ích khi chạy online.

**Nếu dự báo thời lượng sai thì sao?** (Hình F11a) Lợi ích giảm dần. Ở σ = 1 (lệch ~2.7 lần), SAF online (0.90 × SAF
biết chính xác) đã **tốt hơn** SA (0.95); với GA, điểm hòa vốn đến từ σ = 0.6. Luật online chỉ dùng p̂ để xếp hạng nên
bền hơn. Ngoài ra đánh giá GA/SA ở thí nghiệm này còn lạc quan (giải mã lại với thời lượng thật). Kết luận: chỉ dùng bộ
tối ưu khi có dự báo thời lượng đủ tốt; nếu không, dùng SAF online.

**Tại sao thuật toán này phù hợp hơn solver/gradient?**
Bài toán rời rạc, NP-khó, không có gradient. Solver chính xác (CP-SAT) có sẵn nhưng 60 s × 8 luồng vẫn không chứng minh được tối ưu ở
n = 100 và khi cùng thời gian thì kém GA/SA ~28%. Hoán vị + SGS cho không gian luôn khả thi, phù hợp láng giềng chèn/đổi chỗ.

**Nếu tăng budget gấp đôi?** (Bảng ngân sách, Hình F13b) 20k → 40k: SA/SAF 0.592 → 0.585, thời gian ×2. Lợi ích biên giảm dần.

**Kết quả có ổn định qua seed không? Std nói gì?** CV giữa seed: SA 2.6%, GA 3.8%; worst/best seed ≈ 1.08 (SA). Mọi lần chạy GA/SA đều tốt
hơn SAF (boxplot nằm dưới 1).

**Constraint nào active tại nghiệm?** Năng lực G trong đợt dồn job (GPU dùng = G, giờ 2–6 của cửa sổ d28); ràng buộc thời điểm đến
active với ~79% job (bắt đầu ngay khi đến). Ràng buộc công bằng W_j ≤ ε active khi ε nhỏ: lưới ε được neo giữa chờ-max
tối thiểu W*_max (CP-SAT min-max) và chờ-max của SAF, nên mọi mức ε đều khả thi; ε càng gần W*_max thì chờ TB càng tăng
và GA + hàm phạt càng khó thỏa ràng buộc.

**Test set được dùng ở bước nào?** Chỉ ở đánh giá cuối. Tham số GA/SA chọn trên tập tune (ngày 6–20) bằng `scripts/02_tune.py`;
tập test (ngày 21–67) không tham gia chọn tham số hay chọn phương pháp.

**Điểm yếu lớn nhất của thiết kế thực nghiệm?** Lập lịch offline (biết trước job đến trong cửa sổ) → mức giảm ~30% so với luật online
là cận trên; thí nghiệm sai số dự báo còn lạc quan cho GA/SA; G chuẩn hóa theo κ thay vì cấu hình cụm thật; cụm coi như trống
lúc 09:00; GPU lẻ coi như chia liên tục; pool đồng nhất, chưa đặt job theo máy. Bước tiếp theo: SA online theo cửa sổ trượt,
so trực tiếp với luật online.

**Nếu triển khai trên thiết bị chậm hơn?** Giảm ngân sách: 2,500 đánh giá (~70 ms) đã đạt SA/SAF ≈ 0.62; nếu rất chậm, dùng leo đồi
(tương đương SA) hoặc chỉ SAF + backfill.

**Phần nào của kết luận đã được dữ liệu chứng minh, phần nào là giả thuyết?**
Đã chứng minh (trong phạm vi dữ liệu/giả định offline): SA tốt hơn cả 7 luật (kể cả luật online và luật tốt nhất chọn theo từng
cửa sổ) trên 10/10 cửa sổ test, giữ trên T4/P100, có chờ TB thấp nhất ở mọi κ, có ý nghĩa thống kê. Cũng đã thấy giới hạn: khi dự
báo sai nhiều (σ = 1), SAF online tốt hơn SA. Còn là giả thuyết: hiệu quả khi chạy online theo cửa sổ trượt, khi có ràng buộc
đặt máy, và với mô hình dự báo thời lượng thật.

**Vì sao Random Search đã vượt SAF?** Vì bộ giải mã SGS (backfilling bảo thủ) biến mọi hoán vị thành lịch "chặt"; nhiều hoán vị ngẫu
nhiên tốt hơn thứ tự cố định của SAF. GA/SA còn tốt hơn RS ~18–20% nhờ tìm kiếm có định hướng. (So với SAF online, RS chỉ còn
tốt hơn ~15% và thua ở 3/10 cửa sổ.)

**CP-SAT có chứng minh được GA/SA đã tối ưu không?** Ở n = 100 thì không (cận dưới lỏng). Em chạy thêm CP-SAT 300 s × 8
luồng trên 6 cửa sổ nhỏ n ≤ 50 (bảng T06c) để có thêm nghiệm được chứng minh tối ưu và so SA với tối ưu thật.

**Vì sao bỏ lai ghép OX mà GA không kém đi?** Ablation: OX phá các khối thứ tự tốt; tiến bộ chủ yếu từ đột biến chèn/đổi chỗ + chọn
lọc + elitism. Tương tự, SA không cần ủ nhiệt (leo đồi ≈ SA) → cảnh quan tìm kiếm khá "hiền".
