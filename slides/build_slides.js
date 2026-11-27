// Dựng slide thuyết trình (.pptx) – số liệu đọc từ slides/slide_data.json (sinh bởi report/build_report.py)
// Chạy (từ thư mục gốc):  set NODE_PATH=slides\node_modules && node slides\build_slides.js
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const D = JSON.parse(fs.readFileSync(path.join(__dirname, "slide_data.json"), "utf8"));
const FIG = (f) => path.join(ROOT, "results", "figures", f);
const SKILL_THEME = process.env.APPLY_THEME_JS || path.join(__dirname, "apply_theme.js"); // áp màu theme sau khi ghi file

const THEME = {
  name: "GPU Scheduling",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1A1A1A", lt1: "FFFFFF", dk2: "0F1B2D", lt2: "F2F4F7",
    accent1: "2A78D6", accent2: "EB6834", accent3: "1BAF7A", accent4: "6250D6", accent5: "EDA100", accent6: "D03B3B",
    hlink: "2A78D6", folHlink: "6250D6",
  },
};
const HEX = { navy: "0F1B2D", line: "DDE2E8", muted: "5F6B7A", light: "F2F4F7" };

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Tối ưu hóa lập lịch job AI trên cụm GPU dùng chung";
pres.subject = "Đồ án Nhập môn Tối ưu hóa";
pres.author = "Phan Thanh Tú";
const C = pres.SchemeColor;

// ------------------------------------------------------------------ layouts
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: HEX.navy },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.25, w: 8.8, h: 1.55, fontSize: 34, bold: true,
      color: C.background1, valign: "bottom", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 2.95, w: 8.8, h: 0.9, fontSize: 16,
      color: "C9D3E0", valign: "top", align: "left" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: "FFFFFF" },
  margin: [0.4, 0.5, 0.45, 0.5],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.22, w: 9.0, h: 0.72, fontSize: 28, bold: true,
      color: C.text2, valign: "middle", align: "left" }, text: "" } },
    { text: { text: "Nhập môn Tối ưu hóa · Lập lịch job AI trên cụm GPU dùng chung",
      options: { x: 0.5, y: 5.28, w: 6.5, h: 0.25, fontSize: 9, color: HEX.muted } } },
  ],
  slideNumber: { x: 9.0, y: 5.26, w: 0.5, h: 0.25, fontSize: 9, color: HEX.muted, align: "right" },
});
pres.defineSlideMaster({
  title: "CLOSING_DARK",
  background: { color: HEX.navy },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.3, w: 8.8, h: 0.75, fontSize: 28, bold: true,
      color: C.background1, valign: "middle", align: "left" }, text: "" } },
  ],
  slideNumber: { x: 9.0, y: 5.26, w: 0.5, h: 0.25, fontSize: 9, color: "9AA7B8", align: "right" },
});

// ------------------------------------------------------------------ helpers
function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
function img(slide, file, x, y, w, h, name) {
  // đặt ảnh vừa khung (contain), căn giữa
  const s = pngSize(file);
  const r = s.w / s.h;
  let ww = w, hh = w / r;
  if (hh > h) { hh = h; ww = h * r; }
  slide.addImage({ path: file, x: x + (w - ww) / 2, y: y + (h - hh) / 2, w: ww, h: hh, objectName: name || path.basename(file),
    altText: name || path.basename(file) });
}
function card(slide, x, y, w, h, fill) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill || C.background2 },
    line: { color: HEX.line, width: 0.75 }, rectRadius: 0.08, objectName: "card" });
}
function dot(slide, x, y, label, color) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: 0.42, h: 0.42, fill: { color }, line: { color, width: 0 }, objectName: "badge" });
  slide.addText(label, { x, y, w: 0.42, h: 0.42, fontSize: 13, bold: true, color: C.background1, align: "center",
    valign: "middle", margin: 0, isTextBox: true });
}
function stat(slide, x, y, w, value, label, color) {
  slide.addText(value, { x, y, w, h: 0.75, fontSize: 38, bold: true, color: color || C.accent1, align: "left",
    valign: "bottom", margin: 0, isTextBox: true, fontFace: THEME.headFontFace });
  slide.addText(label, { x, y: y + 0.78, w, h: 0.62, fontSize: 12, color: C.text1, align: "left", valign: "top", margin: 0,
    isTextBox: true });
}
// markup: **đậm**, _{chỉ số dưới}, ^{chỉ số trên}
function rich(str, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|_\{[^}]+\}|\^\{[^}]+\})/g;
  let last = 0, m;
  while ((m = re.exec(str)) !== null) {
    if (m.index > last) out.push({ text: str.slice(last, m.index), options: { ...base } });
    const t = m[0];
    if (t.startsWith("**")) out.push({ text: t.slice(2, -2), options: { ...base, bold: true } });
    else if (t.startsWith("_{")) out.push({ text: t.slice(2, -1), options: { ...base, subscript: true } });
    else out.push({ text: t.slice(2, -1), options: { ...base, superscript: true } });
    last = m.index + t.length;
  }
  if (last < str.length) out.push({ text: str.slice(last), options: { ...base } });
  return out;
}
function bullets(slide, items, x, y, w, h, fontSize = 14, opts = {}) {
  const paras = items.map((t, i) => {
    const str = Array.isArray(t) ? t.map((r) => (r.bold ? `**${r.text}**` : r.text)).join("") : t;
    const runs = rich(str, { color: C.text1 });
    runs.forEach((r, k) => {
      if (k === 0) { r.options.bullet = opts.plain ? false : { indent: 15 }; r.options.paraSpaceAfter = 6; }
      if (k === runs.length - 1 && i < items.length - 1) r.options.breakLine = true;
    });
    return runs;
  });
  slide.addText(paras.flat(), { x, y, w, h, fontSize, valign: "top", margin: 0, isTextBox: true });
}
const f1 = (x) => (x == null ? "–" : x.toFixed(1));
const f2 = (x) => (x == null ? "–" : x.toFixed(2));
const f3 = (x) => (x == null ? "–" : x.toFixed(3));
const fmt = (x) => x.toLocaleString("en-US");
const M = D.main;
const T = (k) => D.tests[k] || {};
const pfmt = (p) => (p < 0.001 ? "< 0.001" : p.toFixed(3));

function content(title, section) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
}

// ================================================================== 1. Tiêu đề
pres.addSection({ title: "Mở đầu" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Mở đầu" });
s.addText("Tối ưu hóa lập lịch job huấn luyện AI trên cụm GPU dùng chung", { placeholder: "title" });
s.addText("GA · Simulated Annealing · CP-SAT trên dữ liệu thật Alibaba PAI GPU Trace 2020", { placeholder: "body" });
s.addText("Đồ án Nhập môn Tối ưu hóa · Khoa CNTT – Trường Đại học Văn Lang · LHP 261_71ITAI51403_0102\nSVTH: Phan Thanh Tú (MSSV 2474802010419)   |   GVHD: Nguyễn Thị Diễm Anh",
  { x: 0.6, y: 4.35, w: 8.8, h: 0.7, fontSize: 12, color: "9AA7B8", margin: 0, isTextBox: true });
s.addNotes("Giới thiệu bản thân và đề tài. Thông điệp chính: dùng tối ưu hóa để quyết định thứ tự chạy job trên cụm GPU, kiểm chứng trên log thật của Alibaba.");

// ================================================================== 2. Vấn đề
s = content("Vấn đề: GPU đắt, job phải xếp hàng", "Mở đầu");
const v = D.v100;
card(s, 0.5, 1.15, 2.85, 2.05); card(s, 3.575, 1.15, 2.85, 2.05); card(s, 6.65, 1.15, 2.85, 2.05);
stat(s, 0.75, 1.3, 2.45, `${f1(v.p90_thoi_luong_gio)} giờ`, "10% job V100 chạy lâu hơn mức này (trung vị chỉ " +
  `${Math.round(v.trung_vi_thoi_luong_phut)} phút): thời lượng đuôi dài`, C.accent1);
stat(s, 3.825, 1.3, 2.45, `${Math.round(100 * v.ti_le_nhieu_gpu)}%`, "job V100 cần > 1 GPU cùng lúc (gang): job lớn chặn job nhỏ", C.accent2);
stat(s, 6.9, 1.3, 2.45, "10–11h", "đỉnh nộp job trong ngày: nhu cầu vượt năng lực cụm", C.accent3);
s.addText([
  { text: "Câu hỏi tối ưu: ", options: { bold: true, color: C.text2 } },
  { text: "khi cụm thiếu GPU, nên cho job nào chạy trước để tổng thời gian chờ nhỏ nhất – mà vẫn đúng ràng buộc năng lực?" },
], { x: 0.5, y: 3.45, w: 9.0, h: 0.6, fontSize: 15, color: C.text1, margin: 0, isTextBox: true });
s.addText("Mặc định FIFO gây chặn đầu hàng; luật SJF/SAF chỉ nhìn từng job riêng lẻ. Với 100 job có 100! ≈ 9.3×10¹⁵⁷ thứ tự → cần tối ưu hóa có kiểm chứng.",
  { x: 0.5, y: 4.15, w: 9.0, h: 0.7, fontSize: 13, color: HEX.muted, margin: 0, isTextBox: true });
s.addNotes("1 phút: bài toán và lý do đáng tối ưu. Nêu 3 đặc điểm từ dữ liệu thật: đuôi dài, gang, giờ cao điểm.");

// ================================================================== 3. Dữ liệu
s = content("Dữ liệu thật: Alibaba PAI GPU Trace 2020", "Mở đầu");
const fu = D.funnel;
const steps = [["Job thô", fu.jobs_raw], ["Hoàn thành", fu.job_status_terminated], ["Có dùng GPU", fu.gpu_jobs], ["Sạch, 1 loại GPU", fu.final_jobs]];
steps.forEach(([lab, n], i) => {
  const x = 0.5 + i * 2.27;
  card(s, x, 1.08, 2.1, 0.92);
  s.addText(fmt(n), { x: x + 0.15, y: 1.12, w: 1.8, h: 0.5, fontSize: 22, bold: true, color: C.text2, margin: 0, isTextBox: true,
    fontFace: THEME.headFontFace });
  s.addText(lab, { x: x + 0.15, y: 1.6, w: 1.8, h: 0.3, fontSize: 12, color: HEX.muted, margin: 0, isTextBox: true });
});
img(s, FIG("F01_data_overview.png"), 0.5, 2.15, 9.0, 2.75, "Đặc trưng dữ liệu");
s.addText("Cụm sản xuất > 6,500 GPU (NSDI'22) · SHA-256 khớp 100% · 40 instance = cửa sổ thời gian thật; tune: ngày 6–20, test: ngày 21–67",
  { x: 0.5, y: 4.92, w: 9.0, h: 0.3, fontSize: 11, color: HEX.muted, margin: 0, isTextBox: true });
s.addNotes("Nguồn dữ liệu, quy trình lọc, ba đặc trưng chính. Nhấn mạnh tách tập tune/test theo thời gian để không rò rỉ.");

// ================================================================== 4. Mô hình hóa
pres.addSection({ title: "Mô hình hóa" });
s = content("Mô hình hóa: x, f(x) và ràng buộc", "Mô hình hóa");
const cols = [
  ["x", "Biến quyết định", ["Thời điểm bắt đầu S_{j} của mỗi job (CP-SAT)", "Hoặc hoán vị ưu tiên π → lịch S = SGS(π) (GA, SA, RS)"], C.accent1],
  ["f", "Hàm mục tiêu", ["min W̄ = (1/n) Σ (S_{j} − r_{j}): chờ trung bình", "≡ min JCT trung bình vì JCT_{j} = W_{j} + p_{j}"], C.accent2],
  ["g", "Ràng buộc", ["S_{j} ≥ r_{j} (job chỉ chạy sau khi nộp)", "Σ GPU đang dùng ≤ G tại mọi thời điểm", "Chạy liền mạch, đủ g_{j} GPU (gang)"], C.accent3],
];
cols.forEach(([k, head, items, col], i) => {
  const x = 0.5 + i * 3.05;
  card(s, x, 1.1, 2.85, 2.95);
  dot(s, x + 0.2, 1.25, k, col);
  s.addText(head, { x: x + 0.72, y: 1.25, w: 2.0, h: 0.42, fontSize: 16, bold: true, color: C.text2, valign: "middle", margin: 0, isTextBox: true });
  bullets(s, items, x + 0.22, 1.85, 2.45, 2.1, 13);
});
s.addText(rich("**Trade-off:** hiệu quả (chờ TB) ↔ công bằng (chờ lớn nhất, ràng buộc W_{j} ≤ ε) · chất lượng ↔ thời gian tính. Bài toán P|size_{j}, r_{j}|ΣC_{j} là NP-khó.", { color: C.text1 }),
  { x: 0.5, y: 4.25, w: 9.0, h: 0.75, fontSize: 13.5, margin: 0, isTextBox: true });
s.addNotes("2 phút: đọc rõ x, f(x), ràng buộc. Giải thích vì sao tối thiểu chờ tương đương tối thiểu JCT. G = 0.5 × nhu cầu đỉnh (κ = 0.5).");

// ================================================================== 5. Biểu diễn
s = content("Biểu diễn: hoán vị π + bộ giải mã Serial SGS", "Mô hình hóa");
bullets(s, [
  [{ text: "Luôn khả thi: ", bold: true }, { text: "SGS đặt từng job (theo π) vào thời điểm sớm nhất còn đủ GPU → không cần phạt ràng buộc cứng." }],
  [{ text: "Không mất tối ưu: ", bold: true }, { text: "SGS sinh đúng tập lịch active, luôn chứa nghiệm tối ưu với mục tiêu ΣC_{j} (Kolisch 1996)." }],
  [{ text: "Baseline công bằng: ", bold: true }, { text: "π theo thời điểm đến = FIFO + conservative backfilling; mọi phương pháp dùng chung SGS." }],
  [{ text: "Chi phí: ", bold: true }, { text: `O(n²) mỗi lần giải mã – đo được ${Math.round(D.decode_us_100)} µs ở n = 100 (Numba).` }],
], 0.5, 1.1, 9.0, 1.9, 14);
img(s, FIG("F00_pipeline.png"), 0.5, 3.0, 9.0, 2.2, "Pipeline");
s.addNotes("Đây là điểm mấu chốt về mô hình hóa: biến hoán vị + bộ giải mã biến bài toán có ràng buộc thành tìm kiếm không ràng buộc mà vẫn giữ nghiệm tối ưu.");

// ================================================================== 6. Phương pháp
pres.addSection({ title: "Phương pháp" });
s = content("Baseline và phương pháp tối ưu", "Phương pháp");
card(s, 0.5, 1.1, 4.3, 3.95);
s.addText("Baseline – luật điều phối (tất định)", { x: 0.7, y: 1.2, w: 3.9, h: 0.4, fontSize: 15, bold: true, color: C.text2, margin: 0, isTextBox: true });
bullets(s, [
  [{ text: "FIFO không backfill: ", bold: true }, { text: "chính sách ngây thơ" }],
  [{ text: "FIFO + backfill: ", bold: true }, { text: "thực hành phổ biến (Slurm)" }],
  [{ text: "SJF + backfill: ", bold: true }, { text: "job ngắn trước (luật Smith)" }],
  [{ text: "SAF + backfill: ", bold: true }, { text: "diện tích p·g nhỏ trước (tốt nhất nhóm SGS)" }],
  [{ text: "FIFO/SJF/SAF online: ", bold: true }, { text: "chỉ xếp job đã đến, chạy ngay job vừa GPU – sát thực tế, mạnh hơn" }],
], 0.75, 1.72, 3.9, 3.2, 12.5);
card(s, 5.0, 1.1, 4.5, 3.95);
s.addText("Tối ưu (cùng ngân sách 20,000 đánh giá)", { x: 5.2, y: 1.2, w: 4.1, h: 0.4, fontSize: 15, bold: true, color: C.text2, margin: 0, isTextBox: true });
bullets(s, [
  [{ text: "Random Search: ", bold: true }, { text: "kiểm tra toán tử có giá trị không" }],
  [{ text: "GA: ", bold: true }, { text: "N = 100, OX, swap/chèn pm = 0.3, tournament 3, elite 2, gieo FIFO/SJF/SAF" }],
  [{ text: "SA: ", bold: true }, { text: "chèn/đổi chỗ, T0 = 0.01 (Δ tương đối), nguội hình học, bắt đầu từ SAF" }],
  [{ text: "CP-SAT: ", bold: true }, { text: "Interval + Cumulative, min ΣS_{j}; 60 s × 8 luồng và \"cùng thời gian\" 1 luồng" }],
], 5.25, 1.72, 4.1, 3.2, 13.5);
s.addNotes("2 phút: vì sao chọn mỗi phương pháp. Tham số GA/SA được chọn bằng lưới trên tập tune.");

// ================================================================== 7. Thiết kế thực nghiệm
s = content("Thiết kế thực nghiệm công bằng", "Phương pháp");
const checks = [
  ["1", "Không rò rỉ", "Chỉnh tham số trên 5 cửa sổ tune (ngày 6–20); test 10 cửa sổ (ngày 21–67)"],
  ["2", "Baseline mạnh", "Cùng instance, SGS, metric; so với cả luật online và luật tốt nhất từng cửa sổ"],
  ["3", "Cùng ngân sách", "RS/GA/SA: 20,000 lần đánh giá; CP-SAT: 60 s và \"cùng thời gian\""],
  ["4", "Nhiều seed", "20 seed/instance; Wilcoxon ghép cặp + hiệu chỉnh Holm"],
  ["5", "Kiểm tra nghiệm", "Hàm kiểm tra ràng buộc độc lập với bộ giải mã cho mọi lịch"],
  ["6", "Tái lập", `Lưu ${fmt(D.total_runs)} lần chạy, đường hội tụ, config, môi trường`],
];
checks.forEach(([k, head, txt], i) => {
  const x = 0.5 + (i % 3) * 3.05, y = 1.1 + Math.floor(i / 3) * 2.0;
  card(s, x, y, 2.85, 1.8);
  dot(s, x + 0.18, y + 0.18, k, i % 2 ? C.accent2 : C.accent1);
  s.addText(head, { x: x + 0.7, y: y + 0.18, w: 2.05, h: 0.42, fontSize: 15, bold: true, color: C.text2, valign: "middle", margin: 0, isTextBox: true });
  s.addText(txt, { x: x + 0.2, y: y + 0.72, w: 2.5, h: 0.95, fontSize: 12.5, color: C.text1, valign: "top", margin: 0, isTextBox: true });
});
s.addNotes("2 phút: 6 nguyên tắc so sánh công bằng theo đúng hướng dẫn đồ án.");

// ================================================================== 8. Kết quả chính
pres.addSection({ title: "Kết quả" });
s = content(`Kết quả: SA giảm ${Math.round(M.SA.red_on)}% chờ so với SAF online`, "Kết quả");
img(s, FIG("F03_main_dotplot.png"), 0.4, 1.0, 5.9, 4.15, "Kết quả chính");
card(s, 6.5, 1.05, 3.0, 4.05);
stat(s, 6.7, 1.1, 2.6, `−${f1(M.SA.red_on)}%`, `so với SAF online (GA: −${f1(M.GA.red_on)}%); thắng ${M.SA.wins_best}/10 cả luật tốt nhất từng cửa sổ`, C.accent2);
stat(s, 6.7, 2.45, 2.6, `−${f1(M.SA.red_saf)}%`, `so với SAF + backfill; −${Math.round(M.SA.red_fifo)}% so với FIFO + backfill`, C.accent1);
stat(s, 6.7, 3.8, 2.6, `${f2(M.SA.runtime)} s`, "mỗi lần chạy · 100% lịch khả thi", C.accent3);
s.addNotes(`Kết quả chính trên 10 cửa sổ test, n = 100 job. Baseline mạnh nhất là luật online SAF (chỉ xếp job đã đến): SA vẫn giảm ${f1(M.SA.red_on)}% và thắng 10/10. So với SAF + backfill (cùng bộ giải mã SGS) là ${f1(M.SA.red_saf)}%. Lưu ý: SA lập lịch offline (biết trước job đến trong cửa sổ) nên con số so với luật online là cận trên.`);

// ================================================================== 9. Ổn định & thống kê
s = content("Ổn định qua seed và ý nghĩa thống kê", "Kết quả");
img(s, FIG("F04_main_boxplot.png"), 0.4, 1.0, 5.6, 3.3, "Boxplot");
const rows = [
  [{ text: "So sánh", options: { bold: true, fill: { color: "D9E2F3" } } }, { text: "Thắng", options: { bold: true, fill: { color: "D9E2F3" } } },
   { text: "p (Holm)", options: { bold: true, fill: { color: "D9E2F3" } } }],
];
[["SA vs SAF online", "SA vs SAF onl."], ["GA vs SAF online", "GA vs SAF onl."],
 ["SA vs Luật tốt nhất (từng instance)", "SA vs luật tốt nhất"], ["SA vs GA", "SA vs GA"],
 ["CP-SAT (60 s) vs SA", "CP-SAT 60s vs SA"], ["GA vs CP-SAT (cùng thời gian)", "GA vs CP-SAT (=t)"]]
  .forEach(([k, lab]) => { const t = T(k); rows.push([lab, `${t.wins}/10`, pfmt(t.p_holm)]); });
s.addTable(rows, { x: 6.15, y: 1.05, w: 3.35, colW: [1.75, 0.65, 0.95], fontSize: 12, color: "1A1A1A",
  border: { type: "solid", pt: 0.75, color: "C9D3E0" }, valign: "middle", rowH: 0.36 });
s.addText(`CV giữa seed: SA ${f1(M.SA.cv)}%, GA ${f1(M.GA.cv)}%. SA tốt hơn GA ${Math.abs(T("SA vs GA").med_rel).toFixed(1)}% (có ý nghĩa nhưng nhỏ); ${T("CP-SAT (60 s) vs SA").p_holm < 0.05 ? `CP-SAT 60 s tốt hơn SA ${Math.abs(T("CP-SAT (60 s) vs SA").med_rel).toFixed(1)}% (có ý nghĩa nhưng rất nhỏ).` : "CP-SAT 60 s và SA không khác biệt có ý nghĩa."}`,
  { x: 0.5, y: 4.4, w: 9.0, h: 0.75, fontSize: 13, color: C.text1, margin: 0, isTextBox: true });
s.addNotes("Không báo cáo best run: 20 seed, boxplot, CV. Kiểm định Wilcoxon ghép cặp theo instance, hiệu chỉnh Holm.");

// ================================================================== 10. Hội tụ & CP-SAT
s = content("Hội tụ: SA nhanh nhất, CP-SAT chậm", "Kết quả");
img(s, FIG("F05_convergence.png"), 0.4, 1.0, 9.2, 3.0, "Hội tụ");
bullets(s, [
  [{ text: "SA vượt GA sau khoảng ", bold: false }, { text: `${fmt(D.cross_mean)} đánh giá`, bold: true }, { text: `; đạt mức của RS@20k chỉ sau trung vị ${fmt(D.thr.SA.evals_bang_RS_20k_trung_vi)} đánh giá.` }],
  [{ text: "CP-SAT 8 luồng cần trung vị ", bold: false }, { text: `${f1(D.cpsat_catch_med_s)} s`, bold: true }, { text: ` để bắt kịp GA; cùng thời gian (≈${M.GA.runtime.toFixed(1)} s) thì GA tốt hơn ${Math.abs(T("GA vs CP-SAT (cùng thời gian)").med_rel).toFixed(0)}%. Cận dưới lỏng → chưa chứng minh tối ưu ở n = 100.` }],
], 0.5, 4.1, 9.0, 1.1, 13);
s.addNotes("Đường hội tụ trung bình 200 lần chạy mỗi phương pháp. Ý nghĩa: metaheuristic đạt gần chất lượng solver với chưa tới 1% chi phí.");

// ================================================================== 11. Diễn giải nghiệm
s = content("Vì sao tối ưu thắng luật SAF?", "Kết quả");
img(s, FIG("F08_job_timeline.png"), 0.4, 1.0, 5.9, 4.15, "Timeline");
const it = D.interpret || {};
card(s, 6.5, 1.05, 3.0, 4.05);
bullets(s, [
  [{ text: "Ràng buộc năng lực active ", bold: true }, { text: "trong đợt dồn job (giờ 2–6): GPU dùng = G." }],
  [{ text: `${it.release_active_ga || "–"}/100 job `, bold: true }, { text: "bắt đầu ngay khi đến (S_{j} = r_{j} active)." }],
  [{ text: "SAF đẩy cả nhóm job lớn xuống cuối; ", bold: true }, { text: `GA cho nhóm này chạy ngay, đổi lại vài job ngắn chờ chút → ${f1(it.wait_saf_min)} → ${f1(it.wait_ga_min)} phút.` }],
], 6.7, 1.25, 2.65, 3.8, 13);
s.addNotes("Giải thích output: constraint nào active, vì sao nghiệm tốt. Đỏ là thời gian chờ, màu là thời gian chạy.");

// ================================================================== 12. Robustness & tổng quát hóa
s = content("Robustness và tổng quát hóa", "Kết quả");
img(s, FIG("F11_robustness.png"), 0.4, 1.0, 9.2, 2.95, "Robustness");
const gen = (D.T07_generalization || []);
const gv = (pool, m, col = "mean") => { const r = gen.find((x) => x.pool === pool && x.mkey === m); return r ? r[col] : null; };
const nz = D.T08a_robust_noise || [];
const nv = (sg, m) => { const r = nz.find((x) => x.sigma === sg && x.method === m); return r ? r.mean : null; };
const cap = D.T08b_robust_capacity || [];
const cv9 = cap.find((x) => x.kappa === 0.9 && x.method === "SA") || {};
bullets(s, [
  [{ text: "Sai số dự báo: ", bold: true }, { text: `lợi ích giảm dần; ở σ = 1 luật SAF online (${f2(nv(1.0, "SAF-online"))}) đã tốt hơn SA (${f2(nv(1.0, "SA"))}) → cần dự báo thời lượng tốt.` }],
  [{ text: "Mọi mức tải κ = 0.3–0.9: ", bold: true }, { text: `SA có chờ TB thấp nhất; khi gần đủ GPU (κ = 0.9) chỉ thắng SAF online ${cv9.thang_SAF_online == null ? "–" : cv9.thang_SAF_online}/10 cửa sổ.` }],
  [{ text: "Pool khác (không chỉnh lại tham số): ", bold: true }, { text: `SA/SAF online = ${f2(gv("T4", "SA", "ratio_safon"))} (T4), ${f2(gv("P100", "SA", "ratio_safon"))} (P100).` }],
], 0.5, 4.05, 9.0, 1.15, 12.5);
s.addNotes("Tổng quát hóa sang pool T4 (suy luận) và P100; robustness với sai số dự báo và độ chặt ràng buộc năng lực.");

// ================================================================== 13. Ablation & ngân sách
s = content("Ablation: điều gì thực sự quan trọng?", "Kết quả");
img(s, FIG("F13_ablation_budget.png"), 0.4, 1.0, 9.2, 3.0, "Ablation");
bullets(s, [
  [{ text: "Quan trọng: ", bold: true }, { text: "biểu diễn + bộ giải mã + láng giềng chèn/đổi chỗ; elitism và gieo nghiệm luật cho GA." }],
  [{ text: "Không cần: ", bold: true }, { text: "lai ghép OX (bỏ đi còn tốt hơn chút), ủ nhiệt (leo đồi ≈ SA)." }],
  [{ text: "Gấp đôi ngân sách 20k → 40k: ", bold: true }, { text: "chỉ cải thiện ~1% nhưng gấp đôi thời gian – lợi ích biên giảm dần." }],
], 0.5, 4.1, 9.0, 1.1, 12.5);
s.addNotes("Ablation trả lời 'vì sao phương pháp hoạt động'. Trả lời trước câu hỏi: tăng gấp đôi budget thì sao?");

// ================================================================== 14. Mở rộng
s = content("Mở rộng theo số job n", "Kết quả");
img(s, FIG("F09_scalability.png"), 0.4, 1.0, 9.2, 2.95, "Scalability");
const sc = D.T06_scalability || [];
const scv = (n, m) => { const r = sc.find((x) => x.n === n && x.mkey === m); return r ? r.ratio_saf : null; };
const tim = D.timing_sequential || [];
const tv = (n, m) => { const r = tim.find((x) => x.n === n && x.method === m); return r ? r.runtime_s_median : null; };
const cpb = D.T06b_scalability_cpsat || [];
const cpl = D.T06c_cpsat_long || [];
const cplOpt = cpl.filter((r) => r.cp_status === "OPTIMAL");
const cplHit = cplOpt.length ? cplOpt.reduce((a, r) => a + r.sa_hit_opt, 0) / cplOpt.length : null;
const cplTxt = cpl.length ? `CP-SAT ${cpl[0].time_limit_s} s chứng minh tối ưu ${cplOpt.length}/${cpl.length} cửa sổ n ≤ 50` +
  (cplHit == null ? "" : `, SA đúng tối ưu ở ${Math.round(100 * cplHit)}% seed`) : "";
bullets(s, [
  `**Chi phí ~O(n²):** một lần chạy SA ${f2(tv(25, "SA"))} s (n = 25) → ${f2(tv(400, "SA"))} s (n = 400), đo tuần tự 1 lõi.`,
  `**Cùng ngân sách 20k, lợi ích tăng theo n:** SA/SAF = ${f2(scv(25, "SA"))} (n = 25) → ${f2(scv(400, "SA"))} (n = 400); khoảng cách với RS rộng dần.`,
  `**So với CP-SAT:** ${cplTxt || "–"}; SA ≈ CP-SAT 60 s đến n = 100, ở n ≥ 200 cần tăng ngân sách (SA/CP-SAT = ${f2((D.sa_vs_cpsat_by_n || {})["400"])} ở n = 400).`,
], 0.5, 4.05, 9.0, 1.15, 12.5);
s.addNotes("Khả năng mở rộng: runtime theo n (log-log) và chất lượng ở ngân sách cố định.");

// ================================================================== 15. Trade-off
s = content("Trade-off hiệu quả – công bằng (ε-constraint)", "Kết quả");
if (fs.existsSync(FIG("F14_tradeoff.png"))) img(s, FIG("F14_tradeoff.png"), 0.4, 1.0, 9.2, 2.95, "Trade-off");
const tr = D.T11_tradeoff || [];
const nInf = tr.filter((r) => r.method === "CPSAT-eps" && r.status === "INFEASIBLE").length;
const okKeys = new Set(tr.filter((r) => r.method === "CPSAT-eps" && (r.status === "OPTIMAL" || r.status === "FEASIBLE"))
  .map((r) => `${r.instance}|${r.eps_frac}`));
const gaEps = tr.filter((r) => r.method === "GA" && r.eps_frac != null && okKeys.has(`${r.instance}|${r.eps_frac}`));
const feas = gaEps.length ? gaEps.reduce((a, r) => a + r.feasible_rate, 0) / gaEps.length : null;
// mức giảm chờ TB khi tối ưu theo thứ tự (ε = W*_max) so với nghiệm min-max thuần
const lexRed = [...new Set(tr.map((r) => r.instance))].map((inst) => {
  const mm = tr.find((r) => r.instance === inst && r.method === "CPSAT-minmax");
  const e0 = tr.find((r) => r.instance === inst && r.method === "CPSAT-eps" && r.eps_frac === 0);
  return mm && e0 && e0.avg_wait_h != null ? 100 * (1 - e0.avg_wait_h / mm.avg_wait_h) : null;
}).filter((x) => x != null);
bullets(s, [
  "**Mô hình:** min chờ TB  s.t.  W_{j} ≤ ε ∀j; ε neo giữa W*_{max} (CP-SAT min chờ-max) và chờ-max của SAF → mọi mức ε khả thi.",
  `**Kết quả:** siết ε → chờ max giảm, chờ TB tăng; GA + hàm phạt thỏa ε ở ${feas == null ? "–" : Math.round(100 * feas)}% lần chạy` +
    (nInf ? `; CP-SAT chứng minh không khả thi ở ${nInf} mức ε.` :
      (lexRed.length ? `; ở ε = W*_{max}, CP-SAT giảm chờ TB ${Math.round(Math.min(...lexRed))}–${Math.round(Math.max(...lexRed))}% so với nghiệm min-max thuần.` : ".")),
  `**Quyết định:** chọn ε theo SLA; không ràng buộc, chờ max TB của SA (${f1(M.SA.maxwait_h)} giờ) đã thấp hơn SAF (${f1(M.SAF.maxwait_h)} giờ).`,
], 0.5, 4.05, 9.0, 1.15, 12);
s.addNotes("Trade-off giữa hiệu quả (chờ trung bình) và công bằng (chờ lớn nhất). Ràng buộc công bằng active khi ε nhỏ.");

// ================================================================== 16. Kết luận
pres.addSection({ title: "Kết luận" });
s = pres.addSlide({ masterName: "CLOSING_DARK", sectionTitle: "Kết luận" });
s.addText("Kết luận và quyết định", { placeholder: "title" });
const cl = [
  ["Bằng chứng", `SA: −${f1(M.SA.red_on)}% chờ so với luật online tốt nhất (−${f1(M.SA.red_saf)}% so với SAF + backfill), < 1 s, thắng 10/10; ổn định, giữ trên pool khác.`],
  ["Quyết định", "Dùng SA (hoặc leo đồi) tái tối ưu hàng đợi định kỳ khi cụm nghẽn và có dự báo thời lượng tốt; dự báo kém thì dùng SAF online. CP-SAT để đối chiếu."],
  ["Hạn chế", "Offline (biết trước job đến) → lợi ích là cận trên; ở σ = 1 SAF online thắng SA; pool đồng nhất, chưa đặt job theo máy."],
  ["Hướng phát triển", "Online rolling-horizon, kết hợp mô hình dự báo, ràng buộc đặt máy/GPU khác loại, đa mục tiêu NSGA-II."],
];
cl.forEach(([h, t], i) => {
  const y = 1.2 + i * 0.98;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y, w: 8.8, h: 0.85, fill: { color: "1B2B44" }, line: { color: "2C3E5C", width: 0.75 }, rectRadius: 0.08 });
  s.addText(h, { x: 0.8, y, w: 2.0, h: 0.85, fontSize: 15, bold: true, color: i === 1 ? "F5A983" : "8FBDF2", valign: "middle", margin: 0, isTextBox: true });
  s.addText(t, { x: 2.8, y, w: 6.45, h: 0.85, fontSize: 13, color: "E8EDF3", valign: "middle", margin: 0, isTextBox: true });
});
s.addNotes("1–2 phút: chốt vấn đề → phương pháp → bằng chứng → quyết định, và phạm vi hiệu lực của kết luận.");

// ================================================================== 17. Demo
s = content("Demo: chạy tối ưu trực tiếp (3–5 phút)", "Kết luận");
if (fs.existsSync(path.join(ROOT, "demo", "demo_output.png"))) img(s, path.join(ROOT, "demo", "demo_output.png"), 4.6, 1.05, 5.0, 2.6, "Demo output");
bullets(s, [
  [{ text: "1. ", bold: true }, { text: "streamlit run demo/app.py (offline, dữ liệu đã sinh sẵn)" }],
  [{ text: "2. ", bold: true }, { text: "Chọn cửa sổ dữ liệu thật và năng lực G – giảm G để siết ràng buộc" }],
  [{ text: "3. ", bold: true }, { text: "Chạy FIFO/SAF (+ backfill và online) và GA/SA/CP-SAT → bảng chỉ số + kiểm tra khả thi" }],
  [{ text: "4. ", bold: true }, { text: "Xem hội tụ, hồ sơ GPU (ràng buộc active), timeline job" }],
  [{ text: "Dự phòng: ", bold: true }, { text: "python demo/quick_demo.py (~10 s, không cần giao diện)" }],
], 0.5, 1.1, 3.95, 3.9, 13.5, { plain: true });
s.addText("Cảm ơn thầy/cô và các bạn đã lắng nghe – Hỏi & đáp", { x: 4.6, y: 4.0, w: 5.0, h: 0.9, fontSize: 18, bold: true,
  color: C.text2, align: "center", valign: "middle", margin: 0, isTextBox: true, fontFace: THEME.headFontFace });
s.addNotes("Demo phần tối ưu: thay đổi G, chạy GA/SA, giải thích vì sao nghiệm tốt, ràng buộc nào active. Có phương án offline.");

// ------------------------------------------------------------------ ghi file + theme
const out = path.join(__dirname, "Slide_DoAn_ToiUuHoa_LapLichGPU.pptx");
pres.writeFile({ fileName: out }).then(async () => {
  if (SKILL_THEME) {
    const { applyTheme } = require(SKILL_THEME);
    await applyTheme(out, THEME);
  }
  console.log("Wrote", out);
});
