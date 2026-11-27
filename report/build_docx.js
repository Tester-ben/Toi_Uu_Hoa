// Dựng báo cáo Word (.docx) từ report/report_content.json (sinh bởi report/build_report.py).
// Chạy:  node report/build_docx.js   (từ thư mục gốc dự án)
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, ShadingType, BorderStyle, ImageRun, Footer, Header, PageNumber, TableOfContents,
  LevelFormat, TabStopType, VerticalAlign, NumberFormat, PageBreak,
  HorizontalPositionRelativeFrom, VerticalPositionRelativeFrom, TextWrappingType, UnderlineType, StyleLevel,
} = require("docx");

const ROOT = path.resolve(__dirname, "..");
const content = JSON.parse(fs.readFileSync(path.join(__dirname, "report_content.json"), "utf8"));

const FONT = "Times New Roman";
const SZ = 24; // 12pt
const LINE = 276; // ~1.15 dòng
const PAGE_W = 11906, PAGE_H = 16838; // A4 (DXA)
const MARGIN = { top: 1134, bottom: 1134, left: 1701, right: 1134 }; // 2cm, 2cm, 3cm, 2cm
const TEXT_W = PAGE_W - MARGIN.left - MARGIN.right; // 9071 DXA ~ 16 cm
const BLUE = "1F3864";

// ---- inline markup: **đậm**, *nghiêng*, _{chỉ số dưới}, ^{chỉ số trên}, `mã`
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|_\{[^}]+\}|\^\{[^}]+\}|`[^`]+`)/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, size: SZ, ...base }));
    const tok = m[0];
    if (tok.startsWith("**")) out.push(new TextRun({ text: tok.slice(2, -2), bold: true, font: FONT, size: SZ, ...base }));
    else if (tok.startsWith("_{")) out.push(new TextRun({ text: tok.slice(2, -1), subScript: true, font: FONT, size: SZ, ...base }));
    else if (tok.startsWith("^{")) out.push(new TextRun({ text: tok.slice(2, -1), superScript: true, font: FONT, size: SZ, ...base }));
    else if (tok.startsWith("`")) out.push(new TextRun({ text: tok.slice(1, -1), font: "Consolas", size: SZ - 4, ...base }));
    else out.push(new TextRun({ text: tok.slice(1, -1), italics: true, font: FONT, size: SZ, ...base }));
    last = m.index + tok.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, size: SZ, ...base }));
  return out;
}

function para(text, opts = {}) {
  return new Paragraph({
    children: runs(text, opts.run || {}),
    alignment: opts.align || AlignmentType.JUSTIFIED,
    spacing: { before: opts.before ?? 0, after: opts.after ?? 80, line: opts.line ?? LINE },
    indent: opts.indent,
    keepNext: opts.keepNext,
    keepLines: opts.keepLines,
  });
}

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20), data: b };
}

function figure(block) {
  const file = path.join(ROOT, block.path);
  const { w, h, data } = pngSize(file);
  const widthCm = block.width_cm || 16;
  const pxW = Math.round(widthCm / 2.54 * 96);
  const pxH = Math.round(pxW * h / w);
  return [
    new Paragraph({
      children: [new ImageRun({ type: "png", data, transformation: { width: pxW, height: pxH } })],
      alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true,
    }),
    new Paragraph({
      style: "HinhCaption", // kiểu riêng → Word tự lập Danh mục hình ảnh
      children: runs(block.caption, { size: 23 }),
      alignment: AlignmentType.CENTER, spacing: { before: 0, after: 200, line: 260 },
    }),
  ];
}

const thin = { style: BorderStyle.SINGLE, size: 4, color: "8EA9DB" };
const cellBorders = { top: thin, bottom: thin, left: thin, right: thin };

function table(block) {
  const ncol = block.header.length;
  const rel = block.widths || Array(ncol).fill(1);
  const tot = rel.reduce((a, b) => a + b, 0);
  const total = Math.round(TEXT_W * (block.width_frac || 1));
  const cw = rel.map((r) => Math.floor(total * r / tot));
  cw[cw.length - 1] += total - cw.reduce((a, b) => a + b, 0);
  const fs_ = block.font_size || 21; // 10.5pt
  const mkCell = (txt, i, isHead, shade) => new TableCell({
    width: { size: cw[i], type: WidthType.DXA },
    borders: cellBorders,
    shading: isHead ? { fill: "D9E2F3", type: ShadingType.CLEAR, color: "auto" }
      : (shade ? { fill: shade, type: ShadingType.CLEAR, color: "auto" } : undefined),
    margins: { top: 40, bottom: 40, left: 80, right: 80 },
    verticalAlign: VerticalAlign.CENTER,
    children: [new Paragraph({
      children: runs(String(txt), { size: fs_, bold: isHead ? true : undefined }),
      alignment: (!isHead && (i === 0 || (block.left_cols || []).includes(i))) ? AlignmentType.LEFT : AlignmentType.CENTER,
      spacing: { before: 0, after: 0, line: 240 },
    })],
  });
  const rows = [new TableRow({ tableHeader: true, cantSplit: true, children: block.header.map((t, i) => mkCell(t, i, true)) })];
  (block.rows || []).forEach((r, k) => {
    const hl = (block.highlight_rows || []).includes(k) ? "FFF2CC" : undefined;
    rows.push(new TableRow({ cantSplit: true, children: r.map((t, i) => mkCell(t, i, false, hl)) }));
  });
  const out = [];
  if (block.caption) {
    out.push(new Paragraph({ style: "BangCaption", children: runs(block.caption, { size: 23 }), alignment: AlignmentType.CENTER,
      spacing: { before: 160, after: 80, line: 260 }, keepNext: true }));
  }
  out.push(new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: cw, rows,
    alignment: AlignmentType.CENTER }));
  if (block.note) {
    out.push(new Paragraph({ children: runs(block.note, { size: 21, italics: true }), alignment: AlignmentType.LEFT,
      spacing: { before: 60, after: 160, line: 250 } }));
  } else {
    out.push(new Paragraph({ children: [], spacing: { before: 0, after: 120 } }));
  }
  return out;
}

function boxed(lines, fill, mono, title) {
  const kids = [];
  if (title) kids.push(new Paragraph({ children: runs(title, { bold: true, size: 23, color: BLUE }), spacing: { after: 60 } }));
  for (const ln of lines) {
    kids.push(new Paragraph({
      children: mono ? [new TextRun({ text: ln.length ? ln : " ", font: "Consolas", size: 18 })] : runs(ln, { size: 24 }),
      spacing: { before: 0, after: mono ? 0 : 60, line: mono ? 240 : 270 },
      alignment: mono ? AlignmentType.LEFT : AlignmentType.JUSTIFIED,
    }));
  }
  const b = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
  return [new Table({
    width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: [TEXT_W],
    rows: [new TableRow({ cantSplit: !!mono, children: [new TableCell({
      width: { size: TEXT_W, type: WidthType.DXA },
      borders: { top: b, bottom: b, right: b, left: { style: BorderStyle.SINGLE, size: 18, color: mono ? "7F7F7F" : "2A78D6" } },
      shading: { fill, type: ShadingType.CLEAR, color: "auto" },
      margins: { top: 100, bottom: 100, left: 160, right: 160 },
      children: kids,
    })] })],
  }), new Paragraph({ children: [], spacing: { before: 0, after: 120 } })];
}

function equation(block) {
  return new Paragraph({
    children: [new TextRun({ text: "\t", font: FONT, size: SZ }), ...runs(block.text, { font: "Cambria Math", size: 25 }),
      new TextRun({ text: "\t" + (block.num || ""), font: FONT, size: SZ })],
    tabStops: [{ type: TabStopType.CENTER, position: Math.round(TEXT_W / 2) }, { type: TabStopType.RIGHT, position: TEXT_W }],
    spacing: { before: 80, after: 80, line: LINE },
  });
}

function render(blocks) {
  const out = [];
  for (const b of blocks) {
    switch (b.type) {
      case "h1":
        out.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: b.text })],
          pageBreakBefore: b.pagebreak !== false }));
        break;
      case "h2": out.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: b.text })] })); break;
      case "h3": out.push(new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun({ text: b.text })] })); break;
      case "title":
        if (b.toc) { // tiêu đề phần đầu có mặt trong Mục lục (như báo cáo mẫu): dùng kiểu Heading 1
          out.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: b.text })],
            pageBreakBefore: b.pagebreak !== false }));
          break;
        }
        out.push(new Paragraph({ children: [new TextRun({ text: b.text, bold: true, font: FONT, size: 30, color: BLUE })],
          alignment: AlignmentType.CENTER, spacing: { before: 0, after: 240 }, pageBreakBefore: b.pagebreak !== false }));
        break;
      case "sign": // khối ngày ký + người thực hiện, căn giữa ở nửa phải trang như báo cáo mẫu
        b.lines.forEach((t, i) => out.push(new Paragraph({
          alignment: AlignmentType.CENTER, indent: { left: Math.round(TEXT_W / 2) - 400 },
          spacing: { before: i === 0 ? 360 : (i === b.lines.length - 1 ? 300 : 40), after: 0, line: LINE },
          children: [new TextRun({ text: t, font: FONT, size: SZ, italics: i === 0, bold: i === 1 })],
        })));
        break;
      case "caption_list": // Danh mục hình ảnh / bảng biểu: trường TOC \t lấy mọi đoạn có kiểu chú thích tương ứng
        out.push(new TableOfContents(b.style, { hyperlink: true, stylesWithLevels: [new StyleLevel(b.style, 1)] }));
        break;
      case "p": out.push(para(b.text, { indent: b.noindent ? undefined : { firstLine: 567 } })); break;
      case "pc": out.push(para(b.text, { align: AlignmentType.CENTER })); break;
      case "bullets":
        for (const it of b.items) {
          out.push(new Paragraph({ numbering: { reference: "bullets", level: 0 }, children: runs(it),
            alignment: AlignmentType.JUSTIFIED, spacing: { before: 0, after: 60, line: LINE } }));
        }
        break;
      case "numbered":
        for (const it of b.items) {
          out.push(new Paragraph({ numbering: { reference: b.ref || "numbers", level: 0 }, children: runs(it),
            alignment: AlignmentType.JUSTIFIED, spacing: { before: 0, after: 60, line: LINE } }));
        }
        break;
      case "eq": out.push(equation(b)); break;
      case "figure": out.push(...figure(b)); break;
      case "table": out.push(...table(b)); break;
      case "code": out.push(...boxed(b.lines, "F5F5F5", true, b.title)); break;
      case "box": out.push(...boxed(b.lines, "EEF4FC", false, b.title)); break;
      case "toc":
        out.push(new Paragraph({ children: [new TextRun({ text: "MỤC LỤC", bold: true, font: FONT, size: 30, color: BLUE })],
          alignment: AlignmentType.CENTER, spacing: { before: 0, after: 240 }, pageBreakBefore: true }));
        out.push(new TableOfContents("MỤC LỤC", { hyperlink: true, headingStyleRange: "1-2" }));
        break;
      case "pagebreak": out.push(new Paragraph({ children: [new PageBreak()] })); break;
      case "spacer": out.push(new Paragraph({ children: [], spacing: { before: 0, after: b.after || 200 } })); break;
      case "ref":
        out.push(new Paragraph({ children: runs(b.text, { size: 24 }), alignment: AlignmentType.JUSTIFIED,
          indent: { left: 567, hanging: 567 }, spacing: { before: 0, after: 80, line: 270 } }));
        break;
      default: throw new Error("Unknown block " + b.type);
    }
  }
  return out;
}

// ---- trang bìa: dựng theo khung bìa mẫu của sinh viên (bìa báo cáo môn Học máy và ứng dụng).
// Viền hoa văn của bìa mẫu là nét vector, đã vẽ lại thành report/assets/khung_bia.png (300 dpi, nền trong suốt);
// logo Văn Lang lấy từ cùng PDF. Mọi toạ độ (pt, tính từ mép trái/mép trên trang A4) đo trên PDF mẫu.
const ASSETS = path.join(__dirname, "assets");
const EMU_PER_PT = 12700, PX_PER_PT = 96 / 72;
const FRAME = { file: "khung_bia.png", x: 67.92, y: 57.36, w: 478.08, h: 688.56 };
const LOGO = { file: "logo_vlu.png", x: 250.95, y: 177.43, w: 102.55, h: 102.55 };
const COVER_LEFT = 96.7, COVER_RIGHT = 517.2; // vùng chữ của bìa mẫu (chữ căn giữa quanh x ≈ 307 pt)
const LINE_H = 1.15;    // chiều cao dòng đơn của Times New Roman trong Word (× cỡ chữ)
const GLYPH_TOP = 0.035; // mép trên khung chữ so với mép trên dòng (× cỡ chữ), đo trên PDF do Word xuất ra

function pageImage(img, z) {
  return new ImageRun({
    type: "png", data: fs.readFileSync(path.join(ASSETS, img.file)),
    transformation: { width: img.w * PX_PER_PT, height: img.h * PX_PER_PT },
    floating: {
      horizontalPosition: { relative: HorizontalPositionRelativeFrom.PAGE, offset: Math.round(img.x * EMU_PER_PT) },
      verticalPosition: { relative: VerticalPositionRelativeFrom.PAGE, offset: Math.round(img.y * EMU_PER_PT) },
      behindDocument: true, allowOverlap: true, lockAnchor: true, zIndex: z, wrap: { type: TextWrappingType.NONE },
    },
  });
}

// Các dòng của bìa: y = mép trên chữ (pt) như bìa mẫu; dòng không có trong mẫu (phụ đề, LHP) xếp theo cùng nhịp.
function coverRows(c) {
  const rows = [
    { y: 76.8, text: c.school, size: 17 },
    { y: 102.1, text: c.faculty, size: 17 },
    { y: 274.6, text: c.kind, size: 14 },
    { y: 295.8, text: c.course, size: 18, color: "2E74B5" },
    { y: 324.0, text: c.major, size: 14, bold: false },
    { y: 347.1, text: "Đề tài:", size: 14, left: true, italics: true, underline: true },
    ...c.title_lines.map((t, i) => ({ y: 368.1 + 27 * i, text: t, size: 18, color: "FF0000" })),
  ];
  let y = rows[rows.length - 1].y + 33;
  c.subtitle_lines.forEach((t) => { rows.push({ y, text: t, size: 12, bold: false, italics: true }); y += 13.8; });
  y = Math.max(498.5, y + 56); // khối sinh viên cách tên đề tài ≈ 56 pt như bìa mẫu
  c.students.forEach((s, i) => {
    if (i) y += 48.2; // khối sinh viên thứ hai trở đi cách như bìa mẫu (498.5 → 562.8)
    rows.push({ y, text: `SVTH: ${s.name}`, size: 14 }, { y: y + 16.1, text: `MSSV: ${s.mssv}`, size: 14 });
    y += 16.1;
  });
  rows.push({ y: y + 16.1, text: `LHP: ${c.lhp}`, size: 14 });
  const gv = Math.max(627.3, y + 64.4);
  rows.push({ y: gv, text: `GVHD: ${c.gvhd}`, size: 14 }, { y: Math.max(692.1, gv + 64.8), text: c.place_date, size: 12 });
  return rows;
}

function cover(c) {
  const rows = coverRows(c);
  const lineTop = (r) => r.y - GLYPH_TOP * r.size;
  let bottom = lineTop(rows[0]); // = lề trên của trang bìa
  return rows.map((r, k) => {
    const before = Math.max(0, lineTop(r) - bottom);
    bottom = lineTop(r) + LINE_H * r.size;
    return new Paragraph({
      alignment: r.left ? AlignmentType.LEFT : AlignmentType.CENTER,
      spacing: { before: Math.round(before * 20), after: 0, line: 240 },
      children: [
        ...(k === 0 ? [pageImage(FRAME, 1), pageImage(LOGO, 2)] : []),
        new TextRun({ text: r.text, font: FONT, size: Math.round(r.size * 2), bold: r.bold !== false, italics: r.italics,
          color: r.color, underline: r.underline ? { type: UnderlineType.SINGLE } : undefined }),
      ],
    });
  });
}
const coverMargin = (c) => ({ top: Math.round((coverRows(c)[0].y - GLYPH_TOP * 17) * 20), bottom: 1134,
  left: Math.round(COVER_LEFT * 20), right: Math.round((PAGE_W / 20 - COVER_RIGHT) * 20) });

const headingRun = (size, extra = {}) => ({ run: { font: FONT, size, bold: true, color: BLUE, ...extra } });
const doc = new Document({
  creator: "Phan Thanh Tú", title: content.meta.title, description: "Báo cáo đồ án Nhập môn Tối ưu hóa",
  features: { updateFields: true },
  styles: {
    default: {
      document: { run: { font: FONT, size: SZ } },
      heading1: { ...headingRun(29), paragraph: { alignment: AlignmentType.CENTER, spacing: { before: 0, after: 240 }, keepNext: true, outlineLevel: 0 } },
      heading2: { ...headingRun(26), paragraph: { spacing: { before: 200, after: 100 }, keepNext: true, outlineLevel: 1 } },
      heading3: { ...headingRun(24, { italics: true, color: "2F2F2F" }), paragraph: { spacing: { before: 140, after: 80 }, keepNext: true, outlineLevel: 2 } },
    },
    // Kiểu đoạn riêng cho chú thích hình/bảng: là nguồn của Danh mục hình ảnh / Danh mục bảng biểu (TOC \t "…,1")
    paragraphStyles: [
      { id: "HinhCaption", name: "HinhCaption", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 23 }, paragraph: { alignment: AlignmentType.CENTER } },
      { id: "BangCaption", name: "BangCaption", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 23 }, paragraph: { alignment: AlignmentType.CENTER } },
    ],
  },
  numbering: {
    config: [
      { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 567, hanging: 284 } } } }] },
      { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 567, hanging: 340 } } } }] },
      { reference: "numbers2", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 567, hanging: 340 } } } }] },
      { reference: "numbers3", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 567, hanging: 340 } } } }] },
    ],
  },
  sections: [
    { properties: { page: { size: { width: PAGE_W, height: PAGE_H }, margin: coverMargin(content.cover) } }, children: cover(content.cover) },
    {
      properties: { page: { size: { width: PAGE_W, height: PAGE_H }, margin: MARGIN, pageNumbers: { start: 1, formatType: NumberFormat.LOWER_ROMAN } } },
      footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 22 })] })] }) },
      children: render(content.front),
    },
    {
      properties: { page: { size: { width: PAGE_W, height: PAGE_H }, margin: MARGIN, pageNumbers: { start: 1, formatType: NumberFormat.DECIMAL } } },
      headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF", space: 2 } },
        children: [new TextRun({ text: content.meta.header, font: FONT, size: 19, italics: true, color: "7F7F7F" })] })] }) },
      footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 22 })] })] }) },
      children: render(content.body),
    },
  ],
});

const outPath = path.join(__dirname, content.meta.filename);
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(outPath, buf); console.log("Wrote", outPath); });
