// Ghi bảng màu theme của nhóm vào file .pptx do pptxgenjs tạo ra.
// pptxgenjs chỉ ghi font theme, còn màu theme luôn là bảng màu mặc định của Office;
// script này thay khối <a:clrScheme> trong ppt/theme/theme1.xml bằng màu của nhóm.
const fs = require("fs");
const JSZip = require("jszip"); // đi kèm pptxgenjs trong slides/node_modules

const SLOTS = ["dk1", "lt1", "dk2", "lt2", "accent1", "accent2", "accent3", "accent4", "accent5", "accent6", "hlink", "folHlink"];

async function applyTheme(file, theme) {
  for (const k of SLOTS) {
    if (!/^[0-9A-Fa-f]{6}$/.test(String(theme.colors[k]))) throw new Error(`Màu theme ${k} không hợp lệ: ${theme.colors[k]}`);
  }
  const zip = await JSZip.loadAsync(fs.readFileSync(file));
  const part = "ppt/theme/theme1.xml";
  const xml = await zip.file(part).async("string");
  const name = String(theme.name).replace(/[&<>"]/g, "");
  const scheme = `<a:clrScheme name="${name}">` +
    SLOTS.map((k) => `<a:${k}><a:srgbClr val="${String(theme.colors[k]).toUpperCase()}"/></a:${k}>`).join("") +
    "</a:clrScheme>";
  const out = xml.replace(/<a:clrScheme\b[\s\S]*?<\/a:clrScheme>/, () => scheme);
  if (!out.includes(scheme)) throw new Error("Không tìm thấy <a:clrScheme> trong theme1.xml");
  zip.file(part, out);
  fs.writeFileSync(file, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

module.exports = { applyTheme };
