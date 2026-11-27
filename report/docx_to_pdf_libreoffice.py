"""Xuất PDF bằng LibreOffice (Linux/macOS – thay cho docx_to_pdf.ps1 / pptx_to_pdf.ps1 vốn cần Microsoft Office).

Với .docx: mở bằng LibreOffice, CẬP NHẬT Mục lục + Danh mục hình/bảng (trường TOC), rồi xuất PDF.
Với .pptx: xuất PDF trực tiếp.
File nguồn .docx/.pptx không bị ghi đè. Font của Office được thay bằng font tương thích kích thước (Times New Roman →
Liberation Serif, Calibri → Carlito, Cambria → Caladea, Consolas → JetBrains Mono – đủ dấu tiếng Việt).

Trang bìa của báo cáo được canh toạ độ theo Word nên LibreOffice dàn dòng hơi khác. Nếu bìa không đổi, có thể giữ trang
bìa từ một bản PDF do Word xuất trước đó:  --keep-cover-from <file.pdf>  (cần PyMuPDF).

Chạy (cần LibreOffice; dùng python hệ thống có module `uno`, ví dụ /usr/bin/python3 trên Ubuntu):
    /usr/bin/python3 report/docx_to_pdf_libreoffice.py report/BaoCao_DoAn_ToiUuHoa_LapLichGPU.docx
    /usr/bin/python3 report/docx_to_pdf_libreoffice.py slides/Slide_DoAn_ToiUuHoa_LapLichGPU.pptx
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import uno  # noqa: F401  (python của LibreOffice / python3-uno)
from com.sun.star.beans import PropertyValue


FONTS_CONF = """<?xml version="1.0"?>
<!DOCTYPE fontconfig SYSTEM "fonts.dtd">
<fontconfig>
  <include ignore_missing="yes">/etc/fonts/fonts.conf</include>
  <alias binding="same"><family>Consolas</family><prefer><family>JetBrains Mono</family><family>DejaVu Sans Mono</family></prefer></alias>
  <alias binding="same"><family>Times New Roman</family><prefer><family>Liberation Serif</family></prefer></alias>
  <alias binding="same"><family>Calibri</family><prefer><family>Carlito</family></prefer></alias>
  <alias binding="same"><family>Cambria</family><prefer><family>Caladea</family></prefer></alias>
</fontconfig>
"""


def _prop(name, value):
    p = PropertyValue()
    p.Name, p.Value = name, value
    return p


def convert(src: Path) -> Path:
    src = src.resolve()
    out = src.with_suffix(".pdf")
    pipe = f"lo_pdf_{os.getpid()}"
    profile = Path(tempfile.mkdtemp(prefix="lo_profile_"))
    fc = profile / "fonts.conf"
    fc.write_text(FONTS_CONF, encoding="utf-8")
    env = {**os.environ, "FONTCONFIG_FILE": str(fc)}
    proc = subprocess.Popen(["soffice", "--headless", "--invisible", "--nologo", "--norestore",
                             f"-env:UserInstallation=file://{profile}",
                             f"--accept=pipe,name={pipe};urp;StarOffice.ComponentContext"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    try:
        local = uno.getComponentContext()
        resolver = local.ServiceManager.createInstanceWithContext("com.sun.star.bridge.UnoUrlResolver", local)
        ctx = None
        for _ in range(120):
            try:
                ctx = resolver.resolve(f"uno:pipe,name={pipe};urp;StarOffice.ComponentContext")
                break
            except Exception:
                time.sleep(0.5)
        if ctx is None:
            raise RuntimeError("Không kết nối được LibreOffice")
        desktop = ctx.ServiceManager.createInstanceWithContext("com.sun.star.frame.Desktop", ctx)
        doc = desktop.loadComponentFromURL(src.as_uri(), "_blank", 0, (_prop("Hidden", True),))
        if src.suffix.lower() == ".docx":
            # cập nhật bố cục rồi cập nhật các mục lục 2 lần (số trang của mục lục ảnh hưởng số trang phía sau)
            for _ in range(2):
                idx = doc.getDocumentIndexes()
                for i in range(idx.getCount()):
                    idx.getByIndex(i).update()
                doc.refresh()
            filt = "writer_pdf_Export"
        else:
            filt = "impress_pdf_Export"
        doc.storeToURL(out.as_uri(), (_prop("FilterName", filt),))
        doc.close(True)
        print("PDF:", out)
    finally:
        try:
            desktop.terminate()  # noqa: F821
        except Exception:
            pass
        proc.terminate()
        proc.wait(timeout=30)
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    cover = None
    if "--keep-cover-from" in args:
        i = args.index("--keep-cover-from")
        cover = Path(args[i + 1]).resolve()
        cover_bytes = cover.read_bytes()  # đọc trước: file bìa có thể chính là file PDF sắp bị ghi đè
        del args[i:i + 2]
    for a in args:
        out = convert(Path(a))
        if cover is not None and out.suffix == ".pdf" and Path(a).suffix.lower() == ".docx":
            import pymupdf
            new, old = pymupdf.open(out), pymupdf.open(stream=cover_bytes, filetype="pdf")
            res = pymupdf.open()
            res.insert_pdf(old, from_page=0, to_page=0)
            res.insert_pdf(new, from_page=1)
            res.set_metadata(new.metadata)
            tmp = out.with_suffix(".tmp.pdf")
            res.save(tmp, garbage=3, deflate=True)
            new.close()
            tmp.replace(out)
            print("Giữ trang bìa từ", cover)
