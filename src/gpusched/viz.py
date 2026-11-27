"""Phong cách biểu đồ thống nhất (matplotlib) – màu theo PHƯƠNG PHÁP, cố định trên mọi hình.

Bảng màu: 3 slot categorical đầu (đã kiểm tra CVD all-pairs bằng validator) cho GA / SA / RS;
CP-SAT là đường tham chiếu màu mực đậm; các baseline là thang xám (định danh bằng nhãn trục/nhãn trực tiếp).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

COLOR = {
    "GA": "#2a78d6",
    "SA": "#eb6834",
    "RS": "#1baf7a",
    "CPSAT-60s": INK,
    "CPSAT-eqtime": "#6f6e69",
    "FIFO-strict": "#cfcec7",
    "FIFO": "#b2b1aa",
    "SJF": "#94938c",
    "SAF": "#6f6e69",
    # baseline online tham lam (không giữ chỗ, không biết job tương lai): họ màu tím nhạt
    "FIFO-online": "#cdbfe3",
    "SJF-online": "#a991d1",
    "SAF-online": "#7656b3",
    "BEST-RULE": "#3d2a66",
}
LABEL = {
    "FIFO-strict": "FIFO (không backfill)",
    "FIFO": "FIFO + backfill",
    "SJF": "SJF + backfill",
    "SAF": "SAF + backfill",
    "FIFO-online": "FIFO online",
    "SJF-online": "SJF online",
    "SAF-online": "SAF online",
    "BEST-RULE": "Luật tốt nhất (từng instance)",
    "RS": "Random Search",
    "GA": "GA",
    "SA": "SA",
    "CPSAT-eqtime": "CP-SAT (cùng thời gian)",
    "CPSAT-60s": "CP-SAT (60 s)",
}
ORDER = ["FIFO-strict", "FIFO", "SJF", "SAF", "FIFO-online", "SJF-online", "SAF-online", "BEST-RULE",
         "RS", "GA", "SA", "CPSAT-eqtime", "CPSAT-60s"]
# Mọi luật điều phối (tất định); BEST-RULE = luật tốt nhất trong số này, chọn SAU khi biết kết quả từng instance
RULES_ALL = ["FIFO-strict", "FIFO", "SJF", "SAF", "FIFO-online", "SJF-online", "SAF-online"]
GPU_COLOR = {"V100": "#2a78d6", "T4": "#eb6834", "P100": "#1baf7a"}


def _font_family() -> list[str]:
    """Segoe UI (Windows) -> Inter -> DejaVu Sans (luôn có sẵn trong matplotlib); chỉ giữ font đã cài để
    matplotlib không in cảnh báo 'findfont' trên Linux/macOS."""
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    fam = [f for f in ("Segoe UI", "Inter", "DejaVu Sans") if f in have]
    return fam or ["DejaVu Sans"]


def setup():
    plt.rcParams.update({
        "font.family": _font_family(),
        "font.size": 9.5,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK2,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "xtick.color": AXIS,
        "ytick.color": AXIS,
        "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "lines.linewidth": 1.6,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
    })


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
