#!/usr/bin/env bash
# Chạy lại TOÀN BỘ pipeline trên Linux/macOS (tương đương run_all.ps1). ~1 giờ trên CPU 6 lõi.
# Yêu cầu: đã tạo môi trường .venv (xem README.md, mục 5).
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-.venv/bin/python}"
mkdir -p results/logs
run() {  # run <log> <script> [args...]  – hiện log ra màn hình và lưu UTF-8
  local log="$1"; shift
  "$PY" -I -X utf8 "$@" 2>&1 | tee "results/logs/$log"
}
"$PY" -I -X utf8 scripts/00_download_data.py
run 01_prepare_data.log      scripts/01_prepare_data.py
run 02_tune.log              scripts/02_tune.py
run 03_main_meta.log         scripts/03_main.py meta
run 03_main_cpsat.log        scripts/03_main.py cpsat
run 03b_online_baselines.log scripts/03b_online_baselines.py
run 10_timing.log            scripts/10_timing.py
run 06_robustness.log        scripts/06_robustness.py
run 07_ablation_budget.log   scripts/07_ablation_budget.py
run 05_generalization.log    scripts/05_generalization.py
run 04_scalability.log       scripts/04_scalability.py
run 08_tradeoff.log          scripts/08_tradeoff.py
run 09_analysis.log          scripts/09_analysis.py
echo "Hoàn tất. Bảng: results/tables  Hình: results/figures"
