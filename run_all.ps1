# Chạy lại TOÀN BỘ pipeline (Windows PowerShell). Tổng thời gian ~1 giờ trên CPU 6 lõi.
# Yêu cầu: đã tạo môi trường .venv (xem README.md).
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8  # đọc đúng tiếng Việt mà Python in ra (-X utf8)
$py = ".\.venv\Scripts\python.exe"
$flags = @("-I", "-X", "utf8")
New-Item -ItemType Directory -Force results\logs | Out-Null

# Hiện log ra màn hình và lưu file UTF-8 (Tee-Object của PowerShell 5.1 lưu UTF-16 nên chữ Việt bị lỗi)
function Save-Log([string]$Path) {
    begin { $lines = New-Object System.Collections.Generic.List[string] }
    process { Write-Host $_; $lines.Add([string]$_) }
    end { [IO.File]::WriteAllLines((Join-Path (Get-Location) $Path), $lines, (New-Object System.Text.UTF8Encoding $false)) }
}

& $py @flags scripts\00_download_data.py
& $py @flags scripts\01_prepare_data.py      | Save-Log results\logs\01_prepare_data.log
& $py @flags scripts\02_tune.py              | Save-Log results\logs\02_tune.log
& $py @flags scripts\03_main.py meta         | Save-Log results\logs\03_main_meta.log
& $py @flags scripts\03_main.py cpsat        | Save-Log results\logs\03_main_cpsat.log
& $py @flags scripts\03b_online_baselines.py | Save-Log results\logs\03b_online_baselines.log
& $py @flags scripts\10_timing.py            | Save-Log results\logs\10_timing.log
& $py @flags scripts\06_robustness.py        | Save-Log results\logs\06_robustness.log
& $py @flags scripts\07_ablation_budget.py   | Save-Log results\logs\07_ablation_budget.log
& $py @flags scripts\05_generalization.py    | Save-Log results\logs\05_generalization.log
& $py @flags scripts\04_scalability.py       | Save-Log results\logs\04_scalability.log   # gồm cả CP-SAT chạy dài (cpsat_long)
& $py @flags scripts\08_tradeoff.py          | Save-Log results\logs\08_tradeoff.log
& $py @flags scripts\09_analysis.py          | Save-Log results\logs\09_analysis.log
Write-Host "Hoàn tất. Bảng: results\tables  Hình: results\figures"
