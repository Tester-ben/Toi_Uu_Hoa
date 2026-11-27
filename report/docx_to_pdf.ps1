# Mở báo cáo bằng Microsoft Word, cập nhật Mục lục, lưu lại và xuất PDF.
# Dùng: powershell -ExecutionPolicy Bypass -File report\docx_to_pdf.ps1 report\BaoCao_DoAn_ToiUuHoa_LapLichGPU.docx
param([string]$DocxPath)
$full = (Resolve-Path $DocxPath).Path
$pdf = [System.IO.Path]::ChangeExtension($full, ".pdf")
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($full)
    foreach ($toc in $doc.TablesOfContents) { $toc.Update() | Out-Null }
    $doc.Fields.Update() | Out-Null
    foreach ($toc in $doc.TablesOfContents) { $toc.Update() | Out-Null }
    $doc.Save()
    $doc.ExportAsFixedFormat($pdf, 17)
    $pages = $doc.ComputeStatistics(2)
    Write-Output "PDF: $pdf  (so trang: $pages)"
    $doc.Close([ref]0)
}
finally {
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
