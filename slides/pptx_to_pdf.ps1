# Xuất slide sang PDF bằng Microsoft PowerPoint (để in/nộp hoặc kiểm tra hiển thị).
# Dùng: powershell -ExecutionPolicy Bypass -File slides\pptx_to_pdf.ps1 slides\Slide_DoAn_ToiUuHoa_LapLichGPU.pptx
param([string]$PptxPath)
$full = (Resolve-Path $PptxPath).Path
$pdf = [System.IO.Path]::ChangeExtension($full, ".pdf")
$app = New-Object -ComObject PowerPoint.Application
try {
    $pres = $app.Presentations.Open($full, $true, $false, $false)  # ReadOnly, Untitled, WithWindow=false
    $pres.SaveAs($pdf, 32)  # ppSaveAsPDF
    Write-Output "PDF: $pdf  (so slide: $($pres.Slides.Count))"
    $pres.Close()
}
finally {
    $app.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($app) | Out-Null
}
