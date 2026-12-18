# Launch Inspection Dashboard over local Wi-Fi for Phone Browser access
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

$streamlit = Join-Path $ScriptDir ".venv\Scripts\streamlit.exe"
if (-not (Test-Path $streamlit)) {
    Write-Error "Virtual environment not found at $streamlit. Create .venv and install streamlit, opencv-python, numpy, pillow first."
    exit 1
}

$lanIp = (Get-NetIPAddress -AddressFamily IPv4 |
    Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" -and $_.PrefixOrigin -ne "WellKnown" } |
    Select-Object -First 1 -ExpandProperty IPAddress)

Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "  Hosting Inspection AI Dashboard over Wi-Fi..." -ForegroundColor Green
if ($lanIp) {
    Write-Host "  Open on your phone: http://${lanIp}:8501" -ForegroundColor Yellow
}
Write-Host "  Local PC URL:       http://localhost:8501" -ForegroundColor Gray
Write-Host "========================================================" -ForegroundColor Cyan

& $streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true --browser.gatherUsageStats false
