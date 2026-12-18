# Launch Toothbrush Quality Inspection AI Dashboard
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "  Launching Toothbrush Quality Inspection AI Dashboard..." -ForegroundColor Green
Write-Host "========================================================" -ForegroundColor Cyan

& ".\.venv\Scripts\streamlit.exe" run app.py --server.headless true --browser.gatherUsageStats false
