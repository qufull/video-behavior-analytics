# Production supervisor loop (Waitress + CUDA + Auto-Restore)
$ErrorActionPreference = "Continue"
$ProjectDir = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectDir

$env:OPENCV_FFMPEG_CAPTURE_OPTIONS = "rtsp_transport;tcp|stimeout;5000000"

while ($true) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$ts] Starting Video Analytics Server (Waitress + CUDA)..." -ForegroundColor Cyan
    python web_app.py --device cuda --port 5000
    $code = $LASTEXITCODE
    $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    if ($code -eq 0) {
        Write-Host "[$ts2] Server exited cleanly (code 0)." -ForegroundColor Green
        break
    }
    Write-Host "[$ts2] Server exited with code $code. Restarting in 3 seconds..." -ForegroundColor Yellow
    Start-Sleep -Seconds 3
}
