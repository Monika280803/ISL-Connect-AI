# ISL Connect AI - start backend + frontend together (Windows PowerShell)
#   powershell -ExecutionPolicy Bypass -File scripts\start.ps1
# Press ENTER in this window (or run scripts\stop.ps1) to stop BOTH.
# Only the processes started here are stopped - other Python/Node programs are not touched.
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$VPy = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $VPy)) { throw "Run scripts\setup.ps1 first." }
$RunDir = Join-Path $Root ".run"
New-Item -ItemType Directory -Force -Path $RunDir | Out-Null
$PidFile = Join-Path $RunDir "pids.json"
if (Test-Path $PidFile) { & (Join-Path $PSScriptRoot "stop.ps1") }

function PortBusy($port) {
    try { $c = New-Object System.Net.Sockets.TcpClient; $c.Connect("127.0.0.1", $port); $c.Close(); return $true } catch { return $false }
}
foreach ($p in 8000, 5173) {
    if (PortBusy $p) { throw "Port $p is already in use. Close the program using it (or run scripts\stop.ps1) and try again." }
}

Write-Host "Starting backend  -> http://127.0.0.1:8000" -ForegroundColor Cyan
$be = Start-Process -FilePath $VPy -ArgumentList "-m","uvicorn","app.main:app","--host","127.0.0.1","--port","8000" `
      -WorkingDirectory (Join-Path $Root "backend") -RedirectStandardOutput (Join-Path $RunDir "backend.log") `
      -RedirectStandardError (Join-Path $RunDir "backend.err.log") -PassThru -WindowStyle Hidden
Write-Host "Starting frontend -> http://localhost:5173" -ForegroundColor Cyan
$fe = Start-Process -FilePath "cmd.exe" -ArgumentList "/c","npm run dev" -WorkingDirectory (Join-Path $Root "frontend") `
      -RedirectStandardOutput (Join-Path $RunDir "frontend.log") -RedirectStandardError (Join-Path $RunDir "frontend.err.log") `
      -PassThru -WindowStyle Hidden
@{ backend = $be.Id; frontend = $fe.Id } | ConvertTo-Json | Set-Content $PidFile

Write-Host "Waiting for the backend to load the model..."
$ok = $false
for ($i = 0; $i -lt 90; $i++) {
    Start-Sleep -Seconds 1
    try { $h = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/health" -TimeoutSec 2; $ok = $true; break } catch { }
    if ($be.HasExited) { break }
}
if (-not $ok) {
    Write-Host "Backend did not start. Last error lines:" -ForegroundColor Red
    Get-Content (Join-Path $RunDir "backend.err.log") -Tail 20
    & (Join-Path $PSScriptRoot "stop.ps1"); exit 1
}
if ($h.model_loaded) { Write-Host "Model loaded ($($h.num_classes) signs)." -ForegroundColor Green }
else { Write-Host "Backend running WITHOUT a model: $($h.model_error)" -ForegroundColor Yellow; Write-Host "Camera works; train with scripts\train.ps1 for recognition." }
for ($i = 0; $i -lt 30 -and -not (PortBusy 5173); $i++) { Start-Sleep -Seconds 1 }
Start-Process "http://localhost:5173"
Write-Host ""
Write-Host "ISL Connect AI is running at http://localhost:5173  (logs in the .run folder)" -ForegroundColor Green
Read-Host "Press ENTER to stop the app"
& (Join-Path $PSScriptRoot "stop.ps1")
