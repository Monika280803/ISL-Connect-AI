# Stops ONLY the backend/frontend processes recorded by start.ps1 (and their child processes).
$Root = Split-Path -Parent $PSScriptRoot
$PidFile = Join-Path $Root ".run\pids.json"
if (-not (Test-Path $PidFile)) { Write-Host "Nothing to stop (no .run\pids.json)."; exit 0 }
$pids = Get-Content $PidFile | ConvertFrom-Json
foreach ($name in "frontend", "backend") {
    $id = $pids.$name
    if ($id -and (Get-Process -Id $id -ErrorAction SilentlyContinue)) {
        & taskkill.exe /PID $id /T /F | Out-Null
        Write-Host "Stopped $name (process $id)"
    }
}
Remove-Item $PidFile -Force
