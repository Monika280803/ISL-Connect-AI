# ISL Connect AI - one-time setup (Windows PowerShell). Run from the project folder:
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
# Creates .venv (Python 3.11), installs Python packages into it (NOT globally),
# downloads the MediaPipe model files if missing, and installs the frontend packages.
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "== 1/4 Checking Python 3.11 ==" -ForegroundColor Cyan
$py = $null
try { & py -3.11 --version 2>&1 | Out-Null; if ($LASTEXITCODE -eq 0) { $py = @("py", "-3.11") } } catch { }
if (-not $py) {
    try { $v = (& python --version 2>&1) | Out-String; if ($v -match "3\.11") { $py = @("python") } } catch { }
}
if (-not $py) { throw "Python 3.11 was not found. Install it from https://www.python.org/downloads/release/python-3119/ (tick 'Add python.exe to PATH') and run this script again." }

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating virtual environment .venv"
    if ($py.Count -gt 1) { & $py[0] $py[1] -m venv .venv } else { & $py[0] -m venv .venv }
}
$VPy = Join-Path $Root ".venv\Scripts\python.exe"
& $VPy --version

Write-Host "== 2/4 Installing Python packages into .venv (this can take 5-10 minutes) ==" -ForegroundColor Cyan
& $VPy -m pip install --upgrade pip
& $VPy -m pip install -r backend\requirements.txt
if ($LASTEXITCODE -ne 0) { throw "pip install failed - see the messages above." }

Write-Host "== 3/4 MediaPipe model files ==" -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path models\pretrained | Out-Null
$models = @{
    "models\pretrained\hand_landmarker.task" = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
    "models\pretrained\pose_landmarker_lite.task" = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
}
foreach ($k in $models.Keys) {
    if (Test-Path $k) { Write-Host "  $k already present (kept)" }
    else { Write-Host "  downloading $k"; Invoke-WebRequest -Uri $models[$k] -OutFile $k -UseBasicParsing }
}

Write-Host "== 4/4 Frontend packages (Node.js) ==" -ForegroundColor Cyan
try { $nv = & node --version } catch { throw "Node.js was not found. Install the LTS version from https://nodejs.org and run this script again." }
Write-Host "  Node $nv"
Push-Location frontend
& npm ci
if ($LASTEXITCODE -ne 0) { & npm install }
Pop-Location

Write-Host ""
Write-Host "Setup finished." -ForegroundColor Green
Write-Host "Next: get the dataset and train  ->  powershell -ExecutionPolicy Bypass -File scripts\train.ps1"
Write-Host "Then start the app               ->  powershell -ExecutionPolicy Bypass -File scripts\start.ps1"
