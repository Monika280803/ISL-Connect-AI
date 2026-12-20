# ISL Connect AI - dataset preparation + REAL model training + evaluation (Windows PowerShell)
#   powershell -ExecutionPolicy Bypass -File scripts\train.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\train.ps1 -SourceDir "D:\old_isl_project\dataset\raw"
# -SourceDir : copy videos you already have first (originals are never changed)
# -Compare   : also train small LSTM and GRU and keep the best on VALIDATION data
param([string]$SourceDir = "", [switch]$Compare, [int]$Epochs = 50)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$VPy = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $VPy)) { throw "Run scripts\setup.ps1 first." }

function Step($title, [string[]]$pyArgs) {
    Write-Host ""
    Write-Host "== $title ==" -ForegroundColor Cyan
    & $VPy @pyArgs
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $title" }
}

$dl = @("-m", "ml.download_dataset")
if ($SourceDir) { $dl += @("--source-dir", $SourceDir) }
Step "1/8 Get INCLUDE videos (asks before downloading)" $dl
Step "2/8 Manifest, integrity check and split" @("-m", "ml.prepare_dataset")
Step "3/8 MediaPipe landmark extraction" @("-m", "ml.extract_features")

Write-Host ""
Write-Host "Training takes roughly 5-20 minutes on a laptop CPU." -ForegroundColor Yellow
$ans = Read-Host "Start training now? (y/N)"
if ($ans -notmatch "^(y|yes)$") { Write-Host "Stopped before training."; exit 0 }
$tr = @("-m", "ml.train_model", "--epochs", "$Epochs")
if ($Compare) { $tr += "--compare" }
Step "4/8 Train the model" $tr
Step "5/8 Calibrate live thresholds on VALIDATION videos" @("-m", "ml.calibrate_thresholds")
Step "6/8 Evaluate on held-out TEST videos" @("-m", "ml.evaluate_model")
Step "7/8 Reference-video pipeline test" @("-m", "ml.test_reference_videos", "--all-test")
Step "8/8 Learn Signs videos and contact sheets" @("-m", "ml.prepare_practice")
Write-Host ""
Write-Host "All done. Results are in the reports folder. Start the app with scripts\start.ps1" -ForegroundColor Green
