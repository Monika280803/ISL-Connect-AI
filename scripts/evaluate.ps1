# Re-run evaluation, the reference-video test and all automated tests (no training).
#   powershell -ExecutionPolicy Bypass -File scripts\evaluate.ps1
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$VPy = Join-Path $Root ".venv\Scripts\python.exe"
& $VPy -m ml.evaluate_model;               if ($LASTEXITCODE -ne 0) { throw "evaluation failed" }
& $VPy -m ml.test_reference_videos --all-test; if ($LASTEXITCODE -ne 0) { throw "reference test failed" }
& $VPy tests\run_all.py
Push-Location frontend; & npm test; Pop-Location
Write-Host "Reports updated in the reports folder." -ForegroundColor Green
