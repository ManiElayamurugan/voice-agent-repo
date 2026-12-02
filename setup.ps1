# One-time setup for the LinguaBridge POC (Windows PowerShell).
#   powershell -ExecutionPolicy Bypass -File setup.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path

# Prefer Python 3.12 (best wheel coverage for torch / ctranslate2 / onnxruntime).
$py = "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
if (-not (Test-Path $py)) { $py = "python" }

Write-Host "== Backend: virtualenv + dependencies ==" -ForegroundColor Cyan
Set-Location "$root\backend"
if (-not (Test-Path ".venv")) { & $py -m venv .venv }
$vpy = "$root\backend\.venv\Scripts\python.exe"
& $vpy -m pip install --upgrade pip
& $vpy -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $vpy -m pip install -r requirements.txt

Write-Host "== Backend: models (~3 GB download, first run only) ==" -ForegroundColor Cyan
& $vpy scripts\download_models.py
& $vpy scripts\make_samples.py

Write-Host "== Extension: build ==" -ForegroundColor Cyan
Set-Location "$root\extension"
npm install
npm run build

Write-Host ""
Write-Host "Setup complete." -ForegroundColor Green
Write-Host "1) Start the service:   .\start-backend.ps1"
Write-Host "2) Chrome -> chrome://extensions -> Developer mode -> Load unpacked -> $root\extension\dist"
