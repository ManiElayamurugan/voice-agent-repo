# Start the LinguaBridge local service on ws://127.0.0.1:8765/ws
#   powershell -ExecutionPolicy Bypass -File start-backend.ps1
# Optional tuning, e.g.:  $env:LB_WHISPER_MODEL = "small"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location "$root\backend"
& "$root\backend\.venv\Scripts\python.exe" run.py
