$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
$FallbackPython = "F:\yolov13-main\yolov13-main\.venv312\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
  if (Test-Path $FallbackPython) {
    & $FallbackPython -m venv (Join-Path $Root ".venv")
  } else {
    python -m venv (Join-Path $Root ".venv")
  }
}

& $VenvPython -m pip install --upgrade pip
& $VenvPython -m pip install -r (Join-Path $Root "requirements_runtime.txt")

Write-Host "Runtime ready: $VenvPython"

