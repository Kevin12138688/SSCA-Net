$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$LocalPython = Join-Path $Root ".venv\Scripts\python.exe"
$FallbackPython = "F:\yolov13-main\yolov13-main\.venv312\Scripts\python.exe"
$Python = if (Test-Path $LocalPython) { $LocalPython } else { $FallbackPython }
$App = Join-Path $Root "desktop_app\ssca_desktop.py"

Set-Location $Root
& $Python -m PyInstaller --noconfirm --windowed --name "SSCA-Net-Defect-Platform" `
  --hidden-import PIL.ImageDraw `
  --hidden-import PIL.ImageFont `
  --add-data "config;config" `
  --add-data "algorithm_core;algorithm_core" `
  --add-data "models;models" `
  --add-data "datasets;datasets" `
  --add-data "demo_app;demo_app" `
  --add-data "desktop_app;desktop_app" `
  $App

Write-Host "Build output: $Root\dist\SSCA-Net-Defect-Platform"
