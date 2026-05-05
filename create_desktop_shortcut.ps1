$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Target = Join-Path $Root "start_installed.bat"
$Shortcut = Join-Path ([Environment]::GetFolderPath("Desktop")) "精鉴智眼-缺陷审查平台.lnk"

$Shell = New-Object -ComObject WScript.Shell
$Link = $Shell.CreateShortcut($Shortcut)
$Link.TargetPath = $Target
$Link.WorkingDirectory = $Root
$Link.Description = "精鉴智眼：面向细颗粒缺陷审查的轻量高精度视觉算法"
$Link.Save()

Write-Host "Desktop shortcut created: $Shortcut"
