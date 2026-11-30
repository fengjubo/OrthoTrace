$ErrorActionPreference = 'Stop'
$demoRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $demoRoot
Write-Host 'OrthoTrace Explorer: http://127.0.0.1:8767/#view=v2'
Write-Host 'Keep this window open. Press Ctrl+C to stop.'
python -m http.server 8767 --bind 127.0.0.1 --directory explorer/dist
