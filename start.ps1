# Unlimited-SVG-Studio launcher (Windows)
param([string]$Bind = "127.0.0.1:7860")
$root = Split-Path -Parent $PSScriptRoot
$env:TEMP = Join-Path $root "tmp"; $env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
& (Join-Path $root ".venv\Scripts\python.exe") (Join-Path $root "app.py") $Bind
