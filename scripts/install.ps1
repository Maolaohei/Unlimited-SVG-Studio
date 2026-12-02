# Unlimited-SVG-Studio installer (Windows)
# Engines: vtracer (pip) + llama.cpp (download GGUF models + llama-server binary, see tools/gguf/)
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot | Split-Path -Parent
Set-Location $root
$env:TEMP = Join-Path $root "tmp"; $env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP, "cache", "outputs" | Out-Null
$py = "python"
& $py -m venv .venv
$vp = Join-Path $root ".venv\Scripts\python.exe"
& $vp -m pip install -U pip
& $vp -m pip install -r requirements.txt
Write-Host "Install complete. Get GGUF models + llama-server per tools/gguf/model_setup.md,"
Write-Host "copy .env.example to .env and edit paths, then run start.ps1."
