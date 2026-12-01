# Unlimited-SVG-Studio installer (Windows)
# Default: lightweight (no PyTorch). -WithPyTorch [-TorchVariant cuda|xpu|cpu] adds the torch backend.
param(
  [switch]$WithPyTorch,
  [ValidateSet("cuda", "xpu", "cpu")][string]$TorchVariant = "cuda"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:TEMP = Join-Path $root "tmp"; $env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP, "cache", "outputs" | Out-Null
$py = "python"
& $py -m venv .venv
$vp = Join-Path $root ".venv\Scripts\python.exe"
& $vp -m pip install -U pip
& $vp -m pip install -r requirements.txt
if ($WithPyTorch) {
  switch ($TorchVariant) {
    "cuda" { & $vp -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 }
    "xpu"  { & $vp -m pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu }
    "cpu"  { & $vp -m pip install torch torchvision }
  }
  & $vp -m pip install -r requirements-pytorch.txt
}
Write-Host "Install complete. Copy .env.example to .env and edit paths, then run start.ps1."
