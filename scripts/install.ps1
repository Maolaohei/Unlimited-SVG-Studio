param(
    [ValidateSet("auto", "cuda", "xpu", "cpu")]
    [string]$Backend = "auto"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

function Import-DotEnv {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) { return }
    Get-Content -LiteralPath $Path -Encoding UTF8 | ForEach-Object {
        $line = $_.Trim()
        if (-not $line -or $line.StartsWith("#")) { return }
        if ($line.StartsWith("export ")) { $line = $line.Substring(7).Trim() }
        $eq = $line.IndexOf("=")
        if ($eq -lt 1) { return }
        $key = $line.Substring(0, $eq).Trim()
        $value = $line.Substring($eq + 1).Trim()
        if ($value.Length -ge 2 -and (($value[0] -eq '"' -and $value[-1] -eq '"') -or ($value[0] -eq "'" -and $value[-1] -eq "'"))) {
            $value = $value.Substring(1, $value.Length - 2)
        }
        if ($key -match "^[A-Za-z_][A-Za-z0-9_]*$") { Set-Item -Path "Env:$key" -Value $value }
    }
}

Import-DotEnv (Join-Path $Root ".env")

if (-not $env:USVG_DATA_DIR) { $env:USVG_DATA_DIR = $Root }
$DataDir = [System.IO.Path]::GetFullPath($env:USVG_DATA_DIR)
$CacheRoot = Join-Path $DataDir "cache"
$TmpRoot = Join-Path $DataDir "tmp"
foreach ($pair in @{
    "HF_HOME" = (Join-Path $CacheRoot "huggingface")
    "TORCH_HOME" = (Join-Path $CacheRoot "torch")
    "GRADIO_TEMP_DIR" = (Join-Path $TmpRoot "gradio")
    "TEMP" = $TmpRoot
    "TMP" = $TmpRoot
    "UV_CACHE_DIR" = (Join-Path $CacheRoot "uv")
    "PIP_CACHE_DIR" = (Join-Path $CacheRoot "pip")
    "UV_PYTHON_INSTALL_DIR" = (Join-Path $CacheRoot "uv-python")
}.GetEnumerator()) {
    if (-not [Environment]::GetEnvironmentVariable($pair.Key)) {
        [Environment]::SetEnvironmentVariable($pair.Key, $pair.Value, "Process")
    }
}
New-Item -ItemType Directory -Force -Path $DataDir, $CacheRoot, $TmpRoot, (Join-Path $TmpRoot "gradio") | Out-Null

if ($Backend -eq "auto") {
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        $Backend = "cuda"
    } elseif (Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | Where-Object { $_.Name -match "Intel.*Arc" }) {
        $Backend = "xpu"
    } else {
        $Backend = "cpu"
    }
}

$TorchIndex = switch ($Backend) {
    "cuda" { "https://download.pytorch.org/whl/cu128" }
    "xpu" { "https://download.pytorch.org/whl/xpu" }
    default { "https://download.pytorch.org/whl/cpu" }
}

Set-Location $Root
$Venv = Join-Path $Root ".venv"
$uv = Get-Command uv -ErrorAction SilentlyContinue
if ($uv) {
    Write-Host "[install] Using uv; backend=$Backend"
    if (-not (Test-Path -LiteralPath (Join-Path $Venv "Scripts\python.exe"))) {
        & $uv.Source venv --python 3.12 $Venv
    }
    $Python = Join-Path $Venv "Scripts\python.exe"
    & $uv.Source pip install --python $Python --index-url $TorchIndex torch torchvision
    & $uv.Source pip install --python $Python -r (Join-Path $Root "requirements.txt")
} else {
    Write-Host "[install] uv not found; using venv + pip"
    if (-not (Test-Path -LiteralPath (Join-Path $Venv "Scripts\python.exe"))) {
        $py = Get-Command py -ErrorAction SilentlyContinue
        if ($py) {
            & $py.Source -3.12 -m venv $Venv
        } else {
            & python -m venv $Venv
        }
    }
    $Python = Join-Path $Venv "Scripts\python.exe"
    & $Python -m pip install --upgrade pip
    & $Python -m pip install --index-url $TorchIndex torch torchvision
    & $Python -m pip install -r (Join-Path $Root "requirements.txt")
}

Write-Host "[install] Complete. Backend=$Backend"
Write-Host "[install] Launch with: .\start.bat"
& $Python -c "import torch; print('torch', torch.__version__); print('cuda', torch.cuda.is_available()); print('xpu', hasattr(torch, 'xpu') and torch.xpu.is_available())"
