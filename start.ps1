$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot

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
if (-not $env:HF_HOME) { $env:HF_HOME = Join-Path $DataDir "cache/huggingface" }
if (-not $env:TORCH_HOME) { $env:TORCH_HOME = Join-Path $DataDir "cache/torch" }
if (-not $env:GRADIO_TEMP_DIR) { $env:GRADIO_TEMP_DIR = Join-Path $DataDir "tmp/gradio" }
if (-not $env:TEMP) { $env:TEMP = Join-Path $DataDir "tmp" }
if (-not $env:TMP) { $env:TMP = Join-Path $DataDir "tmp" }
$env:NO_PROXY = "localhost,127.0.0.1"
$env:no_proxy = "localhost,127.0.0.1"
$env:GRADIO_ANALYTICS_ENABLED = "False"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

New-Item -ItemType Directory -Force -Path $DataDir, (Join-Path $DataDir "tmp/gradio"), (Join-Path $DataDir "outputs") | Out-Null
Set-Location $Root

$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) {
    Write-Error "Python environment not found at $Python. Run scripts/install.ps1 first."
    exit 1
}
& $Python "$Root\app.py" @args
exit $LASTEXITCODE
