# Unlimited-SVG-Studio launcher (Windows)
param([string]$Bind = "127.0.0.1:7860")
$root = $PSScriptRoot
# gradio 5 (httpx) chokes on NO_PROXY entries like [::1]; sanitize before import
$env:NO_PROXY = "127.0.0.1,localhost"
$env:no_proxy = $env:NO_PROXY
$env:TEMP = Join-Path $root "tmp"; $env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
# Machine-specific asset paths live in .env (gitignored); see .env.example
$env:USVG_PORT = ($Bind -split ":")[-1]
# Python resolution: USVG_PYTHON in .env (gitignored) > repo .venv > PATH python
$py = $null
$envFile = Join-Path $root ".env"
if (Test-Path $envFile) {
  $line = Select-String -Path $envFile -Pattern '^\s*USVG_PYTHON\s*=' | Select-Object -First 1
  if ($line) { $py = ($line.Line -split '=', 2)[1].Trim() }
}
if (-not $py -or -not (Test-Path $py)) {
  $local = Join-Path $root ".venv\Scripts\python.exe"
  if (Test-Path $local) { $py = $local } else { $py = "python" }
}
& $py (Join-Path $root "app.py")
