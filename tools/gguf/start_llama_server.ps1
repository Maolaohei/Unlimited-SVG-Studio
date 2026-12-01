# Unlimited-SVG-Studio llama-server launcher (Windows)
# Usage: start_llama_server.ps1 [-Spec] [-CpuVision] [-Port 8080]
param(
  [switch]$Spec,
  [switch]$CpuVision,
  [int]$Port = 8080,
  [string]$Model = "",
  [string]$Mmproj = "",
  [string]$Server = ""
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
if (-not $Model)  { $Model  = if ($env:USVG_GGUF_MODEL)  { $env:USVG_GGUF_MODEL }  else { Join-Path $root "models/gguf/markldn/Unlimited-SVG-Q8_0.gguf" } }
if (-not $Mmproj) { $Mmproj = if ($env:USVG_GGUF_MMPROJ) { $env:USVG_GGUF_MMPROJ } else { Join-Path $root "models/gguf/markldn/mmproj-Unlimited-SVG-F16.gguf" } }
if (-not $Server) { $Server = if ($env:USVG_LLAMA_BIN)   { $env:USVG_LLAMA_BIN }   else { Join-Path $root "bin/llama-vulkan/llama-server.exe" } }
$env:TEMP = Join-Path $root "tmp"; $env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
$extra = @()
if ($Spec)     { $extra += @("--spec-type","ngram-map-k4v","--spec-ngram-map-k4v-size-n","8","--spec-ngram-map-k4v-size-m","8","--spec-ngram-map-k4v-min-hits","2","--spec-draft-n-max","32") }
if ($CpuVision){ $extra += @("--no-mmproj-offload") }
& $Server -m $Model --mmproj $Mmproj -ngl 999 -fa on -c 32768 -np 1 -b 2048 -ub 512 -t 6 --cache-type-k f16 --cache-type-v f16 --fit off --host 127.0.0.1 --port $Port @extra
