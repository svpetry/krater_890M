# Sets Krater up on Windows: ROCm SDK and server packages in two Python environments inside this folder, then the build.
#   powershell -ExecutionPolicy Bypass -File krater\install.ps1 [-Python PATH] [-Rocm DIR] [-Jobs 12]
# Nothing is installed system-wide. Safe to run again: finished steps are skipped or repeated without harm.
param(
    [string]$Python = "", [string]$Rocm = "", [int]$Jobs = 12,
    [ValidateSet("gfx1150", "gfx1100")][string]$Arch = "gfx1150",
    [string]$Models = ""
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
if (-not $Rocm) { $Rocm = Join-Path $repo ".rocm" }
$wheelTarget = if ($Arch -eq "gfx1150") { "gfx1150" } else { "gfx110X-dgpu" }
$index = "https://repo.amd.com/rocm/whl/$wheelTarget/"
$version = "7.10.0"

function Invoke-Tool([string]$Exe, [string[]]$Arguments) {
    $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"   # a tool's stderr is no error by itself
    & $Exe @Arguments
    $code = $LASTEXITCODE; $ErrorActionPreference = $old
    if ($code -ne 0) { throw "$Exe $($Arguments -join ' ') failed with code $code" }
}

$need = "Krater needs 64-bit Python 3.12 or newer (tested with 3.14). Install it from python.org, or pass -Python PATH."
if (-not $Python) {
    $found = Get-Command python -ErrorAction SilentlyContinue
    if (-not $found) { throw $need }
    $Python = $found.Source
}
# A fresh Windows has a "python" that only opens the Store: it fails this check like an old version does.
try { Invoke-Tool $Python @("-c", "import sys; sys.exit(0 if sys.version_info >= (3, 12) and sys.maxsize > 2**32 else 1)") } catch { throw $need }

Write-Host "== 1/3  ROCm SDK $version in $Rocm (about 9 GB)"
$sdk = Join-Path $Rocm "Lib\site-packages\_rocm_sdk_devel"
if (-not (Test-Path "$sdk\lib\llvm\bin\clang++.exe")) {
    if (-not (Test-Path "$Rocm\Scripts\python.exe")) { Invoke-Tool $Python @("-m", "venv", $Rocm) }
    Invoke-Tool "$Rocm\Scripts\python.exe" @("-m", "pip", "install", "--index-url", $index, "rocm[libraries,devel]==$version")
    Invoke-Tool "$Rocm\Scripts\rocm-sdk.exe" @("init")   # unpacks the compiler and headers
    if (-not (Test-Path "$sdk\lib\llvm\bin\clang++.exe")) { throw "The ROCm SDK did not unpack to $sdk" }
}

Write-Host "== 2/3  Server packages in $repo\.venv"
if (-not (Test-Path "$repo\.venv\Scripts\python.exe")) { Invoke-Tool $Python @("-m", "venv", "$repo\.venv") }
Invoke-Tool "$repo\.venv\Scripts\python.exe" @("-m", "pip", "install", "-r", "$repo\requirements.txt", "huggingface_hub==2.8.0")

Write-Host "== 3/3  Building the engine"
& "$PSScriptRoot\build.ps1" -Rocm $Rocm -Jobs $Jobs -Arch $Arch -Models $Models
$port = if ($Arch -eq "gfx1150") { 1400 } else { 8085 }
Write-Host "`nDone. Next: .venv\Scripts\python.exe krater\models.py qwen4 --port $port"
