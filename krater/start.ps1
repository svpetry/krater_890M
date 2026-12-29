# Starts the Krater server in this window. Stop it with krater\stop.ps1 from another one.
#   powershell -ExecutionPolicy Bypass -File krater\start.ps1 [-Config FILE] [-Rocm DIR] [-Device N] [-Arch gfx1150]
param(
    [string]$Config = "", [string]$Rocm = "", [int]$Device = -1,
    [ValidateSet("gfx1150", "gfx1100")][string]$Arch = "gfx1150"
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
if (-not $Rocm) { $Rocm = Join-Path $repo ".rocm" }
if (-not $Config) { $Config = Join-Path $PSScriptRoot "config.json" }
$sdk = Join-Path $Rocm "Lib\site-packages\_rocm_sdk_devel"
$exe = Join-Path $repo "bin\basalt.exe"
if (-not (Test-Path $exe)) { throw "$exe is missing. Run krater\install.ps1 first." }
if (-not (Test-Path $Config)) { throw "$Config is missing. Run krater\models.py first." }

$env:ROCM_PATH = $sdk
$env:PATH = "$sdk\bin;$repo\bin;$env:PATH"

function Get-HipAdapters {
    $info = & "$sdk\bin\hipInfo.exe"
    if ($LASTEXITCODE -ne 0) { throw "HIP device discovery failed (exit code $LASTEXITCODE)." }
    foreach ($block in (($info -join "`n") -split '(?m)(?=^device#\s+\d+)')) {
        if ($block -match '(?ms)^device#\s+(\d+)[ \t]*\r?\n.*?^Name:[ \t]+([^\r\n]+).*?^gcnArchName:[ \t]+(gfx\w+)') {
            [pscustomobject]@{ Index = [int]$Matches[1]; Name = $Matches[2].Trim(); Arch = $Matches[3] }
        }
    }
}

# Discover physical indices first, then expose just the selected adapter as device 0.
Remove-Item Env:\HIP_VISIBLE_DEVICES, Env:\ROCR_VISIBLE_DEVICES, Env:\CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
$adapters = @(Get-HipAdapters | Where-Object { $_.Arch -eq $Arch })
if ($Device -ge 0) { $adapters = @($adapters | Where-Object { $_.Index -eq $Device }) }
if ($adapters.Count -ne 1) {
    throw "Expected one HIP adapter for $Arch. If several match, specify its physical index with -Device N."
}
$adapter = $adapters[0]
$env:HIP_VISIBLE_DEVICES = "$($adapter.Index)"
$visible = @(Get-HipAdapters)
if ($visible.Count -ne 1 -or $visible[0].Index -ne 0 -or
    $visible[0].Arch -ne $Arch -or $visible[0].Name -ne $adapter.Name) {
    throw "Could not isolate $($adapter.Name) ($Arch) as HIP device 0."
}

Set-Location $repo
Write-Host "Krater on $($adapter.Name) ($Arch, physical HIP device $($adapter.Index)). Models load on their first request."
$ErrorActionPreference = "Continue"
& $exe serve --config $Config --python (Join-Path $repo ".venv\Scripts\python.exe")
exit $LASTEXITCODE
