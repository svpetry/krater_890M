# Builds the engine (bin\basalt.exe). install.ps1 calls this; run it alone after changing code.
#   powershell -ExecutionPolicy Bypass -File krater\build.ps1 [-Rocm DIR] [-Jobs 12] [-Targets basalt,basalt-bench]
param(
    [string]$Rocm = "",
    [int]$Jobs = 12,
    [string[]]$Targets = @("basalt", "basalt-device"),
    [switch]$ConfigureOnly,
    [ValidateSet("gfx1150", "gfx1100")][string]$Arch = "gfx1150",
    [string]$Models = ""
)
$ErrorActionPreference = "Stop"
$Targets = $Targets -split ","   # -File hands a list over as one string
$repo = Split-Path -Parent $PSScriptRoot
if (-not $Rocm) { $Rocm = Join-Path $repo ".rocm" }
if (-not $Models) {
    $Models = if ($Arch -eq "gfx1150") { "qwen4exp" } else { "all" }
}
$sdk = Join-Path $Rocm "Lib\site-packages\_rocm_sdk_devel"
if (-not (Test-Path "$sdk\lib\llvm\bin\clang++.exe")) { throw "No ROCm SDK in $sdk. Run krater\install.ps1 first." }

# Visual Studio 2022 (or its Build Tools) with the C++ workload: linker, Windows SDK, CMake and Ninja
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = ""
if (Test-Path $vswhere) {
    $vs = & $vswhere -latest -products * -version "[17.0,18.0)" -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
}
if (-not $vs) { throw "Visual Studio 2022 Build Tools with the C++ workload are missing. See krater\SETUP.md, step 1." }
$vsEnv = cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && set"
foreach ($line in $vsEnv) {
    if ($line -match "^([^=]+)=(.*)$") { Set-Item -Path "env:$($Matches[1])" -Value $Matches[2] }
}
$vsCmake = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake"
$env:PATH = "$vsCmake\CMake\bin;$vsCmake\Ninja;$sdk\bin;$sdk\lib\llvm\bin;$env:PATH"
foreach ($tool in "cmake", "ninja") {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { throw "$tool is missing. Add 'C++ CMake tools for Windows' to Visual Studio." }
}

$r = $sdk -replace "\\", "/"
$bitcode = "$r/lib/llvm/amdgcn/bitcode"
$env:ROCM_PATH = $r; $env:ROCM_DEVEL = $r; $env:HIP_PATH = $r
$env:HIP_PLATFORM = "amd"; $env:HIP_DEVICE_LIB_PATH = $bitcode

$build = Join-Path $repo "build"
$options = @(
    "-S", $repo, "-B", $build, "-G", "Ninja",
    "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=ON",
    "-DBASALT_BACKEND=HIP", "-DBASALT_MODELS=$Models", "-DBASALT_HIP_ARCHES=$Arch",
    "-DCMAKE_HIP_ARCHITECTURES=$Arch", "-DHIP_PLATFORM=amd", "-DCMAKE_HIP_PLATFORM=amd",
    "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$r",
    "-DCMAKE_HIP_FLAGS=--rocm-path=$r --rocm-device-lib-path=$bitcode",
    "-DCMAKE_C_COMPILER=$r/lib/llvm/bin/clang.exe",
    "-DCMAKE_CXX_COMPILER=$r/lib/llvm/bin/clang++.exe",
    "-DCMAKE_HIP_COMPILER=$r/lib/llvm/bin/clang++.exe",
    "-DCMAKE_PREFIX_PATH=$r/lib/cmake"
)
$ErrorActionPreference = "Continue"   # Windows PowerShell 5.1 treats a tool's stderr as an error otherwise
& cmake @options
if ($LASTEXITCODE -ne 0) { throw "CMake could not configure the build." }
if ($ConfigureOnly) { return }
& cmake --build $build -j $Jobs --target @Targets
if ($LASTEXITCODE -ne 0) { throw "The build failed." }
$ErrorActionPreference = "Stop"

# The HIP runtime of the SDK has to lie beside the program: System32 may hold another version of the same DLL.
foreach ($dir in (Join-Path $repo "bin"), $build) {   # the tests land in build\
    New-Item -ItemType Directory -Force $dir | Out-Null
    Copy-Item "$sdk\bin\amdhip64_7.dll" $dir -Force
}
Write-Host "Built: $($Targets -join ', ')"
