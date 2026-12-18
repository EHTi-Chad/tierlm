# The ROCm build's AMD runtime, copied from ROCm 10's Python packages (called by package-windows.bat rocm):
#   next to tierlm-server   amdhip64_7.dll, rocm_kpack.dll, amd_comgr.dll (ahead of the AMD driver's copies in System32)
#   rocm\bin                hipBLAS, rocBLAS, rocSOLVER, hipBLASLt, origami, with rocblas\library and hipblaslt\library
#   rocm\.kpack             rocBLAS's GPU kernel packs, one per card family (rocBLAS looks in ..\.kpack from its folder)
# and the start files put rocm\bin on PATH. Every card family whose kernel package is installed is taken.
param([Parameter(Mandatory)][string]$Rocm, [Parameter(Mandatory)][string]$Out)
$ErrorActionPreference = "Stop"
$site = Join-Path $Rocm "Lib\site-packages"
$core = Join-Path $site "_rocm_sdk_core\bin"
$lib  = Join-Path $site "_rocm_sdk_libraries"
foreach ($f in @("amdhip64_7.dll", "rocm_kpack.dll", "amd_comgr.dll")) { Copy-Item (Join-Path $core $f) $Out }
$bin = Join-Path $Out "rocm\bin"
New-Item -ItemType Directory -Force -Path $bin | Out-Null
foreach ($f in @("hipblas.dll", "rocblas.dll", "rocsolver.dll", "libhipblaslt.dll", "origami.dll")) { Copy-Item (Join-Path $lib "bin\$f") $bin }
foreach ($d in @("rocblas", "hipblaslt")) {
  $src = Join-Path $lib "bin\$d\library"
  if (-not (Test-Path $src)) { throw "no $d kernels in ${src}: install the GPU kernel packages (scripts\install-rocm.bat)" }
  New-Item -ItemType Directory -Force -Path (Join-Path $bin $d) | Out-Null
  Copy-Item -Recurse $src (Join-Path $bin "$d\")
}
$kp = Join-Path $Out "rocm\.kpack"
New-Item -ItemType Directory -Force -Path $kp | Out-Null
$packs = Get-ChildItem (Join-Path $lib ".kpack") -Filter "blas_lib_*.kpack"
if (-not $packs) { throw "no rocBLAS kernel packs: install the GPU kernel packages (scripts\install-rocm.bat)" }
$packs | ForEach-Object { Copy-Item $_.FullName $kp }
Write-Host ("  AMD card families: " + (($packs | ForEach-Object { $_.BaseName -replace '^blas_lib_', '' }) -join ", "))
foreach ($b in Get-ChildItem (Join-Path $Out "start-tierlm*.bat")) {
  $t = Get-Content -Raw $b.FullName
  if ($t -notmatch 'rocm\\bin') {
    $t = $t -replace '(?m)^@echo off\r?\n', "@echo off`r`nset `"PATH=%~dp0rocm\bin;%PATH%`"`r`n"
    Set-Content -NoNewline -Path $b.FullName -Value $t
  }
}
"tierlm with AMD's ROCm engine. Radeon RX 6000, 7000 and 9000 cards and Ryzen AI Max use it (shown as ROCm0 on the`r`n" +
"setup screen); every other GPU uses Vulkan. Run start-tierlm.bat: it adds the rocm folder to PATH. For the console`r`n" +
"without it, first: set PATH=<this folder>\rocm\bin;%PATH%`r`nAMD's ROCm needs a recent Adrenalin driver." |
  Out-File -Encoding ascii (Join-Path $Out "README-ROCM.txt")
