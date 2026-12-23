# build_windows.ps1 - build WITA CAM for Windows x64 with PyInstaller.
#
# Produces dist\WITA CAM\WITA CAM.exe (onedir).  Set -OneFile for a single exe.
# DirectML is the DEFAULT inference EP on Windows (works on any DX12 GPU with no
# CUDA install); see the CUDA/TensorRT note at the bottom for the NVIDIA variant.
#
# Usage (PowerShell):
#   powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1
#   powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1 -OneFile
#   powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1 -Accelerator nvidia
#   powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1 -SkipInstall

param(
    [switch]$OneFile,
    [switch]$SkipInstall,
    [string]$Accelerator = ""
)

$ErrorActionPreference = "Stop"

# Resolve repo root (this script lives in packaging\).
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Root = Split-Path -Parent $ScriptDir
Set-Location $Root

if ($env:VENV) { $Venv = $env:VENV } else { $Venv = ".venv" }
$Py = Join-Path $Venv "Scripts\python.exe"

Write-Host "==> WITA CAM Windows build"
Write-Host "    repo: $Root"
Write-Host "    venv: $Venv"

# -- 1. venv ------------------------------------------------------------------
if (-not (Test-Path $Py)) {
    Write-Host "==> Creating venv at $Venv"
    py -3.12 -m venv $Venv
    if ($LASTEXITCODE -ne 0) { throw "Python 3.12 virtual environment creation failed." }
    if (-not (Test-Path $Py)) { throw "Python 3.12 was not found. Install Python 3.12 and retry." }
}

# -- 2. dependencies ----------------------------------------------------------
# DirectML EP for onnxruntime: install onnxruntime-directml in place of the CPU
# onnxruntime from base.txt (DirectML accelerates on any DX12 GPU).
if (-not $SkipInstall) {
    if (-not $Accelerator) {
        if ($env:ACCELERATOR) { $Accelerator = $env:ACCELERATOR } else { $Accelerator = "directml" }
    }
    Write-Host "==> Installing dependencies (accelerator=$Accelerator)"
    # Include BoT-SORT + OSNet ReID: the torch-free default only has IoU tracking
    # and cannot reliably preserve a selected person through crossings/occlusions.
    & $Py tools\install.py --upgrade-pip --packaging --editable --with-tracking --accelerator $Accelerator
    if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed (exit code $LASTEXITCODE)." }
} else {
    Write-Host "==> -SkipInstall - using existing venv as-is"
}

# -- 3. pre-fetch detector, pose, face, and OSNet ReID models -----------------
# OSNet is mandatory: it is bundled and CPU-load-tested here so target recovery
# never depends on an internet download on the church computer. Detector/pose
# and face assets are also prepared for offline first launch.
Write-Host "==> Pre-fetching models into autoptz\models (bundled, zero-setup)"
& $Py -m tools.fetch_models --cache-dir autoptz\models
if ($LASTEXITCODE -ne 0) {
    Write-Error "Model pre-fetch failed. Stopping the build to avoid producing an incomplete/offline-unusable WITA CAM package."
    exit 1
}
$ReIDModel = "autoptz\models\osnet_x0_25_msmt17.pt"
if (-not (Test-Path $ReIDModel) -or (Get-Item $ReIDModel).Length -lt 1000000) {
    Write-Error "The required OSNet ReID checkpoint was not prepared correctly. Stopping the build."
    exit 1
}
$DefaultDetector = "autoptz\models\yolo11n.onnx"
if (-not (Test-Path $DefaultDetector) -or (Get-Item $DefaultDetector).Length -lt 262144) {
    Write-Error "The required default detector YOLO11n was not prepared correctly. Stopping the build."
    exit 1
}
$FacePack = "autoptz\models\insightface\models\buffalo_l"
if (-not (Test-Path $FacePack) -or -not (Get-ChildItem $FacePack -Filter *.onnx -ErrorAction SilentlyContinue)) {
    Write-Warning "InsightFace buffalo_l pack was not prefetched into $FacePack; Windows face recognition will warn until the pack is installed."
}

# -- 4. NDI runtime (optional) ------------------------------------------------
# cyndilib is installed from requirements/base.txt and collected by the spec when
# present. If you need to add an external NDI runtime DLL, drop it in
# packaging\ndi\ (or set $env:NDI_RUNTIME) before building.

# -- 5. build -----------------------------------------------------------------
Write-Host "==> Cleaning previous build"
if (Test-Path build) { Remove-Item -Recurse -Force build }
if (Test-Path dist)  { Remove-Item -Recurse -Force dist }

if ($OneFile) { $env:ONEFILE = "1" } else { $env:ONEFILE = "0" }

Write-Host "==> Running PyInstaller (ONEFILE=$($env:ONEFILE))"
& $Py -m PyInstaller packaging\autoptz.spec --noconfirm
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed (exit code $LASTEXITCODE)." }

if ($OneFile) {
    $Out = "dist\WITA CAM.exe"
} else {
    $Out = "dist\WITA CAM\WITA CAM.exe"
}

if (-not (Test-Path $Out)) {
    Write-Error "Build did not produce $Out"
    exit 1
}
Write-Host "==> Built $Out"

# PyInstaller must carry the OSNet checkpoint into the distributable bundle.
# In onedir mode, verify the real output tree rather than trusting the spec input.
if (-not $OneFile) {
    $BundledReID = Get-ChildItem -Path "dist\WITA CAM" -Filter "osnet_x0_25_msmt17.pt" -Recurse -File |
        Select-Object -First 1
    if ($null -eq $BundledReID -or $BundledReID.Length -lt 1000000) {
        Write-Error "PyInstaller output is missing the OSNet ReID checkpoint. Refusing incomplete WITA CAM build."
        exit 1
    }
    Write-Host "==> Bundled OSNet verified: $($BundledReID.FullName)"
}

# -- 6. (optional) Inno Setup installer ---------------------------------------
# MakeInstaller (or $env:MAKE_INSTALLER=1) compiles the onedir bundle into
# dist\WITA-CAM-<version>-windows-x64-setup.exe when iscc.exe (Inno Setup 6) is on
# PATH. The release workflow installs Inno Setup and sets this. Skipped for
# -OneFile (the installer packages the onedir tree).
$MakeInstaller = $env:MAKE_INSTALLER -eq "1"
if (-not $OneFile -and $MakeInstaller) {
    $Iscc = (Get-Command iscc.exe -ErrorAction SilentlyContinue)
    if ($null -eq $Iscc) {
        throw "MAKE_INSTALLER=1 but iscc.exe (Inno Setup 6) was not found on PATH."
    }
    $Ver = (& $Py -c "import autoptz; print(autoptz.__version__)").Trim()
    if ($LASTEXITCODE -ne 0 -or -not $Ver) { throw "Could not read WITA CAM version from autoptz.__version__." }
    Write-Host "==> Compiling Inno Setup installer (v$Ver)"
    & $Iscc.Source "/DMyAppVersion=$Ver" "packaging\autoptz.iss"
    if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed (exit code $LASTEXITCODE)." }
    $Installer = "dist\WITA-CAM-$Ver-windows-x64-setup.exe"
    if (Test-Path $Installer) { Write-Host "==> Built $Installer" }
    else { Write-Error "Inno Setup did not produce $Installer"; exit 1 }
}

@'

============================================================================
 NEXT STEPS - code-sign ON YOUR MACHINE (needs YOUR code-signing certificate)
============================================================================
 Not run here: signing needs your OV/EV code-signing certificate + signtool.exe
 (from the Windows SDK).

 1) Sign the exe (and, for onedir, the folder) with a timestamp:
      signtool sign /fd SHA256 /tr http://timestamp.digicert.com /td SHA256 ^
        /a "dist\WITA CAM\WITA CAM.exe"
      signtool verify /pa /v "dist\WITA CAM\WITA CAM.exe"

 2) (Optional) Build an installer with Inno Setup or WiX, then sign the
    installer the same way.

 CUDA / TensorRT variant (NVIDIA GPUs, instead of the DirectML default):
      powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1 -Accelerator nvidia
    then rebuild.  Requires CUDA 12.x + cuDNN 9.x (CUDA EP) and TensorRT 10.x
    (TensorRT EP) installed on the build + target machines.
============================================================================
'@ | Write-Host
