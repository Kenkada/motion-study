# Author: Pranjal Singh Sesodia
# One-time setup on Windows: Python environment, libraries (CPU only) and the models.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (-not (Get-Command git -ErrorAction SilentlyContinue)) { throw 'Git is needed (https://git-scm.com). Install it, then run this again.' }
if (-not (Test-Path .venv)) { py -3 -m venv .venv; if (-not $?) { python -m venv .venv } }
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install --upgrade pip setuptools wheel
& $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r figure_service\requirements.txt
& $py -m pip install --no-deps rtmlib
$env:SAM2_BUILD_CUDA = '0'
& $py -m pip install --no-build-isolation 'git+https://github.com/facebookresearch/sam2.git'
& $py figure_service\fetch_models.py models
Write-Host "`nDone. Start with: start_windows.bat"
