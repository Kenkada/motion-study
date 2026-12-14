#!/usr/bin/env bash
# Author: Pranjal Singh Sesodia
# One-time setup on Linux / macOS: Python environment, libraries (CPU only) and the models.
set -e
cd "$(dirname "$0")"
command -v git >/dev/null || { echo "Git is needed. Install it, then run this again."; exit 1; }
[ -d .venv ] || python3 -m venv .venv
PY=.venv/bin/python
$PY -m pip install --upgrade pip setuptools wheel
$PY -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
$PY -m pip install -r figure_service/requirements.txt
$PY -m pip install --no-deps rtmlib
SAM2_BUILD_CUDA=0 $PY -m pip install --no-build-isolation "git+https://github.com/facebookresearch/sam2.git"
$PY figure_service/fetch_models.py models
echo; echo "Done. Start with: bash start_linux.sh"
