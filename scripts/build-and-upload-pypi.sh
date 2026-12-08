#!/usr/bin/env bash
set -euo pipefail

# Build and upload FluidCR to PyPI.
#
# Prerequisites:
#   - python -m pip install --upgrade pip build twine
#   - PyPI credentials configured in ~/.pypirc, e.g.:
#       [distutils]
#       index-servers =
#           pypi
#
#       [pypi]
#       repository = https://upload.pypi.org/legacy/
#       username = __token__
#       password = pypi-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
#
# Usage:
#   ./scripts/build-and-upload-pypi.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[FluidCR] Cleaning previous dist/ artefacts..."
rm -rf dist/ build/

echo "[FluidCR] Building sdist + wheel..."
python -m build

echo "[FluidCR] Uploading to PyPI..."
python -m twine upload dist/*

echo "[FluidCR] Done. You can install from PyPI with:"
echo "  python -m pip install fluidcr"

