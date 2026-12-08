#!/usr/bin/env bash
set -euo pipefail

# Build and upload FluidCR to TestPyPI.
#
# Prerequisites:
#   - python -m pip install --upgrade pip build twine
#   - TestPyPI credentials configured in ~/.pypirc, e.g.:
#       [distutils]
#       index-servers =
#           testpypi
#
#       [testpypi]
#       repository = https://test.pypi.org/legacy/
#       username = __token__
#       password = pypi-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
#
# Usage:
#   ./scripts/build-and-upload-testpypi.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[FluidCR] Cleaning previous dist/ artefacts..."
rm -rf dist/ build/

echo "[FluidCR] Building sdist + wheel..."
python -m build

echo "[FluidCR] Uploading to TestPyPI..."
python -m twine upload --repository testpypi dist/*

echo "[FluidCR] Done. You can install from TestPyPI with:"
echo "  python -m pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple fluidcr"

