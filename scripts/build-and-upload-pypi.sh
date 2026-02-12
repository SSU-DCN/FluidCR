#!/usr/bin/env bash
set -euo pipefail

# Build and upload HeGM to PyPI.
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

echo "[HeGM] Cleaning previous dist/ artefacts..."
rm -rf dist/ build/

echo "[HeGM] Building sdist + wheel..."
python -m build

echo "[HeGM] Uploading to PyPI..."
python -m twine upload dist/*

echo "[HeGM] Done. You can install from PyPI with:"
echo "  python -m pip install hegm"

