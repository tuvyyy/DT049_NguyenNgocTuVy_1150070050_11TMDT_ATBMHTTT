#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
py="${DT049_PYTHON:-.venv/bin/python}"
"$py" scripts/verify_package.py --lock
"$py" -m pip check
"$py" scripts/download_hai.py --verify-only
