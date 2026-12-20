#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec "${DT049_PYTHON:-.venv/bin/python}" -m streamlit run demo/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
