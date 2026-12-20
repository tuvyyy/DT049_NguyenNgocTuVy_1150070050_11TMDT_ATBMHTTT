#!/usr/bin/env bash
set -euo pipefail
mode="${1:---current}"
if [[ "$mode" != --current && "$mode" != --historical ]] || (( $# > 2 )); then
  echo "Usage: bash verify_kali.sh [--current|--historical] [evidence-directory]" >&2
  exit 2
fi
root="$(cd -- "$(dirname -- "$0")/../.." && pwd -P)"
parent="${2:-$root/build/verification}"
mkdir -p -- "$parent"
parent="$(cd -- "$parent" && pwd -P)"
work="$(mktemp -d "$parent/dt049.XXXXXXXX")"
evidence="$work/evidence"
mkdir "$evidence"
echo "Evidence: $evidence"
exec > >(tee "$evidence/verification.log") 2>&1
echo "Mode $mode"
uname -srmo
if [[ -r /etc/os-release ]]; then
  grep -E '^(ID|PRETTY_NAME)=' /etc/os-release || true
fi
export PYTHONHASHSEED=42 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
if [[ "$mode" == --current ]]; then
  cd -- "$root"
  py="${DT049_PYTHON:-.venv/bin/python}"
  if [[ ! -f "$py" ]]; then
    echo "Create .venv first or set DT049_PYTHON to its interpreter" >&2
    exit 2
  fi
  "$py" scripts/check_current.py
  exit 0
fi
# Legacy reproduction always uses a separate clone.
if [[ ! -r /etc/os-release ]]; then exit 2; fi
. /etc/os-release
if [[ "$ID" != kali ]]; then
  echo "Historical mode requires Kali" >&2
  exit 2
fi
repo="$work/repo"
git clone --branch full-project https://github.com/tuvyyy/DT049_NguyenNgocTuVy_1150070050_11TMDT_ATBMHTTT.git "$repo"
cd -- "$repo"
git checkout --detach 8f2e35f9bc4b8e1683cc2d7fdb3616ec90567eca
git rev-parse HEAD
git status --short
python3.14 -m venv .venv
export PYTHONHASHSEED=42 PYTHONIOENCODING=utf-8
echo 'Installing the repository lock'
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lock.txt
.venv/bin/python -c 'import sys, torch; print(sys.version); print(torch.__version__)'
.venv/bin/python scripts/download_hai.py
.venv/bin/python scripts/download_hai.py --verify-only
.venv/bin/python -B DT049_replay_GRU_readonly.py --repo .
.venv/bin/python -B -m unittest discover -s tests -p 'test_*.py' -v
.venv/bin/python -B demo/check_product.py
DT049_RUN="$(.venv/bin/python -B demo/create_demo_run.py)"
export DT049_RUN
for mode in samples log result event; do
  ./show "$mode" --run "$DT049_RUN" --detail | tee "$evidence/show_$mode.log"
done
setsid bash demo/run_dashboard.sh >"$evidence/dashboard.log" 2>&1 &
dashboard=$!
trap 'kill -- "-$dashboard" 2>/dev/null || true' EXIT
for attempt in {1..40}; do
  if [[ "$(curl -fsS http://127.0.0.1:8501/_stcore/health 2>/dev/null || true)" == ok ]]; then
    printf 'Streamlit health: HTTP 200, body ok\n'
    exit 0
  fi
  kill -0 "$dashboard" 2>/dev/null || break
  sleep 1
done
printf 'Dashboard health check failed\n' >&2
exit 1
