$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:PYTHONUTF8 = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
$python = if ($env:DT049_PYTHON) { $env:DT049_PYTHON } else { ".\.venv\Scripts\python.exe" }
& $python scripts/verify_package.py --lock
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $python -m pip check
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $python scripts/download_hai.py --verify-only
exit $LASTEXITCODE
