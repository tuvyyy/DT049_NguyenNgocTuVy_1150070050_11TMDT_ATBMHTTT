"""Run the legacy unmodified unit suite from an isolated archive of audited HEAD."""
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[1]
with tempfile.TemporaryDirectory(prefix="dt049-lstm-legacy-tests-") as directory:
    stage = Path(directory)
    archive = stage / "head.tar"
    subprocess.run(["git", "archive", "--format=tar", "-o", str(archive), "HEAD"], cwd=root, check=True)
    with tarfile.open(archive) as stream:
        stream.extractall(stage, filter="data")
    argv = [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"]
    result = subprocess.run(argv, cwd=stage, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    sys.exit(result.returncode)

