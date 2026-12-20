"""Execute the four original unittest discovery roots in isolated interpreters."""
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
codes = []
for suite in ('tests','experiments/lstm_w30_h54/tests','experiments/usad_w30/tests','final_verification/tests'):
    print(suite,flush=True)
    codes.append(subprocess.call([sys.executable,'-B','-m','unittest','discover','-s',suite,'-v'], cwd=root))
sys.exit(int(any(codes)))
