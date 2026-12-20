"""Verify the local source tree without switching revisions or writing model weights."""
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
PY=[sys.executable,'-B']


def run(*args):
    print('Running',*args,flush=True)
    subprocess.run([*PY,*args],check=True)


def health(app):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    proc=subprocess.Popen([*PY,'-m','streamlit','run',app,'--server.address','127.0.0.1',
                           '--server.port',str(port),'--server.headless','true',
                           '--browser.gatherUsageStats','false'])
    try:
        for _ in range(100):
            if proc.poll() is not None:
                raise RuntimeError('Server exited early')
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/_stcore/health',timeout=2) as res:
                    if res.status==200 and res.read().strip()==b'ok':
                        print(app,'HTTP 200 ok',flush=True)
                        return
            except OSError:
                pass
            time.sleep(.3)
        raise RuntimeError('Health check timed out')
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__=='__main__':
    print(platform.system(),platform.release(),sys.version,flush=True)
    if (ROOT/'.git').exists():
        print('Git HEAD',subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),flush=True)
        print('Pending changes (including untracked files):',flush=True)
        subprocess.run(['git','status','--short'],check=True)
    else:
        print('Snapshot without Git HEAD. Base commit cf92b66d26ba5b52a7c2aa5280e7c4f05e5fc76d',flush=True)
    print('release.sha256 digest',hashlib.sha256(Path('release.sha256').read_bytes()).hexdigest(),flush=True)
    run('scripts/verify_package.py','--lock')
    run('-m','pip','check')
    run('scripts/download_hai.py','--verify-only')
    run('scripts/tests.py')
    run('DT049_replay_GRU_readonly.py','--repo','.')
    run('final_verification/tools/replay_cli_check.py')
    cases=json.loads(Path('final_verification/evidence/replay_cli_status.json').read_text(encoding='utf-8-sig'))
    expected={'matching','different_metric','invalid_csv','missing_csv','missing_config','missing_checkpoint'}
    if len(cases)!=6 or {r['case'] for r in cases}!=expected or not all(r['matched_expected_status'] for r in cases):
        raise RuntimeError('Replay CLI mismatch')
    print('6/6 replay CLI PASS',flush=True)
    run('demo/check_product.py')
    for app in ('demo/app.py','demo/report.py'):
        health(app)
    run('scripts/verify_package.py','--lock')
    print('Current verification PASS',platform.system(),flush=True)
