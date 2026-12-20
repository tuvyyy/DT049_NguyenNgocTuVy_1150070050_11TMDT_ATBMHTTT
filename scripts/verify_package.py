"""Check the source distribution before loading trusted serialized models."""
import argparse
import csv
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
from check_links import scan, ROOT

def digest(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def require(ok, path):
    if not ok:
        raise ValueError(str(path))

def check(lock=False):
    pairs=(ROOT/'release.sha256').read_text(encoding='utf8').splitlines()
    actual={p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file() and
            not set(p.relative_to(ROOT).parts)&{'.git','.venv','node_modules','build','__pycache__'}}
    expected=set()
    for line in pairs:
        value,name=line.split('  ',1)
        require(name in actual and digest(ROOT/name)==value,name)
        expected.add(name)
    require(len({n.casefold() for n in expected})==len(pairs),'filename collision')
    print('SHA-256 and case OK',len(expected))
    with (ROOT/'docs/report/asset_manifest.csv').open(encoding='utf-8-sig',newline='') as f:
        assets=list(csv.DictReader(f))
    for row in assets:
        name=row['repository_path']
        require(name in expected and digest(ROOT/name)==row['sha256'],name)
        require(row['generation_script'] in expected,row['generation_script'])
    print('Assets OK',len(assets))
    usad=ROOT/'experiments/usad_w30'
    u=usad/'runs/dt049-final-01'
    data=json.loads((u/'provenance.json').read_text())
    for file,key in [(usad/'usad.py','usad'),(usad/'config.json','base_config'),
                     (usad/'archive/run_usad_cf92b66.py.txt','runner'),(u/'frozen_config.json','frozen_config')]:
        require(digest(file)==data[key+'_sha256'],file.name)
    with (u/'file_inventory.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            require(digest(u/row['path'])==row['sha256'],row['path'])
    lstm=ROOT/'experiments/lstm_w30_h54'
    frozen=json.loads((lstm/'thresholds/frozen.json').read_text())
    require(digest(lstm/'config/lstm_config.yaml')==frozen['config_sha256'],'LSTM config')
    for record in frozen['seeds']:
        seed=record['seed']
        require(digest(lstm/f'checkpoints/lstm_seed{seed}.pt')==record['checkpoint_sha256'],seed)
        require(digest(lstm/record['score_path'])==record['score_sha256'],seed)
    for n in expected:
        if n.endswith(('.md','.py','.sh','.ps1','.csv','.cjs','.json','.yaml','.txt','.log','.svg')):
            body=(ROOT/n).read_text(encoding='utf-8-sig')
            require(chr(65533) not in body,n)
    print('UTF-8 OK')
    gru=ROOT/'models/primary'
    refs=json.loads((gru/'gru_metadata.json').read_text(encoding='utf-8-sig'))['checkpoint_sha256']
    for seed in (42,43,44):
        model=gru/f'gru_w30_seed{seed}.pt'
        require(digest(model)==refs[model.name],model.name)
        folder=u/f'seed{seed}'
        frozen_usad=json.loads((folder/'threshold.json').read_text())
        require(digest(folder/'checkpoint.pt')==frozen_usad['checkpoint_sha256'],seed)
    print('Nine benchmark checkpoints OK')
    print('USAD inventory, LSTM checkpoints and calibration OK')
    links=list(scan())
    require(not any(r['issue'] for r in links),'Run scripts/check_links.py')
    print('Internal links OK',len(links))
    if lock:
        lines=(ROOT/'requirements-lock.txt').read_text().splitlines()
        for line in lines:
            pkg,pin=line.split('==')
            require(metadata.version(pkg)==pin,pkg)
        print('Exact package versions OK',len(lines))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--lock',action='store_true')
    check(parser.parse_args().lock)
