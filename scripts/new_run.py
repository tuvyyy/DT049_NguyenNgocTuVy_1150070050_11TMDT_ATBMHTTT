"""Run original models in a new directory, keeping historical files read-only."""
from report_paths import R, A, L, RAW, read, save, git, sha, sys, shutil, subprocess, datetime, Path
import argparse
from verify_package import check

parser=argparse.ArgumentParser()
parser.add_argument('family',choices=('lstm','usad','gru'))
parser.add_argument('--etapr',type=Path)
parser.add_argument('--train',action='store_true',help='Without this option only validate inputs.')
args=parser.parse_args()
check(lock=True)
subprocess.run([sys.executable,'scripts/download_hai.py','--verify-only'],cwd=R,check=True)
out=A/('NEW_RUN_'+args.family+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
u=R/'experiments/usad_w30'
if args.family=='usad':
    import psutil
    if not args.etapr or git(args.etapr,'rev-parse','HEAD')!='af9e7aed35cfd160cbe0d04c8ec4c102502cb677':
        parser.error('Provide pinned --etapr directory')
    sys.path.insert(0,str(args.etapr.resolve()))
    from eTaPR_pkg import etapr
    if hasattr(psutil.Process(),'cpu_affinity'):
        if not set(read(u/'config.json')['cpu_affinity']) <= set(psutil.Process().cpu_affinity()):
            raise RuntimeError('Original USAD requires logical processors 0,2,4,6')
elif args.family=='lstm':
    sys.path.insert(0,str(L))
    import experiment_inputs as inp
    import train_lstm
    cfg=inp.settings()
    inputs=inp.protected_hashes()
    for name in ['train1','train2','train3']:
        assert (RAW/(name+'.csv.gz')).relative_to(R).as_posix() in inputs
else:
    import train_gru

if not args.train:
    print('Ready for NEW_RUN',args.family,'(validation only)')
    sys.exit()
out.mkdir(exist_ok=False)
save(out/'source.json',dict(id=out.name,package=sha(R/'release.sha256'),family=args.family))
print(out.relative_to(R),flush=True)
if args.family=='usad':
    # The original evaluator writes final_verification/tables. Give it a private tree.
    for name in ['src','configs','models/preprocessing','data/source/hai_repo/hai-21.03',
                 'experiments/lstm_w30_h54','experiments/usad_w30','final_verification/tools']:
        shutil.copytree(R/name,out/name,ignore=shutil.ignore_patterns('runs','__pycache__'))
    subprocess.run([sys.executable,'-B','experiments/usad_w30/run_usad.py','--run-id',out.name,
                    '--etapr',str(args.etapr.resolve())],cwd=out,check=True)
elif args.family=='lstm':
    cfg['audited_commit']='NEW_RUN-'+sha(R/'release.sha256')
    inp.configure_runtime(cfg)
    train_lstm.run_all(out,cfg,inputs,False)
    assert inputs==inp.protected_hashes()
else:
    for seed in (42,43,44):
        subprocess.run([sys.executable,'-B','scripts/train_gru_new.py',str(seed),str(out)],cwd=R,check=True)
print('Finished',out.name)
