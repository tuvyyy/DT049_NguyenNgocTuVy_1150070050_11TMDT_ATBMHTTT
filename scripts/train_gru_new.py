from report_paths import *
import train_gru as tr,torch,numpy as np,pandas as pd,yaml,joblib,logging
seed=int(sys.argv[1])
if seed not in (42,43,44):raise ValueError(seed)
H=Path(sys.argv[2]).resolve()
if H.parent!=A or not H.name.startswith('NEW_RUN_gru_'):raise ValueError(H)
W=H
cfg=R/'configs/primary_gru.yaml'; config=yaml.safe_load(cfg.read_text(encoding='utf8'))
torch.set_num_threads(4);torch.set_num_interop_threads(1)
logging.basicConfig(level=logging.INFO)
old=R/f'models/primary/gru_w30_seed{seed}.pt'
assert sha(old)==read(R/'models/primary/gru_metadata.json')['checkpoint_sha256'][old.name]
q=torch.load(old,map_location='cpu',weights_only=True)
print('original',sha(old),list(q),q['epoch'],q['seed'],q['window_size'])
assert 'history' not in q
sc=R/'models/preprocessing/scaler.joblib'
assert sha(sc)==read(R/'results/audit/final_test_execution.json')['scaler_sha256']
s=joblib.load(sc);cols=read(sc.with_name('scaler_metadata.json'))['ordered_feature_names']
expected={x['session']:x['sha256_expected'] for x in csv.DictReader((V/'tables/preprocessing_array_hashes.csv').open(encoding='utf-8-sig')) if x['array']=='features'}
arrays=[]
for name in ('train1','train2','train3'):
 p=W/(name+'.npy')
 if not p.exists():
  chunks=[s.transform(d[cols].to_numpy(np.float64)).astype(np.float32) for d in pd.read_csv(RAW/(name+'.csv.gz'),chunksize=100000)]
  np.save(p,np.ascontiguousarray(np.concatenate(chunks)));del chunks
 print(name,sha(p),expected[name]);assert sha(p)==expected[name]
 arrays.append(np.load(p,mmap_mode='c'))
out=H/f'NEW_RUN_{seed}';out.mkdir()
ck=out/'gru.pt'
res=tr.train_single_run(30,seed,arrays[:2],arrays[2:],config,ck,logging.getLogger('NEW_RUN'),torch.device('cpu'))
table(out/'training_history.csv',res.pop('history'))
save(out/'training.json',dict(run_id=out.name,config_sha256=sha(cfg),checkpoint_sha256=sha(ck),script_sha256=sha(R/'src/train_gru.py'),release_sha256=sha(R/'release.sha256'),result=res))
print('NEW_RUN',seed,res['best_epoch'],res['stop_epoch'],sha(ck))
