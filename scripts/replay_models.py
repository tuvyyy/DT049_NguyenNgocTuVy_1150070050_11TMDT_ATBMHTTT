from report_paths import *
import psutil,statistics,threading
cores=[0,2,4,6]
proc=psutil.Process()
if hasattr(proc,'cpu_affinity'):
 allowed=proc.cpu_affinity()
 cores=cores if set(cores)<=set(allowed) else allowed[:4]
 proc.cpu_affinity(cores)
os.environ.update(OMP_WAIT_POLICY='PASSIVE',KMP_BLOCKTIME='0',PYTHONHASHSEED='42')
if len(sys.argv)==1:
 rows=[];summary=[]
 for seed in (42,43,44):
  families=['gru','lstm','usad'];i=seed-42
  for family in families[i:]+families[:i]:
   key=f'{family}_seed{seed}'
   status=run('cpu_'+key,[sys.executable,'-u',__file__,family,str(seed)])
   if status:print('FAILED',key);continue
   rec=read(A/f'logs/cpu_{key}.json');rows+=rec;table(T/'cpu_trials.csv',rows)
   med={k:statistics.median(x[k] for x in rec) for k in ['seconds','targets_s','single_ms','rss_peak_MiB','rss_gain_MiB']}
   summary.append(dict(model_id=key,reps=len(rec),batch=512,threads=4,interop=1,targets=401855,**med,max_abs_error=max(x['max_abs_error'] for x in rec),alarm_differences=max(x['alarm_differences'] for x in rec),sha256=rec[0]['sha256']))
   table(A/'cpu.csv',summary)
 assert len(summary)==9 and not any(r['alarm_differences'] for r in rows)
 sys.exit()
import numpy as np,torch
sys.path[:0]=[str(R/'experiments/lstm_w30_h54'),str(R/'experiments/usad_w30')]
from gru_model import OneStepGRU
from lstm_model import OneStepLSTM
from usad import USAD
torch.set_num_threads(4);torch.set_num_interop_threads(1)
family,seed=sys.argv[1:];key=family+'_seed'+seed
path={'gru':R/f'models/primary/gru_w30_seed{seed}.pt','lstm':L/f'checkpoints/lstm_seed{seed}.pt','usad':U/f'seed{seed}/checkpoint.pt'}[family]
m={'gru':OneStepGRU,'lstm':OneStepLSTM,'usad':lambda:USAD(2370,[96,48],16)}[family]()
ck=torch.load(path,map_location='cpu',weights_only=True);m.load_state_dict(ck['model_state_dict']);m.eval()
q=next(float(row['reported']) for row in csv.DictReader((REF/'tables/thresholds.csv').open(encoding='utf-8-sig')) if row['model_id']==key)
xs=[];refs=[]
for j in range(1,6):
 n='test'+str(j)
 xs.append(torch.from_numpy(np.load(W/f'{n}_z.npy')))
 if family=='gru':ref=np.load(F/'audit_final/evidence/test_scores.npz')[n+'_'+key]
 if family=='lstm':ref=np.load(L/f'predictions/seed{seed}/{n}.npz')['rmse']
 if family=='usad':ref=np.load(U/f'seed{seed}/{n}.npz')['reconstruction_score']
 refs.append(ref)
ref=np.concatenate(refs)
@torch.inference_mode()
def batch(x,b):
 windows=x.unfold(0,31,1).transpose(1,2)
 res=[]
 for piece in windows.split(b):
  if family=='usad':
   values=m.score(piece[:,1:,:].contiguous().flatten(1),.5,.5)
  else:
   yh=m(piece[:,:-1,:].contiguous())
   values=(yh.double()-piece[:,-1,:].double()).square().mean(1).sqrt().float()
  res.append(values.numpy())
 return np.concatenate(res)
single=[xs[0][i-30:i+1] for i in np.linspace(30,len(xs[0])-1,128,dtype=int)]
batch(xs[0][:542],512)
for v in single[:8]:batch(v,1)
def rss():return proc.memory_info().rss/2**20
def monitor():
 while not stop.wait(.005):mem.append(rss())
rows=[]
for trial in range(1,4 if os.getenv("DT049_TIMING")=="1" else 2):
 mem=[rss()];stop=threading.Event();thr=threading.Thread(target=monitor);thr.start()
 t=time.perf_counter();scores=np.concatenate([batch(x,512) for x in xs]);elapsed=time.perf_counter()-t
 t=time.perf_counter()
 for v in single:batch(v,1)
 latency=(time.perf_counter()-t)*1000/128
 mem.append(rss());stop.set();thr.join()
 assert len(scores)==len(ref)==401855 and np.isfinite(scores).all()
 row=dict(model_id=key,trial=trial,threads=torch.get_num_threads(),interop=torch.get_num_interop_threads(),affinity=str(proc.cpu_affinity() if hasattr(proc,"cpu_affinity") else None),batch=512,targets=len(scores),seconds=elapsed,targets_s=len(scores)/elapsed,single_ms=latency,rss_peak_MiB=max(mem),rss_gain_MiB=max(mem)-mem[0],sha256=sha(path),max_abs_error=float(abs(scores-ref).max()),alarm_differences=int(((scores>q)!=(ref>q)).sum()))
 rows.append(row);print(row,flush=True)
save(A/f'logs/cpu_{key}.json',rows)
