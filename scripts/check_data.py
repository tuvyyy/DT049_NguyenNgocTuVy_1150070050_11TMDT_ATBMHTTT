from report_paths import *
import numpy as np,pandas as pd,joblib
from sklearn.preprocessing import StandardScaler
meta=read(R/'models/preprocessing/scaler_metadata.json');cols=meta['ordered_feature_names']
frozen=joblib.load(R/'models/preprocessing/scaler.joblib')
dev=StandardScaler();dates={};sess=[];over=[];pairs=[]
labels=['attack','attack_P1','attack_P2','attack_P3']
for name in ['train1','train2','train3']+[f'test{i}' for i in range(1,6)]:
 p=RAW/(name+'.csv.gz');digest=sha(p)
 assert digest+'  '+p.relative_to(R).as_posix() in (R/'results/audit/hai_21_03_sha256.txt').read_text()
 parts=[];tt=[];ys=[];miss=nan=inf=0;ok=True
 for df in pd.read_csv(p,chunksize=50000,float_precision='round_trip'):
  ok &= list(df.columns)==['time',*cols,*labels]
  x=df[cols].to_numpy('float64')
  miss+=df.isna().sum().sum();nan+=np.isnan(x).sum();inf+=np.isinf(x).sum()
  tt.append(df.time.to_numpy('datetime64[s]'));ys.append(df[labels].to_numpy('int8'))
  parts.append(x)
  if name in ['train1','train2']:dev.partial_fit(x)
 t=np.concatenate(tt);y=np.concatenate(ys);x=np.concatenate(parts);del parts
 n=len(t);delta=np.diff(t).astype(int);e=int((np.diff(np.r_[0,y[:,0]])>0).sum())
 sess.append(dict(session=name,sha256=digest,rows=n,start=t[0],end=t[-1],schema79=ok,missing=miss,nan=nan,inf=inf,duplicate_timestamp=n-len(np.unique(t)),gap=(delta>1).sum(),reverse=(delta<0).sum(),constant=(np.ptp(x,axis=0)==0).sum(),stride1=n-30,stride5=len(range(30,n,5)),attack_rows=y[:,0].sum(),events=e))
 print(sess[-1],flush=True)
 assert ok and not (miss+nan+inf) and np.all(delta==1)
 if name.startswith('train'):
  dates[name]=t;np.save(W/(name+'_raw.npy'),x)
 else:
  dup=np.zeros(n,bool)
  for a,v in dates.items():
   same,i,j=np.intersect1d(t,v,return_indices=True)
   ref=np.load(W/(a+'_raw.npy'),mmap_mode='r')
   hit=(x[i]==ref[j]).all(axis=1);dup[i[hit]]=True
   pairs.append(dict(train=a,test=name,shared_time=len(same),equal79=hit.sum(),first=same[0] if len(i) else '',last=same[-1] if len(i) else ''))
  keep=~np.lib.stride_tricks.sliding_window_view(dup,31).any(axis=1)
  assert not y[30:,0][~keep].any()
  np.savez(W/(name+'_audit.npz'),keep=keep,y=y[30:],t=t[30:])
  over.append(dict(session=name,targets=n-30,events=e,duplicate_rows=dup.sum(),duplicate_targets=dup[30:].sum(),excluded=(~keep).sum(),retained=keep.sum(),segments=(np.diff(np.r_[0,keep])==1).sum()))
 if name.startswith('test') or name=='train3':
  z=np.concatenate([frozen.transform(part[cols].to_numpy(np.float64)).astype(np.float32) for part in pd.read_csv(p,chunksize=100000)])
  np.save(W/('train3.npy' if name=='train3' else name+'_z.npy'),z)
  del z
 del x
table(T/'sessions.csv',sess);table(T/'pairs.csv',pairs)
over.append(dict(session='Tổng',**{k:sum(r[k] for r in over) for k in list(over[0])[1:]}))
table(A/'overlap.csv',over);print(over[-1])
small=dev.var_<1e-12
print('near constant',small.sum(),dev.n_samples_seen_)
out=[]
for k,raw,stored in [('mean',dev.mean_,frozen.mean_),('var',np.where(small,0,dev.var_),frozen.var_),('scale',np.where(small,1,dev.scale_),frozen.scale_)]:
 print(k,np.max(abs(raw-stored)),np.allclose(raw,stored,rtol=1e-10,atol=1e-10))
 for i,c in enumerate(cols):out.append(dict(feature=c,near=small[i],stat=k,train12=raw[i],frozen=stored[i],delta=raw[i]-stored[i]))
table(T/'scaler.csv',out)
assert small.sum()==22
assert [int(over[-1][k]) for k in ('targets','events','duplicate_rows','duplicate_targets','retained')]==[401855,50,43202,43172,358653]
assert all(np.isclose(r['train12'],r['frozen'],atol=1e-10,rtol=1e-10) for r in out)
