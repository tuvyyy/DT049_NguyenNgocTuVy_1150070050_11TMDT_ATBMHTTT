"""Replay GRU42 on real input and export local, inspectable 30 x 79 examples."""
from report_paths import R, A, REF, L, sys, read
import torch
import numpy as np
import pandas as pd
sys.path.insert(0, str(L))
from experiment_inputs import load_scaler, read_session
from gru_model import OneStepGRU

torch.set_num_threads(4)
model = OneStepGRU()
model.load_state_dict(torch.load(R/'models/primary/gru_w30_seed42.pt',
                                map_location='cpu', weights_only=True)['model_state_dict'])
model.eval()
scaler, names = load_scaler()
cut = read(R/'results/audit/final_test_execution.json')['frozen_primary_thresholds']['gru_seed42']
events = pd.read_csv(REF/'tables/events.csv').query("scenario=='full' and model_id=='gru_seed42'")
out = A/'cases'
out.mkdir(exist_ok=True)
summary = []
with np.load(R/'audit_final/evidence/test_scores.npz') as data, torch.inference_mode():
    for session, event_id in [('test1','test1_atk_02'), ('test2','test2_atk_09')]:
        features, times, labels, _ = read_session(session, scaler, names, test=True)
        scores = data[session+'_gru_seed42']
        event = events[events.event_id==event_id].iloc[0]
        inside = (times[30:] >= np.datetime64(event.start)) & (times[30:] <= np.datetime64(event.end))
        hit = inside & (scores > cut)
        assert bool(hit.any()) == event.detected
        cases = [('hit', np.flatnonzero(hit)[0])] if hit.any() else [('miss', np.argmax(np.where(inside,scores,-1)))]
        if session=='test1':
            cases.append(('false_alarm', np.flatnonzero((scores>cut) & (labels[0][30:]==0))[0]))
        for kind, i in cases:
            t = i+30
            first = i//512*512
            batch = torch.from_numpy(features[first:first+512+30]).unfold(0,31,1).transpose(1,2)
            yhat = model(batch[:,:-1].contiguous())[i-first].numpy()
            err = features[t].astype(float)-yhat
            rmse = np.sqrt(np.mean(err**2))
            assert np.isclose(rmse,scores[i],rtol=1e-5,atol=1e-6) and (rmse>cut)==(kind!='miss')
            df = pd.DataFrame(features[i:t], columns=names, index=times[i:t])
            assert df.shape==(30,79)
            df.to_csv(out/(kind+'_window.csv'),index_label='time')
            detail = pd.DataFrame(dict(signal=names,prediction=yhat,actual=features[t],error=err))
            detail.to_csv(out/(kind+'_signals.csv'),index=False)
            summary.append(dict(case=kind,session=session,event=event_id if kind!='false_alarm' else 'normal',
                                time=times[t],attack=int(labels[0][t]),rmse=rmse,q999=cut,alarm=bool(rmse>cut)))
print('HAI 21.03 | 30 x 79 | GRU seed 42 | standardized')
print(', '.join(names))
print(pd.DataFrame(summary).to_string(index=False))
pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
print('See build/cases for all windows and predicted values.')
