"""Explain archived GRU and LSTM RMSE through squared feature residuals."""
import numpy as np
import pandas as pd
import torch
from matplotlib import dates as mdates
from matplotlib import pyplot as plt

from common import EVIDENCE, FIG, TABLE, csv_write, read, write
from experiment_inputs import load_scaler, read_session
from measure_cpu import model_info
from score_analysis import archives, save_fig


def predict(model, array, low, high):
    dims = array.shape[1]
    # Replay the original 512-item batches enclosing the requested interval.
    first, last = (low-30)//512*512+30, min(len(array), ((high-30)//512+1)*512+30)
    tensor = torch.from_numpy(array)
    source = tensor.unfold(0,30,1).transpose(-1,-2)
    result = []
    with torch.inference_mode():
        for start in range(first,last,512):
            result.append(model(source[start-30:min(start+512,last)-30].contiguous()).cpu().numpy())
    stacked = np.concatenate(result,axis=0)
    if stacked.shape != (last-first,dims):
        raise ValueError("Unexpected hourly curve tensor dimensions")
    return stacked[low-first:high-first+1]


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    scaler,columns=load_scaler()
    scores,_,axes,cutoffs=archives()
    cases=read(EVIDENCE / "representative_event_ids.json")
    chosen=list(dict.fromkeys(dict(cases["cases"])[item] for item in ("all_detected","all_missed","high_delay","near_threshold")
                              if item in dict(cases["cases"])))
    all_events=pd.read_csv(TABLE/"events_50_long.csv",parse_dates=["start","end"])
    reference=all_events[(all_events.model_id=="gru_seed42") & all_events.event_id.isin(chosen)]
    rows,timelines=[],{}
    for model_id in ("gru_seed42","lstm_seed42"):
        model,_=model_info(model_id)
        for row in reference.itertuples():
            if row.session not in timelines:
                timelines[row.session]=read_session(row.session,scaler,columns,test=True)
            array,ts,ys,_=timelines[row.session]
            start,end=np.searchsorted(ts,[row.start.to_datetime64(),row.end.to_datetime64()])
            actual=array[start:end+1]
            guesses=predict(model,array,start,end)
            residual=actual.astype(np.float64)-guesses.astype(np.float64)
            squares=np.square(residual)
            reference_rmse=scores[model_id,row.session][start-30:end-29]
            rmse=np.sqrt(squares.mean(axis=1))
            deviation=float(np.max(np.abs(rmse-reference_rmse)))
            if not np.allclose(rmse,reference_rmse,atol=2e-5,rtol=1e-5):
                raise ValueError(f"Prediction scores differ from frozen archive for {row.event_id}/{model_id}: {deviation}")
            per_feature = squares.sum(axis=0)
            total = per_feature.sum()
            share = np.divide(squares,squares.sum(axis=1,keepdims=True),out=np.zeros_like(squares),
                              where=squares.sum(axis=1,keepdims=True)>0)
            ranks=np.argsort(-per_feature,kind="stable")
            for rank,c in enumerate(ranks,1):
                rows.append(dict(model_id=model_id,event_id=row.event_id,session=row.session,rank=rank,feature=columns[c],
                                 sum_squared_error=per_feature[c],share_total_squared_error=per_feature[c]/total if total else 0,
                                 mean_per_second_share=share[:,c].mean(),mean_actual_z=np.mean(actual[:,c]),
                                 mean_predicted_z=np.mean(guesses[:,c]),archive_rmse_max_abs_delta=deviation))
            stamp = ts[start:end+1]
            e=pd.DataFrame({"timestamp":stamp})
            for c in ranks[:8]:
                e[f"{columns[c]}_actual_z"]=actual[:,c]
                e[f"{columns[c]}_predicted_z"]=guesses[:,c]
                e[f"{columns[c]}_squared_error_share"]=share[:,c]
            e.to_csv(TABLE/f"residual_trace_{model_id}_{row.event_id}.csv",index=False,encoding="utf-8-sig")
            fig,axs=plt.subplots(2,1,figsize=(8.5,5.6),gridspec_kw={"height_ratios":[1.4,1]})
            rank=ranks[:8]
            x0,x1=mdates.date2num(stamp[[0,-1]])
            im=axs[0].imshow(np.abs(residual[:,rank]).T,aspect="auto",interpolation="nearest",cmap="magma",
                             extent=[x0,x1,len(rank)-.5,-.5])
            axs[0].set(yticks=range(len(rank)),yticklabels=[columns[c] for c in rank])
            axs[0].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
            fig.colorbar(im,ax=axs[0],label="Absolute residual (z)",shrink=.75)
            top=rank[0]
            axs[1].plot(stamp,actual[:,top],lw=1.2,label="Observed")
            axs[1].plot(stamp,guesses[:,top],lw=1,label="Predicted")
            axs[1].set(ylabel=f"{columns[top]} (z)")
            axs[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
            axs[1].legend(frameon=False)
            fig.suptitle(f"{model_id} | {row.event_id} | largest squared residuals")
            save_fig(fig,f"residual_{model_id}_{row.event_id}")
    csv_write("event_signal_contributions",rows)
    normal=pd.read_csv(TABLE/"normal_alarm_events.csv",parse_dates=["start_time","end_time"])
    g=normal[normal.model_id=="gru_seed42"].sort_values(["duration_seconds","session","start_time"],ascending=[False,True,True])
    g.head(10).to_csv(TABLE/"gru42_longest_normal_alarms.csv",index=False,encoding="utf-8-sig")
    baseline=g.iloc[0]
    ts, ys=axes[baseline.session]
    start,end=baseline.start_time.to_datetime64(),baseline.end_time.to_datetime64()
    t=ts[30:]
    context=(t>=start-np.timedelta64(30,"s"))&(t<=end+np.timedelta64(30,"s"))
    fig,ax=plt.subplots(figsize=(8.2,3.9))
    ax.plot(t[context],scores["gru_seed42",baseline.session][context],color="#176A93",label="GRU seed 42")
    ax.axhline(cutoffs["gru_seed42"],ls="--",c="#BC3E29",label="Frozen threshold")
    ax.axvspan(start,end,color="#A7C6D4",alpha=.45,label="Normal false alarm run")
    actual_alarm=ys[0][30:][context].astype(bool)
    if actual_alarm.any():
        ax.fill_between(t[context],0,1,where=actual_alarm,transform=ax.get_xaxis_transform(),color="#F9BC68",
                        alpha=.4,label="Ground-truth attack")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    ax.set(ylabel="RMSE",title=f"{baseline.session} | longest GRU seed 42 alarm during normal labels")
    ax.legend(frameon=False,fontsize=8)
    save_fig(fig,"normal_alarm_gru42")
    write(EVIDENCE/"residual_method.json",dict(cases=chosen,models=["gru_seed42","lstm_seed42"],snapshot_dtype="float32",
                                               residual_accumulation_dtype="float64",comparison="match archived RMSE",
                                               note="Observed squared error contribution on standardized features."))


if __name__=="__main__":
    main()
