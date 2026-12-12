"""Export checked source summaries and Word-ready figures from real DT049 data."""
from pathlib import Path
import shutil

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

from common import AUDIT, EVIDENCE, FIG, LSTM, RAW, ROOT, SEEDS, TABLE, csv_write, digest, write
from score_analysis import save_fig

COLORS = ["#166884","#6D4599","#BF542C","#4B7D54"]
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":10})


def chart(x, y, title, ylabel, name):
    fig, ax = plt.subplots(figsize=(7.4,3.8))
    ax.bar(x,y,color=COLORS[0],width=.64)
    ax.bar_label(ax.containers[-1], labels=[f"{v:,}" for v in y], padding=3, fontsize=9)
    ax.margins(y=.17)
    ax.set(ylabel=ylabel,title=title)
    ax.grid(axis="y",alpha=.22)
    ax.set_axisbelow(True)
    save_fig(fig,name)


def diagram(name,title,blocks,footer):
    fig, ax = plt.subplots(figsize=(9,2.55))
    ax.set(xlim=(0,1),ylim=(0,1),title=title)
    ax.axis("off")
    width=.88/len(blocks)
    step=.98/len(blocks)
    for i, block in enumerate(blocks):
        x=.01+i*step
        box=FancyBboxPatch((x,.31),width,.38,boxstyle="round,pad=0.008,rounding_size=0.02",
                           fc="#EAF3F5",ec="#176A93",lw=1.2)
        ax.add_patch(box)
        ax.text(x+width/2,.50,block,ha="center",va="center",fontsize=9)
        if i < len(blocks)-1:
            ax.annotate("",xy=(x+step-.006,.50),xytext=(x+width+.008,.50),
                        arrowprops={"arrowstyle":"->","color":"#176A93"})
    ax.text(.5,.18,footer,ha="center",va="center",fontsize=9,color="#444")
    save_fig(fig,name)


def data():
    for src, name in [
        ("dataset_sessions","dataset_sessions"),("dataset_events","dataset_events"),("preprocessing","preprocessing_counts"),
        ("preprocessing_array_hashes","preprocessing_array_hashes"),("scaler_feature_checks","scaler_feature_checks"),
        ("session_features","session_feature_ranges"),("input_checksums","dataset_sha256")]:
        shutil.copyfile(AUDIT / f"tables/{src}.csv",TABLE / f"{name}.csv")
    sessions = pd.read_csv(TABLE / "dataset_sessions.csv")
    events = pd.read_csv(TABLE / "dataset_events.csv")
    prep = pd.read_csv(TABLE / "preprocessing_counts.csv").set_index("session")
    quality = sessions.join(prep[["rows_after","rows_imputed","rows_dropped","rows_inserted","constant_features_after","nan_after","inf_after"]],on="session")
    scaler_table = pd.read_csv(TABLE / "scaler_feature_checks.csv")
    quality["near_zero_nonconstant_on_train12_fit"] = int(((scaler_table.empirical_train12_variance < 1e-12) & (scaler_table.empirical_train12_variance > 0)).sum())
    quality.to_csv(TABLE / "dataset_before_after.csv",index=False,encoding="utf-8-sig")
    tests = sessions[sessions.session.str.startswith("test")]
    split_rows = [int(sessions.iloc[:2].rows.sum()),int(sessions.iloc[2].rows),int(tests.rows.sum())]
    chart(["Train1 + Train2","Train3 validation","Test1–5"],split_rows,"HAI 21.03 | data by split","Raw rows","data_01_split")
    chart(sessions.session,sessions.rows,"HAI 21.03 | source rows by session","Raw rows","data_02_sessions")
    fig,ax=plt.subplots(figsize=(7.4,3.8))
    ax.bar(tests.session,tests.normal_label_rows,label="Normal",color=COLORS[0])
    ax.bar(tests.session,tests.attack_label_rows,bottom=tests.normal_label_rows,label="Attack",color=COLORS[1])
    for i,r in enumerate(tests.itertuples()):
        ax.text(i,r.rows+1900,f"{r.attack_rate:.2%}",ha="center",fontsize=9)
    ax.margins(y=.16)
    ax.set(title="HAI 21.03 | Normal and attack rows in test recordings",ylabel="Rows")
    ax.legend(frameon=False)
    save_fig(fig,"data_03_labels")
    chart(tests.session,tests.attack_events,"HAI 21.03 | attack events by session","Labeled events","data_04_events")
    fig,ax=plt.subplots(figsize=(7.4,3.8))
    ax.hist(events.duration_seconds,bins=np.arange(0,461,30),color=COLORS[0],edgecolor="white")
    ax.axvline(events.duration_seconds.median(),color=COLORS[2],ls="--",label=f"Median {events.duration_seconds.median():.1f} s")
    ax.set(xlabel="Inclusive event duration (s)",ylabel="Events",title="HAI 21.03 | 50 labeled attack durations")
    ax.legend(frameon=False)
    save_fig(fig,"data_05_event_lengths")

    dynamic = scaler_table[~scaler_table.exact_constant_train1_to_train3].feature.tolist()
    signal_cols = [sorted(c for c in dynamic if c.startswith(p+"_"))[0] for p in ("P1","P2","P3")]
    selected = sorted(dynamic)[::max(1,len(dynamic)//9)][:9]
    region_event = events.sort_values("event_id").iloc[0]
    i, j = int(region_event.orig_start_idx), int(region_event.orig_end_idx)
    test = pd.read_csv(RAW / "test1.csv.gz",usecols=["time","attack",*signal_cols],nrows=j+121,
                       parse_dates=["time"]).iloc[i-120:j+121]
    fig,axs=plt.subplots(3,1,figsize=(8.2,5.4),sharex=True)
    for ax, col in zip(axs,signal_cols):
        ax.plot(test.time,test[col],color=COLORS[0],lw=.9)
        ax.axvspan(pd.Timestamp(region_event.orig_start),pd.Timestamp(region_event.orig_end),color="#F9BC68",alpha=.28)
        ax.set_ylabel(col)
    axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    fig.suptitle(f"{region_event.event_id} | source signals, 120 s context; attack shaded")
    save_fig(fig,"data_06_normal_attack_signals")

    train = pd.read_csv(RAW / "train1.csv.gz",usecols=list(set(selected+signal_cols)))
    sampled = train.iloc[::10]
    scaler = scaler_table.set_index("feature")
    fig,axs=plt.subplots(3,2,figsize=(8.2,6.3))
    for i,c in enumerate(signal_cols):
        raw=sampled[c]
        z=(raw-scaler.loc[c,"scaler_mean"])/scaler.loc[c,"scaler_scale"]
        for j,(x,label) in enumerate(((raw,"raw value"),(z,"standardized z"))):
            ax=axs[i,j]
            ax.hist(x,bins=40,color=COLORS[j],alpha=.9)
            ax.set(xlabel=f"{c} | {label}",ylabel="Rows")
    fig.suptitle("Train1 | before and after the frozen Train1+Train2 StandardScaler")
    save_fig(fig,"data_07_scaler_distributions")
    fig, ax=plt.subplots(figsize=(7.5,6.5))
    img = ax.imshow(sampled[selected].corr().to_numpy(),vmin=-1,vmax=1,cmap="RdBu_r")
    ax.set(xticks=range(len(selected)),xticklabels=selected,yticks=range(len(selected)),yticklabels=selected,
           title="Train1 | Pearson correlation of selected dynamic features")
    ax.tick_params(axis="x",rotation=60)
    fig.colorbar(img,ax=ax,shrink=.78,label="Pearson r")
    save_fig(fig,"data_08_correlation")
    diagram("data_09_preprocessing","HAI 21.03 | preprocessing",[
        "Read source CSV\nValidate timeline","Separate time,\nlabels and features","Fit StandardScaler\nTrain1 + Train2",
        "Transform 79 features\nRepeat by session","Build W=30 windows\nwithin each session"],
        "Rows are preserved. Missing cells, non-finite values and timestamp gaps were checked.")
    diagram("data_10_sliding_w30","W=30 | one-step forecasting",[
        "First input\nx[t−30]","⋯","Last input\nx[t−1]","Predict at t\nx̂[t]","Compare with\nobserved x[t]"],
        "Inputs contain 30 rows. For each file, the first shared target is at zero-based row 30.")
    diagram("architecture_gru_lstm","GRU and LSTM | one-step predictors",[
        "Input\n30 × 79","GRU hidden 64\nLSTM hidden 54","Last hidden state\n64 or 54","Linear layer\n79 outputs",
        "RMSE across\n79 features"],
        "GRU 32,975 parameters. LSTM 33,505 parameters. Both use one recurrent layer.")
    write(EVIDENCE / "figure_source_rules.json",dict(
        time_figure=dict(features=signal_cols,session="test1",event=region_event.event_id,
                         start=str(test.time.iloc[0]),end=str(test.time.iloc[-1]),
                         units="Source CSV values; engineering units were not assigned by this audit.",
                         rule="First lexicographical feature of each process among nonconstant development features."),
        distributions=dict(session="train1",sample_stride=10,scaler_fit_sessions=["train1","train2"],features=signal_cols),
        correlation=dict(session="train1",sample_stride=10,features=selected,
                         rule="Evenly spaced entries in lexicographically sorted dynamic features."),dpi=300))


def training():
    gru=pd.read_csv(AUDIT / "tables/training_checkpoints.csv",float_precision="round_trip").set_index("seed")
    lstm=pd.read_csv(LSTM / "tables/training_summary.csv",float_precision="round_trip").set_index("seed")
    thresholds=pd.read_csv(TABLE / "threshold_verification.csv",float_precision="round_trip").set_index("model_id")
    rows=[]
    fig_h,axs=plt.subplots(1,2,figsize=(8.1,4))
    fig_c,cal_axes=plt.subplots(2,3,figsize=(9,5))
    for i,seed in enumerate(SEEDS):
        gh=gru.loc[seed]
        lh=lstm.loc[seed]
        path_gru=ROOT / str(gh.checkpoint).replace("\\","/")
        path_lstm=LSTM / lh.checkpoint
        h=pd.read_csv(LSTM / f"history/seed{seed}_history.csv",float_precision="round_trip")
        best=h[h.epoch==lh.best_epoch].iloc[0]
        if int(h.epoch.max()) != lh.stop_epoch or best.val_mean_rmse_s5 != lh.best_val_rmse_s5:
            raise ValueError(f"History summary mismatch LSTM {seed}")
        axs[0].plot(h.epoch,h.train_mse,label=f"Seed {seed}")
        axs[1].plot(h.epoch,h.val_mean_rmse_s5,label=f"Seed {seed}")
        axs[1].scatter([best.epoch],[best.val_mean_rmse_s5],s=21)
        for family,rec,path,best_epoch,stop_epoch,duration,val,history,mse in [
            ("gru",gh,path_gru,gh.selected_epoch,gh.stop_epoch,gh.run_total_duration_sec,gh.checkpoint_best_val_rmse_stride5,
             "historical plot and checkpoint; numeric epochs unavailable",np.nan),
            ("lstm",lh,path_lstm,lh.best_epoch,lh.stop_epoch,lh.run_seconds,lh.best_val_rmse_s5,
             f"experiments/lstm_w30_h54/history/seed{seed}_history.csv",best.train_mse)]:
            model=f"{family}_seed{seed}"
            rows.append(dict(model_id=model,best_epoch=int(best_epoch),stop_epoch=int(stop_epoch),
                             early_stopping=rec.stop_reason,reported_run_seconds=duration,
                             best_train_mse=mse,best_validation_mean_rmse_stride5=val,
                             threshold=thresholds.loc[model,"threshold_frozen"],checkpoint=path.relative_to(ROOT).as_posix(),
                             checkpoint_sha256=digest(path),history=history))
            if family=="gru":
                with np.load(EVIDENCE / f"{model}_train3_calibration.npz") as source:
                    v=source["scores"]
            else:
                v=np.load(LSTM / f"thresholds/seed{seed}_train3_scores.npy")
            ax=cal_axes[0 if family=="gru" else 1,i]
            th=thresholds.loc[model,"threshold_frozen"]
            ax.hist(v,bins=65,color=COLORS[i],log=True)
            ax.axvline(th,color="#282828",ls="--",label=f"Q99.9 {th:.4f}")
            ax.set(title=f"{family.upper()} {seed}",xlabel="Validation RMSE",ylabel="Targets")
            ax.legend(fontsize=7,frameon=False)
    for ax,label in zip(axs,("Training MSE","Validation mean RMSE (stride 5)")):
        ax.set(xlabel="Epoch",ylabel=label)
        ax.grid(alpha=.2)
        ax.legend(frameon=False,fontsize=8)
    fig_h.suptitle("LSTM | training and validation history")
    save_fig(fig_h,"lstm_training_history")
    fig_c.suptitle("Train3 | 478,771 validation scores per model")
    save_fig(fig_c,"validation_rmse_thresholds")
    csv_write("training_six_runs",rows)
    shutil.copyfile(AUDIT / "figures/training_curves_archived.png",FIG / "gru_training_curves_archived.png")
    for p in (ROOT/"results/metrics").glob("ablation_dynamic57*.csv"):
        shutil.copyfile(p,TABLE / p.name)


if __name__=="__main__":
    data()
    training()
