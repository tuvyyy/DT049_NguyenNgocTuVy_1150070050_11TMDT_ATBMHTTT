"""Cross-check earlier statistics and score the frozen USAD overlap sensitivity."""
from itertools import product
import json

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import binomtest

from common import AUDIT, EVIDENCE, FIG, LSTM, ROOT, SEEDS, SESSIONS, TABLE, csv_write, digest, write
from score_analysis import aggregate, archives, evaluate, scores_metrics


def equal(reference, observed, label, rows):
    same=bool(np.isclose(reference,observed,atol=1e-11,rtol=0,equal_nan=True))
    rows.append(dict(check=label,reference=reference,observed=observed,match=same))


def contrasts(per, events, first, second, counts):
    out={}
    for m in (first,second):
        p=per[per.model_id==m].set_index("session").loc[list(SESSIONS)]
        tp,fn,fp,n,fa,fpoint=(counts @ p[k].to_numpy() for k in ("tp_events","fn_events","event_level_fp",
                             "normal_seconds","normal_fa_events","normal_alarm_seconds"))
        out[m]=dict(event_f1=2*tp/(2*tp+fn+fp),event_recall=tp/(tp+fn),fa_per_hour=fa*3600/n,point_fpr=fpoint/n)
    deltas={k:out[first][k]-out[second][k] for k in out[first]}
    a=events[events.model_id==first].set_index("event_id")
    b=events[events.model_id==second].set_index("event_id").loc[a.index]
    d=(a.matched_delay-b.matched_delay).dropna()
    paired=pd.DataFrame(dict(session=a.loc[d.index,"session"],delta=d)).groupby("session").delta.agg(["sum","count"])
    paired=paired.reindex(SESSIONS,fill_value=0)
    delay_count=counts @ paired["count"].to_numpy()
    deltas["mean_common_delay_seconds"]=np.divide(counts @ paired["sum"].to_numpy(),delay_count,
       out=np.full(len(counts),np.nan),where=delay_count>0)
    only_a=int((a.detected & ~b.detected).sum())
    only_b=int((b.detected & ~a.detected).sum())
    return deltas, binomtest(only_a,only_a+only_b,.5).pvalue if only_a+only_b else 1.0


def previous():
    output=[]
    all_metrics=pd.read_csv(TABLE/"metrics_eight_models.csv")
    per=pd.read_csv(TABLE/"metrics_per_session.csv").query("scenario == 'full'")
    events=pd.read_csv(TABLE/"events_50_long.csv")
    combos=np.array(list(product(range(5),repeat=5)))
    counts=np.stack([(combos==i).sum(axis=1) for i in range(5)],axis=1)
    counts=np.vstack([np.ones(5,dtype=int),counts])
    same={}
    for seed in SEEDS:
        same[f"seed{seed}"]=contrasts(per,events,f"lstm_seed{seed}",f"gru_seed{seed}",counts)[0]
    same["mean_of_three_fixed_seeds"]={k:np.mean([d[k] for d in same.values()],axis=0) for k in same["seed42"]}
    for row in pd.read_csv(LSTM/"tables/paired_session_bootstrap.csv").itertuples():
        values=same[row.comparison][row.metric]
        label=f"previous LSTM bootstrap {row.comparison}/{row.metric}"
        equal(row.lstm_minus_gru,values[0],label+" estimate",output)
        for bound,q in (("lower_95",.025),("upper_95",.975)):
            equal(getattr(row,bound),np.nanquantile(values[1:],q),label+" "+bound,output)
    mapping={"recall_delta":"event_recall","event_f1_delta":"event_f1","normal_fa_per_hour_delta":"fa_per_hour",
             "mean_delay_common_delta_seconds":"mean_common_delay_seconds"}
    for row in pd.read_csv(AUDIT/"tables/posthoc_paired_inference.csv").itertuples():
        v,p=contrasts(per,events,row.gru,row.baseline,counts)
        values=v[mapping[row.measure]]
        label=f"previous baseline bootstrap {row.baseline}/{row.measure}"
        equal(row.estimate,values[0],label+" estimate",output)
        for side,q in (("low",.025),("high",.975)):
            equal(getattr(row,f"paired_session_bootstrap_pct_95_{side}"),np.nanquantile(values[1:],q),label+" "+side,output)
        if not np.isnan(row.two_sided_exact_mcnemar_event_independence):
            equal(row.two_sided_exact_mcnemar_event_independence,p,label+" exact p",output)
    old_overlap=pd.read_csv(LSTM/"tables/overlap_sensitivity.csv").set_index("model_id")
    new_overlap=all_metrics.query("scenario == 'overlap_filtered'").set_index("model_id")
    for model in old_overlap.index:
        for col in ("total_scored_transitions","tp_detected","fn_missed","event_f1","normal_fa_events_per_hour",
                    "point_fpr","point_ap","trapezoidal_pr_auc"):
            equal(old_overlap.at[model,col],new_overlap.at[model,col],f"previous overlap {model}/{col}",output)
    old_extra=pd.read_csv(AUDIT/"tables/posthoc_additional_metrics.csv").query("session == 'all_pooled'").set_index("model_id")
    new_extra=all_metrics.query("scenario == 'full'").set_index("model_id")
    for model in old_extra.index:
        for a,b in (("average_precision","point_ap"),("eTaP","eta_precision"),("eTaR","eta_recall"),("eTaF1","eta_f1")):
            equal(old_extra.at[model,a],new_extra.at[model,b],f"previous point/range {model}/{a}",output)
    csv_write("historical_statistics_checks",output)
    fail=[row for row in output if not row["match"]]
    if fail:
        raise ValueError(f"{len(fail)} previous output comparisons differ: {fail[:4]}")
    print(f"Matched {len(output)} prior numeric outputs",flush=True)


def check_usad():
    _, masks, axes, _ = archives()
    run=ROOT/"experiments/usad_w30/runs/dt049-final-01"
    manifest=pd.read_csv(run/"file_inventory.csv")
    for row in manifest.itertuples():
        if digest(run/row.path)!=row.sha256:
            raise ValueError(f"USAD manifest mismatch {row.path}")
    overall=pd.read_csv(run/"metrics.csv").set_index("model_id")
    masked,frozen=[],[]
    for s in SEEDS:
        folder=run/f"seed{s}"
        meta=json.loads((folder/"threshold.json").read_text())
        cal=np.load(folder/"train3_scores.npy")
        if len(cal)!=478771 or float(np.quantile(cal,.999,method="linear"))!=meta["q999"]:
            raise ValueError(f"USAD train3 frozen quantile differs for seed {s}")
        p, delays, values, groups=[],[],[],[]
        model=f"usad_seed{s}"
        for name,(ts,labels) in axes.items():
            with np.load(folder/f"{name}.npz") as data:
                x=data["reconstruction_score"]
                if (not np.array_equal(data["timestamp"],ts[30:]) or
                    not np.array_equal(data["attack"],labels[0][30:]) or
                    not np.array_equal(data["source_target_row"],np.arange(30,len(ts))) or
                    not np.array_equal(data["predicted_alarm"],x>meta["q999"]) or
                    float(data["threshold"])!=meta["q999"]):
                    raise ValueError(f"USAD score alignment differs for seed {s}/{name}")
            row, detail, _=evaluate(name,model,x,ts,labels,meta["q999"],masks[name])
            p.append(row)
            delays.extend(e["matched_delay"] for e in detail if e["detected"])
            values.append(x[masks[name]])
            groups.append(labels[0][30:][masks[name]])
        results=aggregate(p,delays)
        if results["total_scored_transitions"]!=358653 or results["evaluable_attacks"]!=50:
            raise ValueError("USAD overlap-filtered timeline mismatch")
        results.update(scores_metrics(np.concatenate(groups),np.concatenate(values),meta["q999"]))
        masked.append(dict(model_id=model,threshold=meta["q999"],**results))
        hist=pd.read_csv(folder/"history.csv")
        frozen.append(dict(model_id=model,best_epoch=meta["best_epoch"],stop_epoch=meta["stop_epoch"],
                           best_validation_mean=meta["validation_best_mean"],
                           final_validation_mean=hist.validation_mean_score.iloc[-1],
                           q999=meta["q999"],checkpoint_sha256=meta["checkpoint_sha256"],
                           epoch_seconds=hist.epoch_seconds.sum(),test_tp=int(overall.at[model,"tp_detected"])))
    csv_write("usad_overlap_sensitivity",masked)
    csv_write("usad_training_summary",frozen)
    print(f"Verified {len(manifest)} USAD run files and all three calibration quantiles",flush=True)


def figures():
    rows=[]
    for p in sorted(FIG.glob("*.png")):
        with Image.open(p) as image:
            image.verify()
        with Image.open(p) as image:
            dpi=image.info.get("dpi",(0,0))
            archived=p.stem=="gru_training_curves_archived"
            if not archived and min(dpi)<299.9:
                raise ValueError(f"New figure below 300 nominal DPI: {p}")
            rows.append(dict(figure=p.name,width_px=image.width,height_px=image.height,
                             dpi_x=dpi[0],dpi_y=dpi[1],archived_original=archived))
    if sum(r["figure"].startswith("data_") for r in rows)!=10:
        raise ValueError("Ten source-data figures are required")
    csv_write("figure_resolution",rows)
    print(f"Verified {len(rows)} PNGs including ten source-data panels",flush=True)


if __name__=="__main__":
    previous()
    check_usad()
    figures()
