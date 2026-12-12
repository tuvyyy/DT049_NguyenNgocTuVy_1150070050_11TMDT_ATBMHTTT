"""Evaluate eight frozen score streams and audit paired event detection."""
import argparse
from itertools import product
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score

from common import AUDIT, EVIDENCE, FIG, LSTM, MODELS, RAW, ROOT, SEEDS, SESSIONS, TABLE, csv_write, read, write
from overlap import LABELS
import evaluate_final_test as official

sys.path.insert(0, str(AUDIT))
from replay_audit import aggregate

PIN = "af9e7aed35cfd160cbe0d04c8ec4c102502cb677"


def archives():
    data, masks, axes, cutoffs = {}, {}, {}, {}
    history = pd.read_csv(LSTM / "tables/model_comparison.csv", float_precision="round_trip")
    cutoffs.update(read(ROOT / "results/audit/final_test_execution.json")["frozen_primary_thresholds"])
    cutoffs.update({f"lstm_seed{row['seed']}": row["threshold"] for row in read(LSTM / "thresholds/frozen.json")["seeds"]})
    if any(not np.isclose(row.operating_threshold, cutoffs[row.model_id], atol=1e-14, rtol=0) for row in history.itertuples()):
        raise ValueError("Historical threshold display differs from frozen metadata")
    with np.load(AUDIT / "evidence/test_scores.npz") as old:
        for name in SESSIONS:
            first = pd.read_csv(RAW / f"{name}.csv.gz", nrows=30, usecols=["time", *LABELS])
            with np.load(LSTM / f"predictions/seed42/{name}.npz") as record:
                timeline = record["timestamp"].astype("datetime64[s]")
                ts = np.r_[first.time.to_numpy(dtype="datetime64[s]"), timeline]
                labels = [np.r_[first[k].to_numpy(dtype=np.int8), record[k]] for k in LABELS]
                masks[name] = ~record["overlap_window_excluded"].astype(bool)
            old_ts = old[f"{name}_timestamps"].astype("datetime64[s]")
            if not np.array_equal(timeline, old_ts) or not np.array_equal(labels[0][30:], old[f"{name}_attack"]):
                raise ValueError(f"Archive time/label mismatch for {name}")
            if not np.all(np.diff(ts) == np.timedelta64(1, "s")) or len(ts) != len(labels[0]):
                raise ValueError(f"Non-contiguous or malformed timeline for {name}")
            axes[name] = ts, labels
            for model in MODELS[:5]:
                data[model, name] = old[f"{name}_{model}"]
            for seed in SEEDS:
                model = f"lstm_seed{seed}"
                with np.load(LSTM / f"predictions/seed{seed}/{name}.npz") as now:
                    if (not np.array_equal(now["timestamp"].astype("datetime64[s]"), timeline)
                            or any(not np.array_equal(now[k], v[30:]) for k, v in zip(LABELS, labels))
                            or float(now["threshold"]) != cutoffs[model]):
                        raise ValueError(f"Seed prediction misalignment: {model}/{name}")
                    data[model, name] = now["rmse"]
    return data, masks, axes, cutoffs


def evaluate(name, model, scores, ts, ys, cutoff, keep):
    timeline, labels = ts[30:], ys[0][30:]
    if len(scores) != len(timeline) or not np.isfinite(scores).all() or np.any(~keep & (labels != 0)):
        raise ValueError("Unaligned scores or mask excluded an attack")
    raw_scores = np.where(keep, scores, -np.inf)
    points = raw_scores > cutoff
    events = [a for a in official.extract_ground_truth_events(name, ts, *ys) if a["evaluable"]]
    alarms = official.extract_predicted_alarm_events(name, model, raw_scores, cutoff, timeline)
    normal_alarms = official.extract_normal_false_alarm_events(name, points, labels, timeline)
    historical = official.match_events_one_to_one(events, alarms, points, timeline, delay_mode="historical")
    corrected = official.match_events_one_to_one(events, alarms, points, timeline, delay_mode="matched_overlap")
    pairs = {e["event_id"]: a for e, a in corrected["matched_pairs"]}
    if historical["matched_pairs"] != corrected["matched_pairs"]:
        raise ValueError("Matching changed under alternate delay definition")
    normal = keep & ~labels.astype(bool)
    row = dict(model_id=model, session=name, scored_transitions=int(keep.sum()), threshold=cutoff,
               tp_events=corrected["tp_count"], fn_events=corrected["fn_count"], event_level_fp=corrected["fp_count"],
               normal_seconds=int(normal.sum()), normal_fa_events=len(normal_alarms),
               normal_alarm_seconds=int((points & normal).sum()), positive_points=int(labels[keep].sum()),
               true_positive_points=int((points & labels.astype(bool)).sum()))
    detail = []
    for event in events:
        key = event["event_id"]
        start, end = event["effective_start"], event["orig_end"]
        hit = pairs.get(key)
        peak = float(scores[event["effective_start_idx"]-30:event["orig_end_idx"]-29].max())
        crossings = [alarm for alarm in alarms if max(start, alarm["start_time"]) <= min(end, alarm["end_time"])]
        detail.append(dict(model_id=model, event_id=key, session=name, start=start, end=end,
                           duration_seconds=event["duration_seconds"], process_set="+".join(event["process_set"]),
                           detected=hit is not None, peak_rmse=peak, threshold=cutoff,
                           peak_to_threshold=peak/cutoff, historical_delay=historical["delays"][key],
                           matched_delay=corrected["delays"][key], overlapping_alarms=len(crossings),
                           matched_alarm_id=hit["alarm_id"] if hit else "",
                           matched_alarm_start=hit["start_time"] if hit else None))
    return row, detail, normal_alarms


def scores_metrics(y, scores, threshold):
    p, r, _ = precision_recall_curve(y, scores)
    alarm = scores > threshold
    tp = np.sum(alarm & (y == 1))
    pp = int(alarm.sum())
    positives = int(y.sum())
    return dict(point_precision=tp/pp if pp else 0, point_recall=tp/positives,
                point_f1=2*tp/(pp+positives), point_ap=average_precision_score(y, scores),
                trapezoidal_pr_auc=auc(r,p), auroc=roc_auc_score(y, scores))


def etapr_metrics(etapr, ys, predictions):
    y = np.concatenate([*[np.r_[v, 0] for v in ys], [0]])
    a = np.concatenate([*[np.r_[v.astype(int), 0] for v in predictions], [0]])
    m = etapr.evaluate_w_streams(y.tolist(), a.tolist(), theta_p=.7, theta_r=.1, delta=0)
    return {"eta_precision": m["eTaP"], "eta_recall": m["eTaR"], "eta_f1": m["f1"]}


def run(etapr):
    scores, masks, axes, cutoffs = archives()
    totals, session_rows, events_full, events_masked, delay, normal_details = [], [], [], [], [], []
    for scenario in ("full", "overlap_filtered"):
        for model in MODELS:
            pieces, details, batches, labels = [], [], [], []
            for name in SESSIONS:
                ts, y = axes[name]
                values = scores[model, name]
                keep = np.ones(len(values), dtype=bool) if scenario == "full" else masks[name]
                row, events, normal = evaluate(name, model, values, ts, y, cutoffs[model], keep)
                if scenario == "full":
                    normal_details.extend(dict(model_id=model, session=name, **item) for item in normal)
                pieces.append(row)
                details.extend(events)
                batches.append(values[keep])
                labels.append(y[0][30:][keep])
                r = dict(scenario=scenario, **row)
                r.update(aggregate([row], [item["matched_delay"] for item in events if item["detected"]]))
                r.update(scores_metrics(labels[-1], batches[-1], cutoffs[model]))
                session_rows.append(r)
            old = [e["historical_delay"] for e in details if e["detected"]]
            new = [e["matched_delay"] for e in details if e["detected"]]
            delay.append(dict(scenario=scenario, model_id=model, pairs=len(new), changed=sum(a!=b for a,b in zip(old,new)),
                              historical_mean=np.mean(old), matched_mean=np.mean(new),
                              historical_median=np.median(old), matched_median=np.median(new)))
            p = dict(scenario=scenario, model_id=model, threshold=cutoffs[model], **aggregate(pieces,new))
            p.update(scores_metrics(np.concatenate(labels), np.concatenate(batches), cutoffs[model]))
            if scenario == "full":
                p.update(etapr_metrics(etapr, labels, [b > cutoffs[model] for b in batches]))
                events_full.extend(details)
            else:
                events_masked.extend(details)
            totals.append(p)
            print(f"{scenario} {model}: {p['tp_detected']}/50 F1={p['event_f1']:.6f}", flush=True)
    csv_write("metrics_eight_models", totals)
    csv_write("metrics_per_session", session_rows)
    csv_write("events_50_long", events_full)
    csv_write("events_overlap_filtered", events_masked)
    csv_write("normal_alarm_events", normal_details)
    csv_write("delay_comparison", delay)
    verify(totals, events_full, events_masked)
    events = pd.DataFrame(events_full)
    categories_and_figures(events, pd.DataFrame(normal_details), scores, axes)
    return pd.DataFrame(totals), pd.DataFrame(session_rows), events, scores, axes


def verify(totals, full, masked):
    base = pd.read_csv(LSTM / "tables/events_50.csv").set_index("event_id")
    old = pd.read_csv(LSTM / "tables/overlap_sensitivity.csv")
    for event in full:
        saved = base.loc[event["event_id"]]
        prefix = event["model_id"]
        if event["detected"] != saved[f"{prefix}_detected"] or not np.isclose(
            event["historical_delay"], saved[f"{prefix}_delay_seconds"], equal_nan=True, atol=0
        ):
            raise ValueError(f"Historical event replay differs for {event['event_id']} {prefix}")
    for subset in (full, masked):
        if len(subset) != 400 or len({a["event_id"] for a in subset}) != 50:
            raise ValueError("Expected 50 events per configuration")
    for m in totals:
        expected = 401855 if m["scenario"] == "full" else 358653
        if m["total_scored_transitions"] != expected:
            raise ValueError("Scored timeline does not match frozen and masked counts")
    write(EVIDENCE / "score_replay_checks.json", dict(full_archive_event_matches=400, masked_events=50,
                                                     prior_overlap_rows=len(old), full_points=401855, masked_points=358653))


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=300)
    plt.close(fig)


def categories_and_figures(events, normal, scores, axes):
    detection = events.pivot(index="event_id", columns="model_id", values="detected")
    gru = detection[[f"gru_seed{s}" for s in SEEDS]].any(axis=1)
    lstm = detection[[f"lstm_seed{s}" for s in SEEDS]].any(axis=1)
    group = {
        "all_detected": detection.all(axis=1), "all_missed": ~detection.any(axis=1),
        "gru_family_only": gru & ~lstm, "lstm_family_only": lstm & ~gru,
        "ridge_yes_gru42_no": detection.ridge & ~detection.gru_seed42,
        "gru42_yes_ridge_no": detection.gru_seed42 & ~detection.ridge,
    }
    cases = []
    for label, mask in group.items():
        cases.extend(dict(category=label, event_id=e) for e in detection.index[mask])
    cases.extend(dict(category="delay_at_least_60s", event_id=row.event_id, model_id=row.model_id)
                 for row in events[events.matched_delay >= 60].itertuples())
    cases.extend(dict(category="peak_within_5pct", event_id=row.event_id, model_id=row.model_id)
                 for row in events[(events.peak_to_threshold-1).abs() <= .05].itertuples())
    csv_write("event_categories", cases)
    missed = events[(events.model_id == "gru_seed42") & ~events.detected].sort_values("event_id")
    if len(missed) != 10:
        raise ValueError("GRU42 missed count differs from the benchmark")
    csv_write("gru42_all_missed", missed)
    book = list(missed.event_id)
    chosen = [(label, list(detection.index[mask])[0]) for label, mask in group.items() if mask.any()]
    high = events[events.model_id == "gru_seed42"].sort_values(["matched_delay","event_id"], ascending=[False,True]).iloc[0]
    near = events[events.model_id == "gru_seed42"].assign(gap=lambda x:(x.peak_to_threshold-1).abs()).sort_values(
        ["gap","event_id"]).iloc[0]
    chosen.extend([("high_delay",high.event_id),("near_threshold",near.event_id)])
    for title, eid in chosen:
        rows = events[events.event_id == eid].set_index("model_id")
        ref = rows.loc["gru_seed42"]
        ts = axes[ref.session][0][30:]
        start, end = ref.start.to_datetime64(), ref.end.to_datetime64()
        region = (ts >= start-np.timedelta64(30,"s")) & (ts <= end+np.timedelta64(30,"s"))
        fig, axs = plt.subplots(3, 1, sharex=True, figsize=(8.2,5.7))
        for ax, model in zip(axs, ("ridge","gru_seed42","lstm_seed42")):
            row = rows.loc[model]
            ax.plot(ts[region], scores[model, ref.session][region], lw=1, color="#176A93")
            ax.axhline(row.threshold,color="#BE3C35",ls="--")
            ax.axvspan(start,end,color="#F9BC68",alpha=.24)
            if pd.notna(row.matched_alarm_start):
                ax.axvline(row.matched_alarm_start,color="#222222",ls=":",lw=1)
            ax.set_ylabel(f"{model}\nRMSE", fontsize=9)
        axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
        fig.suptitle(f"{eid} | {title.replace('_',' ')}")
        save_fig(fig, f"event_{title}")
        book.append(eid)
    normal.to_csv(TABLE / "normal_alarm_events.csv", index=False, encoding="utf-8-sig")
    write(EVIDENCE / "representative_event_ids.json", dict(cases=chosen, all_gru42_missed=list(missed.event_id)))


def exact_ap_by_counts(scores, axes, model, count_vectors):
    values = np.concatenate([scores[model,s] for s in SESSIONS])
    labels = np.concatenate([axes[s][1][0][30:].astype(bool) for s in SESSIONS])
    session_id = np.repeat(np.arange(len(SESSIONS)), [len(scores[model,s]) for s in SESSIONS])
    order = np.argsort(values, kind="stable")[::-1]
    distinct = np.r_[True, values[order][1:] != values[order][:-1]]
    ranks = np.cumsum(distinct)-1
    n = int(ranks[-1])+1
    per_pos, per_all = np.zeros((5,n), dtype=np.int32), np.zeros((5,n), dtype=np.int32)
    for i in range(5):
        belongs = session_id[order] == i
        per_all[i] = np.bincount(ranks[belongs], minlength=n)
        per_pos[i] = np.bincount(ranks[belongs & labels[order]], minlength=n)
    result = []
    for c in count_vectors:
        total, pos = c @ per_all, c @ per_pos
        denom = np.cumsum(total)
        precision = np.divide(np.cumsum(pos), denom, out=np.zeros(n), where=denom>0)
        result.append(float(np.dot(pos, precision)/pos.sum()))
    return np.array(result)


def infer(totals, per_session, events, scores, axes):
    indices = np.array(list(product(range(5), repeat=5)))
    raw_counts = np.stack([(indices==i).sum(axis=1) for i in range(5)], axis=1)
    unique, inverse, weights = np.unique(raw_counts,axis=0,return_inverse=True,return_counts=True)
    loo = np.ones((5,5), dtype=int)-np.eye(5,dtype=int)
    counts = np.concatenate([np.ones((1,5), dtype=int), unique, loo])
    measures = ("event_f1", "event_recall", "normal_fa_events_per_hour", "point_fpr", "point_ap", "common_detection_delay_seconds")
    original = totals[totals.scenario=="full"].set_index("model_id")
    ap = {m:exact_ap_by_counts(scores,axes,m,counts) for m in MODELS[2:]}
    if any(not np.isclose(a[0],original.loc[m,"point_ap"],atol=1e-12,rtol=0) for m,a in ap.items()):
        raise ValueError("Exact pooled bootstrap AP disagrees with pooled AP")
    stability, paired, tests, leave, bootdata = [], [], [], [], []
    for family in ("gru","lstm"):
        for metric in measures[:-1]:
            values = np.array([original.loc[f"{family}_seed{s}",metric] for s in SEEDS])
            stability.append(dict(family=family,metric=metric,mean=values.mean(),sample_sd=values.std(ddof=1),
                                  **{f"seed{s}":v for s,v in zip(SEEDS,values)}))
    for i, n in enumerate(SESSIONS):
        if not np.array_equal(counts[-5+i],loo[i]):
            raise AssertionError(n)
    point_metrics = {}
    full = per_session[per_session.scenario=="full"]
    for model in MODELS[2:]:
        data = full[full.model_id==model].set_index("session").loc[list(SESSIONS)]
        tp, fp, fn, normal, fa, fpoint = [counts @ data[k].to_numpy() for k in
           ("tp_events","event_level_fp","fn_events","normal_seconds","normal_fa_events","normal_alarm_seconds")]
        point_metrics[model] = dict(zip(measures[:-1],(2*tp/(2*tp+fn+fp),tp/(tp+fn),fa*3600/normal,fpoint/normal,ap[model])))
    diffs = []
    for seed in SEEDS:
        g, l = f"gru_seed{seed}", f"lstm_seed{seed}"
        ge = events[events.model_id==g].set_index("event_id")
        le = events[events.model_id==l].set_index("event_id").loc[ge.index]
        a, b = int((ge.detected & ~le.detected).sum()), int((le.detected & ~ge.detected).sum())
        tests.append(dict(seed=seed,metric="event_detection_status",gru_only=a,lstm_only=b,
                          jointly_detected=int((ge.detected & le.detected).sum()),
                          p_exact_two_sided=binomtest(a,a+b,.5).pvalue if a+b else 1.0))
        shared = (le.matched_delay-ge.matched_delay).dropna()
        common = pd.DataFrame(dict(session=ge.loc[shared.index,"session"], delta=shared))
        by = common.groupby("session").delta.agg(["sum","count"]).reindex(SESSIONS,fill_value=0)
        diff = {m:point_metrics[l][m]-point_metrics[g][m] for m in measures[:-1]}
        diff[measures[-1]] = (counts @ by["sum"].to_numpy())/(counts @ by["count"].to_numpy())
        diffs.append(diff)
    seq = sorted(range(len(tests)),key=lambda k:tests[k]["p_exact_two_sided"])
    adjusted = np.minimum(1,np.maximum.accumulate([tests[k]["p_exact_two_sided"]*(len(tests)-i) for i,k in enumerate(seq)]))
    for k,p in zip(seq,adjusted):
        tests[k]["p_holm_three_seed_pairs"] = p
    for m in measures:
        d = np.stack([v[m] for v in diffs]).mean(axis=0)
        sampled = d[1:-5][inverse]
        lo, hi = np.quantile(sampled,[.025,.975],method="linear")
        paired.append(dict(metric=m,contrast="LSTM minus GRU; mean of paired seed differences",
                           observed=d[0],bootstrap_95_low=lo,bootstrap_95_high=hi,ordered_resamples=len(sampled),
                           unique_session_weight_vectors=len(unique),**{f"seed{s}_delta":v[m][0] for s,v in zip(SEEDS,diffs)}))
        leave.extend(dict(metric=m,excluded_session=s,delta=x) for s,x in zip(SESSIONS,d[-5:]))
        for i, (amount, c, v) in enumerate(zip(weights, unique, d[1:-5])):
            bootdata.append(dict(metric=m,combination=i,multiplicity=amount,delta=v,**dict(zip(SESSIONS,c))))
    csv_write("seed_stability",stability)
    csv_write("paired_session_bootstrap_3125",paired)
    csv_write("paired_bootstrap_weights",bootdata)
    csv_write("paired_leave_one_session_out",leave)
    csv_write("mcnemar_exact_holm",tests)
    fig, axes_f = plt.subplots(3,2,figsize=(9,6))
    for ax, row in zip(axes_f.flat,paired):
        x,l,h = row["observed"],row["bootstrap_95_low"],row["bootstrap_95_high"]
        ax.axvline(0,color="#555",ls="--",lw=1)
        ax.hlines(0,l,h,lw=2,color="#176A93")
        ax.scatter([x],[0],color="#176A93",zorder=3)
        ax.set(ylim=(-1,1),yticks=[],title=row["metric"].replace("_"," "))
    fig.suptitle("LSTM − GRU | paired sessions, percentile 95% intervals")
    save_fig(fig,"paired_forest")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--etapr", required=True, type=Path)
    parser.add_argument("--dependencies", type=Path)
    opts = parser.parse_args()
    sha = subprocess.check_output(["git","-C",str(opts.etapr),"rev-parse","HEAD"],text=True).strip()
    if sha != PIN:
        raise ValueError("eTaPR revision mismatch")
    if opts.dependencies:
        sys.path.insert(0,str(opts.dependencies))
    sys.path.insert(0,str(opts.etapr))
    import cv2
    from eTaPR_pkg import etapr
    write(EVIDENCE / "etapr_environment.json",dict(commit=sha,opencv=cv2.__version__,theta_p=.7,theta_r=.1,delta=0,
                                                   separation="One normal separator per session followed by final zero"))
    infer(*run(etapr))


if __name__=="__main__":
    main()
