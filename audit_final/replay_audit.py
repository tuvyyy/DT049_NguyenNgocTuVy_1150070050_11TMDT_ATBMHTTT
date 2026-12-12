"""Read-only DT049 audit: verify frozen artifacts, reprocess, score and compare."""
import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import sys
import threading
import time
from itertools import combinations, product
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import torch
import yaml
from scipy.stats import binomtest
from threadpoolctl import threadpool_info, threadpool_limits

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT / "src"))
import evaluate_final_test as protocol
from gru_model import OneStepGRU

AUDIT = ROOT / "results/audit"
SAVED = ROOT / "results/metrics"
RAW = ROOT / "data/source/hai_repo/hai-21.03"
LABELS = ["attack", "attack_P1", "attack_P2", "attack_P3"]
MODELS = ["persistence", "ridge", "gru_seed42", "gru_seed43", "gru_seed44"]
WINDOW = 30
DATASET = "2a814cebc9a66b06c9e5cd545e2d72e65d383737"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_table(name, rows):
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "tables" / f"{name}.csv", index=False, encoding="utf-8-sig")
    return frame


def write_json(name, value):
    (OUT / "evidence" / f"{name}.json").write_text(
        json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class ArrayDigest:
    """Hash an NPY serialization directly without writing the array to disk."""
    def __init__(self):
        self.hash = hashlib.sha256()

    def write(self, data):
        self.hash.update(data)
        return len(data)


def npy_digest(array):
    stream = ArrayDigest()
    np.save(stream, np.ascontiguousarray(array), allow_pickle=False)
    return stream.hash.hexdigest()


def savefig(fig, name):
    fig.savefig(OUT / "figures" / f"{name}.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load_inputs():
    checked = []
    execution = read_json(AUDIT / "final_test_execution.json")
    gru_meta = read_json(ROOT / "models/primary/gru_metadata.json")
    scaler_meta = read_json(ROOT / "models/preprocessing/scaler_metadata.json")
    frozen = read_json(AUDIT / "pretest_freeze_manifest.json")
    conf = yaml.safe_load((ROOT / "configs/final_evaluation.yaml").read_text(encoding="utf-8"))
    model_conf = conf["models"]
    configured = {
        "persistence": model_conf["persistence_baseline_0"]["primary_operating_threshold"],
        "ridge": model_conf["ridge_baseline_1"]["primary_operating_threshold"],
        **{f"gru_seed{seed}": item["primary_operating_threshold"]
           for seed, item in model_conf["gru_primary"]["checkpoints"].items()},
    }
    assert configured == execution["frozen_primary_thresholds"]
    assert scaler_meta["ordered_feature_names"] and frozen["repository"]["hai_upstream_commit"] == DATASET

    def check(path, expected, kind, required=True):
        actual = digest(ROOT / path)
        checked.append(dict(path=path, kind=kind, sha256_expected=expected,
                            sha256_observed=actual, match=actual == expected,
                            bytes=(ROOT / path).stat().st_size))
        if required:
            assert actual == expected, path

    for line in (AUDIT / "hai_21_03_sha256.txt").read_text().splitlines():
        expected, path = line.split()
        check(path, expected, "raw")
    check("models/preprocessing/scaler.joblib", execution["scaler_sha256"], "scaler")
    check("models/preprocessing/scaler_metadata.json",
          frozen["preprocessing_and_feature_pipeline"]["scaler_metadata_sha256"], "metadata", False)
    check("models/baselines/ridge.joblib", execution["model_hashes"]["ridge"], "checkpoint")
    for name, expected in gru_meta["checkpoint_sha256"].items():
        check(f"models/primary/{name}", expected, "checkpoint")
    for seed in [42, 43, 44]:
        assert gru_meta["checkpoint_sha256"][f"gru_w30_seed{seed}.pt"] == execution["model_hashes"][f"gru_seed{seed}"]
    write_table("input_checksums", checked)
    return configured, scaler_meta, execution


def scan(scaler, columns):
    manifest = {}
    for name, field in [("hai_21_03_preprocessing_manifest.csv", "processed_file"),
                        ("final_test_preprocessing_manifest.csv", "output_path")]:
        with (AUDIT / name).open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                manifest[Path(row[field]).name] = row["sha256"]
    sessions, profile, preprocessing, constants, raw_events, hashes = {}, [], [], [], [], []
    normal_feature_min, normal_feature_max = [], []
    train_moments = []
    for name in [*(f"train{i}" for i in range(1, 4)), *(f"test{i}" for i in range(1, 6))]:
        df = pd.read_csv(RAW / f"{name}.csv.gz")
        labeled = name.startswith("test")
        selected = [c for c in df if c not in ["time", *LABELS]]
        assert selected == columns
        raw = df[columns].to_numpy(dtype=np.float64)
        ts = pd.to_datetime(df["time"], errors="raise").to_numpy(dtype="datetime64[s]")
        diffs = np.diff(ts.astype("int64"))
        lo, hi = np.min(raw, axis=0), np.max(raw, axis=0)
        constant = lo == hi
        for column, lower, upper, const in zip(columns, lo, hi, constant):
            constants.append(dict(session=name, feature=column, raw_min=lower, raw_max=upper,
                                  exact_constant=bool(const)))
        n = len(df)
        scaled = np.empty((n, len(columns)), dtype=np.float32)
        for begin in range(0, n, 100_000):
            end = min(begin + 100_000, n)
            scaled[begin:end] = scaler.transform(raw[begin:end]).astype(np.float32)
        arrays = {"features": scaled, "timestamps": ts}
        assert all(label in df and df[label].isin([0, 1]).all() for label in LABELS), name
        labels = [df[label].to_numpy(dtype=np.int8) for label in LABELS]
        assert np.all((labels[1] | labels[2] | labels[3]) <= labels[0])
        events = protocol.extract_ground_truth_events(name, ts, *labels)
        raw_events.extend(events)
        if labeled:
            arrays.update(zip(LABELS, labels))
            sessions[name] = (scaled, ts, labels, events)
        else:
            assert not labels[0].any(), name
            normal_feature_min.append(lo)
            normal_feature_max.append(hi)
            if name in ["train1", "train2"]:
                train_moments.append((n, np.mean(raw, axis=0), np.var(raw, axis=0)))
        positive = int(labels[0].sum())
        profile.append(dict(
            session=name, source_commit=DATASET, rows=n, columns=len(df.columns), features=len(columns),
            label_columns=len(labels), normal_design_rows=n if not labeled else None,
            normal_label_rows=n-positive, attack_label_rows=positive,
            attack_rate=positive/n,
            normal_per_attack=(n-positive)/positive if positive else None,
            first_timestamp=str(ts[0]), last_timestamp=str(ts[-1]),
            elapsed_seconds=int((ts[-1]-ts[0])/np.timedelta64(1, "s")), inclusive_seconds=int((ts[-1]-ts[0])/np.timedelta64(1, "s"))+1,
            attack_events=len(events), missing_cells=int(df.isna().to_numpy().sum()),
            nan_feature_cells=int(np.isnan(raw).sum()), inf_feature_cells=int(np.isinf(raw).sum()),
            duplicate_timestamps=int(pd.Series(ts).duplicated().sum()), timestamp_gaps=int((diffs>1).sum()),
            missing_seconds_inside_gaps=int(np.maximum(diffs-1, 0).sum()),
            timestamp_reverse_steps=int((diffs<0).sum()), exact_constant_features=int(constant.sum()),
            attack_p1_rows=int(labels[1].sum()),
            attack_p2_rows=int(labels[2].sum()),
            attack_p3_rows=int(labels[3].sum())))
        role = "test" if labeled else "fit+train" if name != "train3" else "validation"
        preprocessing.append(dict(session=name, role=role, rows_before=n, rows_after=len(scaled),
            raw_columns=len(df.columns), label_columns_source=len(labels), float32_features=scaled.shape[1], label_columns_separate=len(arrays)-2,
            rows_imputed=0, rows_dropped=0, rows_inserted=0,
            constant_features_after=int(np.sum(np.max(scaled, axis=0) == np.min(scaled, axis=0))),
            nan_after=int(np.isnan(scaled).sum()), inf_after=int(np.isinf(scaled).sum()),
            windows_w30_stride5=len(range(0, n-WINDOW, 5)) if not labeled else None,
            targets_common_stride1=n-WINDOW))
        for kind, array in arrays.items():
            expected = manifest[f"{name}_{kind}.npy"]
            observed = npy_digest(array)
            hashes.append(dict(session=name, array=kind, sha256_expected=expected,
                               sha256_observed=observed, match=expected == observed))
        print(f"Scanned {name}: {n:,} rows, {len(events)} labeled events; "
              f"{sum(h['match'] for h in hashes if h['session']==name)}/{len(arrays)} NPY hashes", flush=True)

    count = sum(m[0] for m in train_moments)
    mean = sum(n * mu for n, mu, var in train_moments) / count
    var = sum(n * (v + (mu-mean)**2) for n, mu, v in train_moments) / count
    write_table("scaler_feature_checks", [
        dict(feature=c, empirical_train12_mean=x, scaler_mean=a, empirical_train12_variance=y, scaler_variance=b,
             scaler_scale=s, train12_variance_below_1e_12=y < 1e-12,
             exact_constant_train1_to_train3=bool(lo==hi))
        for c, x, a, y, b, s, lo, hi in zip(columns, mean, scaler.mean_, var, scaler.var_, scaler.scale_,
            np.min(normal_feature_min, axis=0), np.max(normal_feature_max, axis=0))
    ])
    write_json("scaler_validation", dict(train12_rows=count, scaler_n_samples_seen=int(scaler.n_samples_seen_),
        max_absolute_mean_difference=float(np.max(np.abs(mean-scaler.mean_))),
        max_absolute_variance_difference=float(np.max(np.abs(var-scaler.var_))),
        variance_below_1e_12=int((var<1e-12).sum())))
    write_table("dataset_sessions", profile)
    write_table("dataset_events", raw_events)
    write_table("session_features", constants)
    write_table("preprocessing", preprocessing)
    write_table("preprocessing_array_hashes", hashes)
    plot_data(profile, raw_events)
    return sessions


def plot_data(profile, events):
    p = pd.DataFrame(profile).set_index("session")
    normal = p["normal_label_rows"].fillna(p["normal_design_rows"])
    positive = p["attack_label_rows"].fillna(0)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.9), gridspec_kw={"height_ratios": [1, 1.05]})
    x = range(len(p))
    axes[0].bar(x, normal, color="#32648b", label="Normal (train by design)")
    axes[0].bar(x, positive, bottom=normal, color="#c95c3b", label="Attack label")
    axes[0].set(xticks=list(x), xticklabels=p.index, ylabel="Samples", title="HAI 21.03 recording sizes")
    axes[0].legend()
    ef = pd.DataFrame(events)
    colors = ["#32648b", "#c95c3b", "#2b8278", "#7965a6", "#816941"]
    for x, (name, block) in enumerate(ef.groupby("session_name")):
        j = np.linspace(-0.14, 0.14, len(block))
        axes[1].scatter(x+j, block.duration_seconds, color=colors[x], s=22, alpha=0.8)
    axes[1].set(xticks=range(5), xticklabels=sorted(ef.session_name.unique()),
                ylabel="Duration in seconds", title="Duration of each labeled attack event")
    for ax in axes:
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
    fig.tight_layout()
    savefig(fig, "dataset_profile")


def timed(score):
    process = psutil.Process()
    baseline = process.memory_info().rss
    samples = [baseline]
    stop = threading.Event()

    def sample():
        while not stop.wait(0.005):
            samples.append(process.memory_info().rss)

    poll = threading.Thread(target=sample, daemon=True)
    poll.start()
    start = time.perf_counter()
    try:
        result = score()
    finally:
        elapsed = time.perf_counter() - start
        stop.set()
        poll.join()
    samples.append(process.memory_info().rss)
    return result, elapsed, baseline / 2**20, max(samples) / 2**20


def aggregate(rows, delays):
    tp, fn, fp = (sum(r[key] for r in rows) for key in ("tp_events", "fn_events", "event_level_fp"))
    normal = sum(r["normal_seconds"] for r in rows)
    fa = sum(r["normal_fa_events"] for r in rows)
    alarm_seconds = sum(r["normal_alarm_seconds"] for r in rows)
    hours = normal / 3600
    return dict(total_scored_transitions=sum(r["scored_transitions"] for r in rows),
        total_normal_hours=hours, evaluable_attacks=tp+fn, tp_detected=tp, fn_missed=fn, event_level_fp=fp,
        total_predicted_alarms=tp+fp, event_precision=tp/(tp+fp) if tp+fp else 0,
        event_recall=tp/(tp+fn) if tp+fn else 0, event_f1=2*tp/(2*tp+fn+fp) if 2*tp+fn+fp else 0,
        normal_fa_events=fa, normal_fa_events_per_hour=fa/hours, false_positive_alarm_seconds_per_hour=alarm_seconds/hours,
        point_fpr=alarm_seconds/normal, delay_mean_sec=np.mean(delays) if delays else np.nan,
        delay_median_sec=np.median(delays) if delays else np.nan, delay_std_sec=np.std(delays) if delays else np.nan,
        delay_min_sec=np.min(delays) if delays else np.nan, delay_max_sec=np.max(delays) if delays else np.nan,
        delay_p95_sec=np.quantile(delays, .95) if delays else np.nan, detected_count=len(delays))


def replay(sessions, thresholds):
    ridge_path = ROOT / "models/baselines/ridge.joblib"
    ridge = joblib.load(ridge_path)
    history = pd.read_csv(SAVED / "gru_multiseed_validation.csv").set_index("seed")
    training, costs, per_file, summary, alarms, scores_all = [], [], [], [], [], {}
    event_rows = {e["event_id"]: dict(event_id=e["event_id"], session=name, start=e["orig_start"],
                    end=e["orig_end"], duration_seconds=e["duration_seconds"], evaluable=e["evaluable"],
                    left_censored=e["left_censored"], process_set="+".join(e["process_set"]))
                  for name, (_, _, _, events) in sessions.items() for e in events}
    for model_id in MODELS:
        path = None
        if model_id == "persistence":
            params, scorer = 0, protocol.score_persistence
        elif model_id == "ridge":
            path = ridge_path
            params = ridge.coef_.size + ridge.intercept_.size
            scorer = lambda arr: protocol.score_ridge(arr, ridge)
        else:
            seed = int(model_id[-2:])
            path = ROOT / f"models/primary/gru_w30_seed{seed}.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            model = OneStepGRU()
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            assert checkpoint["seed"] == seed and checkpoint["window_size"] == WINDOW
            params = model.count_parameters()
            scorer = lambda arr: protocol.score_gru(arr, model, torch.device("cpu"), batch_size=512)
            row = history.loc[seed].to_dict()
            assert checkpoint["epoch"] == int(row["selected_epoch"])
            training.append(dict(seed=seed, **row, checkpoint=str(path.relative_to(ROOT)),
                                 checkpoint_best_val_rmse_stride5=checkpoint["best_val_rmse_s5"],
                                 checkpoint_epoch=checkpoint["epoch"], frozen_q999=thresholds[model_id]))
        threshold = thresholds[model_id]
        model_costs, model_rows, model_delays = [], [], []
        for session, (features, ts, labels, events) in sessions.items():
            scores, elapsed, rss_start, rss_peak = timed(lambda: scorer(features))
            assert len(scores) == len(ts)-WINDOW and np.isfinite(scores).all()
            scores_all[f"{session}_{model_id}"] = scores
            ts_common = ts[WINDOW:]
            attacks = labels[0][WINDOW:]
            alarm_mask = scores > threshold
            predicted = protocol.extract_predicted_alarm_events(session, model_id, scores, threshold, ts_common)
            false_alarms = protocol.extract_normal_false_alarm_events(session, alarm_mask, attacks, ts_common)
            evaluable = [e for e in events if e["evaluable"]]
            matches = protocol.match_events_one_to_one(evaluable, predicted, alarm_mask, ts_common)
            alarm_by_event = {a["event_id"]: b for a, b in matches["matched_pairs"]}
            for event in evaluable:
                eid = event["event_id"]
                interval = scores[event["effective_start_idx"]-WINDOW:event["orig_end_idx"]-WINDOW+1]
                matched = alarm_by_event.get(eid)
                event_rows[eid].update({
                    f"{model_id}_detected": matched is not None,
                    f"{model_id}_delay_seconds": matches["delays"][eid],
                    f"{model_id}_peak_rmse": float(np.max(interval)),
                    f"{model_id}_threshold": threshold,
                    f"{model_id}_matched_alarm_id": matched["alarm_id"] if matched else None,
                })
            alarms.extend(predicted)
            tp, fn, fp = (matches[k] for k in ("tp_count", "fn_count", "fp_count"))
            delay = [x for x in matches["delays"].values() if np.isfinite(x)]
            model_delays.extend(delay)
            row = dict(session=session, model_id=model_id, threshold=threshold, total_rows=len(ts),
                scored_transitions=len(scores), evaluable_attacks=len(evaluable),
                tp_events=tp, fn_events=fn, event_level_fp=fp, total_alarm_events=len(predicted),
                normal_seconds=int(np.sum(attacks==0)), normal_fa_events=len(false_alarms),
                normal_alarm_seconds=int(np.sum(alarm_mask & (attacks==0))))
            m = aggregate([row], delay)
            row.update(normal_exposure_hours=m["total_normal_hours"], event_precision=m["event_precision"],
                event_recall=m["event_recall"], event_f1=m["event_f1"],
                normal_fa_events_per_hour=m["normal_fa_events_per_hour"],
                fp_alarm_seconds_per_hour=m["false_positive_alarm_seconds_per_hour"], point_fpr=m["point_fpr"],
                mean_delay_sec=m["delay_mean_sec"], median_delay_sec=m["delay_median_sec"])
            model_rows.append(row)
            model_costs.append(dict(model_id=model_id, session=session, scored_rows=len(scores), time_seconds=elapsed,
                scores_per_second=len(scores)/elapsed, baseline_rss_mib=rss_start, peak_observed_rss_mib=rss_peak,
                peak_observed_rss_growth_mib=rss_peak-rss_start, parameters=params,
                checkpoint_bytes=path.stat().st_size if path else None))
            print(f"{session} {model_id}: TP={tp}, FN={fn}, FP={fp}, "
                  f"normal FA={len(false_alarms)}, {elapsed:.2f}s", flush=True)
        costs.extend(model_costs)
        n = sum(r["scored_rows"] for r in model_costs)
        wall = sum(r["time_seconds"] for r in model_costs)
        costs.append(dict(model_id=model_id, session="all", scored_rows=n, time_seconds=wall,
                          scores_per_second=n/wall, peak_observed_rss_mib=max(r["peak_observed_rss_mib"] for r in model_costs),
                          parameters=params, checkpoint_bytes=path.stat().st_size if path else None))
        per_file.extend(model_rows)
        summary.append(dict(model_id=model_id, operating_threshold=threshold, **aggregate(model_rows, model_delays)))

    write_table("training_checkpoints", training)
    write_table("inference_cost", costs)
    total_frame = write_table("replay_summary", summary)
    session_frame = write_table("replay_per_session", per_file)
    event_frame = write_table("events_50", event_rows.values())
    write_table("gru_seed42_missed", event_frame.loc[~event_frame.gru_seed42_detected])
    alarm_frame = write_table("replay_alarms", alarms)
    compare(total_frame, session_frame, event_frame, alarm_frame)
    for session, (_, ts, labels, _) in sessions.items():
        scores_all[f"{session}_timestamps"] = ts[WINDOW:]
        scores_all[f"{session}_attack"] = labels[0][WINDOW:]
    np.savez_compressed(OUT / "evidence/test_scores.npz", **scores_all)
    plots_and_cases(sessions, thresholds, scores_all, event_frame, total_frame)
    statistics(session_frame, event_frame, total_frame)


def compare(summary, sessions, events, alarms):
    pairs = [
        ("final_test_summary", summary, ["model_id"]),
        ("final_per_file", sessions, ["session", "model_id"]),
        ("final_attack_events", events.rename(columns={"event_id": "attack_event_id",
            "start": "orig_start", "end": "orig_end"}), ["attack_event_id"]),
        ("final_alarm_events", alarms, ["alarm_id"]),
        ("final_test_multiseed", summary.loc[summary.model_id.str.startswith("gru")].assign(
            seed=lambda a: a.model_id.str[-2:].astype(int)), ["model_id"]),
    ]
    comparisons = []
    for name, frame, keys in pairs:
        expected = pd.read_csv(SAVED / f"{name}.csv").set_index(keys)
        actual = frame.set_index(keys)
        common = list(actual.columns.intersection(expected.columns))
        for key in actual.index.union(expected.index):
            if key not in actual.index or key not in expected.index:
                comparisons.append(dict(artifact=name, key=key, field="row_exists",
                    replay=key in actual.index, saved=key in expected.index, status="DIFF"))
                continue
            for field in common:
                a, b = actual.loc[key, field], expected.loc[key, field]
                status = "MATCH"
                if pd.isna(a) or pd.isna(b):
                    status = "MATCH" if pd.isna(a) and pd.isna(b) else "DIFF"
                elif isinstance(a, (bool, np.bool_, int, np.integer)):
                    status = "MATCH" if a == b else "DIFF"
                elif isinstance(a, (float, np.floating)):
                    actual_text = str(b)
                    precision = len(actual_text.split(".")[-1]) if "." in actual_text else 0
                    fixed_digits = {"delay_mean_sec": 2, "delay_std_sec": 2, "delay_p95_sec": 2,
                                    "mean_delay_sec": 2, "median_delay_sec": 2, "delay_median_sec": 2,
                                    "total_normal_hours": 4, "normal_exposure_hours": 4,
                                    "event_precision": 6, "event_recall": 6, "event_f1": 6,
                                    "normal_fa_events_per_hour": 4, "false_positive_alarm_seconds_per_hour": 4,
                                    "fp_alarm_seconds_per_hour": 4, "point_fpr": 8}
                    digits = fixed_digits.get(field, precision)
                    if name == "final_test_multiseed" or field in {"peak_score", "mean_score", "threshold", "operating_threshold"}:
                        digits = 10
                    delta = abs(a-float(b))
                    status = "MATCH" if delta <= 0.5*10**(-digits)+1e-12 else "DIFF"
                else:
                    status = "MATCH" if str(a) == str(b) else "DIFF"
                comparisons.append(dict(artifact=name, key=key, field=field, replay=a, saved=b, status=status))
    cf = write_table("replay_comparison", comparisons)
    write_table("replay_discrepancies", cf.loc[cf.status == "DIFF"])
    print(cf.groupby(["artifact", "status"]).size().to_string(), flush=True)



def plots_and_cases(sessions, thresholds, scores, events, summary):
    cases = [("detected_all", "test1_atk_04"), ("gru_only", "test1_atk_02"),
             ("missed_all", "test2_atk_06"), ("ridge_only", "test2_atk_05"),
             ("near_threshold", "test2_atk_09")]
    details = []
    palette = {"persistence": "#536477", "ridge": "#bd5337", "gru_seed42": "#16726b"}
    for case, eid in cases + [("normal_false_alarm", None)]:
        if eid:
            event = events.loc[events.event_id == eid].iloc[0]
            name = event.session
            _, ts, _labels, _ev = sessions[name]
            center_start = int(np.searchsorted(ts[WINDOW:], np.datetime64(event.start, "s")))
            center_end = center_start + int(event.duration_seconds) - 1
        else:
            candidates = []
            for name in sessions:
                y = scores[f"{name}_attack"]
                s = scores[f"{name}_gru_seed42"]
                eligible = np.flatnonzero((y==0) & (s>thresholds["gru_seed42"]))
                for ix in eligible:
                    if ix>=45 and ix+45<len(y) and not y[ix-45:ix+46].any():
                        candidates.append((float(s[ix]), name, ix))
            _, name, center_start = max(candidates)
            center_end = center_start
        lo = max(0, center_start-45)
        hi = min(len(scores[f"{name}_attack"]), center_end+46)
        offsets = np.arange(lo-center_start, hi-center_start)
        label = scores[f"{name}_attack"][lo:hi]
        fig, axes = plt.subplots(4, 1, figsize=(10.2, 7.0), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 2, 2, 1]})
        for ax, (model, color) in zip(axes, palette.items()):
            series = scores[f"{name}_{model}"]
            th = thresholds[model]
            ax.plot(offsets, series[lo:hi], color=color, linewidth=1.15, label=model)
            ax.axhline(th, color="#292929", linestyle="--", linewidth=.9, label=f"Threshold {th:.4f}")
            ax.fill_between(offsets, 0, 1, where=label==1, transform=ax.get_xaxis_transform(),
                            color="#f1b16f", alpha=.27, step="mid")
            ax.set_ylabel("RMSE")
            ax.legend(loc="upper right", fontsize=8, ncols=2)
            ax.grid(axis="y", alpha=.22)
            details.append(dict(case=case, event_id=eid, session=name, model_id=model,
                center_start=str(scores[f"{name}_timestamps"][center_start]),
                center_end=str(scores[f"{name}_timestamps"][center_end]),
                peak_rmse=float(np.max(series[center_start:center_end+1])), threshold=th))
        axes[-1].step(offsets, label, where="mid", color="#9a472b")
        axes[-1].set(yticks=[0, 1], ylim=(-.15, 1.3), ylabel="Label",
                     xlabel="Seconds relative to attack onset" if eid else "Seconds relative to peak GRU alert")
        fig.suptitle(f"{eid or name}   |   {case.replace('_', ' ')}", x=.12, ha="left", fontweight="bold")
        fig.tight_layout()
        savefig(fig, f"case_{case}")
    write_table("case_examples", details)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3))
    for ax, field, title in zip(axes, ["event_recall", "event_f1", "normal_fa_events_per_hour"],
                               ["Event recall", "Event F1", "Normal false alarms / hour"]):
        ax.bar(range(5), summary[field], color=["#536477", "#bd5337", "#16726b", "#4b918a", "#70a6a1"])
        ax.set(title=title, xticks=range(5), xticklabels=["Pers.", "Ridge", "42", "43", "44"])
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
    fig.tight_layout()
    savefig(fig, "benchmark_replay")


def statistics(per_session, events, summary):
    # Exact conditional independence model, reported as an unadjusted sensitivity analysis.
    # The paired session bootstrap enumerates all 5**5 draws of five sessions with replacement.
    names = sorted(events.session.unique())
    resampling = np.array(list(product(range(len(names)), repeat=len(names))))
    rows, paired_delays, jackknife = [], [], []
    for baseline in ["persistence", "ridge"]:
        model = "gru_seed42"
        a, b = events[f"{model}_detected"], events[f"{baseline}_detected"]
        n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
        p_value = binomtest(n10, n10+n01, .5).pvalue if n10+n01 else 1.0
        both = events.loc[a & b]
        pair = both[f"{model}_delay_seconds"] - both[f"{baseline}_delay_seconds"]
        for i, value in pair.items():
            paired_delays.append(dict(event_id=events.at[i, "event_id"], session=events.at[i, "session"],
                                      baseline=baseline, gru_delay=events.at[i, f"{model}_delay_seconds"],
                                      baseline_delay=events.at[i, f"{baseline}_delay_seconds"], delta_seconds=value))
        a_s = per_session.loc[per_session.model_id == model].set_index("session").loc[names]
        b_s = per_session.loc[per_session.model_id == baseline].set_index("session").loc[names]
        ca = a_s[["tp_events", "fn_events", "event_level_fp", "normal_fa_events", "normal_seconds"]].to_numpy()
        cb = b_s[["tp_events", "fn_events", "event_level_fp", "normal_fa_events", "normal_seconds"]].to_numpy()
        n_delay = np.array([int((both.session==x).sum()) for x in names])
        sum_delay = np.array([float(pair.loc[both.session==x].sum()) for x in names])

        def effects(indices):
            aa = ca[indices].sum(axis=-2)
            bb = cb[indices].sum(axis=-2)
            return {
                "recall_delta": aa[...,0]/(aa[...,0]+aa[...,1]) - bb[...,0]/(bb[...,0]+bb[...,1]),
                "event_f1_delta": 2*aa[...,0]/(2*aa[...,0]+aa[...,1]+aa[...,2]) - 2*bb[...,0]/(2*bb[...,0]+bb[...,1]+bb[...,2]),
                "normal_fa_per_hour_delta": 3600*(aa[...,3]/aa[...,4] - bb[...,3]/bb[...,4]),
                "mean_delay_common_delta_seconds": sum_delay[indices].sum(axis=-1)/n_delay[indices].sum(axis=-1),
            }

        observed = effects(np.arange(len(names)))
        boot = effects(resampling)
        for metric, value in observed.items():
            bounds = np.quantile(boot[metric], [.025, .975])
            rows.append(dict(gru=model, baseline=baseline, measure=metric, estimate=value,
                paired_session_bootstrap_pct_95_low=bounds[0], paired_session_bootstrap_pct_95_high=bounds[1],
                enumerated_draws=len(resampling), common_detected=len(both), gru_only=n10, baseline_only=n01,
                both_missed=int((~a & ~b).sum()), two_sided_exact_mcnemar_event_independence=p_value
                if metric=="recall_delta" else None, median_paired_delay_delta_seconds=float(pair.median())
                if metric=="mean_delay_common_delta_seconds" else None))
        for dropped in range(len(names)):
            ix = np.delete(np.arange(len(names)), dropped)
            jackknife.append(dict(baseline=baseline, omitted_session=names[dropped], **effects(ix)))
    write_table("posthoc_paired_inference", rows)
    write_table("posthoc_paired_delays", paired_delays)
    write_table("posthoc_leave_one_session_out", jackknife)
    seeds = summary.loc[summary.model_id.str.startswith("gru")]
    write_table("posthoc_seed_stability", [
        dict(metric=k, n_seeds=len(seeds), mean=seeds[k].mean(), std_sample_ddof1=seeds[k].std(ddof=1),
             std_population_ddof0=seeds[k].std(ddof=0), minimum=seeds[k].min(), maximum=seeds[k].max())
        for k in ["operating_threshold", "tp_detected", "event_precision", "event_recall", "event_f1",
                  "normal_fa_events_per_hour", "point_fpr", "delay_mean_sec"]])


def architecture():
    model = OneStepGRU()
    batch = torch.zeros((2, 30, 79))
    with torch.no_grad():
        sequence, hn = model.gru(batch)
        output = model(batch)
    write_table("gru_tensors", [
        dict(tensor="input", observed=str(tuple(batch.shape)), general="(B, 30, 79)"),
        dict(tensor="implicit h0", general="(1, B, 64)"),
        dict(tensor="sequence output", observed=str(tuple(sequence.shape)), general="(B, 30, 64)"),
        dict(tensor="h_n", observed=str(tuple(hn.shape)), general="(1, B, 64)"),
        dict(tensor="h_n[-1]", observed=str(tuple(hn[-1].shape)), general="(B, 64)"),
        dict(tensor="prediction", observed=str(tuple(output.shape)), general="(B, 79)"),
    ])
    write_table("gru_parameters", [dict(parameter=n, shape=str(tuple(p.shape)), count=p.numel())
                                  for n,p in model.named_parameters()])
    fig, ax = plt.subplots(figsize=(10, 2.7))
    ax.axis("off")
    blocks = [(0.11, "Window\nB × 30 × 79"), (.35, "1-layer GRU\nhidden size 64"),
              (.62, "Last hidden state\nB × 64"), (.88, "Linear 64 → 79\nprediction B × 79")]
    for x, label in blocks:
        ax.text(x, .68, label, ha="center", va="center", fontsize=10, transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=.55", fc="#eaf2f6", ec="#32648b"))
    for left, right in zip(blocks, blocks[1:]):
        ax.annotate("", xy=(right[0]-.105,.68), xytext=(left[0]+.096,.68), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="->", lw=1.4, color="#32648b"))
    ax.text(.51,.2,"Training  ·  MSE against target row                       Evaluation  ·  RMSE per target row",
            ha="center", transform=ax.transAxes, fontsize=10)
    savefig(fig, "gru_architecture")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    mpl = {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    plt.rcParams.update(mpl)
    result = dict(platform=platform.platform(), processor=platform.processor(),
        logical_cores=psutil.cpu_count(), physical_cores=psutil.cpu_count(logical=False),
        ram_bytes=psutil.virtual_memory().total, python=sys.version, torch=torch.__version__,
        torch_config=torch.__config__.show(), torch_threads=torch.get_num_threads(),
        torch_interop_threads=torch.get_num_interop_threads(), numpy=np.__version__, pandas=pd.__version__,
        cpu_identifier=os.environ.get("PROCESSOR_IDENTIFIER"), joblib=joblib.__version__)
    with threadpool_limits(limits=4):
        result["threadpool_info"] = threadpool_info()
        write_json("environment", result)
        thresholds, meta, _ = load_inputs()
        scaler = joblib.load(ROOT / "models/preprocessing/scaler.joblib")
        assert scaler.n_features_in_==79 and int(scaler.n_samples_seen_)==442802
        architecture()
        shutil.copyfile(ROOT / "results/figures/gru/fig_02_training_loss_curves.png",
                        OUT / "figures/training_curves_archived.png")
        sessions = scan(scaler, meta["ordered_feature_names"])
        if not args.data_only:
            replay(sessions, thresholds)


if __name__ == "__main__":
    main()

