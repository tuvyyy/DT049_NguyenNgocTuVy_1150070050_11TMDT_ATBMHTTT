"""Evaluate only the three pre-frozen LSTM runs and reuse the published GRU replay."""

import argparse
import json
from time import perf_counter

import numpy as np
import pandas as pd
from filelock import FileLock

from experiment_inputs import (
    AUDIT, CONFIG, DEVICE, HERE, atomic_json, configure_runtime, digest, environment, json_read,
    load_scaler, preflight, read_session, settings, verify_protection, write_rows,
)
from gru_inference import score_gru
from lstm_evaluation import aggregate, overlap_masks, point_metrics, score_session
from train_lstm import checkpoint_model, monitor_rss, utc_now

REFERENCE_IDS = ["persistence", "ridge", "gru_seed42", "gru_seed43", "gru_seed44"]


def frozen_inputs(out, conf):
    package = json_read(out / "thresholds/frozen.json")
    if package["config_sha256"] != digest(CONFIG):
        raise RuntimeError("The experiment configuration changed after threshold freeze.")
    seeds = [entry["seed"] for entry in package["seeds"]]
    if seeds != conf["training"]["seeds"]:
        raise RuntimeError("All three seeds must be frozen before evaluation.")
    verified = []
    for entry in package["seeds"]:
        seed = entry["seed"]
        meta_path = out / "history" / f"seed{seed}_metadata.json"
        meta = json_read(meta_path)
        record = meta["training"]
        checkpoint = out / record["checkpoint"]
        score_path = out / entry["score_path"]
        if (
            entry != meta["calibration"]
            or entry["calibration_session"] != "train3"
            or entry["quantile"] != conf["calibration"]["quantile"]
            or entry["method"] != conf["calibration"]["method"]
            or entry["checkpoint_sha256"] != digest(checkpoint)
            or entry["score_sha256"] != digest(score_path)
            or entry["checkpoint_epoch"] != record["best_epoch"]
        ):
            raise RuntimeError(f"Invalid freeze for seed {seed}.")
        scores = np.load(score_path, allow_pickle=False)
        if (len(scores) != 478771 or str(scores.dtype) != "float32"
                or entry["threshold"] != float(np.quantile(scores, .999, method="linear"))):
            raise RuntimeError(f"Stored scores do not support the frozen threshold for seed {seed}.")
        verified.append((entry, record))
    return package, verified


def save_prediction(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".npz.tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **values)
    temp.replace(path)


def summarize_model(model_id, threshold, sessions, scores, results, masks=None):
    labels = np.concatenate([record[2][0][30:] if masks is None else record[2][0][30:][masks[name]]
                             for name, record in sessions.items()])
    scores_all = np.concatenate([vector if masks is None else vector[masks[name]] for name, vector in scores.items()])
    delay = [value for result in results.values() for value in result.delays]
    rows = [result.metrics for result in results.values()]
    return dict(model_id=model_id, operating_threshold=threshold,
                **aggregate(rows, delay), **point_metrics(labels, scores_all))


def score_saved_references(sessions, masks, references):
    sensitivity = []
    score_file = AUDIT / "evidence/test_scores.npz"
    with np.load(score_file, allow_pickle=False) as stored:
        for name, (_, timestamps, labels, _) in sessions.items():
            if not (np.array_equal(stored[f"{name}_timestamps"], timestamps[30:])
                    and np.array_equal(stored[f"{name}_attack"], labels[0][30:])):
                raise RuntimeError(f"Stored reference scores are misaligned for {name}.")
        for row in references.itertuples(index=False):
            scores = {name: stored[f"{name}_{row.model_id}"] for name in sessions}
            results = {
                name: score_session(name, row.model_id, scores[name], timestamps, labels,
                                    row.operating_threshold, masks[name])
                for name, (_, timestamps, labels, _) in sessions.items()
            }
            combined = summarize_model(row.model_id, row.operating_threshold, sessions, scores, results, masks)
            sensitivity.append(combined)
    return sensitivity


def run_evaluation(out, conf, package, verified):
    if (out / "evidence/evaluation.json").is_file():
        raise FileExistsError("Evaluation has a completion manifest. Use the stored tables and scores.")
    test_started = utc_now()
    env = environment()
    atomic_json(out / "evidence/evaluation_environment.json", env)
    scaler, cols = load_scaler()
    sessions = {name: read_session(name, scaler, cols, test=True) for name in conf["test"]["sessions"]}
    preprocessing = [
        dict(session=name, rows=len(features), seconds=seconds, features=features.shape[1], dtype=str(features.dtype))
        for name, (features, _, _, seconds) in sessions.items()
    ]
    write_rows(out / "tables/preprocessing_test.csv", preprocessing)
    masks, coverage = overlap_masks({name: record[1] for name, record in sessions.items()})
    if sum(row["windows_excluded"] for row in coverage) != 43202:
        raise RuntimeError("Unexpected count of windows overlapping a development observation.")
    write_rows(out / "tables/overlap_window_coverage.csv", coverage)

    references = pd.read_csv(AUDIT / "tables/replay_summary.csv")
    if list(references.model_id) != REFERENCE_IDS:
        raise RuntimeError("Unexpected reference-model set in the audited replay.")
    sensitivity = score_saved_references(sessions, masks, references)
    attack_table = pd.read_csv(AUDIT / "tables/events_50.csv").set_index("event_id")
    summaries, per_session, costs, alarms, test_logs = [], [], [], [], []
    for entry, record in verified:
        seed = entry["seed"]
        model_id = f"lstm_seed{seed}"
        cutoff = entry["threshold"]
        model, checkpoint, load_seconds = checkpoint_model(out / record["checkpoint"])
        if (checkpoint["seed"], checkpoint["epoch"], model.count_parameters()) != (
            seed, entry["checkpoint_epoch"], conf["model"]["trainable_parameters"]
        ):
            raise RuntimeError(f"Unexpected checkpoint metadata for {model_id}.")
        per_model_costs, raw_scores, full, restricted, event_metrics = [], {}, {}, {}, {}
        for name, (features, timestamps, labels, prep_time) in sessions.items():
            started = perf_counter()
            with monitor_rss() as rss:
                vector = score_gru(features, model, DEVICE, batch_size=conf["training"]["evaluation_batch_size"])
            spent = perf_counter() - started
            raw_scores[name] = vector
            primary = score_session(name, model_id, vector, timestamps, labels, cutoff)
            full[name] = primary
            restricted[name] = score_session(name, model_id, vector, timestamps, labels, cutoff, masks[name])
            per_session.append(primary.metrics)
            alarms.extend(primary.alarms)
            target_indices = np.arange(30, len(timestamps), dtype=np.int32)
            path = out / "predictions" / f"seed{seed}" / f"{name}.npz"
            save_prediction(path, timestamp=timestamps[30:], source_target_row=target_indices,
                            rmse=vector, predicted_alarm=vector > cutoff, threshold=np.array(cutoff),
                            overlap_window_excluded=~masks[name], **dict(zip(
                                ["attack", "attack_P1", "attack_P2", "attack_P3"], [values[30:] for values in labels])))
            per_model_costs.append(dict(
                model_id=model_id, seed=seed, session=name, scored_targets=len(vector),
                inference_seconds=spent, targets_per_second=len(vector) / spent,
                preprocessing_seconds_shared=prep_time, checkpoint_bytes=record["checkpoint_bytes"],
                parameters=model.count_parameters(), **rss,
            ))
            msg = (f"{name} {model_id}: {len(vector)} targets, {primary.metrics['tp_events']}/"
                   f"{primary.metrics['evaluable_attacks']} hits, {spent:.3f}s")
            print(msg, flush=True)
            test_logs.append(dict(model_id=model_id, session=name, metrics=primary.metrics,
                                  prediction=path.relative_to(out).as_posix(), prediction_sha256=digest(path)))
            for event_id, event in primary.events.items():
                ref = attack_table.loc[event_id]
                if (ref["session"] != name or pd.Timestamp(ref["start"]) != event["start"]
                        or pd.Timestamp(ref["end"]) != event["end"]
                        or int(ref["duration_seconds"]) != event["duration_seconds"]):
                    raise RuntimeError(f"Event does not match the frozen event catalog: {event_id}.")
                event_metrics[event_id] = {
                    f"{model_id}_{key}": event[key]
                    for key in ("detected", "delay_seconds", "matched_alarm_id", "peak_rmse", "threshold")
                }
        if set(event_metrics) != set(attack_table.index):
            raise RuntimeError(f"Incorrect event IDs for {model_id}.")
        attack_table = attack_table.join(pd.DataFrame.from_dict(event_metrics, orient="index"), validate="one_to_one")
        seed_log = out / "evidence" / "test_logs" / f"seed{seed}.json"
        # Pandas/numpy metrics may be missing for a session without a detection.
        safe_seed_log = pd.DataFrame([
            {"session": item["session"], "prediction": item["prediction"],
             "prediction_sha256": item["prediction_sha256"], **item["metrics"]}
            for item in test_logs if item["model_id"] == model_id
        ]).to_json(orient="records")
        atomic_json(seed_log, dict(seed=seed, archived_threshold=cutoff, test_started_utc=test_started,
                                   model_load_seconds=load_seconds, sessions=json.loads(safe_seed_log)))

        summary = summarize_model(model_id, cutoff, sessions, raw_scores, full)
        if (summary["total_scored_transitions"], summary["evaluable_attacks"]) != (
            conf["test"]["scored_targets"], conf["test"]["events"]
        ):
            raise RuntimeError("The primary timeline or attack count differs from the benchmark.")
        summaries.append(summary)
        sensitivity.append(summarize_model(model_id, cutoff, sessions, raw_scores, restricted, masks))
        costs.extend(per_model_costs)
        seconds = sum(row["inference_seconds"] for row in per_model_costs)
        total_targets = sum(row["scored_targets"] for row in per_model_costs)
        costs.append(dict(model_id=model_id, seed=seed, session="all", scored_targets=total_targets,
                          inference_seconds=seconds, targets_per_second=total_targets / seconds,
                          preprocessing_seconds_shared=sum(item["seconds"] for item in preprocessing),
                          model_load_seconds=load_seconds, peak_rss_mib=max(row["peak_rss_mib"] for row in per_model_costs),
                          parameters=model.count_parameters(), checkpoint_bytes=record["checkpoint_bytes"]))
    expected_model_columns = [f"lstm_seed{seed}_detected" for seed in conf["training"]["seeds"]]
    if len(attack_table) != 50 or attack_table[expected_model_columns].isna().any().any():
        raise RuntimeError("Some events are missing from the combined event table.")
    write_rows(out / "tables/replay_summary.csv", summaries)
    write_rows(out / "tables/replay_per_session.csv", per_session)
    write_rows(out / "tables/events_50.csv", attack_table.reset_index())
    write_rows(out / "tables/inference_cost.csv", costs)
    write_rows(out / "tables/lstm_alarm_events.csv", alarms)
    write_rows(out / "tables/overlap_sensitivity.csv", sensitivity)
    verified_count = verify_protection(out)
    atomic_json(out / "evidence/evaluation.json", dict(
        evaluation_started_utc=test_started, evaluation_completed_utc=utc_now(), freeze_utc=package["frozen_utc"],
        freeze_sha256=digest(out / "thresholds/frozen.json"), seeds=conf["training"]["seeds"], sessions=list(sessions),
        score_points_per_seed=conf["test"]["scored_targets"], event_count=50, preserved_files=verified_count,
        benchmark_reference="audit_final/tables/replay_summary.csv",
        evaluator_source_sha256={name: digest(out / name) for name in ["evaluate_lstm.py", "lstm_evaluation.py"]},
        score_rmse="Subtract and accumulate as float64, save float32 through the shared GRU inference helper.",
        overlap_rule="Exclude a test target if its W inputs or the target shares timestamp and all 79 raw features with train1/train2.",
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    conf = settings()
    with FileLock(str(HERE / ".experiment.lock"), timeout=0):
        preflight(HERE, conf)
        package, verified = frozen_inputs(HERE, conf)
        configure_runtime(conf)
        run_evaluation(HERE, conf, package, verified)


if __name__ == "__main__":
    main()

