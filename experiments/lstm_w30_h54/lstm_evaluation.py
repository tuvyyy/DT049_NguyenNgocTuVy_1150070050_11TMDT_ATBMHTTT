"""Adapt LSTM scores to DT049's frozen event evaluator."""

import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, precision_recall_curve

from experiment_inputs import AUDIT
import evaluate_final_test as official

sys.path.insert(0, str(AUDIT))
from replay_audit import aggregate


@dataclass
class SessionResult:
    metrics: dict
    events: dict
    alarms: list
    delays: list


def score_session(name, model_id, scores, timestamps, labels, threshold, keep=None):
    """Apply the official event extractors and matcher on the common W=30 timeline."""
    timeline = timestamps[30:]
    attack = labels[0][30:]
    if len(scores) != len(timeline) or not np.isfinite(scores).all():
        raise ValueError("Scores must be finite and aligned to target row 30 onward.")
    mask = np.ones(len(timeline), dtype=bool) if keep is None else np.asarray(keep, dtype=bool)
    if len(mask) != len(timeline) or not mask.any() or np.any((attack == 1) & ~mask):
        raise ValueError("The DT049 overlap sensitivity mask may exclude only normal targets.")
    # Keep original array indices. Excluded normal seconds also break alarm runs.
    working_scores = np.where(mask, scores, -np.inf)
    alarm_points = working_scores > threshold
    attacks = [event for event in official.extract_ground_truth_events(name, timestamps, *labels)
               if event["evaluable"]]
    alarms = official.extract_predicted_alarm_events(name, model_id, working_scores, threshold, timeline)
    false_alarms = official.extract_normal_false_alarm_events(name, alarm_points, attack, timeline)
    matching = official.match_events_one_to_one(attacks, alarms, alarm_points, timeline)
    matched_by_event = {event["event_id"]: alarm for event, alarm in matching["matched_pairs"]}
    normal = mask & (attack == 0)
    events = {}
    for event in attacks:
        start, end = event["effective_start_idx"] - 30, event["orig_end_idx"] - 30
        event_id = event["event_id"]
        alarm = matched_by_event.get(event_id)
        events[event_id] = dict(
            session=name, start=event["orig_start"], end=event["orig_end"],
            duration_seconds=event["duration_seconds"], process_set="+".join(event["process_set"]),
            detected=alarm is not None, delay_seconds=matching["delays"][event_id],
            matched_alarm_id=alarm["alarm_id"] if alarm else None,
            peak_rmse=float(scores[start:end + 1].max()), threshold=threshold,
        )
    delays = [delay for delay in matching["delays"].values() if np.isfinite(delay)]
    row = dict(
        session=name, model_id=model_id, threshold=threshold, total_rows=len(timestamps),
        scored_transitions=int(mask.sum()), evaluable_attacks=len(attacks),
        tp_events=matching["tp_count"], fn_events=matching["fn_count"], event_level_fp=matching["fp_count"],
        total_alarm_events=len(alarms), normal_seconds=int(normal.sum()), normal_fa_events=len(false_alarms),
        normal_alarm_seconds=int((alarm_points & normal).sum()),
    )
    row.update(metric_summary(row, delays))
    row.update(point_metrics(attack[mask], scores[mask]))
    return SessionResult(row, events, alarms, delays)


def metric_summary(row, delays):
    m = aggregate([row], delays)
    return dict(normal_exposure_hours=m["total_normal_hours"], event_precision=m["event_precision"],
                event_recall=m["event_recall"], event_f1=m["event_f1"],
                normal_fa_events_per_hour=m["normal_fa_events_per_hour"],
                fp_alarm_seconds_per_hour=m["false_positive_alarm_seconds_per_hour"],
                point_fpr=m["point_fpr"], mean_delay_sec=m["delay_mean_sec"],
                median_delay_sec=m["delay_median_sec"], std_delay_sec=m["delay_std_sec"])


def point_metrics(labels, scores):
    if np.any(labels == 1):
        precision, recall, _ = precision_recall_curve(labels, scores)
        return dict(point_ap=average_precision_score(labels, scores), trapezoidal_pr_auc=auc(recall, precision))
    return dict(point_ap=np.nan, trapezoidal_pr_auc=np.nan)


def overlap_masks(timelines):
    """Use exact row matches from the audited CSVs whose raw hashes are verified by preflight."""
    verified = pd.read_csv(AUDIT / "tables/cross_session_timestamps.csv")
    keep = {}
    coverage = []
    for name, timestamps in timelines.items():
        duplicate = np.zeros(len(timestamps), dtype=bool)
        matches = verified[(verified.session_a.isin(["train1", "train2"])) & (verified.session_b == name)
                           & (verified.intersecting_timestamps > 0)]
        for item in matches.itertuples():
            if item.intersecting_timestamps != item.identical_79_feature_rows:
                raise ValueError("An overlapping interval contains nonidentical rows.")
            lower, upper = (np.datetime64(stamp, "s") for stamp in (item.overlap_first, item.overlap_last))
            interval = (timestamps >= lower) & (timestamps <= upper)
            if int(interval.sum()) != item.intersecting_timestamps:
                raise ValueError("Audited overlap length no longer matches the test timeline.")
            duplicate |= interval
        keep[name] = ~np.lib.stride_tricks.sliding_window_view(duplicate, 31).any(axis=-1)
        coverage.append(dict(session=name, raw_rows_identical_to_train=int(duplicate.sum()),
                             duplicate_target_rows=int(duplicate[30:].sum()),
                             windows_excluded=int((~keep[name]).sum()), windows_retained=int(keep[name].sum())))
    return keep, coverage

