"""Compare the three LSTM runs with the fixed GRU replay and summarize pairs."""

from itertools import product

import numpy as np
import pandas as pd

from experiment_inputs import AUDIT, HERE, write_rows

METRICS = [
    "tp_detected", "fn_missed", "event_precision", "event_recall", "event_f1",
    "normal_fa_events_per_hour", "point_fpr", "point_ap", "delay_mean_sec", "delay_median_sec",
]
SEEDS = [42, 43, 44]


def comparison_tables(out):
    archived = pd.read_csv(AUDIT / "tables/replay_summary.csv")
    added_metrics = pd.read_csv(AUDIT / "tables/posthoc_additional_metrics.csv")
    archived = archived.merge(added_metrics.loc[added_metrics.session.eq("all_pooled"),
        ["model_id", "average_precision", "trapezoidal_pr_auc"]].rename(columns={"average_precision": "point_ap"}),
        on="model_id", validate="one_to_one")
    past_cost = pd.read_csv(AUDIT / "tables/inference_cost.csv")
    past_cost = past_cost.loc[past_cost.session.eq("all"), ["model_id", "parameters", "time_seconds"]]
    archived = archived.merge(past_cost.rename(columns={"time_seconds": "inference_seconds"}),
                              on="model_id", validate="one_to_one")
    archived["measurement_source"] = "archived DT049 replay"
    fresh = pd.read_csv(out / "tables/replay_summary.csv")
    live_cost = pd.read_csv(out / "tables/inference_cost.csv")
    fresh = fresh.merge(live_cost.loc[live_cost.session.eq("all"), ["model_id", "parameters", "inference_seconds"]],
                        on="model_id", validate="one_to_one")
    fresh["measurement_source"] = "LSTM experiment on Windows"
    comparison = pd.concat([archived, fresh], ignore_index=True)
    comparison["family"] = comparison.model_id.str.split("_").str[0]
    comparison["seed"] = comparison.model_id.str.extract(r"seed(\d+)")[0].astype("Int64")
    columns = ["model_id", "family", "seed", "parameters", "operating_threshold", *METRICS,
               "event_level_fp", "normal_fa_events", "false_positive_alarm_seconds_per_hour",
               "delay_std_sec", "trapezoidal_pr_auc", "inference_seconds", "measurement_source"]
    write_rows(out / "tables/model_comparison.csv", comparison[columns])
    stability = []
    for family in ["gru", "lstm"]:
        block = comparison.loc[comparison.family.eq(family)]
        for metric in ["operating_threshold", *METRICS]:
            values = block[metric]
            stability.append(dict(family=family, metric=metric, seed_count=int(values.count()), mean=values.mean(),
                                  sample_sd=values.std(ddof=1), minimum=values.min(), maximum=values.max()))
    write_rows(out / "tables/seed_stability.csv", stability)
    current_sessions = pd.read_csv(out / "tables/replay_per_session.csv")
    fixed_sessions = pd.read_csv(AUDIT / "tables/replay_per_session.csv")
    both_sessions = pd.concat([fixed_sessions, current_sessions], ignore_index=True)
    write_rows(out / "tables/model_comparison_per_session.csv", both_sessions)
    return comparison, pd.DataFrame(stability), both_sessions


def pair_events(out):
    frame = pd.read_csv(out / "tables/events_50.csv")
    rows = []
    for seed in SEEDS:
        for event in frame.to_dict("records"):
            g = f"gru_seed{seed}"
            l = f"lstm_seed{seed}"
            old, new = event[f"{g}_detected"], event[f"{l}_detected"]
            if old and new:
                result = "both_detected"
            elif old:
                result = "gru_only"
            elif new:
                result = "lstm_only"
            else:
                result = "both_missed"
            previous, updated = event[f"{g}_delay_seconds"], event[f"{l}_delay_seconds"]
            rows.append(dict(
                seed=seed, event_id=event["event_id"], session=event["session"], duration_seconds=event["duration_seconds"],
                outcome=result, gru_detected=old, lstm_detected=new, gru_delay_seconds=previous, lstm_delay_seconds=updated,
                delay_delta_seconds=updated-previous if old and new else np.nan,
                gru_peak_rmse=event[f"{g}_peak_rmse"], gru_threshold=event[f"{g}_threshold"],
                lstm_peak_rmse=event[f"{l}_peak_rmse"], lstm_threshold=event[f"{l}_threshold"],
            ))
    pairs = pd.DataFrame(rows)
    write_rows(out / "tables/paired_events.csv", pairs)
    write_rows(out / "tables/gru_only_events.csv", pairs.loc[pairs.outcome.eq("gru_only")])
    write_rows(out / "tables/lstm_only_events.csv", pairs.loc[pairs.outcome.eq("lstm_only")])
    write_rows(out / "tables/same_outcome_events.csv", pairs.loc[pairs.outcome.isin(["both_detected", "both_missed"])])
    return pairs


def session_effects(blocks, ids):
    summed = blocks[ids].sum(axis=-2)
    tp, fn, fp, normal, normal_fa, normal_alarm, delay_sum, delay_n = np.moveaxis(summed, -1, 0)
    return {
        "event_f1": 2 * tp / (2 * tp + fn + fp),
        "event_recall": tp / (tp + fn),
        "fa_per_hour": 3600. * normal_fa / normal,
        "point_fpr": normal_alarm / normal,
        "mean_common_delay_seconds": np.divide(delay_sum, delay_n, out=np.full_like(delay_sum, np.nan), where=delay_n>0),
    }


def paired_analysis(out, both_sessions, pairs):
    session_names = sorted(both_sessions.session.unique())
    if len(session_names) != 5:
        raise RuntimeError("Expected five paired test sessions.")
    draws = np.array(list(product(range(len(session_names)), repeat=len(session_names))))
    observed_ids = np.arange(len(session_names))
    statements, per_session, categories = [], [], []
    all_point, all_draw = [], []
    inputs = ["tp_events", "fn_events", "event_level_fp", "normal_seconds", "normal_fa_events", "normal_alarm_seconds"]
    for seed in SEEDS:
        subset = pairs.loc[pairs.seed.eq(seed)]
        counts = subset.outcome.value_counts()
        categories.append(dict(seed=seed, **{group: int(counts.get(group, 0))
                         for group in ["both_detected", "both_missed", "lstm_only", "gru_only"]},
                         mean_delay_delta_sec=subset.delay_delta_seconds.mean(),
                         median_delay_delta_sec=subset.delay_delta_seconds.median()))
        outcome = subset.loc[subset.outcome.eq("both_detected")]
        values = {}
        for family in ["gru", "lstm"]:
            model = f"{family}_seed{seed}"
            metrics = both_sessions.loc[both_sessions.model_id.eq(model)].set_index("session").loc[session_names]
            delays = outcome.groupby("session")[f"{family}_delay_seconds"].agg(["sum", "size"]).reindex(session_names, fill_value=0)
            values[family] = np.column_stack([metrics[inputs].to_numpy(), delays[["sum", "size"]].to_numpy()]).astype(float)
        for ix, name in enumerate(session_names):
            old = session_effects(values["gru"], np.array([ix]))
            new = session_effects(values["lstm"], np.array([ix]))
            joined = subset.loc[subset.session.eq(name)]
            row = dict(seed=seed, session=name, paired_events=len(joined),
                       both_detected=int(joined.outcome.eq("both_detected").sum()),
                       both_missed=int(joined.outcome.eq("both_missed").sum()),
                       lstm_only=int(joined.outcome.eq("lstm_only").sum()),
                       gru_only=int(joined.outcome.eq("gru_only").sum()))
            for k in old:
                row.update({f"gru_{k}": old[k], f"lstm_{k}": new[k], f"delta_{k}": new[k]-old[k]})
            per_session.append(row)

        def differences(ids):
            old, new = (session_effects(values[family], ids) for family in ["gru", "lstm"])
            return {metric: new[metric] - old[metric] for metric in new}

        observed, bootstrap = differences(observed_ids), differences(draws)
        all_point.append(observed)
        all_draw.append(bootstrap)
        for metric, point in observed.items():
            statements.append(interval_row(f"seed{seed}", metric, point, bootstrap[metric], len(draws)))
    for metric in all_point[0]:
        # Seeds stay fixed. Each draw uses the same selected sessions across all three pairs.
        estimates = np.array([record[metric] for record in all_draw])
        points = [record[metric] for record in all_point]
        statements.append(interval_row("mean_of_three_fixed_seeds", metric, np.mean(points),
                                        estimates.mean(axis=0), len(draws)))
    write_rows(out / "tables/paired_detection_counts.csv", categories)
    write_rows(out / "tables/paired_per_session.csv", per_session)
    write_rows(out / "tables/paired_session_bootstrap.csv", statements)
    return pd.DataFrame(categories), pd.DataFrame(statements)


def interval_row(scope, metric, point, bootstrap, total):
    finite = bootstrap[np.isfinite(bootstrap)]
    low, high = np.quantile(finite, [.025, .975]) if len(finite) else (np.nan, np.nan)
    return dict(comparison=scope, metric=metric, lstm_minus_gru=point, lower_95=low, upper_95=high,
                unit="whole paired session", total_resamples=total, finite_resamples=len(finite),
                analysis="exploratory; five test sessions")


def main(out=HERE):
    overview, stability, sessions = comparison_tables(out)
    pairs = pair_events(out)
    categories, intervals = paired_analysis(out, sessions, pairs)
    return overview, stability, categories, intervals

