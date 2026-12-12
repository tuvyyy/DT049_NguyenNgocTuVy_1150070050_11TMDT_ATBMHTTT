"""Verify train3 quantiles and measure warmed scoring on the frozen models."""
from replay_audit import *
from baseline_persistence import compute_persistence_scores
from baseline_ridge import evaluate_ridge_scores
from train_gru import DataLoader, SessionWindowDataset, evaluate_model_on_loader


def load_features(name, columns, scaler):
    df = pd.read_csv(RAW / f"{name}.csv.gz", usecols=columns)
    return scaler.transform(df[columns].to_numpy(dtype=np.float64)).astype(np.float32)


def verify_overlap_and_delay():
    profile = pd.read_csv(OUT / "tables/dataset_sessions.csv").set_index("session")
    overlaps = pd.read_csv(OUT / "tables/cross_session_timestamps.csv")
    thresholds = pd.read_csv(OUT / "tables/replay_summary.csv").set_index("model_id").operating_threshold
    segments = {}
    assignments = []
    for row in overlaps.loc[overlaps.identical_79_feature_rows == overlaps.intersecting_timestamps].itertuples():
        if row.intersecting_timestamps == 0 or not row.session_a.startswith("train") or not row.session_b.startswith("test"):
            continue
        first_train = np.datetime64(profile.at[row.session_a, "first_timestamp"], "s")
        first_test = np.datetime64(profile.at[row.session_b, "first_timestamp"], "s")
        first_overlap = np.datetime64(row.overlap_first, "s")
        train_offset = int((first_overlap-first_train)/np.timedelta64(1, "s"))
        test_offset = int((first_overlap-first_test)/np.timedelta64(1, "s"))
        count = row.intersecting_timestamps
        n_test = int(profile.at[row.session_b, "rows"])
        duplicate = segments.setdefault(row.session_b, np.zeros(n_test, dtype=bool))
        duplicate[test_offset:test_offset+count] = True
        train_w30_count = len(range((train_offset+4)//5*5, train_offset+count-WINDOW, 5))
        assignments.append(dict(train=row.session_a, test=row.session_b, raw_exact_rows=count,
            identical_scored_target_rows=int(duplicate[WINDOW:].sum()),
            identical_complete_gru_window_and_target_rows=max(0, count-WINDOW),
            exact_training_w30_stride5_windows=train_w30_count, first=row.overlap_first, last=row.overlap_last))
    write_table("overlap_exposure", assignments)

    def runs(mask):
        return int(np.count_nonzero(np.diff(np.r_[False, mask].astype(np.int8)) == 1))

    result = []
    with np.load(OUT / "evidence/test_scores.npz", allow_pickle=False) as scores:
        for mid, th in thresholds.items():
            for category in ["repeated_target", "remaining_targets"]:
                totals = dict(normal_seconds=0, normal_alarm_seconds=0, normal_alarm_runs=0)
                for test in [f"test{i}" for i in range(1,6)]:
                    y = scores[f"{test}_attack"]
                    duplicate = segments.get(test, np.zeros(len(y)+WINDOW, bool))[WINDOW:]
                    include = duplicate if category == "repeated_target" else ~duplicate
                    normal = include & (y == 0)
                    alarm = normal & (scores[f"{test}_{mid}"] > th)
                    totals["normal_seconds"] += int(normal.sum())
                    totals["normal_alarm_seconds"] += int(alarm.sum())
                    totals["normal_alarm_runs"] += runs(alarm)
                result.append(dict(model_id=mid, target_subset=category, threshold=th, **totals,
                    normal_fa_per_hour=3600*totals["normal_alarm_runs"]/totals["normal_seconds"]))
    write_table("overlap_normal_alarm_sensitivity", result)

    t = np.arange(np.datetime64("2020-01-01T00:00:00"), np.datetime64("2020-01-01T00:01:30"),
                  np.timedelta64(1, "s"))
    labels = np.zeros(len(t), np.int8)
    labels[31:34] = 1
    labels[37:42] = 1
    score = np.zeros(len(t)-30, np.float32)
    score[0:9] = 2
    score[10] = 3
    gt = protocol.extract_ground_truth_events("synthetic", t, labels, labels, labels*0, labels*0)
    alarms = protocol.extract_predicted_alarm_events("synthetic", "fixture", score, 1, t[30:])
    match = protocol.match_events_one_to_one(gt, alarms, score>1, t[30:])
    assert len(match["matched_pairs"]) == 2
    # The first alarm ends at 00:00:38 and is matched to event 1.
    # The second alarm occurs at 00:00:40 and is matched to event 2.
    assert match["delays"]["synthetic_atk_02"] == 0
    assert (match["matched_pairs"][1][1]["start_time"]-gt[1]["effective_start"]).total_seconds() == 3
    write_json("delay_matching_edge", dict(source="synthetic fixture with two attacks",
        first_alarm_end=str(alarms[0]["end_time"]), second_alarm_start=str(alarms[1]["start_time"]),
        second_attack_start=str(gt[1]["effective_start"]), code_second_attack_delay=match["delays"]["synthetic_atk_02"],
        second_attack_delay_from_assigned_alarm=3))
    print("Overlap sensitivity and synthetic delay edge reproduced.", flush=True)


def main_extra():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warm-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    verify_overlap_and_delay()
    thresholds, meta, _execution = load_inputs()
    cols = meta["ordered_feature_names"]
    scaler = joblib.load(ROOT / "models/preprocessing/scaler.joblib")
    ridge = joblib.load(ROOT / "models/baselines/ridge.joblib")
    device = torch.device("cpu")
    with threadpool_limits(limits=4):
        test = load_features("test1", cols, scaler)
        if not args.warm_only:
            validation = load_features("train3", cols, scaler)
            val_loader = DataLoader(SessionWindowDataset([validation], window_size=WINDOW),
                                    batch_size=512, shuffle=False, num_workers=0)
        costs, quantiles = [], []
        for mid in MODELS:
            if mid == "persistence":
                scorer = protocol.score_persistence
                validation_scorer = lambda: compute_persistence_scores(validation)[0]
            elif mid == "ridge":
                scorer = lambda x: protocol.score_ridge(x, ridge)
                validation_scorer = lambda: evaluate_ridge_scores(ridge, validation)[0]
            else:
                model = OneStepGRU()
                path = ROOT / f"models/primary/gru_w30_seed{mid[-2:]}.pt"
                model.load_state_dict(torch.load(path, map_location=device, weights_only=True)["model_state_dict"])
                scorer = lambda x: protocol.score_gru(x, model, device, batch_size=512)
                validation_scorer = lambda: evaluate_model_on_loader(model, val_loader, device)[1]
            if not args.warm_only:
                scores = validation_scorer()
                q999 = float(np.quantile(scores, .999, method="linear"))
                quantiles.append(dict(model_id=mid, source="train3", targets=len(scores), recomputed_q999=q999,
                                      frozen_q999=thresholds[mid], delta=q999-thresholds[mid]))
                print(f"{mid}, train3 Q99.9 {q999} (frozen {thresholds[mid]})", flush=True)
            scorer(test[:542])
            for i in range(1, 4):
                pred, wall, rss, peak = timed(lambda: scorer(test))
                costs.append(dict(model_id=mid, repetition=i, source="test1", elapsed_seconds=wall,
                                  scored_rows=len(pred), throughput_rows_sec=len(pred)/wall,
                                  rss_before_mib=rss, peak_observed_rss_mib=peak))
            if not args.warm_only:
                write_table("validation_quantile_replay", quantiles)
            print(f"{mid}: three timed test1 repetitions complete", flush=True)
            write_table("inference_cost_warm_test1", costs)
        frame = pd.DataFrame(costs)
        write_table("inference_cost_warm_test1_summary", frame.groupby("model_id", sort=False).agg(
            median_seconds=("elapsed_seconds", "median"), median_throughput=("throughput_rows_sec", "median"),
            min_seconds=("elapsed_seconds", "min"), max_seconds=("elapsed_seconds", "max"),
            highest_observed_rss_mib=("peak_observed_rss_mib", "max")).reset_index())


if __name__ == "__main__":
    main_extra()

