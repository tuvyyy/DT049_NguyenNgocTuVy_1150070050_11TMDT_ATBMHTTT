"""Generate supplemental post hoc outputs from the completed DT049 replay."""
import argparse
import subprocess
import sys

from replay_audit import *
from sklearn.metrics import auc, average_precision_score, precision_recall_curve

ETAPR_COMMIT = "af9e7aed35cfd160cbe0d04c8ec4c102502cb677"


def extra_metrics(scores, etapr_repo):
    etapr = None
    if etapr_repo:
        sha = subprocess.check_output(["git", "-C", str(etapr_repo), "rev-parse", "HEAD"], text=True).strip()
        assert sha == ETAPR_COMMIT
        sys.path.insert(0, str(etapr_repo))
        from eTaPR_pkg import etapr
        import cv2
        write_json("etapr_environment", dict(commit=sha, opencv=cv2.__version__, theta_p=.7, theta_r=.1, delta=0))
    summary = pd.read_csv(OUT / "tables/replay_summary.csv").set_index("model_id")
    baseline = pd.read_csv(OUT / "tables/posthoc_paired_inference.csv")
    mask = baseline.measure == "recall_delta"
    adjusted = baseline.loc[mask, "two_sided_exact_mcnemar_event_independence"].sort_values()
    baseline.loc[adjusted.index, "mcnemar_holm_two_baselines"] = np.minimum(
        1, np.maximum.accumulate(adjusted.to_numpy() * np.arange(len(adjusted), 0, -1)))
    write_table("posthoc_paired_inference", baseline)

    plot, ax = plt.subplots(figsize=(8.6, 5.1))
    data = []
    sessions = [f"test{i}" for i in range(1, 6)]
    for model in MODELS:
        th = summary.at[model, "operating_threshold"]
        labels = [scores[f"{s}_attack"] for s in sessions]
        values = [scores[f"{s}_{model}"] for s in sessions]
        for name, y, v in zip([*sessions, "all_pooled"], [*labels, np.concatenate(labels)], [*values, np.concatenate(values)]):
            alarm = v > th
            point_precision, point_recall, _ = precision_recall_curve(y, v)
            ap = average_precision_score(y, v)
            positive = int(y.sum())
            fp = int(np.sum(alarm & (y==0)))
            row = dict(model_id=model, session=name, threshold=th, points=len(y), positives=positive,
                       point_fpr=fp/(len(y)-positive), average_precision=ap,
                       trapezoidal_pr_auc=auc(point_recall, point_precision))
            if etapr is not None:
                y_e, alarms_e = y, alarm
                if name == "all_pooled":
                    # Separate sessions even if the last and first predicted rows both go high.
                    y_e = np.concatenate([np.r_[a, 0] for a in labels])
                    alarms_e = np.concatenate([np.r_[a > th, False] for a in values])
                # End both streams in a normal point so the upstream range parser always closes a run.
                result = etapr.evaluate_w_streams(np.r_[y_e, 0].tolist(), np.r_[alarms_e, False].astype(int).tolist(),
                                                  theta_p=.7, theta_r=.1, delta=0)
                row.update(eTaP=result["eTaP"], eTaR=result["eTaR"], eTaF1=result["f1"])
            if name == "all_pooled":
                assert abs(row["point_fpr"] - summary.at[model, "point_fpr"]) < 1e-12
                ax.plot(point_recall, point_precision, linewidth=1, label=f"{model} (AP {ap:.4f})")
            data.append(row)
    prevalence = np.concatenate(labels).mean()
    ax.axhline(prevalence, color="#555555", linestyle="--", label=f"Positive rate {prevalence:.4f}")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Point recall", ylabel="Point precision",
           title="Precision–recall across the common test timeline")
    ax.grid(alpha=.22)
    ax.legend()
    savefig(plot, "posthoc_point_pr")
    write_table("posthoc_additional_metrics", data)


def supplementary_figures(scores):
    events = pd.read_csv(OUT / "tables/events_50.csv")
    missed = events.loc[~events.gru_seed42_detected]
    fig, axes = plt.subplots(5, 2, figsize=(11.5, 12.2))
    for ax, ev in zip(axes.flat, missed.itertuples()):
        name = ev.session
        start = np.searchsorted(scores[f"{name}_timestamps"], np.datetime64(ev.start, "s"))
        end = start+ev.duration_seconds
        lo, hi = max(0, start-30), min(len(scores[f"{name}_attack"]), end+30)
        x = np.arange(lo-start, hi-start)
        y = scores[f"{name}_gru_seed42"][lo:hi]
        label = scores[f"{name}_attack"][lo:hi]
        ax.fill_between(x, 0, 1, where=label==1, transform=ax.get_xaxis_transform(),
                        step="mid", color="#efad6f", alpha=.30)
        ax.plot(x, y, color="#16726b", linewidth=1)
        ax.axhline(ev.gru_seed42_threshold, color="#343434", linestyle="--", linewidth=.8)
        ax.set(title=f"{ev.event_id}    peak {ev.gru_seed42_peak_rmse:.4f}", ylabel="RMSE")
    for ax in axes[-1]:
        ax.set_xlabel("Seconds from attack onset")
    fig.suptitle("GRU seed 42 missed events    |    Shading marks attack labels", fontweight="bold")
    fig.tight_layout()
    savefig(fig, "gru_seed42_missed_all")

    signals = ["P1_FT01", "P2_SIT01", "P3_LIT01"]
    raw = pd.read_csv(RAW / "test1.csv.gz", usecols=["time", "attack", *signals])
    start = int(np.flatnonzero(np.diff(np.r_[0, raw.attack.to_numpy()])==1)[1])
    lo, hi = start-90, start+210
    x = np.arange(lo-start, hi-start)
    sample = raw.iloc[lo:hi]
    d = events.duration_seconds.to_numpy()
    fig = plt.figure(figsize=(10, 8))
    layout = fig.add_gridspec(4, 1, height_ratios=[1.4, 1, 1, 1])
    ax = fig.add_subplot(layout[0])
    ax.hist(d, bins=np.histogram_bin_edges(d, bins="fd"), color="#32648b", edgecolor="white")
    ax.set(title="Attack event durations across test1–test5", xlabel="Seconds", ylabel="Events")
    for j, signal in enumerate(signals, start=1):
        ax = fig.add_subplot(layout[j])
        ax.plot(x, sample[signal], color="#226e7e", linewidth=1)
        ax.fill_between(x, 0, 1, where=sample.attack.to_numpy()==1,
                        transform=ax.get_xaxis_transform(), color="#efad6f", alpha=.30, step="mid")
        ax.set_ylabel(signal)
        if j==1:
            ax.set_title("Raw CSV signals around test1_atk_02")
        if j==len(signals):
            ax.set_xlabel("Seconds from attack onset")
    fig.tight_layout()
    savefig(fig, "dataset_durations_and_raw_signals")

    # Inclusive time range is exact for these recordings because there were no intra-file gaps.
    profile = pd.read_csv(OUT / "tables/dataset_sessions.csv", parse_dates=["first_timestamp", "last_timestamp"])
    assert profile.timestamp_gaps.sum() == 0 and profile.duplicate_timestamps.sum() == 0
    overlaps = []
    cols = read_json(ROOT / "models/preprocessing/scaler_metadata.json")["ordered_feature_names"]
    for a, b in combinations(profile.itertuples(), 2):
        start = max(a.first_timestamp, b.first_timestamp)
        end = min(a.last_timestamp, b.last_timestamp)
        overlap = max(0, int((end-start).total_seconds())+1)
        row = dict(session_a=a.session, session_b=b.session, intersecting_timestamps=overlap)
        if overlap:
            blocks = []
            for entry in (a, b):
                df = pd.read_csv(RAW / f"{entry.session}.csv.gz", usecols=["time", "attack", *cols])
                start_i = int((start-entry.first_timestamp).total_seconds())
                blocks.append(df.iloc[start_i:start_i+overlap])
            values = [block[cols].to_numpy(dtype=np.float64) for block in blocks]
            equivalent = np.all(values[0]==values[1], axis=1)
            row.update(overlap_first=str(start), overlap_last=str(end),
                       identical_79_feature_rows=int(equivalent.sum()),
                       distinct_signal_vectors=int((~equivalent).sum()),
                       attack_rows_session_a=int(blocks[0].attack.sum()),
                       attack_rows_session_b=int(blocks[1].attack.sum()))
        overlaps.append(row)
    write_table("cross_session_timestamps", overlaps)


def main_extra():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--etapr-repo", type=Path)
    parser.add_argument("--extra-package-path", type=Path)
    args = parser.parse_args()
    if args.extra_package_path:
        sys.path.insert(0, str(args.extra_package_path))
    with np.load(OUT / "evidence/test_scores.npz", allow_pickle=False) as scores:
        extra_metrics(scores, args.etapr_repo)
        supplementary_figures(scores)
    print("Supplemental metrics, plots and timestamp comparison complete.", flush=True)


if __name__ == "__main__":
    main_extra()

