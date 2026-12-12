"""Find exact cross-split HAI duplicates using timestamps and all raw feature values."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import LSTM, RAW, SEEDS, SESSIONS, csv_write

LABELS = ["attack", "attack_P1", "attack_P2", "attack_P3"]


def index(path):
    times = pd.DatetimeIndex(pd.read_csv(path, usecols=["time"], parse_dates=["time"])["time"])
    if not times.is_unique or not times.is_monotonic_increasing or times.hasnans:
        raise ValueError(f"{path.name}: timestamps must be unique, ordered and present")
    return times


def features(path):
    return [name for name in pd.read_csv(path, nrows=0).columns if name not in ["time", *LABELS]]


def exact_overlap(left, right, features_in_order):
    axes = {path: index(path) for path in [*left, *right]}
    expected = set(features_in_order)
    if any(set(features(path)) != expected for path in axes):
        raise ValueError("Feature schemas differ. Supply a verified feature crosswalk before comparing rows.")
    duplicate = {path: np.zeros(len(axes[path]), dtype=bool) for path in right}
    rows = []
    for a in left:
        values_a = None
        for b in right:
            common = axes[a].intersection(axes[b], sort=False)
            size = len(common)
            equal_count = 0
            if size:
                if values_a is None:
                    values_a = pd.read_csv(a, usecols=features_in_order, float_precision="round_trip")
                values_b = pd.read_csv(b, usecols=features_in_order, float_precision="round_trip")
                ra, rb = axes[a].get_indexer(common), axes[b].get_indexer(common)
                x = values_a.iloc[ra][features_in_order].to_numpy(dtype=np.float64)
                y = values_b.iloc[rb][features_in_order].to_numpy(dtype=np.float64)
                if not np.isfinite(x).all() or not np.isfinite(y).all():
                    raise ValueError("Intersecting features contain non-finite data")
                equal = np.equal(x, y).all(axis=1)
                duplicate[b][rb[equal]] = True
                equal_count = int(equal.sum())
            rows.append(dict(train=a.name, test=b.name, intersecting_timestamps=size,
                             exact_rows=equal_count, timestamp_only=size-equal_count,
                             first_timestamp=common[0] if size else None, last_timestamp=common[-1] if size else None))
    return rows, duplicate


def dt049():
    left = [RAW / f"train{i}.csv.gz" for i in (1, 2, 3)]
    right = [RAW / f"{name}.csv.gz" for name in SESSIONS]
    columns = features(left[0])
    if len(columns) != 79:
        raise ValueError(f"Expected 79 source features, got {len(columns)}")
    pairs, masks = exact_overlap(left, right, columns)
    coverage, archive_masks = [], {}
    for path, session in zip(right, SESSIONS):
        duplicate = masks[path]
        excluded = np.lib.stride_tricks.sliding_window_view(duplicate, 31).any(axis=1)
        labels = pd.read_csv(path, usecols=LABELS).to_numpy()
        if np.any(labels[duplicate]) or np.any(labels[30:][excluded]):
            raise ValueError(f"Non-normal overlap for {session}")
        for seed in SEEDS:
            with np.load(LSTM / f"predictions/seed{seed}/{session}.npz") as data:
                if not np.array_equal(excluded, data["overlap_window_excluded"]):
                    raise ValueError(f"Archive window mask mismatch: {session}/{seed}")
        archive_masks[session] = excluded
        event_count = int(np.sum((labels[:, 0] == 1) & np.r_[True, labels[:-1, 0] == 0]))
        coverage.append(dict(session=session, exact_raw_rows=int(duplicate.sum()),
                             duplicate_scored_targets=int(duplicate[30:].sum()),
                             excluded_windows=int(excluded.sum()), retained_windows=int((~excluded).sum()),
                             additional_windows_due_to_input=int((excluded & ~duplicate[30:]).sum()),
                             attack_events=event_count))
    totals = np.sum([list(row.values())[1:6] for row in coverage], axis=0).tolist()
    if totals != [43202, 43172, 43202, 358653, 30] or sum(r["attack_events"] for r in coverage) != 50:
        raise ValueError(f"Unexpected exact-match totals: {totals}")
    csv_write("overlap_exact_pairs", pairs)
    csv_write("overlap_counts", coverage)
    print("Verified raw rows, scored targets, excluded windows, retained windows and input-only windows:", totals)
    print("WARNING: DT049 development and test splits overlap. All 50 attack events retained.")
    return archive_masks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--left", type=Path, nargs="+")
    p.add_argument("--right", type=Path, nargs="+")
    p.add_argument("--require-independent", action="store_true")
    args = p.parse_args()
    if bool(args.left) != bool(args.right):
        p.error("--left and --right must be supplied together")
    try:
        if args.left:
            cols = features(args.left[0])
            rows, masks = exact_overlap(args.left, args.right, cols)
            csv_write("custom_overlap_pairs", rows)
            found = any(x.any() for x in masks.values()) or any(row["intersecting_timestamps"] for row in rows)
        else:
            found = any(x.any() for x in dt049().values())
        if found:
            print("WARNING: cross-split timestamp or exact feature overlap found", file=sys.stderr)
        return 2 if args.require_independent and found else 0
    except ValueError as exc:
        p.exit(2, f"{exc}\n")


if __name__ == "__main__":
    sys.exit(main())
