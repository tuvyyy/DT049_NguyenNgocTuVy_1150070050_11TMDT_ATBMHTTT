"""Verify the evaluation, output hashes and prediction alignment before delivery."""

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_lstm import frozen_inputs
from experiment_inputs import (DEVICE, HERE, configure_runtime, digest, git, json_read,
                               load_scaler, read_session, settings, verify_protection)
from gru_inference import score_gru
from train_lstm import checkpoint_model


def check():
    out = HERE
    conf = settings()
    configure_runtime(conf)
    package, entries = frozen_inputs(out, conf)
    execution = json_read(out / "evidence/evaluation.json")
    assert execution["freeze_sha256"] == digest(out / "thresholds/frozen.json")
    assert package["frozen_utc"] <= execution["evaluation_started_utc"]
    assert execution["seeds"] == [42, 43, 44]
    assert execution["sessions"] == ["test1", "test2", "test3", "test4", "test5"]
    preprocessing = pd.read_csv(out / "tables/preprocessing_test.csv")
    assert len(preprocessing) == 5 and int(preprocessing.rows.sum()) == 402005
    result = pd.read_csv(out / "tables/replay_summary.csv")
    assert len(result) == 3 and (result.evaluable_attacks == 50).all()
    assert (result.total_scored_transitions == 401855).all()
    assert (result.tp_detected + result.fn_missed == 50).all()
    events = pd.read_csv(out / "tables/events_50.csv")
    assert len(events) == 50 and events.event_id.is_unique
    sensitivity = pd.read_csv(out / "tables/overlap_sensitivity.csv")
    assert len(sensitivity) == 8 and (sensitivity.total_scored_transitions == 358653).all()
    scaler, cols = load_scaler()
    features, test1_timestamps, test1_labels, _ = read_session("test1", scaler, cols, test=True)
    for entry, record in entries:
        seed = entry["seed"]
        model, checkpoint, _ = checkpoint_model(out / record["checkpoint"])
        assert model.count_parameters() == 33505 and checkpoint["seed"] == seed
        assert checkpoint["epoch"] == record["best_epoch"]
        history = pd.read_csv(out / "history" / f"seed{seed}_history.csv")
        assert len(history) == record["stop_epoch"] and history.epoch.tolist() == list(range(1, len(history)+1))
        assert int(history.loc[history.best_checkpoint, "epoch"].max()) == record["best_epoch"]
        logs = json_read(out / "evidence" / "test_logs" / f"seed{seed}.json")
        assert logs["archived_threshold"] == entry["threshold"]
        raw_count = 0
        removed = 0
        for session in logs["sessions"]:
            path = out / session["prediction"]
            assert digest(path) == session["prediction_sha256"]
            with np.load(path, allow_pickle=False) as saved:
                assert np.array_equal(saved["predicted_alarm"], saved["rmse"] > entry["threshold"])
                assert saved["source_target_row"][0] == 30
                assert np.all(np.diff(saved["timestamp"].astype("int64")) == 1)
                assert not saved["attack"][saved["overlap_window_excluded"]].any()
                assert saved["threshold"].item() == entry["threshold"]
                raw_count += len(saved["rmse"])
                removed += int(saved["overlap_window_excluded"].sum())
                if session["session"] == "test1":
                    np.testing.assert_array_equal(test1_timestamps[30:], saved["timestamp"])
                    np.testing.assert_array_equal(test1_labels[0][30:], saved["attack"])
                    reproduced = score_gru(features[:542], model, DEVICE, batch_size=512)
                    np.testing.assert_array_equal(reproduced, saved["rmse"][:512])
        assert raw_count == 401855 and removed == 43202
        assert int(events[f"lstm_seed{seed}_detected"].sum()) == int(result.loc[
            result.model_id.eq(f"lstm_seed{seed}"), "tp_detected"].iloc[0])
        print(f"Seed {seed}: checkpoint, history, calibration, five score archives, overlap and first batch verified.",
              flush=True)
    for code in out.rglob("*.py"):
        ast.parse(code.read_text(encoding="utf-8-sig"), filename=str(code))
    assert git("rev-parse", "HEAD") == conf["audited_commit"]
    assert not git("status", "--porcelain", "--untracked-files=no")
    print(f"Protected files: {verify_protection(out)} unchanged. All experiment code parses.", flush=True)


def links():
    for path in [HERE / "README.md", HERE / "EXPERIMENT_REPORT.md"]:
        for target in re.findall(r"\]\(([^()]+)\)", path.read_text(encoding="utf-8-sig")):
            if "://" not in target:
                resolved = (path.parent / target.split("#")[0])
                if not resolved.is_file():
                    raise FileNotFoundError(resolved)
    inventory = pd.read_csv(HERE / "evidence/file_inventory.csv")
    for row in inventory.itertuples():
        path = HERE / row.path
        if path.stat().st_size != row.bytes or digest(path) != row.sha256:
            raise RuntimeError(f"Inventory mismatch: {row.path}")
    for figure in (HERE / "figures").glob("*.png"):
        with figure.open("rb") as stream:
            assert stream.read(8) == b"\x89PNG\r\n\x1a\n"
    print(f"Markdown links and {len(inventory)} inventoried outputs verified.", flush=True)


if __name__ == "__main__":
    import sys
    links() if "--links" in sys.argv else check()

