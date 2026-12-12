"""Verify the frozen DT049 resources and load arrays without modifying the repository."""

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import psutil
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

RAW = Path("data/source/hai_repo/hai-21.03")
SCALER = Path("models/preprocessing/scaler.joblib")
SCALER_METADATA = Path("models/preprocessing/scaler_metadata.json")
RESULTS = ROOT / "results/audit"
CONFIG = HERE / "config/lstm_config.yaml"
AUDIT = ROOT / "audit_final"
LABEL_COLUMNS = ["attack", "attack_P1", "attack_P2", "attack_P3"]
EXPECTED_ROWS = dict(train1=216001, train2=226801, train3=478801,
                     test1=43201, test2=118801, test3=108001, test4=39601, test5=92401)
SESSIONS = list(EXPECTED_ROWS)
EXISTING_GROUPS = ["audit_final", "models", "results", "data/source/hai_repo/hai-21.03"]
DEVICE = torch.device("cpu")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def atomic_json(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(contents, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(path)


def settings():
    conf = yaml.safe_load(CONFIG.read_text(encoding="utf-8-sig"))
    base = yaml.safe_load((ROOT / "configs/primary_gru.yaml").read_text(encoding="utf-8-sig"))
    training = conf["training"]
    shared = {
        "loss": "loss", "optimizer": "optimizer", "batch_size": "batch_size",
        "num_workers": "num_workers", "learning_rate": "learning_rate", "weight_decay": "weight_decay",
        "max_epochs": "maximum_epochs", "patience": "early_stopping_patience",
        "min_delta": "early_stopping_min_delta", "gradient_clip": "gradient_clipping_max_norm",
    }
    if any(training[lstm_key] != base["training"][gru_key] for lstm_key, gru_key in shared.items()):
        raise ValueError("The LSTM training configuration must match the audited GRU budget.")
    for key in ("device", "num_threads", "num_interop_threads"):
        if conf["environment"][key] != base["environment"][key]:
            raise ValueError(f"Expected the audited GRU setting for {key}.")
    if training["sessions"] != ["train1", "train2"] or training["validation_session"] != "train3":
        raise ValueError("The frozen development sessions are train1, train2 and train3.")
    if conf["calibration"] != {"session": "train3", "stride": 1, "quantile": .999, "method": "linear"}:
        raise ValueError("Threshold calibration requires the frozen train3-only Q99.9 rule.")
    if (training["stride"], training["validation_stride"], training["evaluation_batch_size"]) != (5, 5, 512):
        raise ValueError("Unexpected training/validation strides or evaluation batch size.")
    if conf["model"] != dict(input_size=79, window_size=30, hidden_size=54, num_layers=1,
                             bidirectional=False, batch_first=True, dropout=0.0, output_size=79,
                             output_activation="linear", trainable_parameters=33505):
        raise ValueError("Unexpected experiment architecture.")
    if conf["test"] != dict(sessions=SESSIONS[3:], stride=1, target_min_index=30,
                            scored_targets=401855, events=50) or training["seeds"] != [42, 43, 44]:
        raise ValueError("Unexpected frozen test timeline or seed list.")
    return conf


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def protected_hashes():
    files = {p.relative_to(ROOT).as_posix(): digest(p)
             for group in EXISTING_GROUPS for p in (ROOT / group).rglob("*") if p.is_file()}
    return dict(sorted(files.items()))


def preflight(out, config):
    state = dict(branch=git("branch", "--show-current"), head=git("rev-parse", "HEAD"),
                 local_status=git("status", "--short", "--untracked-files=normal"))
    if (state["branch"], state["head"]) != ("full-project", config["audited_commit"]):
        raise RuntimeError(f"Unexpected checkout: {state}")
    protected_diff = git("status", "--porcelain", "--untracked-files=no", "--",
                         "models", "results", "configs", "src", "tests")
    if protected_diff:
        raise RuntimeError(f"Reviewed sources or benchmarks have changed:\n{protected_diff}")
    baseline = protected_hashes()
    execution = json_read(RESULTS / "final_test_execution.json")
    expected = {SCALER.as_posix(): execution["scaler_sha256"],
                "models/baselines/ridge.joblib": execution["model_hashes"]["ridge"]}
    for name, sha in json_read(ROOT / "models/primary/gru_metadata.json")["checkpoint_sha256"].items():
        expected[f"models/primary/{name}"] = sha
    for line in (RESULTS / "hai_21_03_sha256.txt").read_text().splitlines():
        sha, path = line.split()
        expected[path] = sha
    audit_index = AUDIT / "evidence/file_inventory.csv"
    with audit_index.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["sha256"]:
                expected[f"audit_final/{row['path_under_audit_final']}"] = row["sha256"]

    if wrong := [p for p, sha in expected.items() if baseline.get(p) != sha]:
        raise RuntimeError(f"Frozen input hash mismatch: {wrong}")
    state["manifest_hashes_verified"] = len(expected)
    reference_path = out / "evidence" / "protected_before.json"
    if reference_path.exists() and json_read(reference_path) != baseline:
        raise RuntimeError("The protected files differ from this experiment's initial snapshot.")
    atomic_json(reference_path, baseline)
    atomic_json(out / "evidence" / "preflight.json", state)
    return baseline


def verify_protection(out):
    before = json_read(out / "evidence/protected_before.json")
    after = protected_hashes()
    report = [{"path": name, "sha256_before": before.get(name), "sha256_after": after.get(name),
               "unchanged": before.get(name) == after.get(name)} for name in sorted(set(before) | set(after))]
    write_rows(out / "evidence/hashes.csv", report)
    if any(not row["unchanged"] for row in report):
        raise RuntimeError("A protected input changed during the experiment.")
    return len(report)


def environment():
    cpu = platform.processor()
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return dict(platform=platform.platform(), cpu=cpu, ram_bytes=psutil.virtual_memory().total,
                logical_cpus=psutil.cpu_count(), physical_cpus=psutil.cpu_count(logical=False),
                python=sys.version, torch=str(torch.__version__), numpy=np.__version__, pandas=pd.__version__,
                joblib=joblib.__version__, device="cpu", torch_threads=torch.get_num_threads(),
                interop_threads=torch.get_num_interop_threads(), mkldnn_enabled=torch.backends.mkldnn.enabled,
                torch_config=torch.__config__.show(), deterministic="torch deterministic algorithms warn_only",
                python_hashseed_effect="Assigned at runtime by the shared GRU set_seed; does not reinitialize Python hashing.")


def configure_runtime(conf):
    torch.set_num_threads(conf["environment"]["num_threads"])
    torch.set_num_interop_threads(conf["environment"]["num_interop_threads"])


def read_session(name, scaler, cols, *, test):
    if (name in SESSIONS[3:]) != test:
        raise ValueError(f"Session {name} has the wrong split role.")
    started = perf_counter()
    usecols = ["time", *cols, *(LABEL_COLUMNS if test else [])]
    frame = pd.read_csv(ROOT / RAW / f"{name}.csv.gz", usecols=usecols)
    features = np.empty((len(frame), len(cols)), dtype=np.float32)
    for start in range(0, len(frame), 100000):
        chunk = frame.iloc[start:start + 100000][cols].to_numpy(dtype=np.float64)
        features[start:start + len(chunk)] = scaler.transform(chunk).astype(np.float32)
    time = pd.to_datetime(frame["time"], errors="raise").to_numpy(dtype="datetime64[s]")
    if len(frame) != EXPECTED_ROWS[name] or not np.isfinite(features).all() or not (np.diff(time.astype("int64")) == 1).all():
        raise ValueError(f"Invalid shape, feature values or timeline for {name}.")
    labels = []
    if test:
        for label in LABEL_COLUMNS:
            if not frame[label].isin([0, 1]).all():
                raise ValueError(f"Invalid {label} for {name}.")
            labels.append(frame[label].to_numpy(dtype=np.int8))
        if not ((labels[1] | labels[2] | labels[3]) <= labels[0]).all():
            raise ValueError(f"Inconsistent group labels in {name}.")
    return features, time, labels, perf_counter() - started


def load_scaler():
    cols = json_read(ROOT / SCALER_METADATA)["ordered_feature_names"]
    scaler = joblib.load(ROOT / SCALER)
    if len(cols) != 79 or set(cols) & {"time", *LABEL_COLUMNS} or scaler.n_features_in_ != 79:
        raise ValueError("Invalid frozen feature metadata.")
    return scaler, cols

