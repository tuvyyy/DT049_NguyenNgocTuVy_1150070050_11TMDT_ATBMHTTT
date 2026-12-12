"""Shared dataset, provenance and output helpers for final verification."""
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent
ROOT = OUT.parent
AUDIT = ROOT / "audit_final"
LSTM = ROOT / "experiments/lstm_w30_h54"
RAW = ROOT / "data/source/hai_repo/hai-21.03"
SRC = ROOT / "src"
for path in (SRC, LSTM):
    sys.path.insert(0, str(path))
TABLE = OUT / "tables"
FIG = OUT / "figures"
EVIDENCE = OUT / "evidence"
SEEDS = (42, 43, 44)
SESSIONS = tuple(f"test{i}" for i in range(1, 6))
MODELS = ("persistence", "ridge", *(f"gru_seed{i}" for i in SEEDS), *(f"lstm_seed{i}" for i in SEEDS))
BASE = "8f2e35f9bc4b8e1683cc2d7fdb3616ec90567eca"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(*parts):
    return subprocess.check_output(["git", *parts], cwd=ROOT, text=True).strip()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def csv_write(name, rows):
    import pandas as pd
    TABLE.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(TABLE / f"{name}.csv", index=False, encoding="utf-8-sig")


def protected():
    return {p.relative_to(ROOT).as_posix(): digest(p)
            for name in ("audit_final", "experiments/lstm_w30_h54", "models", "results", "data/source/hai_repo/hai-21.03")
            for p in sorted((ROOT / name).rglob("*")) if p.is_file() and "__pycache__" not in p.parts}


def check_inputs():
    state = dict(branch=git("branch", "--show-current"), head=git("rev-parse", "HEAD"), status=git("status", "--short"),
                 tracked=git("diff", "--name-only"))
    if state["branch"] != "full-project" or state["head"] != BASE:
        raise RuntimeError(f"Unexpected audited base: {state}")
    actual = protected()
    expected = {}
    for root, manifest, field in [
        (AUDIT, AUDIT / "evidence/file_inventory.csv", "path_under_audit_final"),
        (LSTM, LSTM / "evidence/file_inventory.csv", "path"),
    ]:
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["sha256"]:
                    expected[(root / row[field]).relative_to(ROOT).as_posix()] = row["sha256"]
    with (ROOT / "results/audit/hai_21_03_sha256.txt").open() as stream:
        for line in stream:
            sha, name = line.split()
            expected[name] = sha
    frozen = read(ROOT / "results/audit/final_test_execution.json")
    expected["models/preprocessing/scaler.joblib"] = frozen["scaler_sha256"]
    expected["models/baselines/ridge.joblib"] = frozen["model_hashes"]["ridge"]
    expected.update({f"models/primary/{name}": value for name, value in
                     read(ROOT / "models/primary/gru_metadata.json")["checkpoint_sha256"].items()})
    if wrong := [name for name, sha in expected.items() if actual.get(name) != sha]:
        raise RuntimeError(f"Existing manifests disagree: {wrong}")
    before = EVIDENCE / "protected_before.json"
    if before.exists() and read(before) != actual:
        raise RuntimeError("Protected input changed since preflight.")
    if not before.exists():
        write(before, actual)
        write(EVIDENCE / "git_before.json", dict(**state, manifest_entries=len(expected)))
    return len(actual)


def check_after():
    before = read(EVIDENCE / "protected_before.json")
    after = protected()
    changes = [name for name in sorted(before.keys() | after.keys()) if before.get(name) != after.get(name)]
    csv_write("protected_hashes", [dict(path=name, sha256_before=before.get(name), sha256_after=after.get(name),
                                       match=before.get(name) == after.get(name))
                                   for name in sorted(before.keys() | after.keys())])
    write(EVIDENCE / "git_after.json", dict(branch=git("branch", "--show-current"), head=git("rev-parse", "HEAD"),
                                          status=git("status", "--short"), tracked=git("diff", "--name-only"),
                                          protected=len(before), changed=changes))
    if changes:
        raise RuntimeError(f"Protected files changed: {changes}")
    return len(before)


if __name__ == "__main__":
    print(f"Protected files verified: {check_after() if '--after' in sys.argv else check_inputs()}", flush=True)

