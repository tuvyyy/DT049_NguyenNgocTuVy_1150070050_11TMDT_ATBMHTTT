"""Create a quick GRU terminal demo run from the official HAI 21.03 CSVs."""

import argparse
import subprocess
import sys

from be import gru_runtime


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    source = gru_runtime.ROOT / "data/source/hai_repo/hai-21.03"
    missing = gru_runtime.missing_dependencies()
    if missing:
        print("Missing dependencies: " + ", ".join(missing), file=sys.stderr)
        return 1
    downloader = gru_runtime.ROOT / "scripts/download_hai.py"
    settings = {
        "source_kind": "csv",
        "source": str(source),
        "seed": 42,
        "epochs": 3,
        "row_limit": 10_000,
        "learning_rate": 0.001,
        "purpose": "quick terminal demonstration",
    }
    try:
        verified = subprocess.run([sys.executable, str(downloader), "--verify-only"], stdout=sys.stderr)
        if verified.returncode:
            print("Download HAI first with python3 scripts/download_hai.py.", file=sys.stderr)
            return 1
        path = gru_runtime.create_run(settings)
        for stage in gru_runtime.STAGES:
            log = path / f"{stage}.log"
            print(f"[{stage}] {log}", file=sys.stderr, flush=True)
            sessions = ["test1"] if stage == "evaluate" else None
            status = gru_runtime.launch(path, stage, sessions=sessions, wait=True)
            state = gru_runtime.read_state(path)
            if status or state.get("status") != "done" or stage not in state.get("completed", []):
                raise RuntimeError(f"{stage}: {state.get('error') or 'worker did not finish'}. See {log}")
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Demo run failed: {error}", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
