"""Verify DT049 product entry points in a temporary Git archive on Windows or Linux."""
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time

import psutil
from pathlib import Path
from urllib.request import urlopen

OUT = Path(__file__).resolve().parent / "evidence"
ROOT = OUT.parents[1]
SOURCE = Path("data/source/hai_repo/hai-21.03")
def find_bash(platform):
    if platform == "nt":
        candidate = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git/bin/bash.exe"
        if candidate.is_file():
            return candidate
    executable = shutil.which("bash")
    if executable:
        return Path(executable)
    if platform != "nt" and Path("/bin/bash").is_file():
        return Path("/bin/bash")
    raise FileNotFoundError("Install Bash or Git Bash and add it to PATH")


BASH = find_bash(os.name)
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
PYTHON = [sys.executable, "-B"]


def run(cwd, name, command, timeout=200, env=ENV):
    log = OUT / f"{name}.log"
    with log.open("wb") as stream:
        stream.write(("$ " + subprocess.list2cmdline([str(c) for c in command]) + "\n").encode())
        stream.flush()
        result = subprocess.run(command, cwd=cwd, env=env, stdout=stream,
                                stderr=subprocess.STDOUT, timeout=timeout)
        stream.write(f"\nexit_code={result.returncode}\n".encode())
    print(f"{name} -> {result.returncode}", flush=True)
    return result.returncode


def bash_bridge(stage):
    bin_dir = stage / ".venv/bin"
    bin_dir.mkdir(parents=True)
    executable = shlex.quote(Path(sys.executable).as_posix())
    (bin_dir / "python").write_text(f'#!/usr/bin/env bash\nexec {executable} "$@"\n', newline="\n")
    (bin_dir / "streamlit").write_text(f'#!/usr/bin/env bash\nexec {executable} -m streamlit "$@"\n', newline="\n")
    (bin_dir / "activate").write_text(
        'export PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd):$PATH"\n'.replace("\\$", "$"), newline="\n")
    subprocess.run([BASH, "-c", "chmod +x .venv/bin/python .venv/bin/streamlit show"], cwd=stage, check=True)


def dashboard(stage):
    address = ("127.0.0.1", 8501)
    with socket.socket() as probe:
        try:
            probe.bind(address)
        except OSError:
            print("Port 8501 occupied; dashboard shell smoke skipped.", flush=True)
            return "port occupied"
    app = str((stage / "demo/app.py").resolve()).replace("\\", "/").casefold()
    existing = set(psutil.pids())
    with (OUT / "dashboard_server.log").open("w", encoding="utf-8") as log:
        proc = subprocess.Popen([BASH, "demo/run_dashboard.sh"], cwd=stage, env=ENV,
                                stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(50):
                if proc.poll() is not None:
                    return f"launcher exited {proc.returncode}"
                try:
                    with urlopen("http://127.0.0.1:8501/_stcore/health", timeout=1) as response:
                        if response.read().strip() == b"ok":
                            return "HTTP 200 and health body ok"
                except OSError:
                    time.sleep(.25)
            return "health timeout"
        finally:
            # MSYS exec can reparent the actual Python process. Match the unique stage path.
            children = []
            for process in psutil.process_iter(["pid", "cmdline"]):
                args = process.info["cmdline"] or []
                if process.pid in existing or not any(app == arg.replace("\\", "/").casefold() for arg in args):
                    continue
                if "--server.port" in args and "8501" in args:
                    try:
                        process.terminate()
                        children.append(process)
                    except psutil.NoSuchProcess:
                        pass
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=8)
            _, alive = psutil.wait_procs(children, timeout=4)
            if alive:
                raise RuntimeError("A dashboard process from the temporary stage is still active.")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix="dt049-audit-stage-"))
    stage = temp / "project"
    stage.mkdir()
    archive = temp / "source.tar"
    subprocess.run(["git", "archive", "--format=tar", "-o", str(archive), "HEAD"], cwd=ROOT, check=True)
    with tarfile.open(archive) as source:
        source.extractall(stage, filter="data")
    shutil.copytree(ROOT / SOURCE, stage / SOURCE)
    print("Temporary archive stage:", stage, flush=True)
    results = {"stage": str(stage), "scope": f"{sys.platform} and Bash, Git archive of HEAD",
               "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()}
    operations = [
        ("official_replay_seed42", PYTHON + ["DT049_replay_GRU_readonly.py", "--repo", "."]),
        ("official_replay_smoke", PYTHON + ["DT049_replay_GRU_readonly.py", "--smoke"]),
        ("unit_tests", PYTHON + ["-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"]),
        ("product_check", PYTHON + ["demo/check_product.py"]),
    ]
    for name, args in operations:
        results[name] = run(stage, name, args)
    results["demo_create"] = run(stage, "demo_create", PYTHON + ["demo/create_demo_run.py"])
    bash_bridge(stage)
    if results["demo_create"] == 0:
        run_path = (OUT / "demo_create.log").read_text(encoding="utf-8").splitlines()[-3].strip()
        real_run = Path(run_path)
        assert real_run.parent == stage / "runs/gru", run_path
        evidence = OUT / "demo_run"
        evidence.mkdir(exist_ok=True)
        for filename in ["settings.json", "state.json", "data.log", "train.log", "evaluate.log",
                         "training.json", "training_history.csv", "evaluation.json", "attack_events.csv",
                         "per_session.csv", "data_manifest.json"]:
            source = real_run / filename
            if source.is_file():
                shutil.copyfile(source, evidence / filename)
        for name in ["samples", "log", "result", "event"]:
            results[f"show_{name}"] = run(stage, f"show_{name}", [BASH, "./show", name, "--run", str(real_run), "--detail"])
    results["dashboard_server"] = dashboard(stage)
    (OUT / "reproducibility.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()

