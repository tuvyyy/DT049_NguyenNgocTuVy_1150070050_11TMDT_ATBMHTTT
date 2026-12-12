"""Run the Windows/Git Bash product smoke checks in a temporary Git archive."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

from common import AUDIT, EVIDENCE, ROOT, git, write

sys.path.insert(0,str(AUDIT))
import verify_reproducibility as harness

harness.OUT=EVIDENCE/("windows_product_retry" if "--check-only" in sys.argv else "windows_demo")
harness.OUT.mkdir(exist_ok=True)
harness.ENV.update(PYTHONHASHSEED="42",OMP_WAIT_POLICY="PASSIVE",KMP_BLOCKTIME="0")


def main():
    with TemporaryDirectory(prefix="dt049-final-product-") as temp:
        stage=Path(temp)/"snapshot"
        stage.mkdir()
        tar=Path(temp)/"source.tar"
        subprocess.run(["git","archive","--format=tar","-o",str(tar),"HEAD"],cwd=ROOT,check=True)
        with tarfile.open(tar) as source:
            source.extractall(stage,filter="data")
        shutil.copytree(ROOT/harness.SOURCE,stage/harness.SOURCE)
        state=dict(os="Windows",launcher="Git Bash",head=git("rev-parse","HEAD"),
                   bash_version=subprocess.check_output([harness.BASH,"--version"],text=True).splitlines()[0])
        state["product_check"]=harness.run(stage,"product_check",harness.PYTHON+["demo/check_product.py"])
        if "--check-only" in sys.argv:
            raise SystemExit(state["product_check"])
        harness.bash_bridge(stage)
        state["demo_create"]=harness.run(stage,"demo_create",harness.PYTHON+["demo/create_demo_run.py"],timeout=400)
        if state["demo_create"]!=0:
            raise RuntimeError("Demo run creation failed")
        lines=(harness.OUT/"demo_create.log").read_text(encoding="utf-8").splitlines()
        run=Path(next(line.strip() for line in reversed(lines) if line.strip() and not line.startswith("exit_code=")))
        if run.parent!=stage/"runs/gru" or not run.is_dir():
            raise RuntimeError("Demo command returned an unexpected run path")
        for check in ("samples","log","result","event"):
            state[f"show_{check}"]=harness.run(stage,f"show_{check}",[harness.BASH,"./show",check,"--run",str(run),"--detail"])
        for name in ("state.json","training.json","training_history.csv","evaluation.json","per_session.csv","attack_events.csv"):
            source=run/name
            if source.is_file():
                shutil.copyfile(source,harness.OUT/f"demo_{name}")
        state["dashboard_health"]=harness.dashboard(stage)
        write(harness.OUT/"reproducibility.json",state)
        print(state)
        if state["dashboard_health"]!="HTTP 200 and health body ok" or any(
                state[name]!=0 for name in state if name.startswith(("show_","product","demo_create"))):
            raise SystemExit(1)


if __name__=="__main__":
    main()
