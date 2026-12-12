"""Verify real process statuses using a temporary copy of the canonical replay inputs."""
import csv
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

from common import EVIDENCE, ROOT, write

PATHS = ("configs/final_evaluation.yaml", "results/metrics/final_per_file.csv",
         "models/primary/gru_w30_seed42.pt", "models/preprocessing/scaler.joblib",
         "models/preprocessing/scaler_metadata.json", "data/source/hai_repo/hai-21.03/test1.csv.gz")


def main():
    rows=[]
    with TemporaryDirectory(prefix="dt049-replay-cli-") as folder:
        stage=Path(folder)
        for name in PATHS:
            source=ROOT/name
            dest=stage/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,dest)
        csv_path=stage/"results/metrics/final_per_file.csv"
        config=stage/"configs/final_evaluation.yaml"
        original=csv_path.read_bytes()
        config_bytes=config.read_bytes()

        def check(label, expected, message):
            run=subprocess.run([sys.executable,"-B",str(ROOT/"DT049_replay_GRU_readonly.py"),"--repo",str(stage),
                                "--session","test1"],capture_output=True,text=True,encoding="utf-8")
            text=run.stdout+run.stderr
            (EVIDENCE/f"replay_cli_{label}.log").write_text(text+f"\nexit_code={run.returncode}\n",encoding="utf-8")
            status=run.returncode==0
            rows.append(dict(case=label,exit_code=run.returncode,matched_expected_status=status==expected,token=message))
            if status!=expected or message not in text:
                raise ValueError(f"Unexpected exit status/output: {label}")

        check("matching",True,"=> MATCH")
        with csv_path.open(encoding="utf-8",newline="") as stream:
            table=csv.DictReader(stream)
            columns=table.fieldnames
            lines=list(table)
        for line in lines:
            if line["model_id"]=="gru_seed42" and line["session"]=="test1":
                line["event_f1"]="0.999999"
        with csv_path.open("w",encoding="utf-8",newline="") as stream:
            output=csv.DictWriter(stream,fieldnames=columns)
            output.writeheader()
            output.writerows(lines)
        check("different_metric",False,"Event F1")
        csv_path.write_text("model_id,bad_column\ninvalid,1\n",encoding="utf-8")
        check("invalid_csv",False,"Invalid benchmark CSV")
        csv_path.unlink()
        check("missing_csv",False,"final_per_file.csv")
        csv_path.write_bytes(original)
        config.unlink()
        check("missing_config",False,"final_evaluation.yaml")
        config.write_bytes(config_bytes)
        (stage/"models/primary/gru_w30_seed42.pt").unlink()
        check("missing_checkpoint",False,"gru_w30_seed42.pt")
    write(EVIDENCE/"replay_cli_status.json",rows)


if __name__=="__main__":
    main()
