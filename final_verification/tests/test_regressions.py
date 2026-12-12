"""Regression checks for delay, strict read-only replay and overlap boundaries."""
import contextlib
import io
import json
from pathlib import Path
import runpy
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT/"final_verification/tools"))
import DT049_replay_GRU_readonly as replay
import evaluate_final_test as official
from overlap import exact_overlap


class DetectionDelay(unittest.TestCase):
    def test_previously_consumed_alarm_does_not_supply_delay(self):
        t=np.datetime64("2020-01-01T00:00:00")+np.arange(50).astype("timedelta64[s]")
        labels=np.zeros(50,dtype=np.int8)
        labels[31:35]=1
        labels[37:43]=1
        s=np.zeros(20)
        s[:9]=2
        s[10]=2
        gt=official.extract_ground_truth_events("synthetic",t,labels,labels,labels*0,labels*0)
        alarms=official.extract_predicted_alarm_events("synthetic","fixture",s,1,t[30:])
        old=official.match_events_one_to_one(gt,alarms,s>1,t[30:])
        new=official.match_events_one_to_one(gt,alarms,s>1,t[30:],delay_mode="matched_overlap")
        self.assertEqual(old["matched_pairs"],new["matched_pairs"])
        self.assertEqual(list(old["delays"].values()),[0,0])
        self.assertEqual(list(new["delays"].values()),[0,3])

    def test_exact_threshold_and_exclusion_break_alarm_runs(self):
        t=np.datetime64("2020-01-01")+np.arange(5).astype("timedelta64[s]")
        scores=np.where([True,True,False,True,True],[2,1,3,2,2],-np.inf)
        a=official.extract_predicted_alarm_events("fixture","model",scores,1,t)
        self.assertEqual([e["duration_seconds"] for e in a],[1,2])

    def test_overlap_requires_all_feature_values(self):
        with TemporaryDirectory() as temp:
            paths=[Path(temp)/f"{s}.csv" for s in ("a","b")]
            for path,v in zip(paths,([1,2],[1,9])):
                pd.DataFrame({"time":["2020-01-01 01:00:00","2020-01-01 01:00:01"],
                              "P1":v,"P2":[22,23]}).to_csv(path,index=False)
            matches,d=exact_overlap(paths[:1],paths[1:],["P1","P2"])
            self.assertEqual(matches[0]["intersecting_timestamps"],2)
            self.assertEqual(matches[0]["exact_rows"],1)
            self.assertEqual(d[paths[1]].tolist(),[True,False])


class StrictReplay(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo=Path(self.tmp.name)
        for name in ("configs/final_evaluation.yaml","results/metrics/final_per_file.csv"):
            path=self.repo/name
            path.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/name,path)
        self.csv_path=self.repo/"results/metrics/final_per_file.csv"
        self.config=self.repo/"configs/final_evaluation.yaml"
        self.checkpoint=self.repo/"models/primary/gru_w30_seed42.pt"
        self.checkpoint.parent.mkdir(parents=True,exist_ok=True)
        self.checkpoint.write_bytes(b"fixture checkpoint")
        row=replay.read_saved(self.repo,"test1")
        tp=int(row["tp_events"])
        self.metrics=dict(tp=tp,fn=int(row["fn_events"]),fp_events=int(row["event_level_fp"]),
                          normal_fa=float(row["normal_fa_events_per_hour"]),normal_seconds=3600,
                          delays=[float(row["mean_delay_sec"])]*tp)

    def cli(self):
        from gru_model import OneStepGRU
        with (patch.object(sys,"argv",["DT049_replay_GRU_readonly.py","--repo",str(self.repo),"--session","test1"]),
              patch("torch.load",return_value={"model_state_dict":OneStepGRU().state_dict()}),
              patch("torch.set_num_threads"), contextlib.redirect_stdout(io.StringIO()) as stdout):
            try:
                runpy.run_path(str(ROOT/"DT049_replay_GRU_readonly.py"),run_name="__main__",init_globals={
                    # Run the real wrapper while mocking inference inputs inside the new module namespace.
                })
            except SystemExit as exc:
                return 1,str(exc.code),stdout.getvalue()
            return 0,"",stdout.getvalue()

    def main_fixture(self):
        # Inference boundaries are mocked. The real replay was also run on all five HAI files.
        with (patch.object(sys,"argv",["replay","--repo",str(self.repo),"--session","test1"]),
              patch.object(replay,"sha256",return_value=replay.EXPECTED_CKPT_SHA),
              patch.object(replay.torch,"load",return_value={"model_state_dict":replay.OneStepGRU().state_dict()}),
              patch.object(replay,"load_session",return_value=(None,None,"fixture")),
              patch.object(replay,"score_gru",return_value=None),
              patch.object(replay,"evaluate_session",return_value=self.metrics),
              contextlib.redirect_stdout(io.StringIO()) as stream):
            replay.main()
            return stream.getvalue()

    def test_matches(self):
        self.assertIn("=> MATCH",self.main_fixture())

    def test_changed_metric(self):
        self.metrics["fp_events"]+=1
        with self.assertRaisesRegex(ValueError,"Benchmark differences.*Unmatched alarm events"):
            self.main_fixture()

    def test_missing_csv_returns_failure(self):
        self.csv_path.unlink()
        rc,message,_=self.cli()
        self.assertEqual(rc,1)
        self.assertIn("final_per_file.csv",message)

    def test_missing_config_returns_failure(self):
        self.config.unlink()
        rc,message,_=self.cli()
        self.assertEqual(rc,1)
        self.assertIn("final_evaluation.yaml",message)

    def test_invalid_csv_returns_failure(self):
        self.csv_path.write_text("model_id,bad_header\nnot_a_real_row\n",encoding="utf-8")
        rc,message,_=self.cli()
        self.assertEqual(rc,1)
        self.assertIn("Invalid benchmark CSV",message)

    def test_nonfinite_saved_number(self):
        row=replay.read_saved(self.repo,"test1")
        row["event_f1"]="NaN"
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError,"Non-finite value"):
            replay.compare(replay.summarize(self.metrics),row)
