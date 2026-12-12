"""Frozen GRU calibration replay and isolated CPU scoring measurements."""
import argparse
import os
import subprocess
import sys
from contextlib import contextmanager
from time import perf_counter

import psutil

from common import AUDIT, EVIDENCE, LSTM, MODELS, ROOT, SEEDS, SESSIONS, TABLE, csv_write, read, write


def imports(cores):
    psutil.Process().cpu_affinity(cores)
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    return torch, threadpool_limits


def model_info(name):
    import joblib
    import torch
    from gru_model import OneStepGRU
    from lstm_model import OneStepLSTM
    from common import digest
    from experiment_inputs import DEVICE
    if name == "persistence":
        return None, dict(parameters=0, weight_bytes=0, checkpoint_bytes=0, checkpoint_sha256="")
    if name == "ridge":
        path = ROOT / "models/baselines/ridge.joblib"
        model = joblib.load(path)
        arrays = (model.coef_, model.intercept_)
        elements = sum(a.size for a in arrays)
        weight_bytes = sum(a.nbytes for a in arrays)
    else:
        seed = int(name[-2:])
        gru = name.startswith("gru")
        path = ROOT / f"models/primary/gru_w30_seed{seed}.pt" if gru else LSTM / f"checkpoints/lstm_seed{seed}.pt"
        checkpoint = torch.load(path, weights_only=True, map_location=DEVICE)
        model = OneStepGRU() if gru else OneStepLSTM()
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()
        elements = sum(p.numel() for p in model.parameters())
        weight_bytes = sum(p.numel()*p.element_size() for p in model.parameters())
    return model, dict(parameters=elements, weight_bytes=weight_bytes, checkpoint_bytes=path.stat().st_size,
                       checkpoint_sha256=digest(path))


def calibrate(cores):
    torch, limit = imports(cores)
    import numpy as np
    from experiment_inputs import DEVICE, environment, load_scaler, read_session
    from train_gru import evaluate_model_on_loader
    from gru_dataset import SessionWindowDataset
    from torch.utils.data import DataLoader

    with limit(limits=4):
        scaler, cols = load_scaler()
        features, _, _, prep = read_session("train3", scaler, cols, test=False)
        dataset = SessionWindowDataset([features], window_size=30, stride=1)
        if len(dataset) != 478771:
            raise RuntimeError("Calibration timeline mismatch.")
        loader = DataLoader(dataset, batch_size=512, shuffle=False, num_workers=0)
        baseline = read(ROOT / "results/audit/final_test_execution.json")["frozen_primary_thresholds"]
        rows = []
        for seed in SEEDS:
            model_id = f"gru_seed{seed}"
            model, record = model_info(model_id)
            started = perf_counter()
            mean, scores = evaluate_model_on_loader(model, loader, DEVICE)
            if scores.shape != (478771,) or scores.dtype != np.float32 or not np.isfinite(scores).all():
                raise RuntimeError("Unexpected calibration scores.")
            seconds = perf_counter() - started
            current = float(np.quantile(scores, .999, method="linear"))
            old = baseline[model_id]
            rows.append(dict(model_id=model_id, threshold_frozen=old, threshold_verified=current,
                             abs_delta=abs(old-current), relative_delta=abs(old-current)/abs(old), target_count=len(scores),
                             mean_rmse=mean, score_dtype=str(scores.dtype), residual_dtype="float32",
                             accumulation_dtype="float64", stride=1, batch_size=512, session="train3",
                             quantile_method="linear", inference_seconds=seconds, **record))
            np.savez_compressed(EVIDENCE / f"{model_id}_train3_calibration.npz", scores=scores)
            print(f"{model_id}: {current:.12g}, old {old:.12g}, abs delta {abs(old-current):.9g}, {seconds:.2f}s", flush=True)
            csv_write("threshold_verification", rows)
        for record in read(LSTM / "thresholds/frozen.json")["seeds"]:
            from common import digest
            path = LSTM / record["score_path"]
            if digest(path) != record["score_sha256"]:
                raise RuntimeError("LSTM calibration score archive hash mismatch.")
            scores = np.load(path, allow_pickle=False)
            measured = float(np.quantile(scores, .999, method="linear"))
            old = record["threshold"]
            rows.append(dict(model_id=f"lstm_seed{record['seed']}", threshold_frozen=old, threshold_verified=measured,
                             abs_delta=abs(old-measured),relative_delta=abs(old-measured)/abs(old), target_count=len(scores),
                             mean_rmse=float(np.mean(scores, dtype=np.float64)), score_dtype=str(scores.dtype),
                             residual_dtype="float32", accumulation_dtype="float64", stride=1, batch_size=512,
                             session="train3", quantile_method="linear", checkpoint_sha256=record["checkpoint_sha256"]))
        csv_write("threshold_verification", rows)
        write(EVIDENCE / "calibration_environment.json", dict(**environment(), affinity=cores, preprocessing_seconds=prep))


def worker(model_id, cores):
    torch, limit = imports(cores)
    import numpy as np
    from experiment_inputs import DEVICE, environment, load_scaler, read_session
    from gru_inference import prediction_rmse, score_gru
    from train_lstm import monitor_rss
    from evaluate_final_test import score_persistence, score_ridge

    work = EVIDENCE / "perf"
    work.mkdir(exist_ok=True)
    with limit(limits=4), monitor_rss() as total_rss:
        started = perf_counter()
        model, info = model_info(model_id)
        load_seconds = perf_counter()-started
        started = perf_counter()
        scaler, cols = load_scaler()
        sessions = [read_session(name, scaler, cols, test=True)[0] for name in SESSIONS]
        prep_seconds = perf_counter()-started

        def batch(array):
            if model_id == "persistence":
                return score_persistence(array)
            if model_id == "ridge":
                return score_ridge(array, model)
            return score_gru(array, model, DEVICE, 512)

        first = sessions[0]
        targets = np.linspace(30, len(first)-1, 128, dtype=int)
        inputs = [first[index-30:index+1] for index in targets]

        @torch.no_grad()
        def single(window):
            if model_id == "persistence":
                return prediction_rmse(window[-1:], window[-2:-1])
            if model_id == "ridge":
                return prediction_rmse(window[-1:], model.predict(window[-2:-1]))
            x = torch.from_numpy(window[:-1].copy())[None]
            return prediction_rmse(window[-1:], model(x).numpy())

        batch(first[:542])
        for sample in inputs[:8]:
            single(sample)
        rows = []
        for trial in range(1,4):
            started = perf_counter()
            with monitor_rss() as scoring_rss:
                counts = [len(batch(features)) for features in sessions]
            seconds = perf_counter()-started
            if sum(counts) != 401855:
                raise RuntimeError("Benchmark timeline mismatch.")
            start_single = perf_counter()
            for sample in inputs:
                single(sample)
            single_seconds = perf_counter()-start_single
            rows.append(dict(model_id=model_id, trial=trial, batch_size=512 if model_id.startswith(("gru","lstm")) else None,
                             targets=sum(counts), inference_seconds=seconds, targets_per_second=sum(counts)/seconds,
                             single_targets=len(inputs), single_seconds=single_seconds, single_ms=1000*single_seconds/len(inputs),
                             load_seconds=load_seconds, preprocess_seconds=prep_seconds, **info, **scoring_rss))
            print(f"{model_id} trial {trial}/3: {seconds:.3f}s; single {single_seconds:.3f}s/128", flush=True)
    write(work / f"{model_id}.json", dict(rows=rows, full_process_rss=total_rss,
                                        environment=dict(**environment(), affinity=cores)))


def measure(cores):
    import pandas as pd
    work = EVIDENCE / "perf"
    work.mkdir(exist_ok=True)
    env = dict(os.environ, PYTHONHASHSEED="0", KMP_BLOCKTIME="0", OMP_WAIT_POLICY="PASSIVE", PYTHONIOENCODING="utf-8")
    records = []
    for model_id in MODELS:
        artifact = work / f"{model_id}.json"
        if not artifact.exists():
            subprocess.run([sys.executable,"-B","-u",__file__,"worker","--model",model_id,"--cores",*map(str,cores)],
                           cwd=ROOT, env=env, check=True)
        value = read(artifact)
        records.extend(dict(**row, full_observed_peak_rss_mib=value["full_process_rss"]["peak_rss_mib"])
                       for row in value["rows"])
        csv_write("fair_inference_trials", records)
    frame = pd.DataFrame(records)
    results = frame.groupby("model_id", sort=False).agg(
        reps=("trial","count"), mean_seconds=("inference_seconds","mean"),
        median_seconds=("inference_seconds","median"), sample_sd_seconds=("inference_seconds","std"),
        median_targets_per_second=("targets_per_second","median"), single_median_ms=("single_ms","median"),
        single_mean_ms=("single_ms","mean"), single_sample_sd_ms=("single_ms","std"),
        checkpoint_load_seconds=("load_seconds","first"), raw_csv_preprocessing_seconds=("preprocess_seconds","first"),
        observed_peak_rss_mib=("peak_rss_mib","max"), observed_process_peak_mib=("full_observed_peak_rss_mib","max"),
        parameters=("parameters","first"), weight_bytes=("weight_bytes","first"), checkpoint_bytes=("checkpoint_bytes","first"))
    csv_write("fair_inference_summary", results.reset_index())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=["calibrate","measure","worker"])
    cli.add_argument("--model",choices=MODELS)
    cli.add_argument("--cores",type=int,nargs=4,default=[0,2,4,6])
    args = cli.parse_args()
    if args.action == "calibrate":
        calibrate(args.cores)
    elif args.action == "worker":
        worker(args.model,args.cores)
    else:
        measure(args.cores)

