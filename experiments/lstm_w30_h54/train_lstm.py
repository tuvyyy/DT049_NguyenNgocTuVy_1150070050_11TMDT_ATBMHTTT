"""Train and freeze the three LSTM checkpoints using the audited GRU protocol."""

import argparse
import copy
import logging
import os
import random
import threading
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter, strftime, gmtime

import numpy as np
import psutil
import torch
from filelock import FileLock
from torch import nn
from torch.utils.data import DataLoader

from experiment_inputs import (
    CONFIG, DEVICE, HERE, ROOT, RAW, SCALER, SCALER_METADATA, atomic_json,
    configure_runtime, digest, environment, json_read, load_scaler, preflight,
    read_session, settings, verify_protection, write_rows,
)
from gru_dataset import SessionWindowDataset
from lstm_model import OneStepLSTM
from train_gru import evaluate_model_on_loader, set_seed


@contextmanager
def monitor_rss(interval=.05):
    process = psutil.Process()
    readings = [process.memory_info().rss]
    done = threading.Event()

    def sample():
        while not done.wait(interval):
            readings.append(process.memory_info().rss)

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    stats = {}
    try:
        yield stats
    finally:
        done.set()
        thread.join()
        readings.append(process.memory_info().rss)
        stats.update(rss_before_mib=readings[0] / 2**20, peak_rss_mib=max(readings) / 2**20)


def utc_now():
    return strftime("%Y-%m-%dT%H:%M:%SZ", gmtime())


def save_torch(path, package):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(package, temporary)
    temporary.replace(path)


def save_array(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
    temporary.replace(path)


def checkpoint_model(path):
    started = perf_counter()
    checkpoint = torch.load(path, map_location=DEVICE, weights_only=True)
    model = OneStepLSTM()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, checkpoint, perf_counter() - started


def rng_snapshot(generator):
    kind, state, position, cached, cache = np.random.get_state()
    return dict(shuffle=generator.get_state(), torch=torch.get_rng_state(), python=random.getstate(),
                numpy=(kind, state.tolist(), position, cached, cache))


def restore_rng(generator, rng):
    generator.set_state(rng["shuffle"])
    torch.set_rng_state(rng["torch"])
    random.setstate(rng["python"])
    kind, state, position, cached, cache = rng["numpy"]
    np.random.set_state((kind, np.array(state, dtype=np.uint32), position, cached, cache))


def train_seed(out, seed, train_arrays, validation, conf, fingerprint, logger, resume=False):
    cfg = conf["training"]
    window = conf["model"]["window_size"]
    checkpoint_path = out / "checkpoints" / f"lstm_seed{seed}.pt"
    progress_path = out / "checkpoints" / "recovery" / f"seed{seed}.pt"
    history_path = out / "history" / f"seed{seed}_history.csv"
    validation_history_path = out / "history" / f"seed{seed}_validation_history.csv"

    set_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    train = SessionWindowDataset(train_arrays, window, stride=cfg["stride"])
    val = SessionWindowDataset([validation], window, stride=cfg["validation_stride"])
    train_loader = DataLoader(train, batch_size=cfg["batch_size"], shuffle=True,
                              generator=generator, num_workers=cfg["num_workers"])
    val_loader = DataLoader(val, batch_size=cfg["evaluation_batch_size"], shuffle=False,
                            num_workers=cfg["num_workers"])
    model = OneStepLSTM().to(DEVICE)
    if model.count_parameters() != conf["model"]["trainable_parameters"]:
        raise RuntimeError("Unexpected LSTM parameter count.")
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    criterion = nn.MSELoss()
    history = []
    wait = 0
    best = None
    elapsed_prior = 0.
    run_started_utc = utc_now()
    if progress_path.exists():
        if not resume:
            raise FileExistsError(f"{progress_path} exists. Use --resume to continue the same experiment.")
        state = torch.load(progress_path, map_location=DEVICE, weights_only=True)
        if (state["fingerprint"], state["seed"]) != (fingerprint, seed):
            raise RuntimeError("Saved recovery state belongs to a different seed, input, code or environment.")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        restore_rng(generator, state["rng"])
        history, wait, best = state["history"], state["wait"], state["best"]
        elapsed_prior = state["run_elapsed_seconds"]
        run_started_utc = state["run_started_utc"]
        logger.info("Resumed seed %d at epoch boundary after epoch %d", seed, len(history))
    elif checkpoint_path.exists() or history_path.exists() or validation_history_path.exists():
        raise RuntimeError(f"Found seed {seed} outputs without recovery state.")

    logger.info("Seed %d, train windows=%d, validation stride-5 windows=%d", seed, len(train), len(val))
    started = perf_counter()
    max_epochs = cfg["max_epochs"]
    with monitor_rss() as run_rss:
        for epoch in range(len(history) + 1, max_epochs + 1):
            if wait >= cfg["patience"]:
                break
            train_started = perf_counter()
            model.train()
            mse_sum = 0.
            for inputs, targets in train_loader:
                optimizer.zero_grad()
                loss = criterion(model(inputs.to(DEVICE)), targets.to(DEVICE))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg["gradient_clip"])
                optimizer.step()
                mse_sum += loss.item() * len(targets)
            mse = mse_sum / len(train)
            train_seconds = perf_counter() - train_started
            validation_started = perf_counter()
            validation_rmse, _ = evaluate_model_on_loader(model, val_loader, DEVICE)
            val_seconds = perf_counter() - validation_started
            if not np.isfinite(mse) or not np.isfinite(validation_rmse):
                raise RuntimeError(f"Non-finite loss for seed {seed}, epoch {epoch}.")
            better = best is None or best["best_val_rmse_s5"] - validation_rmse > cfg["min_delta"]
            if better:
                wait = 0
                best = dict(epoch=epoch, best_val_rmse_s5=validation_rmse, seed=seed, window_size=window,
                            fingerprint=fingerprint, model_state_dict=copy.deepcopy(model.state_dict()),
                            optimizer_state_dict=copy.deepcopy(optimizer.state_dict()))
            else:
                wait += 1
            row = dict(epoch=epoch, train_mse=mse, val_mean_rmse_s5=validation_rmse,
                       training_seconds=train_seconds, validation_seconds=val_seconds, best_checkpoint=better,
                       patience_counter=wait)
            history.append(row)
            save_torch(progress_path, dict(
                seed=seed, fingerprint=fingerprint, history=history, wait=wait, best=best, rng=rng_snapshot(generator),
                run_started_utc=run_started_utc, run_elapsed_seconds=elapsed_prior + perf_counter() - started,
                model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
            ))
            write_rows(history_path, history)
            write_rows(validation_history_path, [
                {key: item[key] for key in ("epoch", "val_mean_rmse_s5", "validation_seconds", "best_checkpoint")}
                for item in history
            ])
            logger.info("Epoch %d/%d | train MSE %.8f | val RMSE %.8f | fit %.2fs | val %.2fs | wait %d/%d%s",
                        epoch, max_epochs, mse, validation_rmse, train_seconds, val_seconds, wait, cfg["patience"],
                        " | best" if better else "")
    if best is None:
        raise RuntimeError("No checkpoint was selected.")
    write_rows(history_path, history)
    write_rows(validation_history_path, [
        {key: item[key] for key in ("epoch", "val_mean_rmse_s5", "validation_seconds", "best_checkpoint")}
        for item in history
    ])
    if checkpoint_path.exists():
        prior = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
        if (prior["epoch"], prior["fingerprint"], prior["seed"]) != (best["epoch"], fingerprint, seed):
            raise RuntimeError("The public checkpoint does not agree with the completed recovery state.")
        if any(not torch.equal(weights, prior["model_state_dict"][key])
               for key, weights in best["model_state_dict"].items()):
            raise RuntimeError("The existing checkpoint weights differ from the recovered best epoch.")
    else:
        save_torch(checkpoint_path, best)
    return dict(
        seed=seed, best_epoch=best["epoch"], stop_epoch=len(history), best_val_rmse_s5=best["best_val_rmse_s5"],
        stop_reason="early_stopping" if wait >= cfg["patience"] else "max_epochs_reached",
        train_windows=len(train), val_windows=len(val), parameters=model.count_parameters(),
        run_started_utc=run_started_utc, train_completed_utc=utc_now(),
        training_seconds=sum(row["training_seconds"] for row in history),
        validation_seconds=sum(row["validation_seconds"] for row in history),
        run_seconds=elapsed_prior + perf_counter() - started,
        checkpoint=checkpoint_path.relative_to(out).as_posix(), checkpoint_bytes=checkpoint_path.stat().st_size,
        checkpoint_sha256=digest(checkpoint_path), fingerprint=fingerprint, **run_rss,
    )


def calibrate(out, seed, validation_session, conf, training_record):
    name, features = validation_session
    calibration = conf["calibration"]
    if name != "train3" or calibration["session"] != "train3":
        raise ValueError("Calibration accepts only train3.")
    model, checkpoint, load_seconds = checkpoint_model(out / training_record["checkpoint"])
    if (checkpoint["seed"], checkpoint["epoch"], checkpoint["fingerprint"]) != (
        seed, training_record["best_epoch"], training_record["fingerprint"]
    ):
        raise RuntimeError("Calibration checkpoint mismatch.")
    started = perf_counter()
    dataset = SessionWindowDataset([features], conf["model"]["window_size"], stride=calibration["stride"])
    loader = DataLoader(dataset, batch_size=conf["training"]["evaluation_batch_size"],
                        shuffle=False, num_workers=conf["training"]["num_workers"])
    with monitor_rss() as rss:
        mean_rmse, scores = evaluate_model_on_loader(model, loader, DEVICE)
    elapsed = perf_counter() - started
    if not np.isfinite(scores).all():
        raise RuntimeError("Non-finite calibration RMSE.")
    threshold = float(np.quantile(scores, calibration["quantile"], method=calibration["method"]))
    path = out / "thresholds" / f"seed{seed}_train3_scores.npy"
    save_array(path, scores)
    return dict(
        seed=seed, calibration_session=name, stride=calibration["stride"], quantile=calibration["quantile"],
        method=calibration["method"], threshold=threshold, calibration_points=len(scores), mean_rmse=mean_rmse,
        windows=conf["model"]["window_size"], score_dtype=str(scores.dtype), checkpoint_epoch=checkpoint["epoch"],
        checkpoint_sha256=training_record["checkpoint_sha256"], frozen_utc=utc_now(),
        calibration_seconds=elapsed, model_load_seconds=load_seconds, score_path=path.relative_to(out).as_posix(),
        score_sha256=digest(path), **rss,
    )


def seed_logger(out, seed):
    path = out / "evidence" / "training_logs" / f"seed{seed}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"lstm{seed}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)
    for handler in (logging.StreamHandler(), logging.FileHandler(path, encoding="utf-8")):
        handler.setFormatter(logging.Formatter(f"%(asctime)s | seed={seed} | %(message)s"))
        logger.addHandler(handler)
    return logger


def run_all(out, conf, inputs, resume):
    frozen = out / "thresholds" / "frozen.json"
    if frozen.exists():
        raise FileExistsError("All thresholds are already frozen. The next stage is evaluation.")
    if not resume and (out / "checkpoints/recovery").exists():
        raise FileExistsError("Training already started. Use --resume for the same input snapshot.")
    env = environment()
    path = out / "evidence/environment.json"
    if path.exists() and json_read(path) != env:
        raise RuntimeError("The execution environment has changed since training started.")
    atomic_json(path, env)
    code_paths = [CONFIG, Path(__file__), HERE / "lstm_model.py", HERE / "experiment_inputs.py"]
    common_fingerprint = dict(
        files={p.relative_to(ROOT).as_posix(): digest(p) for p in code_paths},
        commit=conf["audited_commit"], runtime=env,
        data={p: inputs[p] for p in [SCALER.as_posix(), SCALER_METADATA.as_posix(),
               *(f"{RAW.as_posix()}/{name}.csv.gz" for name in ["train1", "train2", "train3"])]},
    )
    scaler, cols = load_scaler()
    arrays = {}
    preprocessing = []
    for name in ["train1", "train2", "train3"]:
        features, _, _, seconds = read_session(name, scaler, cols, test=False)
        arrays[name] = features
        preprocessing.append(dict(session=name, rows=len(features), features=features.shape[1],
                                  seconds=seconds, dtype=str(features.dtype)))
    write_rows(out / "tables/preprocessing_development.csv", preprocessing)

    training_rows, threshold_rows = [], []
    for seed in conf["training"]["seeds"]:
        metadata = out / "history" / f"seed{seed}_metadata.json"
        logger = seed_logger(out, seed)
        fingerprint = {**common_fingerprint, "seed": seed}
        if metadata.exists():
            if not resume:
                raise FileExistsError(metadata)
            saved = json_read(metadata)
            training, calibrated = saved["training"], saved["calibration"]
            if (training["fingerprint"] != fingerprint
                    or digest(out / training["checkpoint"]) != training["checkpoint_sha256"]
                    or digest(out / calibrated["score_path"]) != calibrated["score_sha256"]):
                raise RuntimeError(f"Completed outputs for seed {seed} have changed.")
            logger.info("Verified completed seed %d against the input and checkpoint hashes.", seed)
        else:
            training = train_seed(out, seed, [arrays["train1"], arrays["train2"]], arrays["train3"],
                                  conf, fingerprint, logger, resume)
            calibrated = calibrate(out, seed, ("train3", arrays["train3"]), conf, training)
            if calibrated["calibration_points"] != 478771:
                raise RuntimeError("Incorrect train3 calibration length.")
            atomic_json(metadata, dict(training=training, calibration=calibrated, environment=env, config=conf))
            logger.info("Best=%d | stop=%d | Q99.9=%.10f | SHA-256=%s",
                        training["best_epoch"], training["stop_epoch"], calibrated["threshold"],
                        training["checkpoint_sha256"])
        training_rows.append({k: v for k, v in training.items() if k != "fingerprint"})
        threshold_rows.append(calibrated)
        write_rows(out / "tables/training_summary.csv", training_rows)
        write_rows(out / "thresholds/threshold_summary.csv", threshold_rows)
    atomic_json(frozen, dict(frozen_utc=utc_now(), config_sha256=digest(CONFIG), seeds=threshold_rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["preflight", "train", "verify"])
    parser.add_argument("--resume", action="store_true", help="Continue only on a verified epoch boundary.")
    args = parser.parse_args()
    conf = settings()
    out = HERE
    with FileLock(str(out / ".experiment.lock"), timeout=0):
        if args.stage == "verify":
            print(f"Protected files still match: {verify_protection(out)}", flush=True)
            return
        inputs = preflight(out, conf)
        print(f"Protected inputs inventoried: {len(inputs)}", flush=True)
        if args.stage == "train":
            configure_runtime(conf)
            run_all(out, conf, inputs, args.resume)
            print(f"Frozen thresholds saved. Protected files verified: {verify_protection(out)}", flush=True)


if __name__ == "__main__":
    main()

