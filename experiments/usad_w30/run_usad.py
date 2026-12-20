"""Train, freeze and evaluate three independent USAD initializations."""
import argparse
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT / "final_verification/tools"))
from common import csv_write, digest, read, write


def launch(run, config, args):
    run.mkdir(parents=True, exist_ok=False)
    cfg_path = HERE / "config.json"
    write(run / "frozen_config.json", config)
    write(run / "provenance.json", dict(base_config_sha256=digest(cfg_path), frozen_config_sha256=digest(run / "frozen_config.json"),
                                       usad_sha256=digest(HERE / "usad.py"), runner_sha256=digest(Path(__file__)),
                                       cpu_policy_sha256=digest(HERE/"cpu_policy.py")))
    for seed in config["seeds"]:
        env = dict(os.environ, PYTHONHASHSEED=str(seed), OMP_WAIT_POLICY="PASSIVE", KMP_BLOCKTIME="0",
                   PYTHONIOENCODING="utf-8")
        with (run / f"seed{seed}.log").open("w",encoding="utf-8") as stream:
            subprocess.run([sys.executable,"-B","-u",__file__,*args,"--worker-seed",str(seed)],
                           env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        print(f"USAD seed {seed} checkpoint and threshold frozen",flush=True)
    if len(list(run.glob("seed*/threshold.json"))) != len(config["seeds"]):
        raise ValueError("Freeze all seeds before reading test data")
    env = dict(os.environ, PYTHONHASHSEED="0", OMP_WAIT_POLICY="PASSIVE", KMP_BLOCKTIME="0",
               PYTHONIOENCODING="utf-8")
    with (run/"evaluation.log").open("w",encoding="utf-8") as stream:
        subprocess.run([sys.executable,"-B","-u",__file__,*args,"--evaluate"],
                       env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    import csv
    with (run/"file_inventory.csv").open("w",encoding="utf-8",newline="") as stream:
        out=csv.writer(stream)
        out.writerow(("path","bytes","sha256"))
        for p in sorted(run.rglob("*")):
            if p.is_file() and p.name != "file_inventory.csv":
                out.writerow((p.relative_to(run).as_posix(),p.stat().st_size,digest(p)))


def worker(run, conf, seed, scaler, cols):
    import pandas as pd
    import numpy as np
    import torch
    from experiment_inputs import read_session
    from usad import USAD, windows

    if os.environ.get("PYTHONHASHSEED") != str(seed):
        raise ValueError("The worker must be launched with its Python hash seed set")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    folder=run/f"seed{seed}"
    folder.mkdir()
    batch, width=conf["batch_size"],conf["window"]
    model=USAD(width*len(cols),conf["hidden_sizes"],conf["latent_size"])
    params=sum(p.numel() for p in model.parameters())
    validation, _, _, _ = read_session(conf["validation_session"],scaler,cols,test=False)
    val=windows(validation,width,conf["validation_stride"])
    train=torch.cat([windows(read_session(name,scaler,cols,test=False)[0],width,conf["train_stride"])
                     for name in conf["development_sessions"]],dim=0)
    opt1,opt2=model.optimizers(conf["learning_rate"])
    history=[]
    best=float("inf")
    current_checkpoint=folder/"checkpoint.pt"
    for epoch in range(1,conf["max_epochs"]+1):
        model.train()
        started=perf_counter()
        totals=np.zeros(2,dtype=np.float64)
        for indices in torch.randperm(len(train)).split(batch):
            x=train[indices].flatten(1)
            totals+=np.asarray(model.train_batch(x,epoch,opt1,opt2))*len(x)
        scores=score(model,val,conf)
        metric=float(scores.mean(dtype=np.float64))
        if not np.isfinite(metric) or not np.isfinite(totals).all():
            raise ValueError(f"Non-finite objective at epoch {epoch}")
        improved=metric<best
        if improved:
            best,best_epoch=metric,epoch
            torch.save(dict(model_state_dict=model.state_dict(),seed=seed,epoch=epoch,validation_score=best,
                            config_sha256=digest(run/"frozen_config.json"),parameters=params),current_checkpoint)
        history.append(dict(epoch=epoch,train_ae1_objective=totals[0]/len(train),train_ae2_objective=totals[1]/len(train),
                            validation_mean_score=metric,best_checkpoint=improved,epoch_seconds=perf_counter()-started))
        pd.DataFrame(history).to_csv(folder/"history.csv",index=False)
        print(f"seed={seed} epoch={epoch} validation={metric:.9f} seconds={history[-1]['epoch_seconds']:.2f}",flush=True)
        if epoch-best_epoch>=conf["patience"]:
            break
    state=torch.load(current_checkpoint,map_location="cpu",weights_only=True)
    model.load_state_dict(state["model_state_dict"],strict=True)
    cal=score(model,windows(validation,width,conf["score_stride"]),conf)
    if len(cal)!=478771 or not np.isfinite(cal).all():
        raise ValueError("Unexpected train3 calibration array")
    path=folder/"train3_scores.npy"
    np.save(path,cal)
    threshold=float(np.quantile(cal,conf["quantile"],method=conf["quantile_method"]))
    write(folder/"threshold.json",dict(seed=seed,q999=threshold,validation_points=len(cal),training_windows=len(train),
                                        validation_stride5_windows=len(val),best_epoch=best_epoch,stop_epoch=epoch,
                                        validation_best_mean=best,checkpoint_sha256=digest(current_checkpoint),
                                        score_sha256=digest(path),parameters=params,device="cpu",
                                        python_hash_seed=os.environ["PYTHONHASHSEED"],
                                        deterministic_algorithms="enabled with warn_only=True",torch=torch.__version__,
                                        torch_threads=torch.get_num_threads(),interop=torch.get_num_interop_threads()))


def score(model, data, conf):
    import numpy as np
    import torch
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model.score(batch.flatten(1),conf["alpha"],conf["beta"]).numpy()
                               for batch in data.split(conf["batch_size"])])


def evaluate(run, conf, scaler, cols, etapr_repo, dependencies):
    import numpy as np
    import pandas as pd
    import torch
    from experiment_inputs import read_session
    from score_analysis import PIN, aggregate, etapr_metrics, evaluate as score_session, scores_metrics
    from usad import USAD, windows

    if subprocess.check_output(["git","-C",str(etapr_repo),"rev-parse","HEAD"],text=True).strip()!=PIN:
        raise ValueError("Unexpected eTaPR revision")
    if dependencies:
        sys.path.insert(0,str(dependencies))
    sys.path.insert(0,str(etapr_repo))
    from eTaPR_pkg import etapr
    if len(list(run.glob("seed*/threshold.json")))!=len(conf["seeds"]):
        raise ValueError("All three seeds must be locked before evaluation")
    saved={s:read(run/f"seed{s}/threshold.json") for s in conf["seeds"]}
    models={}
    for s in conf["seeds"]:
        path=run/f"seed{s}/checkpoint.pt"
        if digest(path)!=saved[s]["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint checksum differs for seed {s}")
        net=USAD(conf["window"]*len(cols),conf["hidden_sizes"],conf["latent_size"])
        net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model_state_dict"],strict=True)
        net.eval()
        models[s]=net
    by_seed={s:[] for s in models}
    labels_all, predictions, all_events=[],{s:[] for s in models},[]
    for name in conf["test_sessions"]:
        transformed, timeline, labels, _=read_session(name,scaler,cols,test=True)
        w=windows(transformed,conf["window"],1)
        common=timeline[conf["first_target_row"]:]
        labels_all.append(labels[0][conf["first_target_row"]:])
        for s,model in models.items():
            values=score(model,w,conf)
            threshold=saved[s]["q999"]
            if len(values)!=len(common) or not np.isfinite(values).all():
                raise ValueError(f"Invalid prediction array for {s}/{name}")
            np.savez_compressed(run / f"seed{s}/{name}.npz", timestamp=common,
                                source_target_row=np.arange(conf["first_target_row"],len(timeline)),
                                reconstruction_score=values,predicted_alarm=values>threshold,threshold=threshold,
                                attack=labels_all[-1])
            row, detail, _ = score_session(name,f"usad_seed{s}",values,timeline,labels,threshold,
                                            np.ones(len(values),dtype=bool))
            by_seed[s].append(row)
            predictions[s].append(values)
            all_events.extend(detail)
    metrics=[]
    for s,rows in by_seed.items():
        model=f"usad_seed{s}"
        delays=[e["matched_delay"] for e in all_events if e["model_id"]==model and e["detected"]]
        bounds=saved[s]["q999"]
        metrics.append(dict(model_id=model, score_definition="weighted squared reconstruction error",
                            parameters=saved[s]["parameters"], threshold=bounds,
                            **aggregate(rows,delays),
                            **scores_metrics(np.concatenate(labels_all),np.concatenate(predictions[s]),bounds),
                            **etapr_metrics(etapr,labels_all,[x>bounds for x in predictions[s]])))
    event_frame=pd.DataFrame(all_events).rename(columns={"peak_rmse":"peak_reconstruction_score"})
    event_frame.to_csv(run/"events.csv",index=False)
    pd.DataFrame(metrics).to_csv(run/"metrics.csv",index=False)
    pd.DataFrame([x for rs in by_seed.values() for x in rs]).to_csv(run/"per_session_counts.csv",index=False)
    csv_write("usad_metrics",metrics)
    print(pd.DataFrame(metrics)[["model_id","tp_detected","event_f1","normal_fa_events_per_hour","point_ap"]].to_string(index=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",required=True)
    p.add_argument("--etapr",required=True,type=Path)
    p.add_argument("--dependencies",type=Path)
    p.add_argument("--worker-seed",type=int)
    p.add_argument("--evaluate",action="store_true")
    args=p.parse_args()
    if not args.run_id.isascii() or not args.run_id.replace("-","").replace("_","").isalnum():
        p.error("Run IDs must contain only ASCII letters, digits, underscores or hyphens.")
    run=HERE/"runs"/args.run_id
    if args.worker_seed is None and not args.evaluate:
        launch(run,read(HERE/"config.json"),sys.argv[1:])
        return
    import psutil
    conf=read(run/"frozen_config.json")
    if digest(run/"frozen_config.json")!=read(run/"provenance.json")["frozen_config_sha256"]:
        raise ValueError("Frozen configuration changed")
    from cpu_policy import configure
    configure(psutil.Process(), conf, apply=True)
    import torch
    from threadpoolctl import threadpool_limits
    from experiment_inputs import load_scaler
    torch.set_num_threads(conf["cpu_threads"])
    torch.set_num_interop_threads(conf["cpu_interop_threads"])
    with threadpool_limits(limits=conf["cpu_threads"]):
        scaler,cols=load_scaler()
        if len(cols)!=conf["features"]:
            raise ValueError("Frozen feature schema mismatch")
        if args.evaluate:
            evaluate(run,conf,scaler,cols,args.etapr,args.dependencies)
        else:
            worker(run,conf,args.worker_seed,scaler,cols)


if __name__=="__main__":
    main()
