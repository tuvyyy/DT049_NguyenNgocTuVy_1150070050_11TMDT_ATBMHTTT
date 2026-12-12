"""Build and validate the complete and lightweight DT049 evidence packages."""
import argparse
import csv
import hashlib
import io
import os
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory
import zipfile

from common import AUDIT, EVIDENCE, LSTM, OUT, ROOT, check_after, digest, read, write

USAD=ROOT/"experiments/usad_w30"
TEXT={".py",".csv",".json",".md",".yaml",".yml",".txt",".log",".sh",".diff",".patch"}
WORD_EVIDENCE={
    "QA_SUMMARY.md","word_document.json","figure_source_rules.json","etapr_environment.json",
    "replay_cli_status.json","git_after.json","results_check.log","kali_environment.log",
    "residual_method.json","literature_metadata_verification.json","independent_hai_source.json",
}
REQUIRED={"FINAL_REPORT.md","WORD_UPDATE.md","RED_TEXT_REVIEW.md","REMAINING_TASKS.md",
          "LITERATURE_REVIEW.md","REPRODUCIBILITY.md","CHANGELOG.md"}


def files(folder):
    return {p for p in folder.rglob("*") if p.is_file() and not any(
        part in {"__pycache__", ".venv", ".git", ".pytest_cache"} for part in p.parts)
        and p.suffix not in {".pyc",".pyo",".zip"}}


def add_if_file(p, selection):
    if not p.is_file():
        raise FileNotFoundError(p)
    selection.add(p)


def text_sanitize():
    replacements={}
    base_path=Path(os.environ["USERPROFILE"]).resolve()
    temp_path=Path(os.environ["TEMP"]).resolve()
    compiled=[]
    for path,token in ((ROOT,"$WORKTREE"),(temp_path,"$TEMP"),(base_path,"$USERPROFILE")):
        drive=path.drive.rstrip(":").lower()
        variants={str(path),path.as_posix(),path.as_posix().replace(f"{path.drive}/",f"/{drive}/",1),
                  path.as_posix().replace(f"{path.drive}/",f"/mnt/{drive}/",1)}
        for s in variants:
            replacements[s]=token
            replacements[s.replace("\\","\\\\")]=token
    for value,token in sorted(replacements.items(),key=lambda kv:-len(kv[0])):
        compiled.append((re.compile(re.escape(value),re.IGNORECASE),token))
    changed=[]
    for p in sorted(files(EVIDENCE)):
        if p.suffix.lower() not in TEXT:
            continue
        raw=p.read_bytes()
        content=raw.decode("utf-8-sig")
        clean=content
        for expr,token in compiled:
            clean=expr.sub(lambda _:token,clean)
        if content!=clean:
            p.write_bytes((b"\xef\xbb\xbf" if raw.startswith(b"\xef\xbb\xbf") else b"")+clean.encode("utf-8"))
            changed.append(p.relative_to(OUT).as_posix())
    write(EVIDENCE/"public_path_redactions.json",dict(files=changed,
          scope="Only newly generated evidence text was redacted; source experiments retain their original hashes."))


def record(file, name=None):
    return (name or file.relative_to(ROOT).as_posix(),file.stat().st_size,digest(file))


def csv_blob(rows):
    s=io.StringIO(newline="")
    w=csv.writer(s,lineterminator="\n")
    w.writerow(("path","bytes","sha256"))
    w.writerows(rows)
    return s.getvalue().encode("utf-8-sig")


def select():
    if not REQUIRED.issubset({p.name for p in OUT.glob("*.md")}):
        raise ValueError("Missing report document")
    close=files(OUT)-{OUT/"file_inventory.csv"}
    word={p for p in close if (p.parent==OUT and p.suffix==".md") or
          p.parent in [OUT/"tables",OUT/"figures"] or (p.parent==EVIDENCE and p.name in WORD_EVIDENCE)}
    for subpath in ("windows_demo/reproducibility.json","windows_product_retry/product_check.log"):
        add_if_file(EVIDENCE/subpath,word)
    add_if_file(USAD/"README.md",word)
    audit_selected={AUDIT/"replay_audit.py",AUDIT/"verify_reproducibility.py",
                    AUDIT/"additional_validation.py",AUDIT/"figures/training_curves_archived.png",
                    AUDIT/"evidence/file_inventory.csv",AUDIT/"evidence/test_scores.npz",
                    AUDIT/"evidence/delay_matching_edge.json"}
    audit_selected.update(files(AUDIT/"tables"))
    lstm_selected={p for p in LSTM.iterdir() if p.is_file()}
    for name in ("checkpoints","config","history","predictions","tables","tests","thresholds"):
        lstm_selected.update(files(LSTM/name))
    lstm_selected.add(LSTM/"evidence/file_inventory.csv")
    base={ROOT/name for name in ("DT049_replay_GRU_readonly.py","requirements-lock.txt","scripts/download_hai.py",
          "configs/final_evaluation.yaml","configs/primary_gru.yaml","src/evaluate_final_test.py","src/gru_model.py",
          "src/gru_dataset.py","src/gru_inference.py","src/train_gru.py")}
    for name in ("models","results/audit"):
        base.update(files(ROOT/name))
    for name in ("final_per_file.csv","final_test_summary.csv","gru_multiseed_validation.csv",
                 "ablation_dynamic57_summary.csv","ablation_dynamic57_multiseed.csv","ablation_dynamic57_changed_events.csv"):
        base.add(ROOT/"results/metrics"/name)
    for p in base | audit_selected | lstm_selected:
        if not p.is_file():
            raise FileNotFoundError(p)
    full=close|word|base|audit_selected|lstm_selected|files(USAD)
    local_manifest=OUT/"file_inventory.csv"
    local_manifest.write_bytes(csv_blob([record(p,p.relative_to(OUT).as_posix()) for p in sorted(close)]))
    full.add(local_manifest)
    return {"DT049_FINAL_EVIDENCE.zip":full,"DT049_WORD_UPDATE.zip":word}


def check_privacy(paths):
    name=os.environ.get("USERNAME","")
    if not name:
        raise ValueError("Could not determine local account for path validation")
    local=re.compile(r"(?i)(?:[a-z]:[/\\]+Users[/\\]+|/(?:mnt/)?[a-z]/Users/)"+re.escape(name)+r"(?:[/\\]+|$)")
    tok=re.compile(r"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{25,}|"
                   r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----)")
    for p in sorted(paths):
        if p.suffix.lower() not in TEXT:
            continue
        data=p.read_text(encoding="utf-8-sig")
        if local.search(data) or tok.search(data):
            raise ValueError(f"Private local path or credential-like content in {p.relative_to(ROOT)}")


def pack(target, entries):
    manifest_name="ZIP_MANIFEST.csv"
    rows=[record(p) for p in sorted(entries)]
    row_by_name={row[0]:row[1:] for row in rows}
    with TemporaryDirectory(prefix="dt049-zip-check-",dir=target.parent) as work:
        temp=Path(work)
        candidate=temp/target.name
        with zipfile.ZipFile(candidate,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            for name in sorted(row_by_name):
                z.write(ROOT/name,name,compress_type=zipfile.ZIP_STORED if PurePosixPath(name).suffix in {".npz",".png"} else None)
            z.writestr(manifest_name,csv_blob(sorted(rows)))
        with zipfile.ZipFile(candidate) as z:
            listing=z.namelist()
            expected=set(row_by_name)|{manifest_name}
            if set(listing)!=expected or len(listing)!=len(expected) or z.testzip() is not None:
                raise ValueError(f"Unexpected or corrupt ZIP entries in {target.name}")
            for name in listing:
                path=PurePosixPath(name)
                if path.is_absolute() or ".." in path.parts or name.startswith("data/"):
                    raise ValueError(f"Unsafe archive path: {name}")
            destination=temp/"extracted"
            z.extractall(destination)
            for name,(size,sha) in row_by_name.items():
                p=destination/name
                if p.stat().st_size!=size or digest(p)!=sha:
                    raise ValueError(f"Extracted checksum mismatch for {name}")
            parsed={row["path"]:(int(row["bytes"]),row["sha256"]) for row in csv.DictReader(
                (destination/manifest_name).read_text(encoding="utf-8-sig").splitlines())}
            if parsed!=row_by_name:
                raise ValueError(f"ZIP manifest differs for {target.name}")
        result=dict(file=target.name,bytes=candidate.stat().st_size,sha256=digest(candidate),files=len(listing),
                    manifest_records=len(rows),testzip="pass",extraction_sha256_check="all entries match manifest")
        candidate.rename(target)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--word",type=Path,required=True)
    args=p.parse_args()
    sha=digest(args.word)
    evidence=read(EVIDENCE/"word_document.json")
    if sha!=evidence["sha256"]:
        raise ValueError("Word changed since read-only extraction")
    evidence["sha256_after"]=sha
    evidence["source_unchanged"]=True
    write(EVIDENCE/"word_document.json",evidence)
    matches=check_after()
    text_sanitize()
    groups=select()
    all_files=set().union(*groups.values())
    check_privacy(all_files)
    if any((ROOT/name).exists() for name in groups):
        raise FileExistsError("One or more delivery ZIP names already exist")
    results=[pack(ROOT/name,selected) for name,selected in groups.items()]
    write(ROOT/"DT049_ZIP_VERIFICATION.json",dict(protected_files_verified=matches,word_unchanged=True,packages=results))
    (ROOT/"DT049_ZIP_SHA256.txt").write_text("".join(f"{r['sha256']}  {r['file']}\n" for r in results),encoding="utf-8")
    for r in results:
        print(f"{r['file']}: {r['files']} entries, {r['bytes']} bytes, {r['sha256']}")


if __name__=="__main__":
    main()
