"""Check official HAI 22.04/23.05 test schemas and time ranges without fitting."""
from concurrent.futures import ThreadPoolExecutor
import csv
import io
from urllib.request import urlopen

import pandas as pd
from common import AUDIT, EVIDENCE, RAW, csv_write, write
from overlap import features

PIN="2a814cebc9a66b06c9e5cd545e2d72e65d383737"
MEDIA=f"https://media.githubusercontent.com/media/icsdataset/hai/{PIN}/"
SOURCES=[*(f"hai-22.04/test{i}.csv" for i in range(1,5)),
         *(f"hai-23.05/hai-test{i}.csv" for i in (1,2)),
         *(f"hai-23.05/label-test{i}.csv" for i in (1,2))]
KNOWN=features(RAW/"train1.csv.gz")
old=pd.read_csv(AUDIT/"tables/dataset_sessions.csv",parse_dates=["first_timestamp","last_timestamp"])


def scan(path):
    print(f"Inspecting {path} at {PIN}",flush=True)
    with urlopen(MEDIA+path,timeout=75) as stream:
        wrapped=io.TextIOWrapper(stream,encoding="utf-8-sig",newline="")
        columns=next(csv.reader(wrapped))
        stamp=columns[0].strip()
        labels=[x for x in columns[1:] if x.strip().casefold() in {"attack","label","anomaly","attack_label"}]
        label_file="/label-" in path
        if label_file and len(columns)==2:
            labels=columns[1:]
        reviewed=[c for c in columns if c!=columns[0] and c not in labels]
        readcols=[columns[0],*labels]
        frame=pd.read_csv(wrapped,names=columns,usecols=readcols)
    axis=pd.DatetimeIndex(pd.to_datetime(frame[columns[0]],errors="raise"))
    if not len(frame) or axis.hasnans:
        raise ValueError(f"Missing or invalid timeline for {path}")
    binary=None
    if labels:
        binary=frame[labels[0]].astype("int8").to_numpy()
        if not set(binary).issubset({0,1}):
            raise ValueError(f"Non-binary labels for {path}")
    ranges=(old.first_timestamp<=axis.max()) & (old.last_timestamp>=axis.min())
    absent=sorted(set(KNOWN)-set(reviewed))
    extra=sorted(set(reviewed)-set(KNOWN))
    row=dict(release=path.split("/")[0],file=path.split("/")[1],source=MEDIA+path,rows=len(axis),
             timestamp_column=stamp,first=axis.min(),last=axis.max(),timestamp_duplicates=int(axis.duplicated().sum()),
             strict_one_second_axis=bool((axis[1:]-axis[:-1]==pd.Timedelta(seconds=1)).all()),
             labels="|".join(labels),positive_rows=None if binary is None else int(binary.sum()),
             feature_count=len(reviewed),exact_feature_names_in_common=None if label_file else len(KNOWN)-len(absent),
             missing_21_03_features="" if label_file else "|".join(absent),
             additional_features="" if label_file else "|".join(extra),
             overlapping_hai_21_03_session_ranges=int(ranges.sum()),
             direct_frozen_model_compatible=False)
    return row,axis


def main():
    with ThreadPoolExecutor(max_workers=3) as pool:
        result=dict(zip(SOURCES,pool.map(scan,SOURCES)))
    for i in (1,2):
        d, labels=result[f"hai-23.05/hai-test{i}.csv"][1],result[f"hai-23.05/label-test{i}.csv"][1]
        ok=d.equals(labels)
        result[f"hai-23.05/hai-test{i}.csv"][0]["separate_label_timestamps_equal"]=ok
        result[f"hai-23.05/hai-test{i}.csv"][0].update(
            label_timestamp_intersection=len(d.intersection(labels)),
            data_timestamps_without_label=len(d.difference(labels)),
            label_timestamps_without_data=len(labels.difference(d)))
    csv_write("independent_hai_schema",[r for r,_ in result.values()])
    write(EVIDENCE/"independent_hai_source.json",dict(commit=PIN,files=SOURCES,
        license_document=f"https://raw.githubusercontent.com/icsdataset/hai/{PIN}/README.md",
        limitation="README License section CC BY-SA 4.0; README Dataset Metadata CC BY 4.0",
        test_result="No direct test of frozen 79-feature checkpoints; missing signals/crosswalk",
        old_sessions=list(old.session)))
    print("Wrote candidate range and schema checks",flush=True)


if __name__=="__main__":
    main()
