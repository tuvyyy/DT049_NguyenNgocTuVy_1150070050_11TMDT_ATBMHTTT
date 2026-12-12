"""Verify per-session feature moments before and after the frozen StandardScaler."""
import joblib
import numpy as np
import pandas as pd

from common import RAW, ROOT, TABLE, csv_write, read


class Moments:
    def __init__(self,n):
        self.n=0
        self.mean=np.zeros(n)
        self.m2=np.zeros(n)
        self.lo=np.full(n,np.inf)
        self.hi=np.full(n,-np.inf)

    def add(self,x):
        size=len(x)
        n=self.n+size
        mean=x.mean(axis=0,dtype=np.float64)
        delta=mean-self.mean
        self.m2+=np.square(x.astype(np.float64)-mean).sum(axis=0)+delta**2*self.n*size/n
        self.mean+=delta*(size/n)
        self.n=n
        np.minimum(self.lo,x.min(axis=0),out=self.lo)
        np.maximum(self.hi,x.max(axis=0),out=self.hi)

    def row(self,i,prefix):
        constant=bool(self.lo[i]==self.hi[i])
        var=0.0 if constant else self.m2[i]/self.n
        return {f"{prefix}_mean":self.mean[i],f"{prefix}_variance":var,f"{prefix}_min":self.lo[i],
                f"{prefix}_max":self.hi[i],f"{prefix}_exact_constant":constant,
                f"{prefix}_near_zero_nonconstant":0<var<1e-12}


def main():
    features=read(ROOT/"models/preprocessing/scaler_metadata.json")["ordered_feature_names"]
    scaler=joblib.load(ROOT/"models/preprocessing/scaler.joblib")
    output,summaries=[],[]
    for reference in pd.read_csv(TABLE/"dataset_sessions.csv").itertuples():
        name=reference.session
        raw,z=Moments(len(features)),Moments(len(features))
        for chunk in pd.read_csv(RAW/f"{name}.csv.gz",usecols=features,chunksize=20000):
            x=chunk[features].to_numpy(dtype=np.float64)
            y=scaler.transform(x).astype(np.float32)
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError(f"Non-finite {name} feature values")
            raw.add(x)
            z.add(y)
        rows=[dict(session=name,feature=f,**raw.row(i,"raw"),**z.row(i,"standardized"))
              for i,f in enumerate(features)]
        if raw.n!=reference.rows or sum(r["raw_exact_constant"] for r in rows)!=reference.exact_constant_features:
            raise ValueError(f"{name} feature count mismatch")
        output.extend(rows)
        summaries.append(dict(session=name,rows=raw.n,variance_near_zero_rule="0 < population variance < 1e-12",
                              raw_constant=sum(r["raw_exact_constant"] for r in rows),
                              raw_near_zero="|".join(r["feature"] for r in rows if r["raw_near_zero_nonconstant"]),
                              transformed_constant=sum(r["standardized_exact_constant"] for r in rows),
                              transformed_near_zero="|".join(r["feature"] for r in rows if r["standardized_near_zero_nonconstant"])))
        print(f"{name}: {raw.n} samples, {len(features)} reproducible feature profiles",flush=True)
    csv_write("feature_moments_before_after",output)
    csv_write("near_zero_features",summaries)


if __name__=="__main__":
    main()
