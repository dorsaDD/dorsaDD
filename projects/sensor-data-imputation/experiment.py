"""Compare offline reconstruction methods on real accelerometer windows with injected missingness."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import load_split

def make_mask(n,kind,rng):
    mask=np.zeros(n,dtype=bool)
    # Interior gaps only, so all methods have an observed starting value.
    count=int(round(.2*n))
    if kind=="random":
        mask[rng.choice(np.arange(1,n-1),count,replace=False)]=True
    elif kind=="burst":
        i=int(rng.integers(1,n-count));mask[i:i+count]=True
    else: raise ValueError("unknown missingness pattern")
    return mask

def reconstruct(x,mask,method):
    x=np.asarray(x,float);mask=np.asarray(mask,bool)
    if x.ndim!=1 or x.shape!=mask.shape or mask.all(): raise ValueError("invalid input")
    observed=np.flatnonzero(~mask);missing=np.flatnonzero(mask)
    out=x.copy()
    if method=="median": out[missing]=np.median(x[observed])
    elif method=="linear": out[missing]=np.interp(missing,observed,x[observed])
    elif method=="forward_fill":
        idx=np.maximum(0,np.searchsorted(observed,missing,side="right")-1)
        out[missing]=x[observed[idx]]
    else: raise ValueError("unknown method")
    return out

def run(archive,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    windows,_,subjects=load_split(archive,"test",("total_acc",))
    rng=np.random.default_rng(42)
    methods=["median","forward_fill","linear"]
    samples={"random":{},"burst":{}}
    rows=[]
    for kind in ("random","burst"):
        errors={m:[] for m in methods}
        for window in windows:
            for x in window:
                mask=make_mask(len(x),kind,rng)
                incomplete=x.copy();incomplete[mask]=np.nan
                for m in methods:
                    recovered=reconstruct(incomplete,mask,m)
                    errors[m].append(recovered[mask]-x[mask])
                if not samples[kind]:
                    samples[kind]={"original":x,"mask":mask,"incomplete":incomplete}
        for m,e in errors.items():
            error=np.concatenate(e)
            rows.append(dict(pattern=kind,method=m,mae=np.abs(error).mean(),rmse=np.sqrt(np.mean(error**2)),masked_values=len(error)))
    df=pd.DataFrame(rows)
    df.to_csv(out/"metrics.csv",index=False,float_format="%.6f")
    (out/"run_config.json").write_text(json.dumps(dict(seed=42,test_windows=len(windows),subjects=len(set(subjects)),channels=3,missing_fraction_approx=.2,sample_rate_hz=50),indent=2)+"\n")
    fig,axes=plt.subplots(3,1,figsize=(10,9),constrained_layout=True)
    for kind,ax in zip(samples,axes):
        ex=samples[kind];t=np.arange(len(ex["original"]))/50
        ax.plot(t,ex["original"],label="Original (evaluation only)",color="#475569",lw=2)
        ax.scatter(t[ex["mask"]],ex["original"][ex["mask"]],color="#ef4444",s=13,label="Hidden reference values")
        ax.plot(t,reconstruct(ex["incomplete"],ex["mask"],"linear"),"--",color="#0284c7",label="Linear reconstruction")
        ax.set(title=kind.capitalize()+" missingness",xlabel="Time (s)",ylabel="Acceleration (g)");ax.legend(fontsize=8,loc="best")
    df.pivot(index="method",columns="pattern",values="mae").reindex(methods).plot.bar(ax=axes[2],rot=0,color=["#0f766e","#60a5fa"])
    axes[2].set(title="Mean absolute error on hidden samples only (lower is better)",xlabel="",ylabel="MAE (g)")
    fig.savefig(out/"reconstruction.png",dpi=125);plt.close(fig)
    print(df.to_string(index=False))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--archive",type=Path,default=Path("data/uci_har.zip"));p.add_argument("--out",type=Path,default=Path("results"));a=p.parse_args();run(a.archive,a.out)
