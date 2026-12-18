"""Subject-disjoint, feature-based activity recognition on UCI HAR."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import load_split, LABELS

def features(w):
    if w.ndim != 3 or w.shape[-1] != 128 or not np.isfinite(w).all():
        raise ValueError("expected finite windows [n, channels, 128]")
    s = np.abs(np.fft.rfft(w-w.mean(axis=-1,keepdims=True), axis=-1))**2
    freq = np.fft.rfftfreq(w.shape[-1],1/50)
    centroid = (s*freq).sum(axis=-1) / np.maximum(s.sum(axis=-1),1e-12)
    return np.concatenate([w.mean(-1), w.std(-1), np.sqrt(np.mean(w*w,axis=-1)),
                           w.min(-1),w.max(-1),np.quantile(w,.75,axis=-1)-np.quantile(w,.25,axis=-1),
                           centroid, freq[s.argmax(axis=-1)], np.abs(np.diff(w,axis=-1)).mean(-1)],axis=1)

def run(archive,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    train,y,subjects=load_split(archive,"train",("body_acc","body_gyro"))
    test,yt,subt=load_split(archive,"test",("body_acc","body_gyro"))
    assert not set(subjects)&set(subt), "subject leakage"
    x,xt=features(train),features(test)
    models={"Scaled logistic regression":make_pipeline(StandardScaler(),LogisticRegression(max_iter=1500,random_state=42)),
            "Random forest":RandomForestClassifier(n_estimators=120,min_samples_leaf=2,random_state=42,n_jobs=2)}
    metrics=[];f1_rows=[]
    fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    for (name,model),ax in zip(models.items(),axes):
        model.fit(x,y);pred=model.predict(xt)
        metrics.append(dict(model=name,accuracy=accuracy_score(yt,pred),macro_f1=f1_score(yt,pred,average="macro")))
        for activity,score in zip(LABELS,f1_score(yt,pred,labels=np.arange(1,7),average=None)):
            f1_rows.append(dict(model=name,activity=activity,f1=score))
        ConfusionMatrixDisplay(confusion_matrix(yt,pred,labels=np.arange(1,7),normalize="true"),display_labels=LABELS).plot(ax=ax,include_values=True,colorbar=False,cmap="Blues",values_format=".2f",xticks_rotation=45)
        ax.set_title(name)
    fig.suptitle("Held-out subjects · normalized confusion matrices")
    fig.savefig(out/"confusion.png",dpi=125);plt.close(fig)
    pd.DataFrame(metrics).to_csv(out/"metrics.csv",index=False,float_format="%.6f")
    pd.DataFrame(f1_rows).to_csv(out/"f1_by_activity.csv",index=False,float_format="%.6f")
    (out/"run_config.json").write_text(json.dumps(dict(train_windows=len(y),test_windows=len(yt),train_subjects=len(set(subjects)),test_subjects=len(set(subt)),features=x.shape[1],seed=42,sample_rate_hz=50),indent=2)+"\n")
    print(metrics)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--archive",type=Path,default=Path("data/uci_har.zip"));p.add_argument("--out",type=Path,default=Path("results"));a=p.parse_args();run(a.archive,a.out)
