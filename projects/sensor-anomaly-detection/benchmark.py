"""Reproducible, synthetic sensor-window anomaly detection benchmark."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_fscore_support, confusion_matrix
from scipy.signal import periodogram
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KINDS = ("normal", "spike", "level_shift", "noise_burst", "flatline")
FEATURES = ("mean", "std", "rms", "peak", "max_step", "centroid_hz", "dominant_hz", "lag1")
N = 128
FS = 32.0

def generate(kind: str, rng: np.random.Generator) -> np.ndarray:
    """Simulated 4-second waveform; no human or seismic data."""
    if kind not in KINDS:
        raise ValueError(f"Unknown kind: {kind}")
    t = np.arange(N) / FS
    freq = rng.uniform(0.8, 2.4)
    x = rng.uniform(.7, 1.3) * np.sin(2*np.pi*freq*t + rng.uniform(0, 2*np.pi))
    x += .2*np.sin(2*np.pi*2*freq*t + rng.uniform(0, 2*np.pi))
    x += rng.normal(0, rng.uniform(.07, .19), N) + rng.normal(0, .12)
    start = int(rng.integers(16, 80))
    if kind == "spike":
        x[start] += rng.choice([-1, 1]) * rng.uniform(1.5, 4)
    elif kind == "level_shift":
        x[start:] += rng.choice([-1, 1]) * rng.uniform(.6, 1.6)
    elif kind == "noise_burst":
        x[start:start+32] += rng.normal(0, rng.uniform(.5, 1.4), 32)
    elif kind == "flatline":
        x[start:start+32] = x[start]
    return x

def features(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.shape != (N,) or not np.isfinite(x).all():
        raise ValueError("Expected 128 finite samples")
    f, p = periodogram(x, fs=FS)
    total = p.sum()
    a, b = x[:-1], x[1:]
    lag = np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else 0.
    return np.array([x.mean(), x.std(), np.sqrt(np.mean(x*x)), np.abs(x).max(),
                     np.abs(np.diff(x)).max(), (f*p).sum()/total if total else 0.,
                     f[np.argmax(p)] if total else 0., lag])

def make_split(rng, counts):
    labels = np.repeat(list(counts), list(counts.values()))
    rng.shuffle(labels)
    waveforms = np.stack([generate(label, rng) for label in labels])
    return waveforms, labels, np.stack([features(x) for x in waveforms])

def robust_scores(train, x):
    median = np.median(train, axis=0)
    mad = np.median(np.abs(train-median), axis=0)
    scale = np.maximum(1.4826*mad, 1e-8)
    return np.max(np.abs((x-median)/scale), axis=1)

def evaluate(seed=42, out=Path("results")):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    train_rng, calibration_rng, test_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    _, _, train = make_split(train_rng, {"normal": 600})
    _, _, calibration = make_split(calibration_rng, {"normal": 300})
    wave, kind, test = make_split(test_rng, {"normal": 400, **{k:25 for k in KINDS[1:]}})
    y = (kind != "normal").astype(int)
    model = IsolationForest(n_estimators=200, random_state=seed).fit(train)
    scores = {
        "Robust feature baseline": (robust_scores(train, calibration), robust_scores(train, test)),
        "Isolation Forest": (-model.score_samples(calibration), -model.score_samples(test)),
    }
    rows, recall_rows = [], []
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
    colors = ["#2563eb", "#dc2626", "#ca8a04", "#7c3aed", "#059669"]
    example_idx = [np.flatnonzero(kind == k)[0] for k in KINDS]
    for i, idx in enumerate(example_idx):
        axes[0].plot(np.arange(N)/FS, wave[idx] + 4*i, color=colors[i], lw=1.1, label=kind[idx])
    axes[0].set(title="Examples of simulated sensor windows (vertically offset)", xlabel="Time (s)", yticks=np.arange(5)*4, yticklabels=[k.replace("_"," ") for k in KINDS])
    for name, (val_scores, test_scores) in scores.items():
        # Both algorithms calibrate only on normal validation windows; test is untouched.
        cutoff = float(np.quantile(val_scores, .98, method="higher"))
        pred = (test_scores > cutoff).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
        rows.append(dict(model=name, threshold=cutoff, precision=p, recall=r, f1=f1,
                         auroc=roc_auc_score(y,test_scores), average_precision=average_precision_score(y,test_scores),
                         false_positive_rate=fp/(tn+fp), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp)))
        for k in KINDS[1:]:
            recall_rows.append(dict(model=name, anomaly=k, recall=float(pred[kind == k].mean())))
    results = pd.DataFrame(rows)
    per_kind = pd.DataFrame(recall_rows)
    pivot = per_kind.pivot(index="anomaly",columns="model",values="recall").reindex(KINDS[1:])
    pivot.plot.bar(ax=axes[1], color=["#2563eb","#14b8a6"], rot=0, width=.7)
    axes[1].set(title="Detection recall by anomaly type on held-out simulated windows", xlabel="", ylabel="Recall", ylim=(0,1.05))
    axes[1].legend(fontsize=9)
    fig.savefig(out/"benchmark.png", dpi=150)
    plt.close(fig)
    results.to_csv(out/"metrics.csv", index=False, float_format="%.6f")
    per_kind.to_csv(out/"recall_by_type.csv", index=False, float_format="%.6f")
    (out/"run_config.json").write_text(json.dumps(dict(seed=seed, sampling_rate_hz=FS, samples_per_window=N,
        training_normal=600, calibration_normal=300, test_normal=400, test_anomalous=100,
        calibration_quantile=.98, data="synthetic", features=FEATURES), indent=2)+"\n")
    print(results.to_string(index=False))
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--out",type=Path,default=Path("results"))
    args = parser.parse_args()
    evaluate(args.seed,args.out)
