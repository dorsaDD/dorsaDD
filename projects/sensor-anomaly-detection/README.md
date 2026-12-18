# Sensor Time-Series Anomaly Detection

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Data](https://img.shields.io/badge/Dataset-Synthetic-0F766E)
![Tests](https://img.shields.io/badge/Tests-5%20passed-15803D)

A small, reproducible machine-learning benchmark inspired by wearable sensing and seismic time-series analysis. The objective is to compare a transparent robust-statistics baseline with Isolation Forest when labeled anomalous data is unavailable for training.

**Scope and provenance:** AI-assisted portfolio/learning project, using simulated data only. It is not a result of the NISC collaboration, an official thesis experiment, a publication, or a clinical/earthquake detection system. The implementation and results can be reproduced locally; the portfolio owner can extend the experiments as part of their learning.

## Experimental design

```mermaid
flowchart LR
  A[600 normal training windows] --> B[Fit baseline and Isolation Forest]
  C[300 normal calibration windows] --> D[98th percentile score threshold]
  B --> D
  E[500 held-out test windows] --> F[Score and evaluate]
  D --> F
```

- Independent random streams for training, calibration and test; no overlapping windows.
- 128 samples per window, sampled at 32 Hz (four seconds).
- Generated healthy oscillatory signals plus noise and amplitude/frequency variability.
- Test set: 400 normal windows and 100 anomalous windows — 25 each of spike, level shift, noise burst and flatline.
- Eight interpretable features: mean, standard deviation, RMS, peak, maximum step, spectral centroid, dominant frequency and lag-one autocorrelation.
- Both models train/calibrate **only on normal windows**. Thresholds are set by the 98th percentile of normal calibration scores, not by inspecting test labels.

## Results

Seed 42; values below were actually generated from the included benchmark.

| Model | Precision | Recall | F1 | AUROC | Average precision | False-positive rate |
|---|---:|---:|---:|---:|---:|---:|
| Robust feature baseline | 0.828 | 0.820 | **0.824** | 0.932 | **0.903** | 4.25% |
| Isolation Forest | **0.865** | 0.770 | 0.815 | **0.936** | 0.886 | **3.00%** |

![Example generated signals and held-out recall by anomaly type](results/benchmark.png)

The baseline detects more positives at the chosen thresholds; Isolation Forest yields fewer false positives and higher precision. Both models struggle to detect flatlines (32% and 16% recall respectively), suggesting a need for a plateau-duration feature. A more complex model is not necessarily better. Neither reported false-positive rate is guaranteed to match the calibration target on unseen data.

See [raw metrics](results/metrics.csv), [recall by anomaly type](results/recall_by_type.csv), and [run configuration](results/run_config.json).

## Reproduce

Python 3.12 recommended (tested with Python 3.12.16 and the pinned dependency versions).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python benchmark.py --seed 42
python -m unittest discover -s tests -v
```

On Windows use `.venv\Scripts\activate`. The script generates the synthetic data itself and writes all reported artifacts in the results directory. To explore variability, repeat with multiple seeds and compare the operating points.

## Limitations and future work

- Synthetic, independent windows are much simpler than overlapping measurements from real devices, which can exhibit drift, missing values and correlated noise.
- Single-seed metrics are illustrative and do not provide confidence intervals.
- Real-world validation requires a public or properly authorized dataset and splitting by device, subject or event before feature extraction.
- Investigate detection delay and false alarms per hour on continuous streams, not just independent window classification.
- Compare additional unsupervised methods and report multi-seed results.
