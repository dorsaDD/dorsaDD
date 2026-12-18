# Human Activity Recognition from Inertial Sensors

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/ML-Classification-0F766E)
![Dataset](https://img.shields.io/badge/Data-UCI%20HAR-2563EB)

An AI-assisted portfolio learning study comparing interpretable feature engineering and supervised classifiers for smartphone motion signals. The work is inspired by wearable sensing; it is separate from ongoing thesis and laboratory research.

## Research question

How well can simple time- and frequency-domain features generalize to unseen people when recognizing six everyday activities?

## Data and method

This project downloads the public **UCI Human Activity Recognition Using Smartphones** archive (30 volunteers, accelerometer and gyroscope at 50 Hz). It uses the official subject-disjoint training/test split (7,352 training windows and 2,947 test windows). The six activity labels are walking, upstairs, downstairs, sitting, standing and lying.

- Use the six processed inertial channels (three body-acceleration and three gyroscope channels), 128 samples per window.
- Compute nine statistics per channel (54 features), including RMS, dispersion, spectral centroid and dominant frequency.
- Fit scaled logistic regression and random forest using training subjects only. No test-set tuning is performed.
- Compare on the held-out subjects using accuracy, macro-F1 and row-normalized confusion matrices.

## Results

These numbers were obtained by actually executing the included Python experiment.

| Classifier | Accuracy | Macro-F1 |
|---|---:|---:|
| Scaled logistic regression | 87.00% | 87.20% |
| Random forest | **89.79%** | **89.83%** |

![Held-out confusion matrices](results/confusion.png)

Detailed results: [metrics](results/metrics.csv) · [F1 per activity](results/f1_by_activity.csv) · [experiment configuration](results/run_config.json).

## Run locally

Tested with Python 3.12.16 and the pinned dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python experiment.py
python -m unittest discover -s tests -v
```

The first run downloads the public archive (~58 MB). On Windows activate with `.venv\Scripts\activate`. To use an already downloaded archive, pass `--archive path/to/uci_har.zip`. Raw data is not committed here.

## Limitations

The published signals have already been windowed and preprocessed by the dataset creators. Subject-disjoint evaluation reduces identity leakage but a single dataset split does not quantify uncertainty or guarantee cross-device generalization. Future work could compare subject-grouped cross-validation, alternative frequency features, and a neural baseline.

## Dataset attribution

Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013). *Human Activity Recognition Using Smartphones* [Dataset]. UCI Machine Learning Repository. [DOI: 10.24432/C54S4K](https://doi.org/10.24432/C54S4K). [Dataset page](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The code and analysis are an independently generated AI-assisted learning example, not copied from an existing project. Results are not a publication or part of official NISC research.
