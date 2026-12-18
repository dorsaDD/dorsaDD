# Wearable Sensor Data Cleaning & Missing-Value Reconstruction

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Signal Processing](https://img.shields.io/badge/Signal%20Processing-Imputation-0F766E)
![Dataset](https://img.shields.io/badge/Data-UCI%20HAR-2563EB)

An AI-assisted, reproducible portfolio learning experiment evaluating how missing sensor readings can be reconstructed from real accelerometer waveforms. The project is related to wearable data preprocessing, but is independent of the NISC laboratory project and undergraduate thesis.

## Research question

Does the best reconstruction method change when data loss is scattered versus concentrated in a contiguous gap?

## Experimental protocol

- Use the official UCI HAR test partition: 2,947 windows from 9 subjects with the three total-acceleration channels, each 128 samples at 50 Hz.
- Artificially hide 26 interior samples per channel (~20%); compare randomly dispersed samples and a contiguous missing block.
- Preserve observed values and reconstruct only missing positions with median imputation, forward fill, or linear interpolation.
- Evaluate MAE and RMSE only at hidden positions against the original measured values. The same mask is shared by all methods within a scenario.
- Fixed seed (42). This evaluates artificial missingness, not real sensor dropout.

## Results

Computed from the included experiment; MAE and RMSE are measured in acceleration units (g).

| Pattern | Method | MAE | RMSE |
|---|---|---:|---:|
| Random | Median | 0.07176 | 0.14132 |
| Random | Forward fill | 0.03791 | 0.08106 |
| Random | Linear | **0.01911** | **0.04141** |
| Contiguous gap | Median | **0.07395** | **0.14313** |
| Contiguous gap | Forward fill | 0.10221 | 0.19694 |
| Contiguous gap | Linear | 0.09039 | 0.17983 |

![Example reconstruction and method comparison](results/reconstruction.png)

Linear interpolation performs best on dispersed missing samples, but the simpler median baseline performs best on these longer injected gaps. The preferred method therefore depends on the missingness mechanism. See [metrics](results/metrics.csv) and [run configuration](results/run_config.json).

## Reproduce

Tested with Python 3.12.16 and pinned dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python experiment.py
python -m unittest discover -s tests -v
```

The script downloads the original archive if absent (~58 MB); raw data is not committed here. On Windows activate with `.venv\Scripts\activate`. To use an existing archive, pass `--archive path/to/uci_har.zip`.

## Important limitations

- The UCI source signals are already processed and segmented. Adjacent windows can overlap, so samples are not independent.
- Median and linear interpolation use other observed points in the same window, including future samples. They are offline reconstruction methods, not strictly causal real-time methods.
- The evaluation uses simulated gaps on real data and a single seed. It cannot establish clinical or wearable deployment performance. Future experiments should vary missing ratios, report subject-level uncertainty, and use real dropout logs where available.

## Dataset attribution

Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013). *Human Activity Recognition Using Smartphones* [Dataset]. UCI Machine Learning Repository. [DOI: 10.24432/C54S4K](https://doi.org/10.24432/C54S4K). [Dataset page](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The implementation and analysis were generated with AI assistance, not copied from an existing project. The reported results are educational, not published research.
