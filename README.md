# Cross-Dataset Generalization of ML Intrusion Detection Under Class Imbalance

SENG 5070 · Group 05 research project.

- **Project guide:** https://claude.ai/artifact/8d3Gim8Lty3g9fowEbBJB9 (step-by-step explanation, workflow, results and conclusion)
- **Presentation slides:** https://claude.ai/artifact/FfhXE1J56JHaHwZXTCkUoj
- **Full results report:** [REPORT.md](REPORT.md)

We train intrusion-detection models on **CIC-IDS2017** and test them, without any retraining, on **CSE-CIC-IDS2018**, a different network. We compare training on the natural class distribution with class-weighted training.

**Research questions**
1. How does performance change when a model is tested on a different dataset?
2. How does class imbalance affect attack detection and false alarms?
3. Does class-weighted training improve attack detection on the separate dataset?

**Models:** Logistic Regression (baseline), Random Forest (main model), and XGBoost on the GPU as an optional extra. Each model is trained twice: natural and `class_weight="balanced"`.
**Metrics:** attack precision, attack recall, attack F1, false-positive rate, confusion matrices and the generalization gap (F1 on 2017 − F1 on 2018).

## 1. Download the datasets

The datasets are **not** in this repository (several GB).

| Dataset | Official page | Download | Put the CSVs in |
|---|---|---|---|
| CIC-IDS2017 | https://www.unb.ca/cic/datasets/ids-2017.html | `MachineLearningCSV.zip`: 8 CSV files in folder `MachineLearningCVE` (~845 MB) | `Dataset1/MachineLearningCVE/` |
| CSE-CIC-IDS2018 | https://www.unb.ca/cic/datasets/ids-2018.html | `Processed Traffic Data for ML Algorithms`: 10 CSV files (~6.9 GB) | `Dataset2/` |

CSE-CIC-IDS2018 is in a public AWS S3 bucket. Download it with:

```bash
aws s3 sync --no-sign-request --region ca-central-1 "s3://cse-cic-ids2018/Processed Traffic Data for ML Algorithms/" Dataset2/
```

You can also set `DOWNLOAD_2018 = True` in the second cell of the notebook and run that cell once.

```text
Class-Imbalance/
├── Cross_Dataset_IDS_Research.ipynb   main notebook (teaching explanations + experiments)
├── build_notebook.py                  regenerates the notebook (clears outputs)
├── requirements.txt
├── Dataset1/MachineLearningCVE/       CIC-IDS2017 CSVs   (you download)
├── Dataset2/                          CSE-CIC-IDS2018 CSVs (you download)
└── results/
    ├── figures/                       graphs and confusion matrices
    ├── metrics/                       result tables, feature mapping, experiment config
    └── models/                        the 8 trained models (see section 4)
```

## 2. Set up Python

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m ipykernel install --user --name ids-venv --display-name "Python (.venv IDS)"
```

XGBoost uses an NVIDIA GPU (CUDA) when one is available and falls back to the CPU otherwise. scikit-learn models always run on the CPU.

## 3. Run

Open `Cross_Dataset_IDS_Research.ipynb`, select the kernel **Python (.venv IDS)** and run all cells.

- `SAMPLE_MODE = True` (Step 3) runs quickly on a 300k-row sample. These results are **preliminary**.
- `SAMPLE_MODE = False` uses the full data for final results (about 45 minutes on a 16 GB laptop). 2018 is tested chunk by chunk, so it never has to fit in memory at once.
- If the 2018 files are missing, the notebook still runs the 2017 pipeline and marks the cross-dataset results as **PENDING**.

## Results (full run)

The full write-up is in **[REPORT.md](REPORT.md)**. The models were trained on 1,764,676 CIC-IDS2017 flows and tested on 378,145 held-out 2017 flows and on all 11,515,489 unique CSE-CIC-IDS2018 flows.

| Model | Strategy | F1 2017 test | F1 2018 | Recall 2018 | FPR 2018 |
|---|---|---|---|---|---|
| Logistic Regression | natural | 0.874 | 0.263 | 0.203 | 4.56% |
| Logistic Regression | class-weighted | 0.870 | **0.350** | **0.383** | 10.77% |
| Random Forest | natural | 0.998 | 0.026 | 0.013 | 0.03% |
| Random Forest | class-weighted | 0.998 | 0.029 | 0.014 | 0.02% |
| XGBoost (GPU) | natural | 0.999 | 0.132 | 0.071 | 0.06% |
| XGBoost (GPU) | class-weighted | 0.998 | 0.116 | 0.062 | 0.07% |

All models lose most of their performance on the new network. Class weighting helps only Logistic Regression, and it costs extra false alarms. An RF trained on 2018 itself with the same features reaches F1 0.945, so the drop comes from dataset shift, not from the feature mapping.

## 4. Use the trained models

The 8 trained models from the full run are in `results/models/`. You can use them without re-running the notebook. Each file is a complete scikit-learn pipeline: the median imputer (and the scaler for Logistic Regression), fitted on the 2017 training data, plus the model.

| File | Model | Input features |
|---|---|---|
| `logistic_regression_natural.joblib` / `_class_weighted.joblib` | Logistic Regression | 65 |
| `random_forest_natural.joblib` / `_class_weighted.joblib` | Random Forest (200 trees, depth 20) | 65 |
| `xgboost_natural.joblib` / `_class_weighted.joblib` | XGBoost | 65 |
| `random_forest_no_port_natural.joblib` / `_class_weighted.joblib` | Random Forest without `Destination Port` | 64 |

**Predict on CIC-IDS2017-style data:**

```python
import joblib
import numpy as np
import pandas as pd

model = joblib.load("results/models/random_forest_natural.joblib")
features = pd.read_csv("results/metrics/selected_features.csv")["feature"].tolist()   # 65 names, in order

df = pd.read_csv("Dataset1/MachineLearningCVE/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")
df.columns = df.columns.str.strip()                      # 2017 headers have leading spaces
X = df[features].replace([np.inf, -np.inf], np.nan)      # the imputer fills missing values, not infinity

pred = model.predict(X)                  # 0 = normal, 1 = attack
prob = model.predict_proba(X)[:, 1]      # probability of attack
```

**Predict on CSE-CIC-IDS2018 data.** 2018 uses shorter column names, so rename them to the 2017 names first with the saved mapping:

```python
mapping = pd.read_csv("results/metrics/feature_mapping_2017_2018.csv")
mapping = mapping[mapping["CIC-IDS2017 feature"].isin(features)]
to_2017 = dict(zip(mapping["CSE-CIC-IDS2018 feature"], mapping["CIC-IDS2017 feature"]))

df18 = pd.read_csv("Dataset2/Friday-02-03-2018_TrafficForML_CICFlowMeter.csv")
df18.columns = df18.columns.str.strip()
df18 = df18[df18["Label"] != "Label"]                    # some 2018 files repeat the header row
X18 = (df18.rename(columns=to_2017)[features]
       .apply(pd.to_numeric, errors="coerce")
       .replace([np.inf, -np.inf], np.nan))
pred18 = model.predict(X18)
```

**Notes**
- The columns must have the 2017 names and the order in `selected_features.csv`. For the `no_port` models, drop `Destination Port`: `X.drop(columns=["Destination Port"])`.
- XGBoost was trained on the GPU. On a computer without a GPU, switch it to the CPU after loading: `model.named_steps["model"].set_params(device="cpu")`.
- Load the models with the library versions in `requirements.txt`. Other scikit-learn or XGBoost versions may fail to load them or give warnings.
- For a large file, predict in chunks (for example 1 million rows at a time) to save memory.
- These models detect attacks well on 2017-like traffic but poorly on other networks (see [REPORT.md](REPORT.md)). Use them for study and comparison, not as a ready-made IDS.

## Key data decisions (CIC-IDS2017)

- Removed 308,381 exact duplicate rows and 1,396 rows with contradictory labels before splitting, so no identical flow can be in both train and test.
- Infinity and physically impossible negative values become missing values. A median imputer fitted on the training data only fills them in. `Init_Win_bytes = -1` is kept as a valid code.
- Dropped 5 duplicated columns and 8 constant columns, leaving 65 shared features. The 2017-to-2018 feature mapping is checked against the real 2018 headers.
- Used a stratified random split (70/15/15). Every 2017 attack type appears in only one capture day, so a day-based split would hide whole attack families from training.

## Team

Raj Panchal (model training, class-weighting experiments, metrics) and Johnson Amoah (dataset preparation, feature/label alignment, preprocessing pipeline).

## References

- G. Engelen, V. Rimmer, W. Joosen, "Inter-dataset generalization strength of supervised machine learning methods for intrusion detection," *J. Inf. Secur. Appl.*, vol. 54, 2020.
- I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani, "Toward generating a new intrusion detection dataset and intrusion traffic characterization," *ICISSP*, 2018.
