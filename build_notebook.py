"""
Builds Cross_Dataset_IDS_Research.ipynb.

You normally do NOT need to run this file. It exists so the notebook can be
regenerated cleanly. Run:  .venv\\Scripts\\python build_notebook.py
"""
import nbformat as nbf

cells = []


def format_md(text):
    # Keep markdown compact: headings become small bold headings (h4-h6),
    # body text stays normal size and is NOT bold (only headings are bold).
    out, in_fence = [], False
    for line in text.split("\n"):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            out.append(line); continue
        if in_fence:
            out.append(line); continue
        stripped = line.lstrip()
        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            title = stripped[level:].strip().replace("**", "")
            out.append("#" * min(level + 3, 6) + " " + title)
        else:
            out.append(line.replace("**", ""))
    return "\n".join(out)


def md(text):
    cells.append(nbf.v4.new_markdown_cell(format_md(text.strip("\n"))))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


# =============================================================================
# TITLE
# =============================================================================
md(r"""
# Cross-Dataset Generalization of Machine Learning Intrusion Detection Under Class Imbalance

**Course:** SENG 5070 &nbsp;|&nbsp; **Group 05** &nbsp;|&nbsp; Raj Panchal, Johnson Amoah

**Project guide (start here):** https://claude.ai/artifact/8d3Gim8Lty3g9fowEbBJB9
A step-by-step explanation of the project: datasets, end-to-end workflow diagram, metrics and plan.

**Presentation slides:** https://claude.ai/artifact/FfhXE1J56JHaHwZXTCkUoj
The class presentation: problem, method, full-run results, conclusions and limitations.

This notebook is both our **research experiment** and a **step-by-step lesson**.
Every step follows the same pattern:

| Part | Meaning |
|---|---|
| **What are we doing?** | The step in plain English |
| **Why?** | Why it matters for the research |
| **Example** | A small, everyday example |
| **Workflow** | A simple diagram |
| **Code** | The Python that does the work |
| **Expected output** | What you should see |
| **How to read the output** | What the numbers mean |
| **Checkpoint** | An automatic check that the step worked |

> **How to run:** Use the kernel **"Python (.venv IDS)"**, then *Run All*.
> The notebook starts in **SAMPLE MODE** (fast, *preliminary* results). For final
> report numbers, set `SAMPLE_MODE = False` in Step 3 and run again.
""")

md(r"""
## Datasets: download these before running

This notebook needs two public datasets from the Canadian Institute for Cybersecurity (CIC).
They are not included in the GitHub repository because they are several GB.

| Dataset | Official page | What to download | Size | Put the CSV files in |
|---|---|---|---|---|
| CIC-IDS2017 (training + 2017 test) | https://www.unb.ca/cic/datasets/ids-2017.html | `MachineLearningCSV.zip` (contains folder `MachineLearningCVE` with 8 CSV files) | ~845 MB unzipped | `Dataset1/MachineLearningCVE/` |
| CSE-CIC-IDS2018 (cross-dataset test) | https://www.unb.ca/cic/datasets/ids-2018.html | Folder `Processed Traffic Data for ML Algorithms` (10 CSV files) | ~6.9 GB | `Dataset2/` |

CIC-IDS2017: the official page asks for a short form, then gives the download link.
Unzip `MachineLearningCSV.zip` and place the `MachineLearningCVE` folder inside `Dataset1/`.

CSE-CIC-IDS2018 is hosted in a public AWS S3 bucket. Choose one option:

```text
Option A - AWS CLI (no AWS account needed):
aws s3 sync --no-sign-request --region ca-central-1 "s3://cse-cic-ids2018/Processed Traffic Data for ML Algorithms/" Dataset2/

Option B - the Python cell below (set DOWNLOAD_2018 = True and run it once)
```

Expected folder layout:

```text
project folder/
├── Cross_Dataset_IDS_Research.ipynb
├── Dataset1/
│   └── MachineLearningCVE/        8 CSV files (Monday ... Friday)
└── Dataset2/                      10 CSV files (*_TrafficForML_CICFlowMeter.csv)
```
""")

code(r"""
# OPTIONAL: download CSE-CIC-IDS2018 (~6.9 GB) from the public AWS S3 bucket.
# Set DOWNLOAD_2018 = True and run this cell ONCE. Files already downloaded are skipped.
import urllib.request
from pathlib import Path

DOWNLOAD_2018 = False

S3_BASE = ("https://cse-cic-ids2018.s3.ca-central-1.amazonaws.com/"
           "Processed%20Traffic%20Data%20for%20ML%20Algorithms/")
FILES_2018 = [f"{day}_TrafficForML_CICFlowMeter.csv" for day in [
    "Wednesday-14-02-2018", "Thursday-15-02-2018", "Friday-16-02-2018", "Thuesday-20-02-2018",
    "Wednesday-21-02-2018", "Thursday-22-02-2018", "Friday-23-02-2018", "Wednesday-28-02-2018",
    "Thursday-01-03-2018", "Friday-02-03-2018"]]   # "Thuesday" is the official (misspelled) file name

if DOWNLOAD_2018:
    target = Path.cwd() / "Dataset2"
    target.mkdir(exist_ok=True)
    for name in FILES_2018:
        path = target / name
        if path.exists():
            print(f"already there: {name}")
            continue
        print(f"downloading {name} ...", flush=True)
        urllib.request.urlretrieve(S3_BASE + name, path)
        print(f"   done: {path.stat().st_size / 1e6:,.0f} MB")
else:
    print("Skipped (DOWNLOAD_2018 = False). Set it to True to download CSE-CIC-IDS2018.")
""")

md(r"""
## Table of contents

| Phase | Steps |
|---|---|
| 1. Introduction | 1 |
| 2. Environment setup | 2 – 3 |
| 3. Finding and loading data | 4 – 6 |
| 4. Exploring the data (EDA) | 7 – 12 |
| 5. Cleaning the data | 13 – 18 |
| 6. Label engineering | 19 |
| 7. Features and alignment | 20 – 23 |
| 8. Train / validation / test split | 24 |
| 9. Preprocessing pipelines | 25 |
| 10–11. Training (natural + class-weighted) | 26 – 30 |
| 12. Evaluation on 2017 | 31 – 33 |
| 13. Cross-dataset testing on 2018 | 34 – 35 |
| 14–16. Results, graphs, feature importance | 36 – 41 |
| 17–20. Findings, limitations, saving, summary | 42 – 45 |
""")

# =============================================================================
# PHASE 1
# =============================================================================
md(r"""
---
# PHASE 1 — PROJECT INTRODUCTION

## Step 1: What is this project about?

### What is network intrusion detection?
Computers talk to each other by sending small pieces of data called **packets**.
A conversation between two computers (for example, your browser downloading a web page)
is called a **network flow**. An **Intrusion Detection System (IDS)** watches these flows
and raises an alarm when something looks like an attack.

* **Normal (benign) traffic** – people browsing websites, sending email, downloading files.
* **Malicious traffic** – a computer flooding a server with requests (DoS/DDoS), guessing
  passwords thousands of times (brute force), scanning which doors (ports) are open (PortScan), etc.

### Why machine learning?
Writing a rule for every possible attack is impossible. Instead we give a model thousands of
**examples of flows that are already labelled** "normal" or "attack". The model learns patterns
like *"very short flows with huge packet rates are often attacks"*.

### Why might a model fail on a different dataset?
**Example:** A security guard trains for a year at **Office A**. He learns that "people in
blue uniforms are staff". Then he moves to **Office B**, where staff wear green. He may now
treat staff as intruders (false alarms) or let intruders in (missed attacks).

A model trained on one network's traffic can learn things that are *specific to that network*
(its usual ports, its software, its timing) instead of general attack behaviour.

### What is class imbalance?
In real networks, **normal traffic is far more common than attacks**. If 95 out of 100 flows
are normal, a lazy model that always says "normal" is 95% accurate, but it catches **zero** attacks.

### What are we trying to discover?
| Research question | In simple words |
|---|---|
| **RQ1** How does performance change on a different dataset? | Does the model still work on a new network? |
| **RQ2** How does class imbalance affect detection and false alarms? | Does "too much normal data" make the model miss attacks? |
| **RQ3** Does class-weighted training improve detection on the separate dataset? | If we tell the model "attacks matter more", does it help on the new network? |

### Workflow
```text
  CIC-IDS2017 (Network A)                      CSE-CIC-IDS2018 (Network B)
          |                                               |
          v                                               |
   Clean + select features                                |
          |                                               |
          v                                               |
   Split: Train | Validation | Test                       |
          |                                               |
          v                                               |
   Train models (LR, RF) ----> Test on 2017 test set      |
          |                    (WITHIN-dataset)           |
          |                                               v
          +------------------------------------> Test on 2018 (never trained on it)
                                                 (CROSS-dataset)
                                    |
                                    v
                      Compare results -> answer RQ1, RQ2, RQ3
```

### Within-dataset vs cross-dataset testing
* **Within-dataset:** train and test on *different rows of the same dataset*. Like a student
  taking an exam written by their own teacher.
* **Cross-dataset:** train on 2017, test on 2018. Like the same student taking an exam from a
  *different school*. This is a much harder and more honest test.
""")

# =============================================================================
# PHASE 2
# =============================================================================
md(r"""
---
# PHASE 2 — ENVIRONMENT SETUP

## Step 2: Import the libraries

**What are we doing?** Loading the Python toolboxes we need.

| Library | What it does (simple words) |
|---|---|
| `pandas` | Works with tables (like Excel inside Python) |
| `numpy` | Fast maths on numbers and arrays |
| `matplotlib` | Draws graphs |
| `seaborn` | Makes nicer statistical graphs on top of matplotlib |
| `scikit-learn` (`sklearn`) | Machine-learning models, preprocessing, metrics |
| `joblib` | Saves trained models to disk |
| `pathlib` | Handles folder and file paths safely on any computer |
| `os`, `time`, `warnings`, `json` | Small helpers: system info, timing, hiding noisy warnings, saving settings |

**Expected output:** a list of library versions. If something is missing you will see
`MISSING` and the install command to run.
""")

code(r"""
# Check which libraries are installed BEFORE importing them
import importlib

required = ["pandas", "numpy", "matplotlib", "seaborn", "sklearn", "joblib"]
missing = []
for name in required:
    try:
        module = importlib.import_module(name)
        print(f"{name:<12} OK   version {getattr(module, '__version__', '?')}")
    except ImportError:
        print(f"{name:<12} MISSING")
        missing.append(name)

if missing:
    print("\nInstall the missing libraries in a terminal, inside the project folder:")
    print(r"   .venv\Scripts\python -m pip install " + " ".join(
        "scikit-learn" if m == "sklearn" else m for m in missing))
""")

md(r"""
If anything was missing, run this **once** (remove the `#` first). Otherwise skip it.
""")

code(r"""
# !.venv\Scripts\python -m pip install pandas numpy scikit-learn matplotlib seaborn joblib
""")

code(r"""
# ---- Standard library ----
import os
import json
import time
import warnings
from pathlib import Path

# ---- Data handling ----
import numpy as np
import pandas as pd

# ---- Graphs ----
import matplotlib.pyplot as plt
import seaborn as sns

# ---- Machine learning ----
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report,
                             ConfusionMatrixDisplay, PrecisionRecallDisplay)
import joblib

# Hide repeated, harmless warnings so outputs stay readable
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
# ...but ALWAYS show real training problems (e.g. "model did not converge")
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("always", category=ConvergenceWarning)

# Display settings: show more columns, fewer decimals
pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")

# One consistent graph style for the whole report
sns.set_theme(style="whitegrid", context="notebook")
FIGSIZE = (10, 5)

print("All libraries imported.")
""")

md(r"""
## Step 3: Configure the project

**What are we doing?** Putting every setting we might want to change in **one place**.

**Why?** If paths or settings are scattered through the notebook, it is easy to forget one.
One configuration cell makes the experiment **reproducible**: anyone can see exactly what we used.

| Setting | Meaning |
|---|---|
| `DATA_2017_DIR` | Folder with the 8 CIC-IDS2017 CSV files |
| `DATA_2018_DIR` | Folder with the CSE-CIC-IDS2018 CSV files (**update this when you download them**) |
| `OUTPUT_DIR` | Where results, graphs and models are saved |
| `RANDOM_STATE` | A fixed "seed" so random choices (sampling, splitting, trees) are the same every run |
| `SAMPLE_MODE` | `True` = use a smaller sample to develop quickly. `False` = full data for final results |
| `SAMPLE_SIZE` | How many 2017 rows to use in sample mode |
| `MAX_2018_ROWS_PER_FILE` | Limit on rows read from each 2018 file (protects memory) |

> **Important:** Results produced with `SAMPLE_MODE = True` are **PRELIMINARY** and must not
> be reported as final research results. Every results table carries a `run_mode` column so
> this can never be confused.
""")

code(r"""
# ============================ CONFIGURATION ============================
PROJECT_DIR   = Path.cwd()                                   # folder this notebook is in
DATA_2017_DIR = PROJECT_DIR / "Dataset1" / "MachineLearningCVE"
DATA_2018_DIR = PROJECT_DIR / "Dataset2"                     # <-- put CSE-CIC-IDS2018 CSVs here
OUTPUT_DIR    = PROJECT_DIR / "results"

RANDOM_STATE  = 42          # fixed seed -> reproducible results

SAMPLE_MODE   = True        # True = fast development run; False = FINAL full-data run
SAMPLE_SIZE   = 300_000     # 2017 rows used in sample mode (after cleaning)

# 2018 is very large (~16 million rows). Sample mode reads a random part of each file;
# full mode reads EVERY row (chunk by chunk, so memory stays under control).
MAX_2018_ROWS_PER_FILE = 150_000 if SAMPLE_MODE else None        # None = read everything
CHUNK_SIZE    = 250_000     # rows read at a time from each 2018 file
PREDICT_CHUNK = 1_000_000   # rows predicted at a time (protects memory on 16M rows)

# Split proportions: 70% train, 15% validation, 15% test
TEST_SIZE = 0.15
VAL_SIZE  = 0.15

# Model settings (small grids, chosen on the VALIDATION set only)
LR_C_GRID          = [0.1, 1.0, 10.0]       # Logistic Regression regularisation strength
RF_N_ESTIMATORS    = 200                    # number of trees
RF_MAX_DEPTH_GRID  = [20]                   # depth 20 keeps the forests small enough for laptop memory
N_JOBS             = -1                     # use all CPU cores

RUN_PORT_EXPERIMENT = True   # Step 22: also test WITHOUT Destination Port
USE_XGBOOST         = True   # optional 3rd model; trains on the GPU (CUDA) if available
XGB_N_ESTIMATORS    = 300
XGB_MAX_DEPTH_GRID  = [6, 10]
# Note: scikit-learn LR / RF run on the CPU only (no GPU support); XGBoost uses the GPU.

RUN_MODE = "SAMPLE (preliminary)" if SAMPLE_MODE else "FULL (final)"
# =======================================================================

# Create output folders
FIG_DIR, METRIC_DIR, MODEL_DIR = OUTPUT_DIR / "figures", OUTPUT_DIR / "metrics", OUTPUT_DIR / "models"
for folder in (FIG_DIR, METRIC_DIR, MODEL_DIR):
    folder.mkdir(parents=True, exist_ok=True)

np.random.seed(RANDOM_STATE)

def save_fig(name):
    # Save the current figure as a PNG for the report
    path = FIG_DIR / f"{name}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[saved figure] {path.relative_to(PROJECT_DIR)}")

print(f"Run mode      : {RUN_MODE}")
print(f"2017 folder   : {DATA_2017_DIR}")
print(f"2018 folder   : {DATA_2018_DIR}")
print(f"Output folder : {OUTPUT_DIR}")
""")

# =============================================================================
# PHASE 3
# =============================================================================
md(r"""
---
# PHASE 3 — FILE SELECTION AND DATA LOADING

## Step 4: Identify the dataset files

**What are we doing?** Looking inside the data folders *before* loading anything.

**Why?** We should never assume a file exists. Checking first gives a clear message if a
path is wrong, and tells us how big the files are (so we can protect memory).

**Example:** Before cooking, you open the fridge to check which ingredients you actually have.

**About CIC-IDS2017:** it was recorded over 5 working days (Monday–Friday, July 2017).
Each CSV file is one **capture session**. For example, *Wednesday* contains DoS attacks and
*Friday afternoon* contains PortScan and DDoS. Monday has only normal traffic.

**Expected output:** a table of 8 CSV files with their sizes.
""")

code(r"""
def list_csv_files(folder):
    # Return a table describing every CSV file in a folder (or None if the folder is missing)
    folder = Path(folder)
    if not folder.exists():
        print(f"FOLDER NOT FOUND: {folder}")
        print("   -> Update the path in Step 3 (configuration).")
        return None
    files = sorted(folder.glob("*.csv"))
    table = pd.DataFrame({
        "file_name": [f.name for f in files],
        "extension": [f.suffix for f in files],
        "size_MB":   [round(f.stat().st_size / 1e6, 1) for f in files],
    })
    print(f"{len(files)} CSV file(s) found in {folder}")
    return table

files_2017 = list_csv_files(DATA_2017_DIR)
display(files_2017)
if files_2017 is not None:
    print(f"Total size: {files_2017['size_MB'].sum():,.0f} MB")
""")

code(r"""
# CHECKPOINT: do we have the expected 8 capture-session files?
expected_days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
assert files_2017 is not None and len(files_2017) > 0, "No 2017 CSV files found - fix DATA_2017_DIR"
for day in expected_days:
    found = files_2017["file_name"].str.contains(day, case=False).any()
    print(f"{day:<10} {'found' if found else 'MISSING'}")
print(f"\nCHECKPOINT PASSED: {len(files_2017)} CIC-IDS2017 files found (expected 8).")
""")

md(r"""
## Step 5: Load CIC-IDS2017

### Key ideas
* **CSV file:** a plain text table. Each line is a row, values are separated by commas.
* **DataFrame:** pandas' version of a table in memory: rows and named columns.
* **Row:** one **network flow** (one conversation between two computers).
* **Column:** one **measurement** about that flow (duration, number of packets, ...) or the **Label**.
* **`pd.concat()`:** glues several tables together **vertically** (stacks the rows).

```text
Monday.csv   (529,918 rows) --+
Tuesday.csv  (445,909 rows) --+
   ...                        +--> pd.concat() --> df_2017_raw (all rows, one table)
Friday.csv   (225,745 rows) --+
```

### Memory-conscious loading
The files total ~850 MB on disk. pandas stores whole numbers as 64-bit integers by default,
which wastes memory. After loading each file we **downcast** whole-number columns to the
smallest integer type that holds the values *exactly* (no information is lost).
We keep decimal columns as they are so values do not change.

We also add a `source_file` column so we always know which capture session a row came from.
It is **only for analysis**: it will **never** be used as a model feature.

**Encoding:** the files contain one non-standard character (a Windows "en dash" in the web-attack
labels). We read with `encoding="latin-1"`, which can read any byte without crashing; we fix
the label text in Step 14.

**Expected output:** rows/columns per file, loading time, and the final shape (~2.83 million rows).
""")

code(r"""
def downcast_integers(df):
    # Shrink integer columns to the smallest exact type (int8/16/32) to save memory
    for col in df.select_dtypes(include="integer").columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")
    return df

def load_2017(folder):
    parts, summary = [], []
    for path in sorted(Path(folder).glob("*.csv")):
        start = time.time()
        part = pd.read_csv(path, encoding="latin-1", low_memory=False)
        part = downcast_integers(part)
        part["source_file"] = path.stem.replace(".pcap_ISCX", "")
        parts.append(part)
        summary.append({"file": path.name, "rows": len(part), "columns": part.shape[1] - 1,
                        "load_seconds": round(time.time() - start, 1)})
    combined = pd.concat(parts, ignore_index=True)
    del parts                                   # free the per-file copies
    return combined, pd.DataFrame(summary)

start = time.time()
df_2017_raw, load_summary_2017 = load_2017(DATA_2017_DIR)
display(load_summary_2017)

print(f"Files loaded     : {len(load_summary_2017)}")
print(f"Combined shape   : {df_2017_raw.shape[0]:,} rows x {df_2017_raw.shape[1]} columns "
      f"(includes our helper column 'source_file')")
print(f"Total load time  : {time.time() - start:.1f} s")
print(f"Memory used      : {df_2017_raw.memory_usage(deep=True).sum() / 1e9:.2f} GB")
""")

code(r"""
# CHECKPOINT: every file has the same columns, and row counts add up
assert load_summary_2017["columns"].nunique() == 1, "Files have different numbers of columns!"
assert load_summary_2017["rows"].sum() == len(df_2017_raw), "Row counts do not add up!"
print(f"CHECKPOINT PASSED: all files have {load_summary_2017['columns'].iloc[0]} columns; "
      f"{len(df_2017_raw):,} rows in total.")
""")

md(r"""
## Step 6: Load CSE-CIC-IDS2018

**What are we doing?** Loading the second dataset that we will use **only for testing**.

**Why a careful strategy?** CSE-CIC-IDS2018 is much larger (about 16 million rows, ~6–7 GB).
Loading everything at once could crash a 16 GB laptop. So we:

1. **List the files first** (sizes, count).
2. **Read only the columns we need** (the shared features + label).
3. **Read in chunks** (pieces of `CHUNK_SIZE` rows), so only a small piece is in memory at a time.
4. **Sample mode:** keep a **random part** of each chunk (`MAX_2018_ROWS_PER_FILE` rows per file),
   so every attack day is represented. **Full mode:** keep **every** row.
5. Clean each chunk immediately, store numbers as `float32`, let every model predict it, keep only
   the counts, then discard the chunk (Step 34).

```text
2018 file --> read 250k rows --> clean + dedup --> all models predict --> add to counts
          --> discard chunk --> read next 250k --> ...      --> final metrics
```

**If the 2018 files are not available**, the notebook says so clearly and continues with the
2017 pipeline. All cross-dataset results are marked **PENDING**; they are **not** faked.

> The 2018 loading function needs the list of shared features, which we build in Step 21.
> So here we only **inspect** the files; the actual loading happens in Step 34.
""")

code(r"""
files_2018 = list_csv_files(DATA_2018_DIR)
HAS_2018 = files_2018 is not None and len(files_2018) > 0

if HAS_2018:
    display(files_2018)
    print(f"Total size: {files_2018['size_MB'].sum():,.0f} MB")
    print("2018 data FOUND - it will be loaded in Step 34 with the shared features only.")
else:
    print("\n" + "=" * 70)
    print("CSE-CIC-IDS2018 is NOT available yet.")
    print("The cross-dataset experiment (RQ1, RQ3) is PENDING.")
    print("To run it: download the 'Processed Traffic Data for ML Algorithms' CSV files")
    print(f"from https://www.unb.ca/cic/datasets/ids-2018.html into:\n   {DATA_2018_DIR}")
    print("and re-run the notebook. Everything else works without it.")
    print("=" * 70)
""")

# =============================================================================
# PHASE 4 EDA
# =============================================================================
md(r"""
---
# PHASE 4 — EXPLORATORY DATA ANALYSIS (EDA)

## Step 7: Understand the dataset

**What are we doing?** Looking at the data from many angles before changing anything.

**Why?** You cannot clean or model data you do not understand. EDA finds surprises early
(strange values, wrong types, missing data).

| Command | Meaning |
|---|---|
| `df.shape` | (number of rows, number of columns) |
| `df.head()` | first 5 rows |
| `df.tail()` | last 5 rows |
| `df.sample()` | 5 random rows (better picture than only the start/end) |
| `df.dtypes` | the **data type** of each column: `int` = whole numbers, `float` = decimals, `str/object` = text |
| `df.describe()` | count, mean, std (spread), min, quartiles, max for each numeric column |
| `df.nunique()` | how many **different** values a column has. 1 means the column never changes |
""")

code(r"""
print("Shape (rows, columns):", df_2017_raw.shape)
print("\nFirst 5 rows (first 10 columns + label shown):")
preview_cols = list(df_2017_raw.columns[:10]) + [" Label", "source_file"]
display(df_2017_raw[preview_cols].head())
""")

code(r"""
print("Last 5 rows:")
display(df_2017_raw[preview_cols].tail())
print("5 random rows:")
display(df_2017_raw[preview_cols].sample(5, random_state=RANDOM_STATE))
""")

code(r"""
# Column names - note the leading spaces in many names (we fix this in Step 13)
print(f"{len(df_2017_raw.columns)} columns:\n")
print([c for c in df_2017_raw.columns])
""")

code(r"""
print("Data types (how many columns of each type):")
print(df_2017_raw.dtypes.value_counts())
print(f"\nMemory usage: {df_2017_raw.memory_usage(deep=True).sum() / 1e9:.2f} GB")
""")

code(r"""
# Summary statistics for numeric columns (transposed so each feature is one row)
numeric_summary = df_2017_raw.describe().T
display(numeric_summary.head(20))
""")

code(r"""
# Number of distinct values per column (sorted, smallest first)
unique_counts = df_2017_raw.nunique().sort_values()
display(unique_counts.head(15).to_frame("unique_values"))
print("Label column values:", df_2017_raw[" Label"].unique().tolist())
""")

md(r"""
### How to read these outputs
* **Shape:** ~2.83 million flows and 80 columns (78 features + the label + our `source_file`).
* **Types:** almost everything is numeric: good, because our models need numbers.
  Only the `Label` and `source_file` are text.
* **describe():** look at `min` and `max`. Some columns have **negative minimums** (for example
  `Flow Duration`). A duration cannot be negative, which hints at measurement errors (Step 12).
  Some `max` values are huge (billions), so features are on **very different scales** (important for
  Logistic Regression, Step 25).
* **nunique():** several columns have **exactly 1 unique value**: they are *constant* and
  cannot help the model (removed in Step 18).
* **Labels:** we see text such as `'Web Attack \x96 Brute Force'`. The `\x96` is the broken dash
  character (fixed in Step 14).
""")

md(r"""
## Step 8: Analyze the target labels

**What are we doing?** Counting how many flows belong to each label.

**What do the labels mean?**

| Label | Simple meaning |
|---|---|
| **BENIGN** | Normal traffic |
| **DoS** (Hulk, GoldenEye, slowloris, Slowhttptest) | *Denial of Service*: one machine overwhelms a web server so real users cannot use it |
| **DDoS** | *Distributed* DoS: many machines attack together |
| **PortScan** | Knocking on every "door" (port) of a computer to find open services |
| **Bot** | Infected machines controlled remotely by an attacker |
| **FTP-Patator / SSH-Patator** | Password **brute force**: trying thousands of passwords on FTP/SSH logins |
| **Web Attack: Brute Force / XSS / SQL Injection** | Attacks on a website: password guessing, injecting scripts, injecting database commands |
| **Infiltration** | An attacker gets inside the network (e.g. via a malicious file) and moves around |
| **Heartbleed** | Exploits a famous bug in OpenSSL to steal server memory |
""")

code(r"""
label_counts = df_2017_raw[" Label"].value_counts()
label_table = pd.DataFrame({
    "count": label_counts,
    "percent": (label_counts / len(df_2017_raw) * 100).round(4),
})
display(label_table)

fig, ax = plt.subplots(figsize=(10, 6))
label_counts.sort_values().plot.barh(ax=ax, color="steelblue", log=True)
ax.set_xlabel("Number of flows (log scale)")
ax.set_title("CIC-IDS2017: flows per original label (log scale)")
plt.tight_layout(); save_fig("class_distribution_original_labels"); plt.show()
""")

md(r"""
**How to read the chart:** The x-axis is on a **log scale** (each grid step = 10× more).
Without it, the small attack classes would be invisible next to BENIGN. Some attacks have
hundreds of thousands of flows (DoS Hulk, PortScan, DDoS) while others have only a handful
(Heartbleed, SQL Injection, Infiltration). A model will see almost no examples of the rare ones.
""")

md(r"""
## Step 9: Understand class imbalance

**What are we doing?** Measuring how unequal "normal" and "attack" are.

**Simple example:** 95,000 normal flows and 5,000 attacks. A model that **always** predicts
"normal" gets **95% accuracy** but detects **0 attacks**. For security, that model is useless.
That is why **accuracy alone is dangerous** in intrusion detection and we will focus on
**attack recall**, **precision**, **F1** and the **false-positive rate** (Step 31).
""")

code(r"""
is_benign = df_2017_raw[" Label"].str.strip().str.upper().eq("BENIGN")
n_normal, n_attack = int(is_benign.sum()), int((~is_benign).sum())
total = n_normal + n_attack

print(f"Normal flows  : {n_normal:>10,}  ({n_normal / total:.2%})")
print(f"Attack flows  : {n_attack:>10,}  ({n_attack / total:.2%})")
print(f"Normal : attack ratio = {n_normal / n_attack:.2f} : 1")
print(f"\nA model that ALWAYS says 'normal' would score {n_normal / total:.2%} accuracy "
      f"and catch 0 of {n_attack:,} attacks.")

fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
axes[0].bar(["Normal", "Attack"], [n_normal, n_attack], color=["seagreen", "firebrick"])
axes[0].set_title("Count"); axes[0].set_ylabel("Flows")
axes[1].pie([n_normal, n_attack], labels=["Normal", "Attack"], autopct="%1.1f%%",
            colors=["seagreen", "firebrick"])
axes[1].set_title("Percentage")
fig.suptitle("CIC-IDS2017: normal vs attack (raw data)")
plt.tight_layout(); save_fig("normal_vs_attack_raw"); plt.show()
""")

md(r"""
**How to read it:** About 4 out of 5 flows are normal. As a binary problem this is a
*moderate* imbalance. The **extreme** imbalance is *inside* the attack class: a few attack
types make up almost all attack flows, so the model mostly learns "what DoS/PortScan/DDoS look like".
""")

md(r"""
## Step 10: Analyze missing values

**What is NaN?** "Not a Number": pandas' marker for an **empty / missing** value.

**Why is it a problem?** Most models cannot do maths with an empty cell; training will crash
or behave badly.

**Why not just delete those rows?** Deleting rows can throw away useful data and can even
remove more attacks than normal flows, which changes the class balance. First we **investigate**.
""")

code(r"""
missing_per_col = df_2017_raw.isna().sum()
missing_table = pd.DataFrame({
    "missing_count": missing_per_col,
    "missing_percent": (missing_per_col / len(df_2017_raw) * 100).round(4),
}).query("missing_count > 0").sort_values("missing_percent", ascending=False)

print(f"Total missing cells     : {int(missing_per_col.sum()):,}")
print(f"Columns with missing    : {len(missing_table)}")
display(missing_table)

if len(missing_table):
    rows_missing = df_2017_raw[df_2017_raw.isna().any(axis=1)]
    print("Labels of the rows that contain missing values:")
    display(rows_missing[" Label"].value_counts().to_frame("rows_with_missing"))

    fig, ax = plt.subplots(figsize=(8, 3))
    missing_table["missing_percent"].plot.barh(ax=ax, color="darkorange")
    ax.set_xlabel("% of rows missing"); ax.set_title("Columns with missing values (2017)")
    plt.tight_layout(); save_fig("missing_values_2017"); plt.show()
""")

md(r"""
**How to read it:** Only **one** column (`Flow Bytes/s`) has missing values, in a tiny fraction of
rows (~0.05%). It is a **rate** feature (bytes ÷ duration). When the duration is 0, the division
is undefined, which can produce NaN. **Decision:** keep these rows and **fill** the missing value
later with the median *learned from training data only* (Step 16 / Step 25).
""")

md(r"""
## Step 11: Analyze duplicate records

**What is a duplicate?** Two rows where **every** value is identical.

**Why do they occur?** Many network flows are genuinely identical. For example, thousands of
identical failed connection attempts during a DoS attack, or identical tiny "keep-alive" flows.

**Why are they risky?** If the *same* row appears in the training set **and** the test set, the
model is tested on something it has already memorised. That makes results look better than
reality: this is **data leakage**.

**Example:** A student who sees the exact exam questions while studying will score highly,
but that score says nothing about real understanding.
""")

code(r"""
feature_and_label_cols = [c for c in df_2017_raw.columns if c != "source_file"]
feature_only_cols = [c for c in feature_and_label_cols if c != " Label"]

dup_mask = df_2017_raw.duplicated(subset=feature_and_label_cols, keep="first")
n_dup = int(dup_mask.sum())
print(f"Exact duplicate rows (features + label): {n_dup:,} "
      f"({n_dup / len(df_2017_raw):.2%} of all rows)")

print("\nDuplicates by label (how many extra copies each label has):")
dup_by_label = pd.DataFrame({
    "duplicates": df_2017_raw.loc[dup_mask, " Label"].value_counts(),
    "total_rows": df_2017_raw[" Label"].value_counts(),
})
dup_by_label["dup_percent"] = (dup_by_label["duplicates"] / dup_by_label["total_rows"] * 100).round(2)
display(dup_by_label.fillna(0).sort_values("duplicates", ascending=False))

# Same features but DIFFERENT labels = contradictory rows
labels_per_vector = df_2017_raw.groupby(feature_only_cols, dropna=False)[" Label"].nunique()
n_conflict_vectors = int((labels_per_vector > 1).sum())
print(f"Feature vectors that appear with MORE THAN ONE label (contradictions): {n_conflict_vectors:,}")
del labels_per_vector
""")

md(r"""
**How to read it:** About **1 in 9 rows is an exact copy** of another row. Some attack types
(especially DoS) have many copies. We also found a few hundred feature vectors that appear with
**different labels** (for example, the same numbers labelled BENIGN in one row and an attack in
another). No model can get both right; they are labelling ambiguities.

**Policy (applied in Step 17, before splitting):**
1. Keep **one copy** of each exact duplicate row.
2. Remove feature vectors with **contradictory labels** (they are ambiguous and few).

This guarantees that **no identical flow can be in both training and test sets**.
""")

md(r"""
## Step 12: Analyze invalid values

We check for: `+inf`, `-inf`, NaN, text inside numeric columns, constant columns, all-zero
columns, and impossible negative values.

**Why does infinity appear?** Rate features are computed like
`Flow Packets/s = packets / duration`. If `duration = 0`, then `packets / 0 = infinity`.

**Why negative values?** Some are **errors** (a duration or a time gap cannot be negative).
But `Init_Win_bytes_forward/backward = -1` is a **special code** meaning "not observed",
so negative values there are *meaningful*, not errors.
""")

code(r"""
numeric_cols = df_2017_raw.select_dtypes(include="number").columns
numeric_values = df_2017_raw[numeric_cols]

invalid_table = pd.DataFrame({
    "pos_inf":  (numeric_values == np.inf).sum(),
    "neg_inf":  (numeric_values == -np.inf).sum(),
    "nan":      numeric_values.isna().sum(),
    "negative": (numeric_values < 0).sum(),
    "unique":   numeric_values.nunique(),
    "all_zero": (numeric_values == 0).all(),
})
problems = invalid_table[(invalid_table[["pos_inf", "neg_inf", "nan", "negative"]].sum(axis=1) > 0)
                         | (invalid_table["unique"] <= 1)]
display(problems.sort_values(["unique", "pos_inf"], ascending=[True, False]))

text_cols = [c for c in df_2017_raw.columns if c not in numeric_cols]
print("Non-numeric columns:", text_cols, " (expected: only the label and our helper column)")
del numeric_values
""")

md(r"""
**How to read it:**
* `Flow Bytes/s` and `Flow Packets/s` contain **infinity** → will be turned into NaN and imputed.
* `Flow Duration`, the `Flow IAT ...` (inter-arrival time) columns, header lengths and
  `min_seg_size_forward` have **a few negative values** → physically impossible → treated as missing.
* `Init_Win_bytes_*` has ~1 million `-1` values → a **valid "not observed" code** → kept.
* Several columns have **1 unique value** (always 0) → no information → removed in Step 18.
* The only text columns are the label and our helper column, so there is **no stray text** in
  numeric columns.

Nothing has been changed yet; we only looked.
""")

# =============================================================================
# PHASE 5 CLEANING
# =============================================================================
md(r"""
---
# PHASE 5 — DATA CLEANING

```text
df_2017_raw ──> clean names ──> clean labels ──> drop duplicate columns
           ──> inf / impossible negatives → NaN ──> remove duplicate rows
           ──> drop constant / unusable columns ──> df_2017 (clean)
```
We create **one** cleaned copy (`df_2017`) and keep `df_2017_raw` untouched until cleaning is
verified.

## Step 13: Clean column names

**What?** Remove spaces at the start/end of column names.

**Why?** `" Label"` and `"Label"` look the same to us but are **different names** to Python.
Code like `df["Label"]` would fail. Also, 2018 has no leading spaces, so matching
2017 ↔ 2018 features requires clean names.

We also read the **original header line** of a CSV to show duplicates exactly as written.
(pandas automatically renamed the second `Fwd Header Length` to `Fwd Header Length.1`.)
""")

code(r"""
import csv
with open(next(DATA_2017_DIR.glob("*.csv")), encoding="latin-1") as f:
    original_header = next(csv.reader(f))

with_spaces = [c for c in original_header if c != c.strip()]
stripped = [c.strip() for c in original_header]
duplicated_names = sorted({c for c in stripped if stripped.count(c) > 1})

print(f"Columns with leading/trailing spaces : {len(with_spaces)} of {len(original_header)}")
print(f"Duplicate names in the original file : {duplicated_names}")

df_2017 = df_2017_raw.copy()
df_2017.columns = df_2017.columns.str.strip()
print("\nAfter cleaning, example names:", list(df_2017.columns[:4]), "...", list(df_2017.columns[-3:]))
assert not any(c != c.strip() for c in df_2017.columns)
print("CHECKPOINT PASSED: no column name has surrounding spaces.")
""")

md(r"""
## Step 14: Clean labels

**What?** Make label text consistent: remove spaces, fix the broken dash character, check for
missing labels and inconsistent capital letters.

**The encoding problem:** The web-attack labels were written with a Windows "en dash" (–),
stored as byte `0x96`. Read as latin-1 it becomes the invisible control character `\x96`.
We replace **any non-standard character** with a normal hyphen `-`.

We **do not merge** any labels here; that happens in Step 19 (binary labels), with explanation.
""")

code(r"""
original_labels = df_2017["Label"].unique()

df_2017["Label"] = (df_2017["Label"]
                    .str.replace(r"[^\x20-\x7E]+", "-", regex=True)   # non-standard chars -> "-"
                    .str.replace(r"\s+", " ", regex=True)              # collapse repeated spaces
                    .str.strip())

label_map_table = pd.DataFrame({"original": original_labels,
                                "cleaned": pd.Series(original_labels).str.replace(r"[^\x20-\x7E]+", "-", regex=True)
                                .str.replace(r"\s+", " ", regex=True).str.strip()})
label_map_table["changed"] = label_map_table["original"] != label_map_table["cleaned"]
display(label_map_table)

print("Missing labels:", int(df_2017["Label"].isna().sum()))
upper = df_2017["Label"].str.upper()
print("Labels that differ only by capital letters:",
      df_2017["Label"].nunique() - upper.nunique())
""")

md(r"""
## Step 15: Handle duplicate columns

**What?** Find columns whose values are **identical in every row**.

**Why?** A copy of a column adds no new information. It only wastes memory and gives one piece of
information double weight.

We check every pair of numeric columns. The decision depends only on whether two columns are
equal **everywhere**. If two columns are equal in the whole 2017 dataset, they are also equal
in its training part, so this does not leak test information.
""")

code(r"""
numeric_cols = df_2017.select_dtypes(include="number").columns.tolist()
identical_pairs = []
for i, col_a in enumerate(numeric_cols):
    for col_b in numeric_cols[i + 1:]:
        if df_2017[col_a].equals(df_2017[col_b]):
            identical_pairs.append((col_a, col_b))

# Constant columns are handled in Step 18; here we only show pairs of NON-constant columns
non_constant_pairs = [(a, b) for a, b in identical_pairs
                      if df_2017[a].nunique() > 1]
dup_col_table = pd.DataFrame(non_constant_pairs, columns=["kept", "duplicate_removed"])
display(dup_col_table)
""")

md(r"""
**How to read it:**
* `Fwd Header Length` / `Fwd Header Length.1`: the same column written twice in the CSV.
* `Total Fwd Packets` = `Subflow Fwd Packets` (and the backward version): in this dataset each
  flow has exactly one subflow, so they are always equal.
* `Fwd PSH Flags` = `SYN Flag Count` and `Fwd URG Flags` = `CWE Flag Count`: these are known
  quirks of the CICFlowMeter tool used to create the dataset.

We keep the first column of each pair and drop the second, and we record the reason.
""")

code(r"""
removed_features = []   # (feature, reason): our documentation of every removed column

for kept, dropped in non_constant_pairs:
    if dropped in df_2017.columns:
        df_2017 = df_2017.drop(columns=dropped)
        removed_features.append((dropped, f"identical to '{kept}' in every row"))

print(f"Removed {len(non_constant_pairs)} duplicate columns. Shape now: {df_2017.shape}")
""")

md(r"""
## Step 16: Handle infinity and impossible values

**What?**
1. Replace `+inf` / `-inf` with NaN (missing).
2. Replace **physically impossible negative values** with NaN (durations, time gaps, header
   lengths, rates, segment sizes cannot be negative).
3. **Keep** `-1` in `Init_Win_bytes_*` (valid "not observed" code).

**Why NaN and not a number?** NaN honestly says "we do not know this value". The **median imputer**
inside the model pipeline (Step 25) will fill it.

**Why must the imputer learn only from training data?** The median is a statistic of the data.
If we computed it on *all* rows, information from the test set would slip into training
(leakage). So the replacement value is calculated **later**, from `X_train` only.

> These replacement rules (inf → NaN, impossible negative → NaN) are **fixed rules**, not learned
> from data, so applying them to all rows before splitting is safe.
""")

code(r"""
# Columns where a negative value is impossible (time, length, rate, size measurements).
# Init_Win_bytes_* are deliberately NOT in this list (-1 is a valid code there).
NON_NEGATIVE_KEYWORDS = ["Duration", "IAT", "Length", "Bytes/s", "Packets/s", "min_seg_size"]

def clean_invalid_values(df):
    # Replace inf and impossible negatives with NaN. Returns a small report.
    report = {}
    num_cols = df.select_dtypes(include="number").columns
    for col in num_cols:
        n_inf = int(np.isinf(df[col]).sum()) if df[col].dtype.kind == "f" else 0
        must_be_positive = any(k in col for k in NON_NEGATIVE_KEYWORDS) and "Init_Win" not in col
        n_neg = int((df[col] < 0).sum()) if must_be_positive else 0
        if n_inf or n_neg:
            if df[col].dtype.kind != "f":          # integers cannot hold NaN -> convert
                df[col] = df[col].astype("float64")
            df.loc[np.isinf(df[col]), col] = np.nan
            if must_be_positive:
                df.loc[df[col] < 0, col] = np.nan
            report[col] = {"inf_to_nan": n_inf, "negative_to_nan": n_neg}
    return pd.DataFrame(report).T

invalid_report = clean_invalid_values(df_2017)
display(invalid_report)

num_now = df_2017.select_dtypes(include="number")
assert not np.isinf(num_now.to_numpy(dtype="float64")).any(), "Infinity still present!"
print(f"CHECKPOINT PASSED: no infinity left. Missing cells now: {int(num_now.isna().sum().sum()):,} "
      f"(these will be imputed inside the pipeline).")
del num_now
""")

md(r"""
## Step 17: Handle duplicate records (apply the policy from Step 11)

**Decision:**
1. Remove exact duplicate rows (keep the first copy).
2. Remove rows whose feature values appear with **more than one label**.

We use only the feature + label columns (not `source_file`) to decide what is a duplicate.
This is done **before** the train/test split so the same flow cannot end up in both.
""")

code(r"""
rows_before = len(df_2017)
label_before = df_2017["Label"].value_counts()

feature_cols_now = [c for c in df_2017.columns if c not in ("Label", "source_file")]

# 1) exact duplicates
df_2017 = df_2017.drop_duplicates(subset=feature_cols_now + ["Label"], keep="first")
rows_after_exact = len(df_2017)

# 2) contradictory labels
n_labels = df_2017.groupby(feature_cols_now, dropna=False)["Label"].transform("nunique")
df_2017 = df_2017[n_labels == 1]
rows_after = len(df_2017)
del n_labels

print(f"Rows before                      : {rows_before:,}")
print(f"Exact duplicates removed         : {rows_before - rows_after_exact:,}")
print(f"Contradictory-label rows removed : {rows_after_exact - rows_after:,}")
print(f"Rows after                       : {rows_after:,}  "
      f"({(rows_before - rows_after) / rows_before:.2%} removed)")

effect = pd.DataFrame({"before": label_before, "after": df_2017["Label"].value_counts()}).fillna(0).astype(int)
effect["removed"] = effect["before"] - effect["after"]
effect["removed_%"] = (effect["removed"] / effect["before"] * 100).round(1)
display(effect.sort_values("before", ascending=False))
""")

md(r"""
**How to read it:** The table shows how much each label shrank. Labels with many repeated
identical flows (for example DoS attacks) lose the most rows. This is **expected and honest**:
those rows were copies, not new information.
""")

md(r"""
## Step 18: Remove constant and unusable features

**Why remove constant columns?** A column that is always 0 is like a survey question every person
answered the same way. It cannot help separate normal from attack.

We remove:
* columns with only **one unique value** (constant / all-zero),
* columns that are **entirely missing**,
* the helper column `source_file` is **kept for now** for split analysis (Step 24) but is
  **never** a model feature (it is an identifier, not a traffic measurement).

The dataset version we use has **no IP addresses, timestamps or flow IDs**, so no identifier
columns need to be removed from the features.
""")

code(r"""
candidate_cols = [c for c in df_2017.columns if c not in ("Label", "source_file")]
constant_cols = [c for c in candidate_cols if df_2017[c].nunique(dropna=True) <= 1]
all_missing_cols = [c for c in candidate_cols if df_2017[c].isna().all()]

for col in constant_cols:
    removed_features.append((col, "constant (only one value in all rows)"))
for col in all_missing_cols:
    if col not in constant_cols:
        removed_features.append((col, "entirely missing"))

df_2017 = df_2017.drop(columns=sorted(set(constant_cols + all_missing_cols)))

removed_features_table = pd.DataFrame(removed_features, columns=["feature", "reason"])
display(removed_features_table)
print(f"Shape after cleaning: {df_2017.shape}")
""")

code(r"""
# CHECKPOINT for the whole cleaning phase
num_part = df_2017.drop(columns=["Label", "source_file"])
assert "Label" in df_2017.columns, "Target column lost!"
assert not np.isinf(num_part.to_numpy(dtype="float64")).any()
assert num_part.select_dtypes(exclude="number").empty, "Non-numeric feature found!"
print(f"Rows: {len(df_2017):,} | feature columns: {num_part.shape[1]} | "
      f"missing cells (to be imputed): {int(num_part.isna().sum().sum()):,}")
print("CHECKPOINT PASSED: data is clean and numeric.")
del num_part

# Free the raw copy: cleaning is verified and all removals are documented above.
del df_2017_raw
import gc; gc.collect()
print("Released df_2017_raw from memory (it can be reloaded from the CSVs at any time).")
""")

# =============================================================================
# PHASE 6 LABELS
# =============================================================================
md(r"""
---
# PHASE 6 — LABEL ENGINEERING

## Step 19: Convert labels to binary

**What?** Turn 15 labels into 2 classes:

```text
BENIGN                 --> 0  (Normal)
DoS Hulk, PortScan,
DDoS, Bot, ...         --> 1  (Attack)
```

**Why?** 2017 and 2018 do not have the same attack types (e.g. 2018 has no PortScan or
Heartbleed). "Normal vs attack" is the question **both** datasets can answer, so it allows a
fair cross-dataset comparison.

**What will the model learn?** Only *"is this flow normal or an attack?"*. It will **not** say
which attack type it is.
""")

code(r"""
KNOWN_ATTACKS_2017 = {
    "DoS Hulk", "PortScan", "DDoS", "DoS GoldenEye", "FTP-Patator", "SSH-Patator",
    "DoS slowloris", "DoS Slowhttptest", "Bot", "Web Attack - Brute Force",
    "Web Attack - XSS", "Web Attack - Sql Injection", "Infiltration", "Heartbleed",
}

def to_binary(labels):
    # BENIGN (any capitalisation) -> 0, everything else -> 1
    return (labels.str.strip().str.upper() != "BENIGN").astype("int8")

unexpected = set(df_2017["Label"].unique()) - KNOWN_ATTACKS_2017 - {"BENIGN"}
assert not unexpected, f"Unexpected labels found: {unexpected}"

df_2017["Binary_Label"] = to_binary(df_2017["Label"])

check = df_2017.groupby("Label")["Binary_Label"].agg(["min", "max", "count"])
display(check)
assert (check.loc["BENIGN", ["min", "max"]] == 0).all(), "BENIGN not mapped to 0"
assert (check.drop(index="BENIGN")[["min", "max"]] == 1).all().all(), "An attack not mapped to 1"
assert df_2017["Binary_Label"].isna().sum() == 0
print("CHECKPOINT PASSED: BENIGN -> 0, all 14 attack labels -> 1, no missing targets.")
""")

code(r"""
binary_counts = df_2017["Binary_Label"].value_counts().sort_index()
print(binary_counts.rename({0: "Normal (0)", 1: "Attack (1)"}).to_frame("flows"))
print(f"Attack share after cleaning: {binary_counts[1] / binary_counts.sum():.2%}")

fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(["Normal (0)", "Attack (1)"], binary_counts.values, color=["seagreen", "firebrick"])
for i, v in enumerate(binary_counts.values):
    ax.text(i, v, f"{v:,}\n({v / binary_counts.sum():.1%})", ha="center", va="bottom")
ax.set_title("CIC-IDS2017 binary class distribution (after cleaning)"); ax.set_ylabel("Flows")
ax.set_ylim(0, binary_counts.max() * 1.2)
plt.tight_layout(); save_fig("binary_class_distribution_2017"); plt.show()
""")

# =============================================================================
# PHASE 7 FEATURES
# =============================================================================
md(r"""
---
# PHASE 7 — FEATURES AND CROSS-DATASET ALIGNMENT

## Step 20: What is a feature?

A **feature** is one measurable property of a flow. The model looks at features to make a decision.

| Flow Duration (µs) | Packets | Bytes | Label |
|---:|---:|---:|---|
| 100,000 | 20 | 1,500 | Normal |
| 2 | 500 | 900,000 | Attack |

The model might learn: *"many packets and bytes in an extremely short time → suspicious"*.
It learns these rules automatically from hundreds of thousands of examples.

## Step 21: Select the shared features (2017 ↔ 2018)

**Problem:** 2018 uses **different, shorter names** for the same measurements, for example
`Total Fwd Packets` (2017) is `Tot Fwd Pkts` (2018).

**Rule:** a feature is used only if it
1. exists in **both** datasets,
2. has the **same meaning, unit and direction** (forward = client→server, backward = server→client),
3. is a traffic measurement (not a label, ID, IP address, timestamp or file name).

Both datasets were produced by the same research group with **CICFlowMeter**, which uses the
same feature definitions (times in microseconds, lengths in bytes). The mapping below is based on
those shared definitions. **It is verified automatically against the real 2018 column names in
Step 34** and any feature that cannot be found is excluded.

`Protocol` and `Timestamp` exist only in 2018 and are **not used**.
""")

code(r"""
# Candidate mapping: CIC-IDS2017 name  ->  CSE-CIC-IDS2018 name (CICFlowMeter-V3 naming)
FEATURE_MAP_2017_TO_2018 = {
    "Destination Port": "Dst Port",
    "Flow Duration": "Flow Duration",
    "Total Fwd Packets": "Tot Fwd Pkts",
    "Total Backward Packets": "Tot Bwd Pkts",
    "Total Length of Fwd Packets": "TotLen Fwd Pkts",
    "Total Length of Bwd Packets": "TotLen Bwd Pkts",
    "Fwd Packet Length Max": "Fwd Pkt Len Max",
    "Fwd Packet Length Min": "Fwd Pkt Len Min",
    "Fwd Packet Length Mean": "Fwd Pkt Len Mean",
    "Fwd Packet Length Std": "Fwd Pkt Len Std",
    "Bwd Packet Length Max": "Bwd Pkt Len Max",
    "Bwd Packet Length Min": "Bwd Pkt Len Min",
    "Bwd Packet Length Mean": "Bwd Pkt Len Mean",
    "Bwd Packet Length Std": "Bwd Pkt Len Std",
    "Flow Bytes/s": "Flow Byts/s",
    "Flow Packets/s": "Flow Pkts/s",
    "Flow IAT Mean": "Flow IAT Mean",
    "Flow IAT Std": "Flow IAT Std",
    "Flow IAT Max": "Flow IAT Max",
    "Flow IAT Min": "Flow IAT Min",
    "Fwd IAT Total": "Fwd IAT Tot",
    "Fwd IAT Mean": "Fwd IAT Mean",
    "Fwd IAT Std": "Fwd IAT Std",
    "Fwd IAT Max": "Fwd IAT Max",
    "Fwd IAT Min": "Fwd IAT Min",
    "Bwd IAT Total": "Bwd IAT Tot",
    "Bwd IAT Mean": "Bwd IAT Mean",
    "Bwd IAT Std": "Bwd IAT Std",
    "Bwd IAT Max": "Bwd IAT Max",
    "Bwd IAT Min": "Bwd IAT Min",
    "Fwd PSH Flags": "Fwd PSH Flags",
    "Bwd PSH Flags": "Bwd PSH Flags",
    "Fwd URG Flags": "Fwd URG Flags",
    "Bwd URG Flags": "Bwd URG Flags",
    "Fwd Header Length": "Fwd Header Len",
    "Bwd Header Length": "Bwd Header Len",
    "Fwd Packets/s": "Fwd Pkts/s",
    "Bwd Packets/s": "Bwd Pkts/s",
    "Min Packet Length": "Pkt Len Min",
    "Max Packet Length": "Pkt Len Max",
    "Packet Length Mean": "Pkt Len Mean",
    "Packet Length Std": "Pkt Len Std",
    "Packet Length Variance": "Pkt Len Var",
    "FIN Flag Count": "FIN Flag Cnt",
    "SYN Flag Count": "SYN Flag Cnt",
    "RST Flag Count": "RST Flag Cnt",
    "PSH Flag Count": "PSH Flag Cnt",
    "ACK Flag Count": "ACK Flag Cnt",
    "URG Flag Count": "URG Flag Cnt",
    "CWE Flag Count": "CWE Flag Count",
    "ECE Flag Count": "ECE Flag Cnt",
    "Down/Up Ratio": "Down/Up Ratio",
    "Average Packet Size": "Pkt Size Avg",
    "Avg Fwd Segment Size": "Fwd Seg Size Avg",
    "Avg Bwd Segment Size": "Bwd Seg Size Avg",
    "Fwd Avg Bytes/Bulk": "Fwd Byts/b Avg",
    "Fwd Avg Packets/Bulk": "Fwd Pkts/b Avg",
    "Fwd Avg Bulk Rate": "Fwd Blk Rate Avg",
    "Bwd Avg Bytes/Bulk": "Bwd Byts/b Avg",
    "Bwd Avg Packets/Bulk": "Bwd Pkts/b Avg",
    "Bwd Avg Bulk Rate": "Bwd Blk Rate Avg",
    "Subflow Fwd Packets": "Subflow Fwd Pkts",
    "Subflow Fwd Bytes": "Subflow Fwd Byts",
    "Subflow Bwd Packets": "Subflow Bwd Pkts",
    "Subflow Bwd Bytes": "Subflow Bwd Byts",
    "Init_Win_bytes_forward": "Init Fwd Win Byts",
    "Init_Win_bytes_backward": "Init Bwd Win Byts",
    "act_data_pkt_fwd": "Fwd Act Data Pkts",
    "min_seg_size_forward": "Fwd Seg Size Min",
    "Active Mean": "Active Mean",
    "Active Std": "Active Std",
    "Active Max": "Active Max",
    "Active Min": "Active Min",
    "Idle Mean": "Idle Mean",
    "Idle Std": "Idle Std",
    "Idle Max": "Idle Max",
    "Idle Min": "Idle Min",
}

features_after_cleaning = [c for c in df_2017.columns if c not in ("Label", "Binary_Label", "source_file")]
removed_names = dict(removed_features)

rows = []
for f17, f18 in FEATURE_MAP_2017_TO_2018.items():
    if f17 in removed_names:
        decision = f"Excluded - removed in cleaning ({removed_names[f17]})"
        compatible = "n/a"
    elif f17 in features_after_cleaning:
        decision = "Use (verify name in 2018 at Step 34)" if not HAS_2018 else "Use (verified at Step 34)"
        compatible = "Yes - same CICFlowMeter definition"
    else:
        decision, compatible = "Excluded - not in cleaned 2017 data", "n/a"
    rows.append({"CIC-IDS2017 feature": f17, "CSE-CIC-IDS2018 feature": f18,
                 "Compatible?": compatible, "Decision": decision})
feature_mapping_table = pd.DataFrame(rows)

unmapped = [c for c in features_after_cleaning if c not in FEATURE_MAP_2017_TO_2018]
assert not unmapped, f"2017 features with no 2018 candidate: {unmapped}"

display(feature_mapping_table)
SHARED_FEATURES = [f for f in features_after_cleaning if f in FEATURE_MAP_2017_TO_2018]
print(f"Shared features selected: {len(SHARED_FEATURES)}")
""")

md(r"""
**How to read the table:** Each row pairs a 2017 feature with its 2018 name. Features removed during
cleaning (constant or duplicate) are excluded with the reason. The remaining features are the ones
the models will use. Once the 2018 files are present, Step 34 confirms that every chosen 2018 column
really exists. If one is missing, the notebook stops and tells you, so you never silently train on
features that 2018 does not have.
""")

md(r"""
## Step 22: The Destination Port experiment

**Why is Destination Port special?** It tells which service a flow targets (80 = web, 22 = SSH, ...).
That can be genuinely useful, **but** it can also be a **shortcut**: e.g. if in 2017 every attack on
port 21 is FTP-Patator, the model may learn "port 21 → attack". On a different network that rule
may be wrong.

```text
Experiment A: shared features INCLUDING Destination Port   (main experiment)
Experiment B: shared features EXCLUDING Destination Port   (Random Forest only, Step 30b)
```
If B generalises to 2018 almost as well as (or better than) A, the port was acting as a
dataset-specific shortcut.
""")

code(r"""
FEATURES_A = SHARED_FEATURES                                              # with port
FEATURES_B = [f for f in SHARED_FEATURES if f != "Destination Port"]      # without port
print(f"Experiment A: {len(FEATURES_A)} features | Experiment B: {len(FEATURES_B)} features")
""")

md(r"""
## Step 23: Create the final feature matrices

* **X** = the **features** (the inputs; what the model looks at). A table.
* **y** = the **target** (the answer we want to predict: 0 or 1). One column.

```text
         X (features)                        y (target)
| Flow Duration | Packets | ... |     |  Binary_Label  |
|        100000 |      20 | ... |     |       0        |
|             2 |     500 | ... |     |       1        |
```

**Sample mode:** we take a **stratified** sample of `SAMPLE_SIZE` rows. *Stratified* means every
label keeps the same proportion as in the full data (so rare attacks are not lost by accident).
We store features as `float32` to halve memory use.

The 2018 data is tested in Step 34, chunk by chunk (only if the 2018 files exist).
""")

code(r"""
def stratify_key(labels, min_count=10):
    # Use the original label for stratifying, but group very rare labels together
    # (a label with only a few rows cannot be split into 3 parts)
    counts = labels.value_counts()
    rare = counts[counts < min_count].index
    return labels.where(~labels.isin(rare), "RARE_ATTACK")

if SAMPLE_MODE and len(df_2017) > SAMPLE_SIZE:
    df_model, _ = train_test_split(df_2017, train_size=SAMPLE_SIZE, random_state=RANDOM_STATE,
                                   stratify=stratify_key(df_2017["Label"]))
    print(f"SAMPLE MODE: using {len(df_model):,} of {len(df_2017):,} cleaned rows (PRELIMINARY).")
else:
    df_model = df_2017
    print(f"FULL MODE: using all {len(df_model):,} cleaned rows.")

X_2017 = df_model[FEATURES_A].astype("float32")
y_2017 = df_model["Binary_Label"].astype("int8")
labels_2017 = df_model["Label"]           # kept only for analysis, NOT a feature
sessions_2017 = df_model["source_file"]   # kept only for analysis, NOT a feature

print("X_2017 shape:", X_2017.shape, "| y_2017 shape:", y_2017.shape)
assert "Binary_Label" not in X_2017.columns and "Label" not in X_2017.columns
assert list(X_2017.columns) == FEATURES_A
assert not np.isinf(X_2017.to_numpy()).any()
print("CHECKPOINT PASSED: target not in X, feature order fixed, no infinity.")
""")

# =============================================================================
# PHASE 8 SPLIT
# =============================================================================
md(r"""
---
# PHASE 8 — TRAIN, VALIDATION AND TEST SPLITTING

## Step 24: Choose the splitting strategy

| Part | Used for | School analogy |
|---|---|---|
| **Training (70%)** | The model **learns** from it | Textbook and homework |
| **Validation (15%)** | We **choose settings** (hyperparameters) | Practice exams |
| **Test (15%)** | **Final** score, used **once** | The real exam |
| **2018 dataset** | Cross-dataset test, never used for training or tuning | An exam from a different school |

### Random split or day/session-based split?
Flows from the same capture session can be related (same machines, same attack tool). A
**day-based split** (e.g. train on Mon–Wed, test on Thu–Fri) would avoid that. Let us check what it
would do to the attack types:
""")

code(r"""
session_table = pd.crosstab(labels_2017, sessions_2017)
display(session_table)
attack_types_per_session = (session_table.drop(index="BENIGN") > 0).sum()
print("Number of attack types in each session:\n", attack_types_per_session.to_string())
""")

md(r"""
**What this shows:** each attack type appears in **only one** capture session. With a day-based
split, the test days would contain attack families the model **never saw in training**
(for example, training on Mon–Wed means no PortScan, DDoS, Bot or web attacks in training).
That would mix two questions: "does it generalise to new *attack types*?" and "does it work
on held-out data?".

**Decision:**
* Use a **stratified random split (70/15/15)** after **deduplication** (Step 17). Removing exact
  duplicates first means no identical flow can appear in both training and test.
* Stratify by the **original label** so every attack type appears in every split in the same
  proportion.
* The question "does it work on *really* different traffic?" is answered by the **2018
  cross-dataset test**, which is the point of this project.
* **Limitation (documented in Step 43):** related, near-identical flows from the same session may
  still be on both sides of the split, so within-2017 scores are likely **optimistic**.
""")

code(r"""
strat = stratify_key(labels_2017)

# First split: 70% train, 30% temporary
X_train, X_temp, y_train, y_temp, lab_train, lab_temp = train_test_split(
    X_2017, y_2017, labels_2017, test_size=TEST_SIZE + VAL_SIZE,
    random_state=RANDOM_STATE, stratify=strat)

# Second split: the 30% becomes 15% validation + 15% test
X_val, X_test_2017, y_val, y_test_2017, lab_val, lab_test = train_test_split(
    X_temp, y_temp, lab_temp, test_size=TEST_SIZE / (TEST_SIZE + VAL_SIZE),
    random_state=RANDOM_STATE, stratify=stratify_key(lab_temp))
del X_temp, y_temp, lab_temp

# Remember the sizes, then free the big 2017 tables (the splits above are separate copies)
N_CLEAN_2017, N_MODEL_2017 = len(df_2017), len(X_2017)
del X_2017, y_2017, df_model, df_2017
import gc; gc.collect()

split_table = pd.DataFrame({
    "rows": [len(y_train), len(y_val), len(y_test_2017)],
    "normal": [int((y == 0).sum()) for y in (y_train, y_val, y_test_2017)],
    "attack": [int((y == 1).sum()) for y in (y_train, y_val, y_test_2017)],
}, index=["train", "validation", "test_2017"])
split_table["attack_%"] = (split_table["attack"] / split_table["rows"] * 100).round(2)
split_table["share_of_data_%"] = (split_table["rows"] / split_table["rows"].sum() * 100).round(1)
display(split_table)

print("Attack types per split:")
display(pd.DataFrame({"train": lab_train.value_counts(), "val": lab_val.value_counts(),
                      "test": lab_test.value_counts()}).fillna(0).astype(int))
""")

code(r"""
# CHECKPOINT: same attack share in each split, and no overlap of row indices
assert split_table["attack_%"].max() - split_table["attack_%"].min() < 0.5
assert not set(X_train.index) & set(X_test_2017.index)
assert not set(X_train.index) & set(X_val.index)
print("CHECKPOINT PASSED: splits are stratified and do not overlap.")
""")

# =============================================================================
# PHASE 9 PIPELINES
# =============================================================================
md(r"""
---
# PHASE 9 — PREPROCESSING PIPELINES

## Step 25: Build the pipelines

**What is preprocessing?** Preparing numbers so a model can use them well.

1. **Median imputation:** fill missing values with the **middle value** of that feature, learned
   from training data. *Example:* durations 2, 3, 4, 5, 1000 → median = 4 (the mean, 202.8,
   is pulled up by the one huge value).
2. **StandardScaler** (Logistic Regression only): rescales each feature to mean 0 and standard
   deviation 1: `scaled = (value − mean) / std`.
   *Example:* "Bytes" ranges up to billions and "SYN flag" is 0 or 1. Without scaling, Logistic
   Regression would be dominated by the huge numbers. After scaling, both are on similar scales.
   Random Forest does not need scaling: it only asks "is value > threshold?", and that answer
   does not change when you rescale.

**What is a Pipeline?** A chain of steps that behaves like a single model:

```text
Logistic Regression pipeline:   X ──> Imputer(median) ──> StandardScaler ──> LogisticRegression
Random Forest pipeline:         X ──> Imputer(median) ──────────────────────> RandomForest
```

**Why does this prevent leakage?** When we call `pipeline.fit(X_train, y_train)`, the median and
the mean/std are learned **only from `X_train`**. When we later call
`pipeline.predict(X_test_2017)` or `pipeline.predict(<a 2018 chunk>)`, those **same** training values are
reused; nothing is re-learned from the test or 2018 data.
""")

code(r"""
def make_lr_pipeline(C=1.0, class_weight=None):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(C=C, class_weight=class_weight, max_iter=2000,
                                     random_state=RANDOM_STATE)),
    ])

def make_rf_pipeline(max_depth=None, class_weight=None):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(n_estimators=RF_N_ESTIMATORS, max_depth=max_depth,
                                         class_weight=class_weight, n_jobs=N_JOBS,
                                         random_state=RANDOM_STATE)),
    ])

print(make_lr_pipeline())
print(make_rf_pipeline())
""")

# =============================================================================
# PHASE 12 metrics (needed before training) — keep numbering as requested
# =============================================================================
md(r"""
---
# PHASE 12 (moved earlier) — EVALUATION METRICS

We need the evaluation tools **before** training, because we use them on the validation set.
(These are Steps 31–32 of the plan.)

## Step 31: The metrics in simple words

The **confusion matrix** counts four kinds of outcomes (Attack = positive class = 1):

```text
                       Predicted NORMAL        Predicted ATTACK
Actually NORMAL     TN (correctly quiet)     FP (false alarm)
Actually ATTACK     FN (MISSED attack!)      TP (attack caught)
```

| Metric | Formula | Question it answers |
|---|---|---|
| **Accuracy** | (TP+TN) / all | How many predictions were correct overall? (misleading under imbalance) |
| **Attack precision** | TP / (TP+FP) | When the model raises an alarm, how often is it a real attack? |
| **Attack recall** (detection rate) | TP / (TP+FN) | Of all real attacks, how many did we catch? |
| **Attack F1** | 2·P·R / (P+R) | One number balancing precision and recall |
| **False-positive rate (FPR)** | FP / (FP+TN) | What fraction of normal traffic triggered a false alarm? |

**Why recall and FPR matter most in an IDS:**
* Low **recall** = attackers get through unnoticed.
* High **FPR** = analysts drown in false alarms. Even 1% FPR on 1 million normal flows per day
  is 10,000 false alarms per day.

## Step 32: Reusable evaluation functions
""")

code(r"""
def safe_divide(a, b):
    return a / b if b else 0.0

def evaluate(y_true, y_pred):
    # All metrics with Attack = 1 as the positive class
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    return {
        "accuracy": safe_divide(tp + tn, tn + fp + fn + tp),
        "attack_precision": precision,
        "attack_recall": recall,
        "attack_f1": safe_divide(2 * precision * recall, precision + recall),
        "false_positive_rate": safe_divide(fp, fp + tn),
        "true_negative_rate": safe_divide(tn, tn + fp),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }

def plot_confusion(y_true, y_pred, title, filename):
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=[0, 1], display_labels=["Normal", "Attack"],
        values_format=",d", cmap="Blues", colorbar=False, ax=ax)
    ax.set_title(title, fontsize=10)
    plt.tight_layout(); save_fig(filename); plt.show()

# Sanity test on a tiny hand-made example: 4 normal, 4 attack
demo = evaluate(np.array([0, 0, 0, 0, 1, 1, 1, 1]), np.array([0, 0, 0, 1, 1, 1, 0, 0]))
print(demo)
assert demo["TP"] == 2 and demo["FN"] == 2 and demo["FP"] == 1 and demo["TN"] == 3
assert abs(demo["attack_recall"] - 0.5) < 1e-9 and abs(demo["false_positive_rate"] - 0.25) < 1e-9
print("CHECKPOINT PASSED: metric functions give the correct numbers on a known example.")
""")

# =============================================================================
# PHASE 10 TRAINING
# =============================================================================
md(r"""
---
# PHASE 10 — BASELINE MODELS (natural class distribution)

"**Natural**" means we train on the data **as it is**: ~80% normal, ~20% attack, with no special
treatment for the imbalance.

## Step 26: Logistic Regression

**What is it?** Despite the name, it is a **classification** model. It gives each feature a
**weight**, adds them up, and squeezes the total into a probability between 0 and 1:

```text
score = w1·duration + w2·packets + ... + bias
P(attack) = 1 / (1 + e^(−score))          (the "sigmoid" curve)
if P(attack) ≥ 0.5  → predict Attack   (0.5 is the classification THRESHOLD)
```

| Method | What it does |
|---|---|
| `fit(X, y)` | learns the weights from training data |
| `predict(X)` | gives 0/1 answers |
| `predict_proba(X)` | gives the probability of each class |

**Strengths:** fast, simple, explainable (each weight shows a feature's influence).
**Limitations:** it draws one straight "boundary" (linear). Attacks often need more complex
rules ("short AND many packets AND port 80"), so LR is our **baseline**.

### Choosing settings on the validation set
`C` controls how strongly we stop the model from over-fitting (smaller C = simpler model).
We try a few values, measure **attack F1 on the validation set**, and keep the best.
**The test set is not touched.**

**Why not judge on training data?** A model can memorise training data. A high training score
can hide a model that fails on new data, like a student who memorised the answers.
""")

code(r"""
validation_log = []   # every model/setting we try, with validation scores

def fit_and_select(model_name, strategy, make_pipeline, param_grid, X_tr, y_tr, X_v, y_v):
    # Train one pipeline per setting on TRAIN, score on VALIDATION, return the best
    best = None
    for params in param_grid:
        pipe = make_pipeline(**params)
        start = time.time()
        pipe.fit(X_tr, y_tr)
        seconds = time.time() - start
        scores = evaluate(y_v, pipe.predict(X_v))
        validation_log.append({"model": model_name, "strategy": strategy, "params": str(params),
                               "train_seconds": round(seconds, 1), **scores})
        print(f"  {model_name:<20} {strategy:<15} {str(params):<28} "
              f"val F1={scores['attack_f1']:.4f}  recall={scores['attack_recall']:.4f}  "
              f"FPR={scores['false_positive_rate']:.4f}  ({seconds:.1f}s)")
        if best is None or scores["attack_f1"] > best[1]["attack_f1"]:
            best = (pipe, scores, params)
    print(f"  -> selected {best[2]}")
    return best

final_models = {}   # (model, strategy) -> fitted pipeline
""")

code(r"""
print("Logistic Regression - natural distribution")
lr_nat, lr_nat_val, _ = fit_and_select(
    "Logistic Regression", "natural", make_lr_pipeline,
    [{"C": c} for c in LR_C_GRID], X_train, y_train, X_val, y_val)
final_models[("Logistic Regression", "natural")] = lr_nat

print("\nExample predict_proba() output for 5 validation flows [P(normal), P(attack)]:")
print(np.round(lr_nat.predict_proba(X_val.head())[:, :], 3))
plot_confusion(y_val, lr_nat.predict(X_val), "LR natural - VALIDATION", "cm_lr_natural_val")
""")

md(r"""
**How to read it:** Look at the bottom-left cell of the confusion matrix (**missed attacks**) and the
top-right cell (**false alarms**). Logistic Regression usually does reasonably but misses a noticeable
number of attacks, because one linear boundary cannot capture all attack patterns.
""")

md(r"""
## Step 27: Random Forest

**What is a decision tree?** A flow-chart of yes/no questions:
```text
Flow Packets/s > 50,000 ?
 ├── yes → Destination Port == 80 ?
 │          ├── yes → ATTACK
 │          └── no  → ...
 └── no  → Init_Win_bytes_backward < 0 ? → ...
```
**Random Forest** builds **many** trees (`n_estimators = 200`). Each tree sees a random
re-sample of the training rows and a random subset of features at each question, so the trees
make *different* mistakes. The forest **votes**: the majority answer wins.

**Why it suits our data:** handles non-linear patterns, mixed scales (no scaling needed), and
very large/small values well. It is a strong standard model for tabular data.
**Limitations:** slower and bigger than LR, harder to explain, and it can learn
dataset-specific shortcuts very effectively, which is exactly what our cross-dataset test checks.

We try `max_depth` = full trees vs depth 20 (limits how detailed each tree can become).
""")

code(r"""
print("Random Forest - natural distribution")
rf_nat, rf_nat_val, _ = fit_and_select(
    "Random Forest", "natural", make_rf_pipeline,
    [{"max_depth": d} for d in RF_MAX_DEPTH_GRID], X_train, y_train, X_val, y_val)
final_models[("Random Forest", "natural")] = rf_nat
plot_confusion(y_val, rf_nat.predict(X_val), "RF natural - VALIDATION", "cm_rf_natural_val")
""")

# =============================================================================
# PHASE 11 CLASS WEIGHTING
# =============================================================================
md(r"""
---
# PHASE 11 — CLASS-WEIGHTED TRAINING

## Step 28: What are class weights?

In our training data there are roughly 4 normal flows for every attack flow. During learning,
the model "pays" a penalty for each mistake. With equal penalties, it is cheaper to be good at
the majority class.

`class_weight="balanced"` makes the penalty for a mistake **inversely proportional** to how
common the class is:

```text
weight(class) = total_rows / (2 × rows_in_class)
```

It does **not** create new attack records (that would be *oversampling*). It only tells the
model: *"missing an attack costs more than a false alarm."*
""")

code(r"""
n_tr = len(y_train); n0, n1 = int((y_train == 0).sum()), int((y_train == 1).sum())
print(f"Training rows: {n_tr:,}  (normal {n0:,}, attack {n1:,})")
print(f"Balanced weight NORMAL = {n_tr / (2 * n0):.3f}")
print(f"Balanced weight ATTACK = {n_tr / (2 * n1):.3f}")
print(f"=> one attack mistake counts {n0 / n1:.2f}x as much as one normal mistake.")
""")

md(r"""
## Step 29: Class-weighted Logistic Regression
Same training data, same validation data, same test data; **only the weighting changes**.
""")

code(r"""
print("Logistic Regression - class-weighted (balanced)")
lr_bal, lr_bal_val, _ = fit_and_select(
    "Logistic Regression", "class-weighted", make_lr_pipeline,
    [{"C": c, "class_weight": "balanced"} for c in LR_C_GRID], X_train, y_train, X_val, y_val)
final_models[("Logistic Regression", "class-weighted")] = lr_bal
""")

md(r"""
## Step 30: Class-weighted Random Forest
""")

code(r"""
print("Random Forest - class-weighted (balanced)")
rf_bal, rf_bal_val, _ = fit_and_select(
    "Random Forest", "class-weighted", make_rf_pipeline,
    [{"max_depth": d, "class_weight": "balanced"} for d in RF_MAX_DEPTH_GRID],
    X_train, y_train, X_val, y_val)
final_models[("Random Forest", "class-weighted")] = rf_bal
""")

code(r"""
# Natural vs class-weighted on the VALIDATION set (selected settings only)
val_compare = pd.DataFrame([
    {"model": "Logistic Regression", "strategy": "natural", **lr_nat_val},
    {"model": "Logistic Regression", "strategy": "class-weighted", **lr_bal_val},
    {"model": "Random Forest", "strategy": "natural", **rf_nat_val},
    {"model": "Random Forest", "strategy": "class-weighted", **rf_bal_val},
]).rename(columns={"FN": "missed_attacks"})
display(val_compare[["model", "strategy", "attack_precision", "attack_recall", "attack_f1",
                     "false_positive_rate", "missed_attacks", "FP"]])

for model in ["Logistic Regression", "Random Forest"]:
    nat = val_compare.query("model == @model and strategy == 'natural'").iloc[0]
    bal = val_compare.query("model == @model and strategy == 'class-weighted'").iloc[0]
    print(f"{model}: weighting changed recall {nat.attack_recall:.4f} -> {bal.attack_recall:.4f}, "
          f"FPR {nat.false_positive_rate:.4f} -> {bal.false_positive_rate:.4f}, "
          f"missed attacks {int(nat.missed_attacks):,} -> {int(bal.missed_attacks):,}")
""")

md(r"""
**How to read it:** Class weighting usually **increases recall** (fewer missed attacks) but can
**increase false alarms**, because the model now leans towards saying "attack". Whether it is a
good trade depends on both numbers, not on one. The printed lines above state what actually
happened in *this* run.
""")

md(r"""
### Step 30b (optional): Destination Port experiment (Experiment B)
Random Forest (natural and class-weighted) trained **without** `Destination Port`, using the
**same** settings that were selected above. Results are compared in Steps 36–37.
""")

code(r"""
port_models = {}
if RUN_PORT_EXPERIMENT:
    rf_depth_nat = rf_nat.named_steps["model"].max_depth
    rf_depth_bal = rf_bal.named_steps["model"].max_depth
    for strategy, params in [("natural", {"max_depth": rf_depth_nat}),
                             ("class-weighted", {"max_depth": rf_depth_bal, "class_weight": "balanced"})]:
        start = time.time()
        pipe = make_rf_pipeline(**params).fit(X_train[FEATURES_B], y_train)
        port_models[("Random Forest (no port)", strategy)] = pipe
        s = evaluate(y_val, pipe.predict(X_val[FEATURES_B]))
        print(f"RF without port, {strategy:<15} val F1={s['attack_f1']:.4f} "
              f"recall={s['attack_recall']:.4f} FPR={s['false_positive_rate']:.4f} ({time.time()-start:.1f}s)")
else:
    print("Port experiment disabled (RUN_PORT_EXPERIMENT = False).")
""")

md(r"""
### Optional third model: XGBoost (trained on the GPU)

**What is it?** *Gradient boosting* also builds many trees, but **one after another**: each new
tree focuses on fixing the mistakes of the trees before it (Random Forest builds independent trees
and lets them vote).

**Why the GPU here?** scikit-learn's Logistic Regression and Random Forest **only run on the CPU**.
XGBoost can build its trees on an **NVIDIA GPU** (`device="cuda"`), which is much faster on large
data. If no GPU is found, the same code runs on the CPU.

**Class weighting in XGBoost** uses `scale_pos_weight = normal / attack`. It is the same idea as
`class_weight="balanced"`: attack mistakes count more.

The main project is complete without XGBoost. It is an *extra* comparison.
""")

code(r"""
def detect_xgb_device():
    # Return "cuda" if XGBoost can train on the GPU, otherwise "cpu"
    try:
        import xgboost as xgb
        xgb.XGBClassifier(n_estimators=1, device="cuda").fit(np.zeros((4, 2)), [0, 1, 0, 1])
        return "cuda"
    except Exception:
        return "cpu"

def make_xgb_pipeline(max_depth=8, scale_pos_weight=1.0):
    from xgboost import XGBClassifier
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", XGBClassifier(n_estimators=XGB_N_ESTIMATORS, max_depth=max_depth, learning_rate=0.1,
                                tree_method="hist", device=XGB_DEVICE, scale_pos_weight=scale_pos_weight,
                                random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=N_JOBS)),
    ])

if USE_XGBOOST:
    try:
        import xgboost
        XGB_DEVICE = detect_xgb_device()
        print(f"XGBoost {xgboost.__version__} will train on: {XGB_DEVICE.upper()}")
        for strategy, spw in [("natural", 1.0), ("class-weighted", n0 / n1)]:
            pipe, _, _ = fit_and_select("XGBoost", strategy, make_xgb_pipeline,
                                        [{"max_depth": d, "scale_pos_weight": spw} for d in XGB_MAX_DEPTH_GRID],
                                        X_train, y_train, X_val, y_val)
            final_models[("XGBoost", strategy)] = pipe
    except ImportError:
        print("xgboost is not installed - skipping (optional). Install: .venv\\Scripts\\python -m pip install xgboost")
else:
    print("XGBoost skipped (USE_XGBOOST = False). LR and RF form the complete main study.")
""")

# =============================================================================
# Step 33 test evaluation
# =============================================================================
md(r"""
---
## Step 33: Evaluate all final models on the held-out 2017 test set

All settings are now **frozen**. We use the test set **once**. We do not go back and re-tune
based on these numbers. That would turn the test set into another validation set and make the
results optimistic.
""")

code(r"""
def results_row(model, strategy, dataset, features, scores):
    return {"run_mode": RUN_MODE, "dataset": dataset, "model": model, "strategy": strategy,
            "features": features, **scores}

within_rows = []
all_models = {**{k: (v, FEATURES_A, "A: with port") for k, v in final_models.items()},
              **{k: (v, FEATURES_B, "B: no port") for k, v in port_models.items()}}

for (model, strategy), (pipe, feats, feat_name) in all_models.items():
    y_pred = pipe.predict(X_test_2017[feats])
    within_rows.append(results_row(model, strategy, "CIC-IDS2017 test", feat_name,
                                   evaluate(y_test_2017, y_pred)))
    if feat_name.startswith("A"):
        plot_confusion(y_test_2017, y_pred, f"{model} ({strategy}) - 2017 TEST",
                       f"cm_{model.split()[0].lower()}_{strategy}_2017_test".replace("-", "_"))

within_results = pd.DataFrame(within_rows)
display(within_results.drop(columns=["run_mode", "dataset"]))
""")

code(r"""
# Which ATTACK TYPES are missed most on the 2017 test set? (uses the original labels)
miss_rows = []
for (model, strategy), (pipe, feats, feat_name) in all_models.items():
    if not feat_name.startswith("A"):
        continue
    pred = pd.Series(pipe.predict(X_test_2017[feats]), index=X_test_2017.index)
    for label, idx in lab_test[lab_test != "BENIGN"].groupby(lab_test).groups.items():
        miss_rows.append({"model": f"{model} | {strategy}", "attack_type": label,
                          "recall": (pred.loc[idx] == 1).mean(), "n_test": len(idx)})
per_attack = pd.DataFrame(miss_rows).pivot(index=["attack_type"], columns="model", values="recall")
per_attack["n_test"] = lab_test[lab_test != "BENIGN"].value_counts()
display(per_attack.sort_values("n_test"))
""")

md(r"""
**How to read it:** The first table is the within-dataset result for every model. The second table
shows **recall per attack type**. Rare attacks (only a few test rows) are where models usually
struggle, and with so few rows, their recall can swing a lot from run to run.
""")

# =============================================================================
# PHASE 13 2018
# =============================================================================
md(r"""
---
# PHASE 13 — CROSS-DATASET TESTING (CSE-CIC-IDS2018)

## Step 34: Prepare and test the 2018 data, one piece at a time

We apply **exactly the same rules** as for 2017:
1. Read only the mapped 2018 columns + `Label`, **chunk by chunk**.
2. **Verify** every mapped column name exists. Stop with a clear message if not.
3. Rename 2018 columns to the 2017 names, in the **same order**.
4. Remove repeated header lines (some 2018 CSVs contain the header row again in the middle).
5. Convert to numbers; inf / impossible negatives → NaN (the same fixed rules, applied per chunk).
6. Remove exact duplicates, and map labels to binary (`Benign` → 0, everything else → 1).

We **do not fit anything** on 2018: the imputer, scaler and models are the ones already trained on
2017 `X_train`.

**Memory design (streaming).** The full 2018 data has about 16 million rows. Holding all of it in
memory next to 8 trained models does not fit on a laptop with 16 GB RAM. So we never build one big
2018 table. Instead, for every chunk of 250,000 rows we:
1. clean it and remove duplicates;
2. let **every** model predict it;
3. add the results to running **counts** (TN, FP, FN, TP per model, and caught attacks per attack type);
4. throw the chunk away and read the next one.

Every unique 2018 flow is still tested exactly once. The final numbers are identical to testing the
whole table at once, because the metrics only depend on these counts.

**Duplicates across chunks.** Each row gets a **fingerprint**: a 64-bit number computed from all its
values plus its label. Identical rows always get the same fingerprint. We keep a sorted list of the
fingerprints seen so far (8 bytes per row, about 130 MB in total) and skip any row whose fingerprint
was already seen. The chance that two *different* rows share a fingerprint is negligible (about
1 in 100,000 for the whole dataset). For 2017 we compared whole rows directly.

We also keep a small **random sample** of the unique 2018 rows (about 8%). It is only used for
the unit check below and the validity diagnostic in Step 35b, never for the main results.
""")

code(r"""
def row_fingerprints(X, labels=None):
    # One 64-bit number per row; identical rows -> identical numbers
    h = pd.util.hash_pandas_object(X, index=False).to_numpy()
    if labels is not None:
        h = h ^ (pd.util.hash_pandas_object(labels, index=False).to_numpy() * np.uint64(0x9E3779B97F4A7C15))
    return h

def in_sorted(sorted_array, values):
    # True where a value appears in an already-sorted array (fast lookup, no extra copies)
    if len(sorted_array) == 0:
        return np.zeros(len(values), dtype=bool)
    pos = np.searchsorted(sorted_array, values).clip(max=len(sorted_array) - 1)
    return sorted_array[pos] == values

def stream_2018(folder, features_2017, max_rows_per_file, chunk_size, summary, invalid_counts):
    # Yields (file name, unique cleaned features, labels) one chunk at a time
    wanted_2018 = {FEATURE_MAP_2017_TO_2018[f]: f for f in features_2017}
    seen = np.empty(0, dtype=np.uint64)          # sorted fingerprints of every row kept so far

    for path in sorted(Path(folder).glob("*.csv")):
        header = [c.strip() for c in pd.read_csv(path, nrows=0).columns]
        missing = [c for c in wanted_2018 if c not in header]
        if missing:
            raise ValueError(f"{path.name} is missing mapped columns: {missing}\n"
                             "-> Fix FEATURE_MAP_2017_TO_2018 (Step 21) before continuing.")
        start, read, used, kept = time.time(), 0, 0, 0

        keep_fraction = 1.0
        if max_rows_per_file:   # sample mode: count lines to know what fraction to keep
            with open(path, "rb") as fh:
                n_lines = sum(buf.count(b"\n") for buf in iter(lambda: fh.read(1 << 24), b""))
            keep_fraction = min(1.0, max_rows_per_file / n_lines)

        reader = pd.read_csv(path, usecols=lambda c: c.strip() in wanted_2018 or c.strip() == "Label",
                             chunksize=chunk_size, low_memory=False, dtype=str)
        for i, chunk in enumerate(reader):
            chunk.columns = chunk.columns.str.strip()
            chunk = chunk[chunk["Label"].str.strip() != "Label"]          # repeated header rows
            read += len(chunk)
            if keep_fraction < 1.0:                                       # sample THIS chunk only
                chunk = chunk.sample(frac=keep_fraction, random_state=RANDOM_STATE + i)
            chunk = chunk.rename(columns=wanted_2018).reset_index(drop=True)
            feats = chunk[features_2017].apply(pd.to_numeric, errors="coerce").astype("float32")
            labels = chunk["Label"].str.strip()
            del chunk
            report = clean_invalid_values(feats)                          # same fixed rules as 2017
            if len(report):
                invalid_counts.loc[report.index] += report.values
            used += len(feats)

            h = row_fingerprints(feats, labels)
            keep = ~pd.Series(h).duplicated().to_numpy() & ~in_sorted(seen, h)
            seen = np.sort(np.concatenate([seen, np.sort(h[keep])]), kind="stable")
            kept += int(keep.sum())
            yield path.name, feats[keep].reset_index(drop=True), labels[keep].reset_index(drop=True)

        summary.append({"file": path.name, "rows_in_file": read, "rows_used": used,
                        "unique_rows_kept": kept, "seconds": round(time.time() - start, 1)})
        print(f"  {path.name}: {used:,} rows read, {kept:,} new unique rows tested "
              f"({time.time() - start:.0f}s)", flush=True)

DIAG_KEEP = 1.0 if SAMPLE_MODE else 0.08        # share of unique 2018 rows kept for Step 35b

if HAS_2018:
    start = time.time()
    train_fp = np.sort(row_fingerprints(X_train))                 # for the overlap check
    model_keys = list(all_models)
    counts_2018 = {key: np.zeros((2, 2), dtype=np.int64) for key in model_keys}  # confusion counts
    caught_2018 = {key: pd.Series(dtype="int64") for key in model_keys}         # attacks caught per label
    label_counts_2018 = pd.Series(dtype="int64")
    predict_seconds = {key: 0.0 for key in model_keys}
    load_summary, invalid_counts = [], pd.DataFrame(0, index=FEATURES_A, columns=["inf_to_nan", "negative_to_nan"])
    overlap = n_unique_2018 = 0
    diag_X, diag_labels = [], []
    rng = np.random.RandomState(RANDOM_STATE)

    for file_name, Xc, lc in stream_2018(DATA_2018_DIR, FEATURES_A, MAX_2018_ROWS_PER_FILE, CHUNK_SIZE,
                                         load_summary, invalid_counts):
        if len(Xc) == 0:
            continue
        assert list(Xc.columns) == list(X_train.columns), "Feature order differs between 2017 and 2018!"
        yc = to_binary(lc).to_numpy()
        n_unique_2018 += len(Xc)
        label_counts_2018 = label_counts_2018.add(lc.value_counts(), fill_value=0)
        overlap += int(in_sorted(train_fp, row_fingerprints(Xc)).sum())

        for key in model_keys:
            pipe, feats, feat_name = all_models[key]
            t = time.time()
            pred = pipe.predict(Xc[feats]).astype("int8")
            predict_seconds[key] += time.time() - t
            counts_2018[key] += confusion_matrix(yc, pred, labels=[0, 1])
            caught_2018[key] = caught_2018[key].add(
                pd.Series(pred == 1).groupby(lc.to_numpy()).sum(), fill_value=0)

        take = rng.rand(len(Xc)) < DIAG_KEEP
        diag_X.append(Xc[take]); diag_labels.append(lc[take])
        del Xc, lc, yc

    del train_fp; gc.collect()
    X_diag_2018 = pd.concat(diag_X, ignore_index=True)
    labels_diag_2018 = pd.concat(diag_labels, ignore_index=True)
    del diag_X, diag_labels; gc.collect()

    load_summary_2018 = pd.DataFrame(load_summary)
    invalid_report_2018 = invalid_counts[(invalid_counts > 0).any(axis=1)]
    rows_before_2018 = int(load_summary_2018["rows_used"].sum())
    N_UNIQUE_2018 = n_unique_2018
    display(load_summary_2018)
    print(f"Rows read (after removing repeated header lines): {rows_before_2018:,}")
    print(f"Duplicates removed: {rows_before_2018 - N_UNIQUE_2018:,} "
          f"({(rows_before_2018 - N_UNIQUE_2018) / rows_before_2018:.2%}) -> {N_UNIQUE_2018:,} unique flows tested")
    print(f"Read, cleaned and tested in {time.time() - start:.0f}s")
    print("Prediction time per model (s):", {f"{m} | {s}": round(v) for (m, s), v in predict_seconds.items()})
    print("Invalid values converted to NaN (2018):"); display(invalid_report_2018)
    feature_mapping_table["Decision"] = feature_mapping_table["Decision"].str.replace(
        "verify name in 2018 at Step 34", "verified: column found in every 2018 file")
else:
    print("PENDING: CSE-CIC-IDS2018 not available - Step 34 skipped.")
""")

md(r"""
**Checks on the 2018 data:** label counts, overlap with the 2017 training data, and a unit sanity
check (typical values should be of a similar size in both datasets). The medians come from the
random sample kept above.
""")

code(r"""
if HAS_2018:
    label_table_2018 = label_counts_2018.astype("int64").sort_values(ascending=False).to_frame("flows")
    label_table_2018["percent"] = (label_table_2018["flows"] / N_UNIQUE_2018 * 100).round(4)
    print("2018 labels (unique flows):"); display(label_table_2018)
    assert any(str(l).upper() == "BENIGN" for l in label_table_2018.index), "No 'Benign' label found in 2018"
    n_attack_2018 = int(label_table_2018.loc[[l for l in label_table_2018.index if str(l).upper() != "BENIGN"],
                                             "flows"].sum())
    print(f"Unique 2018 flows: {N_UNIQUE_2018:,} | attack share {n_attack_2018 / N_UNIQUE_2018:.2%}")
    print(f"2018 rows identical to a 2017 training row: {overlap:,} ({overlap / N_UNIQUE_2018:.2%})")

    check_cols = ["Flow Duration", "Total Length of Fwd Packets", "Flow IAT Mean", "Init_Win_bytes_forward"]
    display(pd.DataFrame({"2017 train median": X_train[check_cols].median(),
                          f"2018 median (sample of {len(X_diag_2018):,})": X_diag_2018[check_cols].median()}))
    print("CHECKPOINT PASSED: 2018 features aligned with 2017 (same names, same order).")
else:
    print("PENDING: no 2018 data.")
""")

md(r"""
## Step 35: Cross-dataset results for all finalized models

**This is the main experiment.** Models trained only on 2017 have now seen every unique 2018 flow:
traffic from a different network, a different year, and partly different attack tools. Here we turn
the counts collected in Step 34 into the same metrics as for 2017.
""")

code(r"""
def scores_from_counts(cm):
    # Same metrics as evaluate(), computed from a 2x2 confusion matrix [[TN, FP], [FN, TP]]
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    precision, recall = safe_divide(tp, tp + fp), safe_divide(tp, tp + fn)
    return {"accuracy": safe_divide(tp + tn, tn + fp + fn + tp), "attack_precision": precision,
            "attack_recall": recall, "attack_f1": safe_divide(2 * precision * recall, precision + recall),
            "false_positive_rate": safe_divide(fp, fp + tn), "true_negative_rate": safe_divide(tn, tn + fp),
            "TN": tn, "FP": fp, "FN": fn, "TP": tp}

def plot_confusion_counts(cm, title, filename):
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal", "Attack"]).plot(
        values_format=",d", cmap="Blues", colorbar=False, ax=ax)
    ax.set_title(title, fontsize=10)
    plt.tight_layout(); save_fig(filename); plt.show()

# Check: on a known example, counts-based scores equal evaluate()
_t, _p = np.array([0, 0, 0, 0, 1, 1, 1, 1]), np.array([0, 0, 0, 1, 1, 1, 0, 0])
assert scores_from_counts(confusion_matrix(_t, _p, labels=[0, 1])) == evaluate(_t, _p)

cross_rows = []
if HAS_2018:
    for (model, strategy), (pipe, feats, feat_name) in all_models.items():
        cm = counts_2018[(model, strategy)]
        cross_rows.append(results_row(model, strategy, "CSE-CIC-IDS2018", feat_name, scores_from_counts(cm)))
        if feat_name.startswith("A"):
            plot_confusion_counts(cm, f"{model} ({strategy}) - 2018 CROSS-DATASET",
                                  f"cm_{model.split()[0].lower()}_{strategy}_2018".replace("-", "_"))
    cross_results = pd.DataFrame(cross_rows)
    display(cross_results.drop(columns=["run_mode", "dataset"]))
else:
    cross_results = pd.DataFrame()
    print("PENDING: cross-dataset results will appear here once CSE-CIC-IDS2018 is added.")
""")

md(r"""
**Which 2018 attack types does each model catch?** Recall per original 2018 label. This shows
*where* the cross-dataset drop comes from: attack families that look like 2017 attacks may still be
caught, while new or different ones may be missed.
""")

code(r"""
if HAS_2018:
    attack_labels = [l for l in label_table_2018.index if str(l).upper() != "BENIGN"]
    per_attack_2018 = pd.DataFrame({
        f"{model} | {strategy}": caught_2018[(model, strategy)].reindex(attack_labels).fillna(0)
                                 / label_table_2018.loc[attack_labels, "flows"]
        for (model, strategy), (_, _, feat_name) in all_models.items() if feat_name.startswith("A")})
    per_attack_2018.index.name = "attack_type"
    per_attack_2018["n_flows"] = label_table_2018.loc[attack_labels, "flows"]
    display(per_attack_2018.sort_values("n_flows", ascending=False).round(4))
else:
    per_attack_2018 = pd.DataFrame()
    print("PENDING.")
""")

md(r"""
### Step 35b: Validity check (diagnostic only, NOT part of the main experiment)

**Question:** if the models fail on 2018, is that because the networks really differ, or because our
feature mapping is broken?

**Test:** train a separate Random Forest on 70% of a random sample of 2018 and test it on the other
30% of that sample, using exactly the same 65 mapped features. If this "within-2018" model scores
well, the features carry the same kind of information in 2018, and the mapping works. Any
cross-dataset drop is then a real **generalization** problem, not a bug.

This diagnostic model is **never** used to choose features, settings or thresholds for the main
2017-trained models; it only checks that the experiment is valid.
""")

code(r"""
if HAS_2018:
    diag_n = min(1_000_000, len(X_diag_2018))
    diag_idx = np.random.RandomState(RANDOM_STATE).choice(len(X_diag_2018), diag_n, replace=False)
    Xd, yd = X_diag_2018.iloc[diag_idx], to_binary(labels_diag_2018.iloc[diag_idx])
    del X_diag_2018, labels_diag_2018; gc.collect()
    Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(Xd, yd, test_size=0.3, random_state=RANDOM_STATE, stratify=yd)
    start = time.time()
    diag_rf = Pipeline([("imputer", SimpleImputer(strategy="median")),
                        ("model", RandomForestClassifier(n_estimators=100, max_depth=20, n_jobs=N_JOBS,
                                                         random_state=RANDOM_STATE))]).fit(Xd_tr, yd_tr)
    diag_scores = evaluate(yd_te, diag_rf.predict(Xd_te))
    rf17_scores = evaluate(yd_te, final_models[("Random Forest", "natural")].predict(Xd_te))
    validity_check = pd.DataFrame([
        {"model": "RF trained on 2018 (diagnostic)", "tested_on": "2018 held-out 30%", **diag_scores},
        {"model": "RF trained on 2017 (main model)", "tested_on": "same 2018 rows", **rf17_scores}])
    display(validity_check[["model", "tested_on", "attack_precision", "attack_recall", "attack_f1",
                            "false_positive_rate"]])
    print(f"Diagnostic trained on {len(Xd_tr):,} rows in {time.time() - start:.0f}s.")
    print(f"=> Same features: F1 {diag_scores['attack_f1']:.3f} when trained on 2018 vs "
          f"{rf17_scores['attack_f1']:.3f} when trained on 2017. "
          "A large difference means the drop comes from dataset shift, not from the feature mapping.")
    del Xd, yd, Xd_tr, Xd_te, yd_tr, yd_te, diag_rf; gc.collect()
else:
    validity_check = pd.DataFrame()
    print("PENDING.")
""")

# =============================================================================
# PHASE 14 RESULTS
# =============================================================================
md(r"""
---
# PHASE 14 — FINAL RESULTS COMPARISON

## Step 36: Within-dataset results table (CIC-IDS2017 test)
""")

code(r"""
TABLE_COLS = ["model", "strategy", "features", "accuracy", "attack_precision", "attack_recall",
              "attack_f1", "false_positive_rate", "TN", "FP", "FN", "TP"]
print(f"Run mode: {RUN_MODE}")
display(within_results[TABLE_COLS])
""")

md(r"""
## Step 37: Cross-dataset results table (CSE-CIC-IDS2018)
""")

code(r"""
if HAS_2018:
    display(cross_results[TABLE_COLS])
else:
    print("PENDING - no 2018 data yet.")
""")

md(r"""
## Step 38: Generalization gap

```text
Generalization gap = F1 on 2017 test  −  F1 on 2018
```
* **Small gap** → the model behaves similarly on new traffic.
* **Large gap** → it learned patterns that are specific to 2017.

A gap alone is **not proof** of anything: 2018 has a different attack mix and class balance, so
we interpret it together with recall, FPR and the feature-compatibility limitations.
""")

code(r"""
if HAS_2018:
    key = ["model", "strategy", "features"]
    gap = within_results[key + ["attack_f1", "attack_recall", "false_positive_rate"]].merge(
        cross_results[key + ["attack_f1", "attack_recall", "false_positive_rate"]],
        on=key, suffixes=("_2017", "_2018"))
    gap["f1_gap"] = gap["attack_f1_2017"] - gap["attack_f1_2018"]
    gap["recall_gap"] = gap["attack_recall_2017"] - gap["attack_recall_2018"]
    gap["fpr_change"] = gap["false_positive_rate_2018"] - gap["false_positive_rate_2017"]
    display(gap)
else:
    gap = pd.DataFrame()
    print("PENDING - generalization gap needs 2018 results.")
""")

md(r"""
## Step 39: Natural vs class-weighted comparison
""")

code(r"""
def weighting_comparison(results):
    rows = []
    main = results[results["features"].str.startswith("A")]
    for model in main["model"].unique():
        nat = main.query("model == @model and strategy == 'natural'")
        bal = main.query("model == @model and strategy == 'class-weighted'")
        if nat.empty or bal.empty:
            continue
        nat, bal = nat.iloc[0], bal.iloc[0]
        rows.append({"model": model,
                     "recall_change": bal.attack_recall - nat.attack_recall,
                     "precision_change": bal.attack_precision - nat.attack_precision,
                     "f1_change": bal.attack_f1 - nat.attack_f1,
                     "fpr_change": bal.false_positive_rate - nat.false_positive_rate,
                     "missed_attacks_natural": nat.FN, "missed_attacks_weighted": bal.FN,
                     "false_alarms_natural": nat.FP, "false_alarms_weighted": bal.FP})
    return pd.DataFrame(rows)

weight_2017 = weighting_comparison(within_results)
print("Effect of class weighting on the 2017 TEST set (weighted minus natural):")
display(weight_2017)
for _, r in weight_2017.iterrows():
    print(f"- {r.model}: recall {'up' if r.recall_change > 0 else 'down/same'} by {r.recall_change:+.4f}, "
          f"FPR {r.fpr_change:+.4f}, missed attacks {r.missed_attacks_natural:,} -> {r.missed_attacks_weighted:,}")

if HAS_2018:
    weight_2018 = weighting_comparison(cross_results)
    print("\nEffect of class weighting on 2018 (does the improvement transfer?):")
    display(weight_2018)
else:
    weight_2018 = pd.DataFrame()
    print("\n2018 weighting comparison: PENDING.")
""")

# =============================================================================
# PHASE 15 VISUALS
# =============================================================================
md(r"""
---
# PHASE 15 — VISUALIZATIONS

## Step 40: Final graphs
Class-distribution, missing-value and confusion-matrix graphs were already created above
(and saved in `results/figures`). Here are the model comparison graphs.

**Graph 1: model comparison.** Grouped bars of precision, recall, F1 and FPR for each model.
**Good model:** tall precision/recall/F1 bars and a **tiny** FPR bar.
""")

code(r"""
def plot_model_comparison(results, title, filename):
    data = results[results["features"].str.startswith("A")].copy()
    data["name"] = data["model"].str.replace("Logistic Regression", "LR").str.replace(
        "Random Forest", "RF") + "\n" + data["strategy"]
    long = data.melt(id_vars="name", value_vars=["attack_precision", "attack_recall",
                                                 "attack_f1", "false_positive_rate"],
                     var_name="metric", value_name="value")
    fig, ax = plt.subplots(figsize=FIGSIZE)
    sns.barplot(data=long, x="name", y="value", hue="metric", ax=ax)
    ax.set_ylim(0, 1.05); ax.set_xlabel(""); ax.set_ylabel("score")
    ax.set_title(f"{title}  [{RUN_MODE}]"); ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout(); save_fig(filename); plt.show()

plot_model_comparison(within_results, "Model comparison - CIC-IDS2017 test", "model_comparison_2017")
if HAS_2018:
    plot_model_comparison(cross_results, "Model comparison - CSE-CIC-IDS2018 (cross-dataset)",
                          "model_comparison_2018")
""")

md(r"""
**Graphs 2 and 3: attack recall and false-positive rate, 2017 vs 2018.** These are the two numbers
an IDS operator cares about most. If 2018 is available, each model has two bars: within-dataset
and cross-dataset. The FPR is drawn on its own axis because it is usually very small.
""")

code(r"""
combined = pd.concat([within_results, cross_results], ignore_index=True)
combined = combined[combined["features"].str.startswith("A")].copy()
combined["name"] = combined["model"].str.replace("Logistic Regression", "LR").str.replace(
    "Random Forest", "RF") + " " + combined["strategy"]

for metric, fname in [("attack_recall", "recall_comparison"), ("false_positive_rate", "fpr_comparison")]:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    sns.barplot(data=combined, x="name", y=metric, hue="dataset", ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8)
    ax.set_xlabel(""); ax.set_title(f"{metric.replace('_', ' ').title()}  [{RUN_MODE}]")
    plt.xticks(rotation=10); plt.tight_layout(); save_fig(fname); plt.show()
""")

md(r"""
**Graph 4: natural vs class-weighted.** The change caused by class weighting
(weighted − natural). Bars **above 0** for recall = weighting helped catch attacks;
bars **above 0** for FPR = weighting caused more false alarms.
""")

code(r"""
frames = [weight_2017.assign(dataset="CIC-IDS2017 test")]
if HAS_2018 and not weight_2018.empty:
    frames.append(weight_2018.assign(dataset="CSE-CIC-IDS2018"))
wlong = pd.concat(frames).melt(id_vars=["model", "dataset"],
                               value_vars=["recall_change", "precision_change", "f1_change", "fpr_change"],
                               var_name="metric", value_name="change")
g = sns.catplot(data=wlong, x="metric", y="change", hue="model", col="dataset", kind="bar",
                height=4, aspect=1.3)
for ax in g.axes.flat:
    ax.axhline(0, color="black", lw=0.8); ax.tick_params(axis="x", rotation=15)
g.fig.suptitle(f"Class-weighted minus natural  [{RUN_MODE}]", y=1.03)
save_fig("natural_vs_weighted"); plt.show()
""")

md(r"""
**Graph 5: generalization gap** (only when 2018 is available). Taller bar = bigger drop in F1
from 2017 to 2018.

**Graph 6: precision-recall curve (2017 test).** Shows the trade-off for *every* possible threshold,
not only 0.5. The closer the curve is to the top-right corner, the better.
""")

code(r"""
if HAS_2018 and not gap.empty:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    labels_gap = gap["model"] + " | " + gap["strategy"] + " | " + gap["features"]
    ax.barh(labels_gap, gap["f1_gap"], color="slateblue")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("F1(2017 test) - F1(2018)"); ax.set_title(f"Generalization gap  [{RUN_MODE}]")
    plt.tight_layout(); save_fig("generalization_gap"); plt.show()
else:
    print("Generalization-gap graph: PENDING (needs 2018).")

fig, ax = plt.subplots(figsize=(7, 5))
for (model, strategy), pipe in final_models.items():
    PrecisionRecallDisplay.from_estimator(pipe, X_test_2017, y_test_2017, ax=ax,
                                          name=f"{model} ({strategy})")
ax.set_title(f"Precision-recall curves - 2017 test  [{RUN_MODE}]")
plt.tight_layout(); save_fig("precision_recall_2017"); plt.show()
""")

# =============================================================================
# PHASE 16 FEATURE IMPORTANCE
# =============================================================================
md(r"""
---
# PHASE 16 — FEATURE IMPORTANCE

## Step 41: Which features did Random Forest rely on?

**What is it?** For every question a tree asks ("Packets/s > 50,000?"), we can measure how much
that question helped separate normal from attack. Summing over all trees gives each feature's
**importance**.

**What it does NOT mean:**
* It does **not** prove a feature *causes* an attack.
* Correlated features share importance (e.g. several packet-length features), so individual
  values can be misleading.
* It shows what the model relied on **in 2017**. If the top features behave differently in 2018,
  that helps explain a generalization gap.
""")

code(r"""
rf_model = final_models[("Random Forest", "natural")].named_steps["model"]
importance = (pd.Series(rf_model.feature_importances_, index=FEATURES_A)
              .sort_values(ascending=False))
top = importance.head(20)
display(top.to_frame("importance"))

fig, ax = plt.subplots(figsize=(8, 7))
top.sort_values().plot.barh(ax=ax, color="teal")
ax.set_xlabel("Mean decrease in impurity")
ax.set_title(f"Random Forest (natural): top 20 features  [{RUN_MODE}]")
plt.tight_layout(); save_fig("rf_feature_importance"); plt.show()

rank = importance.rank(ascending=False).astype(int)
print(f"Destination Port rank: {rank['Destination Port']} of {len(rank)}")
""")

# =============================================================================
# PHASE 17 FINDINGS
# =============================================================================
md(r"""
---
# PHASE 17 — RESEARCH FINDINGS

## Step 42: Answering the research questions

The answers below are **generated from the actual results** of this run. If 2018 is not available,
the cross-dataset parts say **PENDING** and make no claim.
""")

code(r"""
def row(results, model, strategy, features="A"):
    r = results[(results.model == model) & (results.strategy == strategy) & results.features.str.startswith(features)]
    return r.iloc[0] if len(r) else None

def best_by(results, metric="attack_f1"):
    main = results[results.features.str.startswith("A")]
    return main.loc[main[metric].idxmax()]

print("=" * 80); print(f"RESULTS STATUS: {RUN_MODE}"); print("=" * 80)

print("\nRQ1 - How does performance change on a different dataset?")
if HAS_2018:
    for _, g_ in gap[gap.features.str.startswith("A")].iterrows():
        print(f"  {g_.model} ({g_.strategy}): F1 {g_.attack_f1_2017:.3f} (2017) -> {g_.attack_f1_2018:.3f} (2018); "
              f"recall {g_.attack_recall_2017:.3f} -> {g_.attack_recall_2018:.3f}; "
              f"FPR {g_.false_positive_rate_2017:.4f} -> {g_.false_positive_rate_2018:.4f}")
else:
    print("  PENDING - requires CSE-CIC-IDS2018. Within-2017 F1 values (upper bound):")
    for _, r in within_results[within_results.features.str.startswith("A")].iterrows():
        print(f"    {r.model} ({r.strategy}): F1 = {r.attack_f1:.4f}")

print("\nRQ2 - How does class imbalance affect detection and false alarms?")
print(f"  Training data: {n0:,} normal vs {n1:,} attack ({n0 / n1:.2f}:1).")
for _, r in within_results[(within_results.strategy == "natural") & within_results.features.str.startswith("A")].iterrows():
    print(f"  {r.model} (natural): missed {r.FN:,} of {r.FN + r.TP:,} attacks "
          f"(recall {r.attack_recall:.4f}); {r.FP:,} false alarms (FPR {r.false_positive_rate:.4f}).")
rare = per_attack[per_attack["n_test"] < 100]
if len(rare):
    print("  Rare attack types in the 2017 test set (fewer than 100 rows) - recall per model:")
    print(rare.round(3).to_string())

print("\nRQ3 - Does class weighting improve attack detection on the separate dataset?")
for _, r in weight_2017.iterrows():
    print(f"  2017 test, {r.model}: recall {r.recall_change:+.4f}, FPR {r.fpr_change:+.4f}, "
          f"F1 {r.f1_change:+.4f}")
if HAS_2018:
    for _, r in weight_2018.iterrows():
        print(f"  2018,      {r.model}: recall {r.recall_change:+.4f}, FPR {r.fpr_change:+.4f}, "
              f"F1 {r.f1_change:+.4f}")
else:
    print("  2018 part: PENDING.")
""")

md(r"""
### How to turn this into report text

**Simple English template** (fill with the numbers printed above, from a **FULL** run):
* *RQ1:* "Our models were very good on 2017 test data (F1 ≈ …). On 2018 the F1 dropped to …,
  so the models did / did not transfer well to a new network."
* *RQ2:* "Even with ~4 normal flows per attack, the models caught … % of attacks with … % false alarms.
  The rarest attacks (e.g. …) were detected much less reliably."
* *RQ3:* "Class weighting changed recall by … and false-positive rate by … on 2017, and by … / … on 2018."

**Academic template:**
* *RQ1:* "Models trained on CIC-IDS2017 achieved an attack-class F1 of … on the held-out test
  partition but … on CSE-CIC-IDS2018, a generalization gap of …, consistent / inconsistent with
  Engelen et al. (2021)."
* *RQ2:* "Under the natural class distribution (… : 1), aggregate recall remained …, but recall on
  minority attack families (…) was …, indicating that the binary imbalance masks severe intra-attack imbalance."
* *RQ3:* "Balanced class weighting increased/decreased cross-dataset recall by … at a cost of … in
  FPR, suggesting that re-weighting does / does not address distribution shift."

> Do **not** copy numbers from a SAMPLE-mode run into the report. Re-run with `SAMPLE_MODE = False`.
""")

# =============================================================================
# PHASE 18 LIMITATIONS
# =============================================================================
md(r"""
---
# PHASE 18 — LIMITATIONS

## Step 43: Research limitations

| Limitation | Simple English | Academic wording |
|---|---|---|
| **Dataset age** | The traffic is from 2017/2018; modern networks and attacks differ. | Benchmarks capture a fixed temporal snapshot; concept drift limits external validity. |
| **Synthetic benchmarks** | The traffic was generated in a lab, not a real company network. | Both corpora are testbed-generated, with scripted benign profiles and attack campaigns. |
| **Dataset differences** | 2018 has different attacks, machines and class balance. | Label-space and prior-probability shift confound the cross-dataset comparison. |
| **Feature compatibility** | We assume features mean the same thing because the same tool made them. | Feature equivalence is assumed from shared CICFlowMeter definitions; tool-version differences may alter semantics. |
| **Tool (CICFlowMeter) errors** | The tool that made the features has known bugs (e.g. two flag columns always equal). | Engelen et al. (2021) documented flow-construction and labelling errors in CIC-IDS2017. |
| **Imbalance inside attacks** | Some attacks have only a handful of examples (Heartbleed, SQL injection). | Severe intra-class imbalance makes per-family estimates high-variance. |
| **Duplicates** | ~11% of rows were exact copies; we removed them, which changes the data. | Deduplication alters class priors; near-duplicates remain and may inflate within-dataset scores. |
| **Random split** | Related flows from the same session can be in both train and test. | Temporal/session correlation is not controlled by stratified random splitting. |
| **Binary labels** | We only say "attack or not", not which attack. | Binary reduction discards family-level information. |
| **Memory / sampling** | Sample mode and the 2018 row limit use only part of the data. | Sub-sampling introduces sampling variance; final results require full-data runs. |
| **Offline vs live** | Good scores on stored files do not mean it works on a live network. | Offline evaluation ignores latency, adversarial adaptation and operational base rates. |

**This project does not show that these models are ready for deployment on a real network.**
""")

# =============================================================================
# PHASE 19 SAVE
# =============================================================================
md(r"""
---
# PHASE 19 — SAVE RESULTS

## Step 44: Save everything needed to reproduce and report

```text
results/
├── figures/   all PNG graphs and confusion matrices
├── metrics/   CSV tables + experiment_config.json + final_summary.txt
└── models/    fitted pipelines (.joblib): imputer + scaler + model in one file
```
Saving the **whole pipeline** means the exact preprocessing learned from `X_train` is stored with
the model, so it can be re-used on new data without leakage.
""")

code(r"""
saved = []
def save_csv(df, name):
    path = METRIC_DIR / name
    df.to_csv(path, index=False); saved.append(path)

save_csv(load_summary_2017, "dataset_2017_files.csv")
save_csv(effect.reset_index().rename(columns={"index": "label"}), "dataset_2017_cleaning_effect.csv")
save_csv(removed_features_table, "removed_features.csv")
save_csv(feature_mapping_table, "feature_mapping_2017_2018.csv")
save_csv(pd.DataFrame({"feature": FEATURES_A}), "selected_features.csv")
save_csv(split_table.reset_index().rename(columns={"index": "split"}), "split_summary.csv")
save_csv(pd.DataFrame(validation_log), "validation_model_selection.csv")
save_csv(within_results, "within_dataset_results.csv")
save_csv(per_attack.reset_index(), "per_attack_recall_2017_test.csv")
save_csv(weight_2017, "class_weighting_effect_2017.csv")
if HAS_2018:
    save_csv(cross_results, "cross_dataset_results.csv")
    save_csv(gap, "generalization_gap.csv")
    save_csv(weight_2018, "class_weighting_effect_2018.csv")
    save_csv(load_summary_2018, "dataset_2018_files.csv")
    save_csv(label_table_2018.reset_index().rename(columns={"index": "label"}), "dataset_2018_labels.csv")
    save_csv(per_attack_2018.reset_index(), "per_attack_recall_2018.csv")
    save_csv(validity_check, "validity_check_within_2018.csv")

for (model, strategy), pipe in {**final_models, **port_models}.items():
    name = f"{model}_{strategy}".lower().replace(" ", "_").replace("-", "_").replace("(", "").replace(")", "")
    path = MODEL_DIR / f"{name}.joblib"
    joblib.dump(pipe, path, compress=3); saved.append(path)

config = {
    "run_mode": RUN_MODE, "random_state": RANDOM_STATE, "sample_mode": SAMPLE_MODE,
    "sample_size": SAMPLE_SIZE, "max_2018_rows_per_file": MAX_2018_ROWS_PER_FILE,
    "split": {"train": 1 - TEST_SIZE - VAL_SIZE, "val": VAL_SIZE, "test": TEST_SIZE},
    "lr_c_grid": LR_C_GRID, "rf_n_estimators": RF_N_ESTIMATORS, "rf_max_depth_grid": RF_MAX_DEPTH_GRID,
    "selected_params": {f"{m} | {s}": str(p.named_steps["model"].get_params().get("C",
                         p.named_steps["model"].get_params().get("max_depth"))) for (m, s), p in final_models.items()},
    "n_features": len(FEATURES_A), "features": FEATURES_A, "has_2018": HAS_2018,
    "duplicate_policy": "exact duplicates removed; contradictory-label vectors removed; before split",
    "invalid_value_policy": "inf and impossible negatives -> NaN -> median imputer fitted on X_train",
    "libraries": {"pandas": pd.__version__, "numpy": np.__version__,
                  "scikit-learn": __import__("sklearn").__version__},
}
config_path = METRIC_DIR / "experiment_config.json"
config_path.write_text(json.dumps(config, indent=2)); saved.append(config_path)

for p in saved:
    print(f"saved  {p.relative_to(PROJECT_DIR)}  ({p.stat().st_size / 1e6:.2f} MB)")
""")

# =============================================================================
# PHASE 20 SUMMARY
# =============================================================================
md(r"""
---
# PHASE 20 — FINAL SUMMARY

## Step 45: Automatic project summary

The "best" model is chosen by **attack F1** (balances catching attacks and avoiding false alarms),
**not** by accuracy. We also report the model with the lowest FPR and the one with the highest recall,
because an IDS team may prefer different trade-offs.
""")

code(r"""
lines = []
add = lines.append
add("=" * 78)
add("CROSS-DATASET IDS UNDER CLASS IMBALANCE - FINAL SUMMARY")
add(f"Run mode: {RUN_MODE}")
if SAMPLE_MODE:
    add("!! PRELIMINARY: sample mode. Re-run with SAMPLE_MODE = False for report numbers. !!")
add("=" * 78)
add(f"CIC-IDS2017 cleaned rows: {N_CLEAN_2017:,} | used for modelling: {N_MODEL_2017:,}")
add(f"Split: train {len(X_train):,} | validation {len(X_val):,} | test {len(X_test_2017):,}")
add(f"CSE-CIC-IDS2018: {'%s unique flows evaluated' % format(N_UNIQUE_2018, ',') if HAS_2018 else 'NOT AVAILABLE - cross-dataset experiment PENDING'}")
add(f"Features used: {len(FEATURES_A)} (Experiment B without Destination Port: {len(FEATURES_B)})")
add(f"Models: {', '.join(sorted({m for m, _ in final_models}))} | strategies: natural, class-weighted")
add("")
b = best_by(within_results)
add(f"Best on 2017 test (attack F1): {b.model} ({b.strategy}) F1={b.attack_f1:.4f} "
    f"recall={b.attack_recall:.4f} FPR={b.false_positive_rate:.4f}")
lo = within_results[within_results.features.str.startswith('A')].sort_values('false_positive_rate').iloc[0]
add(f"Lowest FPR on 2017 test: {lo.model} ({lo.strategy}) FPR={lo.false_positive_rate:.5f}")
if HAS_2018:
    b18 = best_by(cross_results)
    add(f"Best on 2018 (attack F1): {b18.model} ({b18.strategy}) F1={b18.attack_f1:.4f} "
        f"recall={b18.attack_recall:.4f} FPR={b18.false_positive_rate:.4f}")
    for _, g_ in gap[gap.features.str.startswith("A")].iterrows():
        add(f"Gap {g_.model} ({g_.strategy}): F1 {g_.attack_f1_2017:.4f} -> {g_.attack_f1_2018:.4f} "
            f"(gap {g_.f1_gap:+.4f})")
else:
    add("Best on 2018 / generalization gap: PENDING")
add("")
add("Class weighting (weighted - natural) on 2017 test:")
for _, r in weight_2017.iterrows():
    add(f"  {r.model}: recall {r.recall_change:+.4f}, FPR {r.fpr_change:+.4f}, F1 {r.f1_change:+.4f}")
if HAS_2018:
    add("Class weighting on 2018:")
    for _, r in weight_2018.iterrows():
        add(f"  {r.model}: recall {r.recall_change:+.4f}, FPR {r.fpr_change:+.4f}, F1 {r.f1_change:+.4f}")
add("")
add("Main limitations: lab-generated 2017/2018 data; assumed feature equivalence across")
add("CICFlowMeter versions; known CICFlowMeter errors; random (not session) split;")
add("rare attack families; binary labels only; offline evaluation, not deployment-ready.")
add("=" * 78)

summary_text = "\n".join(lines)
print(summary_text)
(METRIC_DIR / "final_summary.txt").write_text(summary_text)
print(f"\nSaved: {(METRIC_DIR / 'final_summary.txt').relative_to(PROJECT_DIR)}")
""")

md(r"""
---
## What to do next
1. **Read every section** and its "How to read it" notes. Try to explain each step aloud.
2. Download **CSE-CIC-IDS2018** ("Processed Traffic Data for ML Algorithms") into `Dataset2/`
   and re-run. Step 34 checks the feature mapping automatically.
3. Set `SAMPLE_MODE = False` for final numbers (this takes much longer, mainly Random Forest).
4. Use the tables in `results/metrics` and the figures in `results/figures` in the report.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "ids-venv", "display_name": "Python (.venv IDS)", "language": "python"}
nb["metadata"]["language_info"] = {"name": "python"}
import sys
nbf.write(nb, sys.argv[1] if len(sys.argv) > 1 else "Cross_Dataset_IDS_Research.ipynb")
print(f"Notebook written with {len(cells)} cells.")
