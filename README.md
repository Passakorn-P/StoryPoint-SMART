# Replication Package: TF-IDF Reconsidered for Story Point Estimation

This repository contains the complete replication package for the manuscript *"TF-IDF Reconsidered for Story Point Estimation: An Empirical Evaluation Against Sequential Deep Learning"*. It provides all source code, benchmark datasets, and execution configurations strictly required to fully reproduce the empirical results.

---

## Repository Structure

```
StoryPoint-SMART/
├── codes/
│   ├── run.py                   # Entry point: run the full pipeline from here
│   ├── configs.py               # Experimental configurations (datasets, prediction models, HPO spaces)
│   ├── data_handler.py          # Dataset loading and preprocessing
│   ├── experiments.py           # Core experiment loop
│   ├── optuna_db_helpers.py     # PostgreSQL helpers for Optuna
│   ├── plots.py                 # Publication figure generation
│   └── stats.py                 # Statistical tests and result aggregation
├── datasets/                    # 16 benchmark datasets (CSV)
├── results/                     # Generated at runtime
└── requirements.txt
```

---

## Prerequisites

### 1) Python environment

Python 3.10+ is recommended. Install all dependencies:

```bash
pip install -r requirements.txt
```

The dependencies in `requirements.txt` are strictly pinned. Installing these exact pinned versions is required to ensure a stable execution environment.

---

### 2) R and the WRS package

Statistical tests (Brunner-Munzel and Cliff's delta) are executed using R via `rpy2`.  
This project uses the **`WRS`** package (Wilcox Robust Statistics), specifically:

- `WRS::bprm` — Brunner-Munzel test (p-value)
- `WRS::bpm` — Cliff's delta effect size for large datasets

**Important:** This is **not** `WRS2` (the CRAN package).  
The original `WRS` package from GitHub:
**<https://github.com/nicebread/wrs>** is required.
Follow the installation instructions in the GitHub repository's README for the full set of dependencies.

Verify the installation in the R console:


```R
library(WRS)
```

---

### 3) PostgreSQL (optional, required for parallelized Optuna)

A shared PostgreSQL database can be set up to let all models optimize cooperatively utilizing parallel hardware. While memory and sqlite representations are supported, `postgres` offers the best thread scalability.

#### Required configuration (hardcoded in the source)

| Parameter | Value |
|---|---|
| Host | `localhost` |
| Port | `5432` |
| Database | `optuna_db` |
| User | `optuna` |
| Password | `optuna` |

#### Setup steps

```bash
# Create the role and database (run as postgres superuser)
psql -U postgres -c "CREATE ROLE optuna WITH LOGIN PASSWORD 'optuna';"
psql -U postgres -c "CREATE DATABASE optuna_db WITH OWNER = optuna;"
```

The experiment runner dynamically manages resetting studies internally by leveraging `fast_recreate()` within `optuna_db_helpers.py`. Set environment variable `STORYPOINT_SMART_OPTUNA_BACKEND=postgres` and `STORYPOINT_SMART_OPTUNA_POSTGRES_URL` to route the traffic.

---

## Running the Pipeline

All stages are managed via a single entry point:

```bash
cd codes

# Stage 1: Preprocess datasets into train/val/test splits
python run.py --stage data

# Stage 2: Run the full HPO experiment loop
python run.py --stage experiment

# Stage 3: Aggregate results and run statistical tests
python run.py --stage stats

# Stage 4: Generate all publication figures
python run.py --stage plots
```

### Output paths (relative to project root)

| Stage | Output                                                                      |
|---|-----------------------------------------------------------------------------|
| `data` | `results/prepared/*.parquet`                                                |
| `experiment` | `results/estimation/<dataset>/run*/<dataset>__<pipeline>.parquet`    |
| `stats` | `results/stats/rq1_summary.parquet`, `table_r1.tex`, `table_r3.tex`, etc. |
| `plots` | `results/figures/accuracy_spread.eps`, `rank_boxplot.eps`, `calibration.eps`|

---

## Experimental Design Summary

| Parameter             | Configuration                                                               |
|:----------------------|:----------------------------------------------------------------------------|
| **Datasets**          | 16 software issue benchmark datasets (located in `datasets/`)               |
| **Text Pipelines**    | Combinations of TF-IDF feature extractions                                  |
| **Prediction Models** | ML: ANN, DNN, GBM, RF, SVR; SEQ-DL: RoBERTa/Word2Vec $\times$ BiLSTM/LD-RNN |
| **Data Partitioning** | 60% Train / 20% Val / 20% Test splits per dataset                           |
| **Metrics reported**  | MAE, MdAE, sMAPE, LSD                                                       |
| **Statistical test**  | Brunner-Munzel (`WRS::bprm`)                                                |
| **Effect size**       | Cliff's delta (`WRS::cid`)                                                  |

---

## Datasets

The 16 benchmark datasets are located in the `datasets/` directory as CSV files. Each dataset leverages issue details such as `title`, `description`, and `storypoint` indicating the effort assigned for tracking tasks internally.

---

## Execution Notes and System Constraints

- **Validated execution environment:** The full experimental pipeline was verified with robust testing.
- **Deep learning optimizations:** Models like `RoBERTa` explicitly exploit compatible CUDA acceleration paths if available, otherwise fall back to CPU.
