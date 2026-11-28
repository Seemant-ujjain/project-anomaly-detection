# Project: Anomaly Detection

Statistical Learning Theory project investigating whether graph structural features improve anomaly detection on the original Elliptic Bitcoin transaction dataset.

## Project roadmap

**Research question:** Does adding graph structural information improve anomaly detection on Bitcoin transactions?

| Step | Work | Status |
|---|---|---|
| 1. Obtain and audit the data | Understand the three files; inspect labels, distributions, correlations, extreme values, and temporal shifts. | Done |
| 2. Establish an attribute-only baseline | Train Isolation Forest on local transaction attributes and evaluate on validation data. | Done |
| 3. Extract graph features | Build one graph per time step; compute in-degree, out-degree, PageRank, and undirected clustering coefficient. | Next |
| 4. Run the core comparisons | Compare Isolation Forest, LOF, and One-Class SVM with local attributes only, graph features only, and both combined: nine combinations. | Pending |
| 5. Finalize and test | Tune on validation data, freeze model settings and thresholds, then evaluate selected models on the held-out test period. | Pending |
| 6. Explain the findings | Compare average precision, precision, recall, F1, ROC-AUC, and runtime; examine which graph features help and where models fail. | Pending |
| 7. Prepare the submission | Complete the report, figures, presentation, and reproducible GitHub code. | Pending |

Throughout the experiments, train on earlier time steps and evaluate on later ones. Unknown labels remain separate and are excluded from labeled evaluation. The test period has not yet been evaluated.

**Optional extension:** Add graph embeddings or a GNN after the core comparison is complete, if time permits. Report any supervised GNN separately because it uses labels during training.

**Immediate next step:** Graph construction and structural-feature extraction.

## Setup

Python 3.11 is recommended. From the repository root:

```bash
python3.11 -m venv --prompt SLT-local SLT-local
source SLT-local/bin/activate
python -m pip install -r requirements-lock.txt
python -m ipykernel install --sys-prefix --name slt-local --display-name SLT-local
```

The lock file records the development environment's exact package versions; `requirements.txt` lists direct dependencies. The environment was validated on macOS with Python 3.11.5.

Open notebooks in Cursor with the Python and Jupyter extensions and select `SLT-local/bin/python` as the kernel. Alternatively, run `python -m jupyter lab` from the activated environment.

## Run in order

1. `notebooks/01_download_and_audit.ipynb`: download the original dataset through KaggleHub, inspect the schema, validate graph structure, and explore the data.
2. `notebooks/02_isolation_forest_baseline.ipynb`: train the local-attribute baseline and save validation results and a fitted model.

The original dataset is available at https://www.kaggle.com/datasets/ellipticco/elliptic-data-set. If authentication is requested, authenticate locally. Do not add credentials to notebooks. Existing CSVs in `data/raw/elliptic/` are reused.

## Experimental protocol

- Training: time steps 1–29; validation: 30–39; reserved test: 40–49.
- Primary attribute baseline: 93 numerical local attributes; exclude ID, time step, labels, and the 72 supplied neighbor aggregates.
- Fit detectors on all training transactions without labels; tune on known validation labels.
- Unknown labels are never relabeled as licit and are excluded from labeled metrics.
- Primary metric: average precision. Anomaly scores are not probabilities.
- Planned structural features: in-degree, out-degree, PageRank, and undirected clustering, computed per completed snapshot.

The audit's initial summaries cover the full dataset; deeper feature exploration uses training and validation only. The current baseline has weak validation ranking performance; the saved notebook explains why high recall alone is misleading. Validation selection metrics are not final test results.

## Files

- `configs/`: shared split and experiment settings.
- `notebooks/`: reproducible analysis and baseline code.
- `data/raw/elliptic/`: downloaded CSVs (local only).
- `data/processed/audit/`: generated audit tables and figures (local only).
- `results/`: generated baseline scores, figures, and models (local only).
- `scripts/clean_notebook.py`: removes generated outputs from committed notebooks.

Notebook outputs, datasets, environments, caches, credentials, and generated model artifacts are not distributed here. Run the notebooks to regenerate outputs. Dataset rights remain with the original providers; consult the source dataset's terms.

## Preserve clean notebook commits

After activating the environment, configure the repository-local Git clean filter:

```bash
git config filter.clean-notebook.clean 'python scripts/clean_notebook.py'
git config filter.clean-notebook.required true
```

This removes outputs in Git's staged version while preserving them in your working notebook.

## Reference

Weber et al., *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics*: https://jiechenjiechen.github.io/pub/aml_gcn.pdf
