# Project: Anomaly Detection

Statistical Learning Theory project investigating whether graph structural features improve anomaly detection on the original Elliptic Bitcoin transaction dataset.

## Project roadmap

**Research question:** Does adding graph structural information improve anomaly detection on Bitcoin transactions?

| Step | Work | Status |
|---|---|---|
| 1. Obtain and audit the data | Understand the three files; inspect labels, distributions, correlations, extreme values, and temporal shifts. | Done |
| 2. Establish an attribute-only baseline | Train Isolation Forest on local transaction attributes and evaluate on validation data. | Done |
| 3. Extract graph features | Build one graph per time step; compute in-degree, out-degree, PageRank, and undirected clustering coefficient. | Done; notebook 16 |
| 4. Run the core comparisons | Compare local versus local + graph across six model families; graph-only runs excluded after the initial boosting experiment. | Done; notebooks 17–23 |
| 5. Finalize and test | Tune on validation data, freeze model settings and thresholds, then evaluate selected models on the held-out test period. | Multiple frozen test evaluations complete; exploratory due to repeated inspection |
| 6. Explain the findings | Compare average precision, precision, recall, F1, ROC-AUC, and runtime; examine which graph features help and where models fail. | Pending |
| 7. Prepare the submission | Complete the report, figures, presentation, and reproducible GitHub code. | Pending |

Throughout the experiments, train on earlier time steps and evaluate on later ones. Unknown labels remain separate and are excluded from labeled evaluation. The frozen licit-only reversed Isolation Forest has now been evaluated on the test period; subsequent model selection must continue to use training/validation data only.

**Optional extension:** Add graph embeddings or a GNN after the core comparison is complete, if time permits. Report any supervised GNN separately because it uses labels during training.

**Current status:** Local-versus-graph comparisons across six model families are complete and consolidated in notebook 23. Results remain exploratory; final report and code cleanup are pending.

## Audit findings

- **Data integrity:** 203,769 transactions, 234,355 edges, and 49 time steps; no missing/infinite feature values, duplicate transaction IDs, or missing edge endpoints. No edges cross time steps.
- **Labels:** 4,545 illicit, 42,019 licit, and 157,205 unknown. Unknown labels are not treated as licit.
- **Zero IQR:** 51 of 165 numerical attributes have equal training quartiles (Q1 = Q3), but none are constant. IQR-based outlier flags need care for these columns.
- **Potential redundancy:** 92 feature pairs have absolute Spearman correlation ≥ 0.95 in a seeded sample of 10,000 training transactions; this does not mean 92 removable columns.
- **Class differences:** Known licit and illicit training distributions differ substantially for `local_053`, `local_055`, and `local_041` (KS distances ≈ 0.656, 0.648, and 0.644). These are distribution differences, not classification accuracies.
- **Temporal shifts:** Training-to-validation distributions shift strongly for `aggregate_043`, `aggregate_008`, and `aggregate_010` (KS distances ≈ 0.996, 0.995, and 0.992). These aggregated features were excluded from the local-attribute baseline.
- **Scope:** Deeper exploration excludes the test period. The audit itself preserves the original data; a subsequent, separate Isolation Forest experiment tested correlation-based feature reduction.

## Isolation Forest findings

- **Conventional baseline:** With 93 local attributes, validation AP was **0.0757**, below the illicit prevalence reference of **0.1153**.
- **Tuning and feature experiments:** Changing feature subsampling, contamination, thresholds, adding supplied aggregates, licit-only training, and reducing correlated local features from 93 to 49 did not meaningfully improve conventional detection in the tested settings.
- **Reversed ranking:** Mixed training reached validation AP **0.5518**; licit-only training with 93 local features reached **0.6768**. Known illicit transactions tended to appear more typical to the fitted forests.
- **Best reversed validation result:** Licit-only training achieved **90.50% precision**, **57.80% recall**, and **0.7055 F1** at its validation-F1-selected threshold: 600 illicit transactions detected, 63 false positives, and 438 illicit transactions missed.
- **Recall–precision tradeoff:** Maximum validation precision was **82.61% at ≥60% recall**, falling to **31.91% at ≥70% recall** for the licit-only reversed model.
- **Temporal consistency:** The inverse-ranking pattern persisted through chronological backtests; conventional ROC-AUC was below 0.5 in all 25 evaluated snapshots for both training protocols.
- **Frozen test evaluation:** Using the unchanged licit-only reversed model and validation threshold on steps 40–49 gave **92.20% precision**, **20.44% recall**, **0.3346 F1**, **0.5127 AP**, and **0.7929 ROC-AUC**. Of 636 known illicit transactions, 130 were detected and 506 missed, with 11 false positives. Test illicit prevalence was 5.69% (11.53% in validation).
- **Generalization limitation:** Precision remained high, but recall fell from 57.80% to 20.44%; all test true positives occurred in steps 40–42, with none in steps 43–49. The frozen rule does not provide stable detection coverage across the test period. No test-based refitting or threshold changes were made.
- **Method and status:** Call the reversed approach **label-informed reversed Isolation Forest**: direction and threshold were selected using validation labels. Baseline exploration and one frozen test evaluation are complete; graph-feature comparisons remain. Test results are now known and must not guide further tuning. LOF and One-Class SVM comparisons are documented below.

## LOF findings

- **Setup:** Licit-only novelty detection (`novelty=True`), training-only scaling, 23,510 training rows, and 8,999 known validation labels. Compared 10, 20, 50, and 100 neighbors with 93 local and 165 local-plus-aggregate features.
- **Best conventional local model:** 10 neighbors; validation AP **0.1747**, ROC-AUC **0.6703**, precision **20.87%**, recall **61.66%**, and F1 **0.3118** at the validation-F1-selected threshold (640 true positives, 2,427 false positives).
- **Supplied aggregates:** Best conventional AP was **0.0902** (10 neighbors), below the **0.1153** validation prevalence reference.
- **Exploratory reversal:** The best reversed candidate used all 165 features and 100 neighbors: AP **0.2054**, precision **17.39%**, recall **67.24%**, and F1 **0.2764**. Scoring direction and thresholds are label-informed; reversal did not consistently help every configuration.
- **Mixed-training comparison:** Repeated all eight configurations using all 120,804 training transactions without labels. Best conventional local AP fell from **0.1747 to 0.1569**; conventional local-plus-aggregate AP improved from **0.0902 to 0.1326**. Best mixed reversed AP was **0.1557**, below the licit-only reversed best of **0.2054**. Mixed training did not improve the best overall LOF validation AP; precision remained low.
- **Frozen test evaluation (selected by validation F1):** The licit-only, 93-local-feature, conventional LOF model with 10 neighbors used its unchanged validation cutoff of **1.6841130665320283**. Test precision was **7.98%**, recall **60.69%**, F1 **0.1411**, AP **0.2750**, and ROC-AUC **0.6649**: 386 illicit transactions detected, 250 missed, and 4,451 false positives. Recall transferred better than precision; no threshold was retuned on test data.
- **Status:** Sixteen LOF fits across both training protocols and one frozen test evaluation are complete. The test period had already been inspected for Isolation Forest, so this is not a fresh independent holdout. All implementation remains in notebooks. Clean `src` modules containing the selected models will be created after algorithm comparisons are complete.

## SVM findings

- **Scoring:** Reversed scoring consistently outperformed conventional scoring in the tested comparisons.
- **Best licit-only validation configuration:** 93 local features, StandardScaler, RBF kernel, `nu=0.20`, gamma **2× scale**; F1 **0.7281** on steps 30–39.
- **Frozen licit-only test:** F1 fell to **0.3138**, precision **35.45%**, and recall **28.14%** on steps 40–49.
- **Other experiments:** RobustScaler performed worse; recent-only training provided little improvement.
- **Mixed training:** Training on all 120,804 transactions with labels ignored achieved F1 **0.7842** on steps 35–39, but only **0.1320** on test. Direction and threshold were selected on steps 30–34 and kept fixed.
- **Temporal failure:** Threshold transfer was poor in steps 40–42; ranking was near chance across steps 43–49. Lowering thresholds to raise recall substantially increased false positives.
- **Interpretation:** Reversed scoring and thresholds are label-informed. Test results have been inspected repeatedly; subsequent comparisons are exploratory.

## Autoencoder findings

- **Setup:** Licit-only training with 93 local features and StandardScaler; training duration selected using a separate training-period monitoring block. Direction and threshold selected on steps 30–34; evaluated unchanged on 35–39.
- **Scoring:** Reversed reconstruction-error scoring outperformed conventional scoring in every tested run.
- **Architecture:** The smallest network, **93→16→4→16→93**, outperformed the two larger architectures at seed 42 and was selected using tuning-period F1.
- **Later-validation result (seed 42):** F1 **0.8037**, precision **99.67%**, recall **67.34%**, and AP **0.7720** on steps 35–39.
- **Seed sensitivity:** Later-validation F1 ranged from **0.7001 to 0.8037** across seeds 7, 21, and 42; exceptional precision was not consistently reproduced.
- **Updated status:** Subsequent frozen test evaluations are complete, including illicit-only training and graph-feature comparisons. See the consolidated summary below; the earlier bullets describe the initial licit-only experiment.

## Consolidated graph-feature findings

- **Scope:** Paired 93-local versus 97-local-plus-graph comparisons across six model families; graph features are in-degree, out-degree, PageRank, and undirected clustering. Component size is audit-only; supplied aggregates are separate.
- **Protocol:** Train on steps 1–29, select direction where applicable and threshold on 30–34, evaluate unchanged on 35–39 and test 40–49. IF/LOF train on licit rows; SVM/autoencoder on illicit rows; supervised models use both known classes. LOF uses PCA-16.
- **Interpretation:** Repeated test inspection and some test-informed configuration choices make these exploratory comparisons, not fresh held-out confirmation. Benefits depend on the model.

| Model | Local test F1 | Local + graph test F1 | Local test AP | Local + graph test AP |
|---|---:|---:|---:|---:|
| Isolation Forest | 0.2380 | 0.6306 | 0.4204 | 0.5183 |
| LOF | 0.1432 | 0.1846 | 0.2753 | 0.1597 |
| SVM | 0.2659 | 0.6067 | 0.5790 | 0.5836 |
| Autoencoder (3-seed mean) | 0.5319 | 0.5683 | 0.5934 | 0.5811 |
| Logistic regression | 0.4349 | 0.4537 | 0.1997 | 0.2143 |
| Gradient boosting | 0.6627 | 0.6627 | 0.6207 | 0.6207 |

- **IF/SVM:** Large gains in F1 and recall at frozen thresholds. IF also improves AP substantially; SVM ranking changes only slightly.
- **Autoencoder/LOF:** F1 improves on average for the autoencoder and on test for LOF, but AP declines. Autoencoder seed effects are inconsistent; report all seeds, not only the strongest run.
- **Logistic regression:** Modest gains in precision, recall, F1, and AP.
- **Gradient boosting:** No change; the combined model selected zero graph-feature splits.
- **Temporal limitation:** Gains concentrate in steps 40–42; detection remains poor in steps 43–49 across models.
- **Reproducible summary:** Notebook 23 reads saved outputs only, retains all autoencoder seeds, and reports precision/recall/F1/AP, early/late periods, and paired changes. Autoencoder means are not ensemble metrics. Final `src` cleanup remains deferred until requested.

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
2. `notebooks/02_isolation_forest_baseline.ipynb`: run the baseline, hyperparameter/threshold comparisons, supplied-aggregate comparison, and licit-only experiment.
3. `notebooks/03_isolation_forest_diagnostics.ipynb`: compare score directions and perform chronological backtests.
4. `notebooks/04_isolation_forest_correlation_reduction.ipynb`: compare all local attributes with a correlation-reduced set.
5. `notebooks/05_isolation_forest_reversed_validation.ipynb`: evaluate reversed-score thresholds, precision–recall tradeoffs, confusion matrices, and per-snapshot results.
6. `notebooks/06_isolation_forest_frozen_test.ipynb`: load the saved licit-only reversed model and evaluate test steps 40–49 without refitting or threshold selection.
7. `notebooks/07_isolation_forest_licit_sample_sizes.ipynb`: compare fractional samples per tree with local features and licit-only training.
8. `notebooks/08_isolation_forest_licit_all_features_sample_sizes.ipynb`: repeat that comparison with all 165 numerical attributes.
9. `notebooks/09_isolation_forest_sample_sizes_test.ipynb`: follow-up comparison on the already-observed test period using frozen validation thresholds.
10. `notebooks/10_lof.ipynb`: compare LOF neighbor counts and feature sets, conventional/reversed scores, and validation operating points.
11. `notebooks/11_lof_mixed_training.ipynb`: repeat the LOF grid using all training transactions, compare against licit-only fitting, and evaluate the frozen highest-validation-F1 candidate on test data in section 6.
12. `notebooks/12_one_class_svm.ipynb`: SVM parameter grids, scaling and training-population comparisons, frozen test evaluations, and temporal diagnostics.
13. `notebooks/13_autoencoder.ipynb`: autoencoder training, forward validation, architecture comparisons, and random-seed stability.
14. `notebooks/14_logistic_regression.ipynb`: supervised logistic-regression experiments.
15. `notebooks/15_gradient_boosted_trees.ipynb`: boosted-tree baseline and parameter comparisons.
16. `notebooks/16_graph_construction.ipynb`: per-snapshot graph construction and feature audit.
17. `notebooks/17_gradient_boost_graph_features.ipynb`: boosted-tree graph-feature comparison.
18. `notebooks/18_svm_graph_features.ipynb`: illicit-only SVM graph-feature comparison.
19. `notebooks/19_autoencoder_graph_features.ipynb`: illicit-only autoencoder graph-feature comparison across three seeds.
20. `notebooks/20_isolation_forest_graph_features.ipynb`: licit-only Isolation Forest graph-feature comparison.
21. `notebooks/21_lof_graph_features.ipynb`: licit-only PCA-LOF graph-feature comparison.
22. `notebooks/22_logistic_regression_graph_features.ipynb`: logistic-regression graph-feature comparison.
23. `notebooks/23_graph_comparison_summary.ipynb`: saved-results consolidation, seed summaries, and temporal comparisons.

The original dataset is available at https://www.kaggle.com/datasets/ellipticco/elliptic-data-set. If authentication is requested, authenticate locally. Do not add credentials to notebooks. Existing CSVs in `data/raw/elliptic/` are reused.

## Experimental protocol

- Training: time steps 1–29; validation: 30–39; reserved test: 40–49.
- Primary attribute baseline: 93 numerical local attributes; exclude ID, time step, labels, and the 72 supplied neighbor aggregates.
- Compare fitting on all training transactions without labels with known-licit-only novelty detection; tune on known validation labels. Reversed scoring is reported separately as label-informed.
- Unknown labels are never relabeled as licit and are excluded from labeled metrics.
- Primary metric: average precision. Anomaly scores are not probabilities.
- Planned structural features: in-degree, out-degree, PageRank, and undirected clustering, computed per completed snapshot.

The audit's initial summaries cover the full dataset; deeper feature exploration uses training and validation only. Conventional Isolation Forest has weak validation ranking performance; the label-informed reversed variant performs substantially better on validation. Validation selection metrics are not final test results.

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
