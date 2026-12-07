# Project: Anomaly Detection

Statistical Learning Theory project investigating whether graph information improves illicit Bitcoin transaction detection on the Elliptic dataset.

## Status and main conclusion

- Completed data auditing, attribute-only baselines, structural-feature comparisons, graph-embedding experiments, temporal evaluation, and report figures.
- **Graph features help, but benefits depend on the model and representation.** Structural features substantially improved selected pipelines; learned embeddings offered limited gains over a strong local-only GB baseline.
- Final report and clean, selected-model modules under `src` remain pending.
- [Consolidated findings](reports/consolidated_findings.md) contains a detailed description of the experiments, results, limitations, and figures.

## Work completed

- **Data audit:** Inspected all three dataset files, labels, missing values, duplicates, distributions, zero counts, IQR, correlations, class differences, and temporal shifts.
- **Attribute-only models:** Isolation Forest, LOF, One-Class SVM, autoencoder, logistic regression, and gradient boosting (GB).
- **Model experiments:** Compared training populations, scoring directions, thresholds, scaling, correlation reduction/PCA, architectures, and model-specific hyperparameter grids.
- **Graph construction:** Built 49 directed snapshots; calculated in-degree, out-degree, PageRank, and undirected clustering. Compared 93 local attributes against 93 local + 4 structural features across six model families.
- **Additional graph representations:** Tested incoming/outgoing neighbor-attribute summaries and extra directed-topology features.
- **Learned embeddings:** Tested GraphSAGE, undirected GCN, direction-aware GCN, and self-supervised link-prediction GCN with downstream GB. Explored aggregation, architecture, early stopping, seeds, and GB tuning.
- **Analysis and reporting:** Compared precision, recall, F1, AP, ROC-AUC, seed variation, and timestamp-wise performance; exported learning curves, heatmaps, confusion matrices, and temporal-shift figures as PNG/PDF. Reviewed related Elliptic studies.

## Main findings

- **Dataset:** 203,769 transactions, 234,355 edges, and 49 timestamps; 4,545 illicit, 42,019 licit, and 157,205 unknown labels. No missing/infinite attributes, duplicate IDs/edges, self-loops, missing endpoints, or cross-timestamp edges were found.
- **Feature audit:** 51/165 attributes had zero training IQR, but none was constant. A seeded training sample contained 92 highly correlated feature pairs. Class separation and temporal shift varied considerably across features.
- **Isolation Forest:** Licit-only fitting with reversed scoring improved validation ranking; direction and threshold selection were label-informed. Correlation reduction was not consistently helpful.
- **Other baselines:** PCA helped LOF validation performance, but precision remained difficult. SVM/autoencoder results depended on training population and scoring; their retained structural comparisons used illicit-only training. Nonlinear GB was stronger than logistic regression.
- **Structural features:** Test F1 improved as below. These are paired experimental configurations, not each family's strongest local-only run across the project.

| Model | Local-only F1 | Local + structural F1 |
|---|---:|---:|
| Isolation Forest | 0.2380 | 0.6306 |
| LOF | 0.1432 | 0.1846 |
| One-Class SVM | 0.2659 | 0.6067 |
| Autoencoder (three-seed mean) | 0.5319 | 0.5683 |
| Logistic regression | 0.4349 | 0.4537 |
| Gradient boosting | 0.6627 | 0.6627 |

- **Metric trade-offs:** Structural features improved F1 but reduced AP for LOF and the mean autoencoder result. GB selected no splits on the four structural features; larger neighbor summaries did not improve the structural-feature pipelines.
- **Embeddings + GB:** Supervised embedding pipelines did not beat the strong local-only GB reference. The reported depth-3 self-supervised hybrid achieved mean test F1 **0.6848**, versus **0.6752** for regularized local-only GB, but lower AP (**0.6406 vs 0.6506**). This hybrid was chosen for highest observed test F1; the later validation-selected depth-4 hybrid was essentially tied with local-only GB.
- **Temporal weakness:** Performance deteriorated after timestamp 42. The reported self-supervised hybrid detected none of the 169 labeled illicit transactions in timestamps 43–49 in any of its three seeds. Graph information did not solve temporal generalization.

## Contributions and comparison with prior studies

- **Model-dependent graph benefits:** Paired comparisons across six families show that four structural features can substantially improve detection, particularly for Isolation Forest and SVM, while adding no benefit to the tested GB baseline.
- **Representation comparison:** We distinguish supplied aggregates, structural features, neighbor summaries, and learned embeddings. More graph information or a more complex encoder did not consistently improve performance.
- **Scoring and temporal diagnostics:** Training population and scoring direction matter; illicit transactions are not necessarily ranked as conventional outliers. Timestamp-wise analysis reveals failures hidden by pooled scores.
- **Scope of contribution:** A reproducible empirical comparison and audit, not a new graph architecture or a claim of state-of-the-art performance. The small observed self-supervised hybrid F1 gain does not establish robust superiority over local-only GB.

| Study | Main finding | Relationship to our results |
|---|---|---|
| **Weber et al. (2019) [1]** | Random Forest with all supplied features achieved illicit F1 **0.788**; adding GCN embeddings raised it to **0.796**. Performance deteriorated after timestamp 43. | We also found a strong tree-based baseline, limited hybrid gains, and late-period deterioration. Our structural-feature experiments additionally show substantial benefits for selected anomaly-detection pipelines. |
| **Han et al. (2026) [2]** | FG-EGCN combines temporal graph evolution, a preserved-attribute branch, adaptive gating, and focal loss; reported F1 **0.774**, versus **0.692** for its EvolveGCN baseline. | Supports investigating how attributes and temporal graph information are combined. Our static encoders and downstream GB do not implement this architecture; its reported improvement is not something our experiments establish. |
| **Our project** | Structural features improved F1 in five families; the reported self-supervised GCN + GB reached mean F1 **0.6848**, versus **0.6752** for local-only GB, but lower AP. | Graph information helps conditionally; robust detection in later timestamps remains unresolved. The reported hybrid choice is test-informed. |

**Comparison limits:** Both papers use timestamps **1–34** for training/model selection and **35–49** for testing; ours uses **1–29**, **30–39**, and **40–49** respectively. Inputs, classifiers, tuning, and seed reporting differ, so these scores are contextual references, not a direct performance ranking. FG-EGCN was stronger than its compared graph baselines, not every method reported in that study.

## Evaluation and limitations

- Train on **1–29**; later experiments use **30–34** for tuning and **35–39** for validation/configuration selection; test on **40–49**. Early experiments pooled validation timestamps 30–39.
- Exclude ID/time from predictors. Keep unknown labels separate; they may provide unsupervised training or graph context, but are never relabeled as licit or included in labeled metrics.
- AP was the initial selection emphasis; later experiments prioritized F1. Thresholds and scoring directions use validation labels where applicable.
- Graph features use completed snapshots; this is not a demonstrated real-time detection system. Supplied aggregate attributes, structural features, and learned embeddings are distinct representations.
- Repeated test inspection and some test-informed choices make results **exploratory**, not independent holdout confirmation. Three-seed means are not ensemble results, and seed ranges are not confidence intervals.

## Notebook guide

- **01:** Download and audit.
- **02–09:** Isolation Forest baselines, diagnostics, scoring, and sample-size experiments.
- **10–15:** LOF, SVM, autoencoder, logistic regression, and GB experiments.
- **16–23:** Graph construction, structural/neighbor-feature comparisons, and consolidated model results.
- **24–28:** GraphSAGE and supervised/self-supervised GCN embedding pipelines with GB.
- **29:** Report figures from saved results and models; no retraining. Requires artifacts from the relevant earlier experiments.

## Local setup

Validated on macOS with Python 3.11.5. From the repository root:

```bash
python3.11 -m venv --prompt SLT-local SLT-local
source SLT-local/bin/activate
python -m pip install -r requirements-lock.txt
python -m ipykernel install --sys-prefix --name slt-local --display-name SLT-local
```

- Open notebooks in Cursor with the Python/Jupyter extensions and select `SLT-local/bin/python`.
- `requirements-lock.txt` records exact development versions; `requirements.txt` lists direct dependencies.
- Notebook 01 downloads the [Elliptic dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) using KaggleHub and reuses existing CSVs in `data/raw/elliptic/`. Authenticate locally if required; never commit credentials.
- `configs/` stores shared settings; `data/processed/` stores generated features; `results/` stores scores and models; `reports/figures/` stores report exports.
- Data, environments, caches, and model artifacts remain local. Notebook outputs are stripped from commits; exported report figures are retained. Dataset terms remain those of its providers.

Configure the notebook clean filter after activating the environment:

```bash
git config filter.clean-notebook.clean 'python scripts/clean_notebook.py'
git config filter.clean-notebook.required true
```

## Dataset and related papers

- **Dataset:** [Elliptic Bitcoin transaction dataset — Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set), containing transaction features, class labels, and directed edges. Notebook 01 downloads it using KaggleHub (`ellipticco/elliptic-data-set`).

**Papers referenced in the comparison:**

- [1] Weber et al. (2019), [Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics](https://arxiv.org/abs/1908.02591).
- [2] Han et al. (2026), [Illicit Bitcoin transaction detection via feature-gated temporal graph learning](https://doi.org/10.1038/s41598-026-53783-y).
