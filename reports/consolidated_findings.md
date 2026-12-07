# Consolidated project findings: Elliptic anomaly detection

**Figure update (6 December 2026):** Figure 01 now shows only stacked transaction counts and temporal split boundaries; the lower prevalence line chart has been removed. Figure 02 now has two panels: feature correlations and the top 10 local class differences. The former aggregate-feature ECDF panel has been removed. Temporal-shift figures are separate. [Jump to the current audit figure](#02_audit_evidence-representative-audit-findings).

Prepared 4 December 2026 (America/Phoenix). **Working evidence document for the future report**, not the final submission. This is separate from the README and notebooks; no experiments were run for this consolidation.

## 1. Main research question and conclusions

**Does transaction-graph information improve illicit-transaction detection beyond local attributes, and under what modeling assumptions?**

- **Yes for several structural-feature pipelines.** The four basic graph features substantially improved Isolation Forest and One-Class SVM test F1; improvements for other families were smaller or metric-dependent.
- **Not uniformly.** Original gradient boosting (GB) ignored those structural features, and larger neighbor-attribute summaries did not improve test F1 over the structural-feature alternatives.
- **Learned representations gave mixed results.** GraphSAGE and supervised GCN embeddings did not beat the strong local-only GB references in the tested pipelines, even after directed representations and GB tuning.
- **Self-supervised embeddings showed small exploratory F1 gains.** The initial matched-settings comparison improved mean test F1 by about 0.0051, mainly because of one seed. Later grids traded F1 against AP. The latest validation-selected hybrid is essentially tied with regularized local-only GB, rather than a clear improvement.
- **Temporal generalization is the main unresolved weakness.** Good tuning/validation scores often did not transfer to later timestamps. The self-supervised hybrids detected none of the 169 labeled illicit transactions in steps 43–49.
- The strongest report is about **model-dependent value of graph information, scoring assumptions, and temporal failure**, not a claim that every graph model wins. Tables and qualifications below support these statements.

## 2. Data audit and what it established

### Dataset files and schema

| File | Meaning | Shape / contents |
|---|---|---|
| `elliptic_txs_features.csv` | Transaction ID, time step, numerical attributes | 203,769 rows × 167 columns: ID + time + 93 local + 72 supplied aggregate attributes; original file has no header |
| `elliptic_txs_classes.csv` | Available transaction labels | One label per transaction: `1` illicit, `2` licit, or `unknown` |
| `elliptic_txs_edgelist.csv` | Directed transaction connections | 234,355 rows × 2 endpoint columns |

A row represents a transaction, not a person or wallet. Feature meanings are anonymized; names such as `local_053` are positional identifiers, not known economic interpretations. IDs are join keys, and time is used for splitting/context; neither is a predictor. Unknown is not a third evaluated class and is never relabeled as licit.

### Integrity, distributions, redundancy and temporal shifts

- **Coverage:** 203,769 transactions, 234,355 edges, 49 time steps. Label counts: 4,545 illicit, 42,019 licit, 157,205 unknown. Most nodes therefore lack a known class label.
- **Integrity checks:** no missing/infinite attribute values, duplicate transaction IDs, duplicate edges, self-loops or missing edge endpoints were found. Edges remain within their time step. Clean formatting does not imply an easy prediction problem.
- **Per-column audit:** count, mean, median, standard deviation, min/max, quartiles, unique counts, zero counts/percentages, IQR, skewness and training-IQR fences were inspected. Skewed distributions and extreme values motivate care with scaling/distance-based models; fence flags do not establish fraud or data errors.
- **Zero IQR:** 51/165 attributes have Q1=Q3 in training, but none is constant. Zero IQR means the middle half has no spread, not that every observation is identical. A zero value is not automatically missing.
- **Potential redundancy:** 92 pairs have absolute Spearman correlation ≥0.95 in a seeded 10,000-row training sample. These are pairs, not 92 removable columns; correlation alone does not determine predictive usefulness.
- **Class distributions:** strongest reported training KS differences include `local_053` (0.6559), `local_055` (0.6482), and `local_041` (0.6439). KS is a distribution-distance measure, not classification accuracy or a causal explanation.
- **Temporal distributions:** train-to-validation KS distances reach 0.9963 for `aggregate_043`, 0.9950 for `aggregate_008`, and 0.9917 for `aggregate_010`. This supports distribution shift in observed features, without identifying its cause.
- Initial integrity summaries cover the complete dataset. Deeper feature exploration used training/validation, excluding the reserved test period. Later experiment diagnostics did inspect test results; these are distinct stages.

Sources: [A1](#a1), [A2](#a2), [A3](#a3), [A4](#a4), [A5](#a5), [A6](#a6); [01_download_and_audit.ipynb](../notebooks/01_download_and_audit.ipynb).

## 3. Evaluation protocol and its evolution

| Role in later experiments | Time steps | Known labels | Illicit | Licit |
|---|---|---:|---:|---:|
| Training | 1–29 | 26,381 | 2,871 | 23,510 |
| Threshold/checkpoint tuning | 30–34 | 3,513 | 591 | 2,922 |
| Later validation; subsequently also configuration selection | 35–39 | 5,486 | 447 | 5,039 |
| Test | 40–49 | 11,184 | 636 | 10,548 |

Training includes 120,804 total nodes, of which 94,423 are unknown. Mixed unsupervised fitting can use all of them without class labels; supervised classifiers use the known classes. Test has 46,647 total nodes, including unknown graph context, but labeled classification metrics use only the 11,184 known labels.

- **Early experiments:** often selected directions/thresholds on all 8,999 known validation labels at 30–39. Later experiments separated 30–34 and 35–39. Do not mix their validation metrics as if the selection histories were identical.
- **Later grids:** many GNN/GB configurations were selected using mean F1 on 35–39. Consequently 35–39 is a selection set in those runs, not an independent final validation estimate. Consult each run manifest instead of treating the initial config file as the final protocol.
- **Metrics:** F1 measures precision/recall at a selected threshold; AP measures ranking across thresholds. ROC-AUC supplies another ranking view. Precision/AP also depend on prevalence. High AP need not imply high F1 at a frozen cutoff, and accuracy alone is misleading with class imbalance.
- **Metric emphasis evolved:** AP was the initial emphasis; later model selection explicitly prioritized F1, often with AP as tie-breaker. Report this change rather than claiming a single pre-registered criterion.
- **Thresholds:** use validation labels, typically the cutoff maximizing F1; latest GB helpers choose the highest cutoff on an exact tie. Test evaluation loads fixed models and thresholds. Score direction selection is also label-informed when applicable.
- **Seeds:** autoencoder and GNN comparisons retain seeds 42/7/21. Tables report arithmetic means of per-seed metrics, not predictions averaged into an ensemble. A fractional mean TP/FP is an average count.
- **Test limitation:** many sequential experiments inspected the same test period; some earlier choices were test-informed. Even when each individual evaluation froze its threshold, the overall study is exploratory, not fresh independent holdout confirmation.

### Training populations are part of the method

| Paired structural-feature experiment | Training population | Important qualification |
|---|---|---|
| Isolation Forest | Known licit only | Reversed scoring/threshold informed by validation labels |
| LOF | Known licit only | Novelty detection, StandardScaler + PCA16, conventional scoring |
| One-Class SVM | Known illicit only | Similarity to the illicit training distribution, not conventional normal-only anomaly detection |
| Autoencoder | Known illicit only | Low reconstruction error can indicate similarity to illicit examples; three seeds |
| Logistic regression / GB | Both known classes | Supervised classifiers |
| Supervised GNNs | Both known classes in loss; all nodes as context | Supervised embeddings; no out-of-fold training embeddings |
| Self-supervised GCN | Training graph links/non-links | Encoder objective/checkpoint selection uses no illicit/licit targets; downstream GB is supervised |

Different families have different training populations and preprocessing. Cross-family rankings compare full pipelines; the within-family local-versus-graph pairs provide the cleaner feature comparison.

## 4. What the model experiments taught us

### Isolation Forest: scoring direction and training assumptions

- Conventional local-attribute validation AP was 0.0757, below validation illicit prevalence 0.1153. Changing contamination shifts the decision boundary; it does not repair underlying ranking for an otherwise unchanged fitted forest.
- Reversing the score produced validation AP 0.5518 for mixed fitting and 0.6768 for licit-only fitting. This indicates inverse ranking in these experiments, not that every anomaly detector should be reversed.
- One historical licit-only reversed configuration achieved validation precision 0.9050, recall 0.5780 and F1 0.7055. Its frozen test F1 was 0.3346, with high precision but recall only 0.2044; all detections were in40–42. This is a different configuration from the paired graph-feature local baseline below.
- Correlation reduction from93 to49 features was not uniformly helpful: reversed mixed AP improved 0.5518→0.6246 while F1 fell 0.6670→0.6244; reversed licit-only AP fell 0.6768→0.5698 and F1 0.7055→0.5995.
- Other experiments varied max_features, max_samples, contamination, thresholds and supplied aggregates. Larger samples or more inputs did not guarantee improved temporal transfer. Retain the notebook-specific results rather than combining incompatible “best” rows.
- Correct terminology: **label-informed reversed Isolation Forest**. Unsupervised forest fitting does not make the entire label-tuned pipeline strictly unsupervised.

Sources: [M1](#m1); notebooks [02_isolation_forest_baseline.ipynb](../notebooks/02_isolation_forest_baseline.ipynb), [03_isolation_forest_diagnostics.ipynb](../notebooks/03_isolation_forest_diagnostics.ipynb), [05_isolation_forest_reversed_validation.ipynb](../notebooks/05_isolation_forest_reversed_validation.ipynb), [06_isolation_forest_frozen_test.ipynb](../notebooks/06_isolation_forest_frozen_test.ipynb), [07_isolation_forest_licit_sample_sizes.ipynb](../notebooks/07_isolation_forest_licit_sample_sizes.ipynb), [08_isolation_forest_licit_all_features_sample_sizes.ipynb](../notebooks/08_isolation_forest_licit_all_features_sample_sizes.ipynb), [09_isolation_forest_sample_sizes_test.ipynb](../notebooks/09_isolation_forest_sample_sizes_test.ipynb).

### LOF: dimensionality and distance matter, but precision remained difficult

- Tested licit-only and mixed training, local versus supplied aggregates, neighbor counts, conventional/reversed scores, scaling/reductions and distance metrics. Reversal was not a universal remedy.
- On historical validation30–39, PCA10 improved conventional local LOF F1 **0.3118→0.3464** and AP **0.1747→0.2227**.
- **Correction to a simplified conversational takeaway:** PCA10 + cosine gave F1 **0.3504**, slightly above Euclidean **0.3464**, but lower AP **0.2120 vs0.2227**, more false positives and longer measured runtime. “Cosine was uniformly worse” is not supported.
- A training scree/variance-guided component comparison included10/12/14/16/24/29;16 was selected by validation F1. The heuristic elbow alone was not the final classifier selection criterion. PCA variance preservation is not the same as illicit-class separation.
- Mixed training and supplied aggregates did not solve low precision. The later paired graph experiment uses licit-only PCA16; do not substitute the earlier non-PCA test result for its local control.

Sources: [M2](#m2), [M3](#m3), [M4](#m4); [11_lof_mixed_training.ipynb](../notebooks/11_lof_mixed_training.ipynb).

### SVM, autoencoder, logistic regression and GB

- **SVM:** tested nu×gamma, scaling, training windows, mixed/licit/illicit populations and recall-constrained thresholds. StandardScaler outperformed the tested RobustScaler setup; recent-only fitting was not a general solution. Some models had useful early-test ranking but poor frozen-threshold recall; late ranking was near chance as well. The graph comparison subsequently used illicit-only fitting.
- **Autoencoder:** tested training populations, reconstruction-score direction, architecture and seeds. A small93→16→4→16→93 model was competitive; larger networks did not consistently improve the tested validation result. Results varied across seeds. Low reconstruction error means similarity to the fitted distribution, not an intrinsic illicit/licit definition.
- **Logistic regression:** supplied a supervised linear comparator, with penalty/regularization and feature-set experiments. Its graph-feature gains were modest, and the nonlinear GB reference was substantially stronger.
- **GB:** depth, learning rate, iteration count, minimum leaf size and L2 were explored. Original local-only depth2/lr0.01/400/leaf100/L2=0 became a stable reference. Later regularized local-only depth5/lr0.01/400/leaf200/L2=10 improved observed test F1 to0.6752. Settings selected for local attributes were not assumed optimal for embedding inputs; later hybrid tuning tested that explicitly.
- **Interpretation:** observed training-population and score-direction effects motivate hypotheses about typicality, density and temporal changes. They do not prove that illicit transactions are universally “normal,” that a particular algorithm is broken, or that specific anonymized columns have known financial meanings.

Sources: [12_one_class_svm.ipynb](../notebooks/12_one_class_svm.ipynb), [13_autoencoder.ipynb](../notebooks/13_autoencoder.ipynb), [14_logistic_regression.ipynb](../notebooks/14_logistic_regression.ipynb), [15_gradient_boosted_trees.ipynb](../notebooks/15_gradient_boosted_trees.ipynb), [27_gradient_boost_directed_gcn_embeddings.ipynb](../notebooks/27_gradient_boost_directed_gcn_embeddings.ipynb); [T3](#t3).

## 5. Graph construction and feature comparisons

### Representation choices

- Constructed49 separate directed snapshots. No cross-step edges were found. Each snapshot has one weak component and no isolates; component size is constant within a snapshot, so it was audit-only in the primary comparison.
- Primary graph features: in-degree, out-degree, directed PageRank and undirected clustering. The local+graph comparison has97 inputs versus93 local attributes. Graph statistics use all nodes/edges in the completed snapshot, without class labels.
- This is a **completed-snapshot** prediction setting, not demonstrated real-time detection. A lack of cross-time edges means training labels cannot simply be propagated along graph paths into later snapshots.
- Supplied72 aggregates, four structural features, custom188 neighbor summaries,13 extra directed-topology features, and learned embeddings are different representations; do not merge them under one “graph features” label.

### Paired structural-feature results

Test40–49; autoencoder is a three-seed mean. The local controls here are those of the paired experiments, not the strongest local-only runs chosen across the entire project.

| Model | Local F1 | +Graph F1 | Local AP | +Graph AP | Local recall | +Graph recall |
| --- | --- | --- | --- | --- | --- | --- |
| Isolation Forest | 0.2380 | 0.6306 | 0.4204 | 0.5183 | 0.1368 | 0.4764 |
| LOF | 0.1432 | 0.1846 | 0.2753 | 0.1597 | 0.6242 | 0.5708 |
| SVM | 0.2659 | 0.6067 | 0.5790 | 0.5836 | 0.1541 | 0.4403 |
| Autoencoder | 0.5319 | 0.5683 | 0.5934 | 0.5811 | 0.4481 | 0.4570 |
| Logistic regression | 0.4349 | 0.4537 | 0.1997 | 0.2143 | 0.5362 | 0.5472 |
| Gradient boosting | 0.6627 | 0.6627 | 0.6207 | 0.6207 | 0.5299 | 0.5299 |

- IF improves both ranking and thresholded detection substantially. SVM shows a large recall/F1 gain but a small AP change, indicating that the operating point matters greatly.
- Autoencoder and LOF F1 improve while AP declines; the autoencoder effect varies by seed. These are not uniformly better rankings.
- Logistic regression improves modestly. GB predictions are identical; its trees selected zero of the four graph features.

Sources: [G1](#g1), [G3](#g3); [23_graph_comparison_summary.ipynb](../notebooks/23_graph_comparison_summary.ipynb).

### Neighbor summaries and extra directed topology

Incoming/outgoing means of93 local attributes plus two empty-neighborhood flags add188 columns. Combined dimensions are281 (local+neighbor) or285 (local+structural+neighbor). Test F1:

| Model | Local + structural | Local + neighbor means | Local + structural + neighbor means |
| --- | --- | --- | --- |
| Autoencoder | 0.5683 | 0.3123 | 0.3223 |
| Gradient boosting | 0.6627 | 0.6623 | 0.6623 |
| Isolation Forest | 0.6306 | 0.2661 | 0.1861 |
| LOF | 0.1846 | 0.0448 | 0.0458 |
| Logistic regression | 0.4537 | 0.3241 | 0.3095 |
| SVM | 0.6067 | 0.2725 | 0.2712 |

- No tested family improved test F1 over its local+structural version. Some late-period recalls rose at the cost of many false positives. These conclusions concern this construction and the tested fixed settings, not all possible neighborhood encodings.
-13 extra directed topology features covered unique upstream/downstream reachability within two hops, degree balance, directional neighbor-degree statistics and empty-neighborhood flags. Local+13 gave exactly the original GB predictions; all13 received zero splits. Original graphs were unchanged.
- The later top5/top10/top20 supplied-aggregate selection experiment was explicitly deleted at the user's request. It is not included as a retained, reproducible result. Earlier all-aggregate experiments remain in their original notebooks.

Sources: [G2](#g2), [G4](#g4), [G5](#g5); [16_graph_construction.ipynb](../notebooks/16_graph_construction.ipynb) and [17_gradient_boost_graph_features.ipynb](../notebooks/17_gradient_boost_graph_features.ipynb).

## 6. GNNs and GB embedding experiments

### What was tested

- **GraphSAGE:** mean/max/learned-pooling aggregation, depth, width/dropout and longer training. Mean performed best overall in the tested aggregation comparison. Extending the initial200-epoch budget improved results; three layers were seed-sensitive. The selected width64/dropout0.5 neural head had test mean F1 about0.5766; this is distinct from GB on its embeddings.
- **Undirected GCN:** a two-layer32-dimensional supervised encoder with a binary head; all nodes provide context, known training labels provide loss. GB was tested on embeddings alone and on local+embeddings. Undirected GCN and GraphSAGE comparisons used different widths/tuning histories, so they are not equal-capacity architecture ablations.
- **Directed supervised GCN:** separate incoming/outgoing transformations and a self-node path. This changes parameter count/self processing as well as direction; attribution solely to direction is unsupported.
- **Early stopping:** two original directed seeds selected epochs6 and11 and stopped at31 and36. Minimum150 epochs/patience50 allowed tuning AP to rise from about0.31–0.33 to0.95. Yet later-validation and test GB performance worsened. Fixing premature stopping did not establish better temporal generalization.
- **Architecture/GB tuning:**16/32/64 dimensions × dropout0.1/0.3/0.5 selected16/0.5 by mean downstream GB F1 on35–39. Subsequent GB depth/rate and leaf/L2 grids improved the supervised hybrid modestly, but it remained below local-only GB.
- **Self-supervised GCN:** two16-unit directed layers/dropout0.5 trained to reconstruct links with separate source/destination decoder maps.10% of edges within each training snapshot were held out for checkpoint selection; negatives were sampled within the same snapshot, excluding actual edges/self-links and reserved validation negatives. No illicit/licit targets entered encoder loss or checkpoint selection. The reused scaler was fitted on known training rows; downstream GB remains supervised.
- Self-supervised held-out-link AP was0.6385/0.6334/0.6305. Its evaluation is balanced links/non-links, **not illicit-class AP**. Full completed-snapshot edges were restored for frozen node embedding extraction after checkpoint selection. This is not a prospective unseen-link deployment test.

Sources: notebooks24–28; detailed paths in the source index.

### GB/embedding test results

All learned-embedding rows below are means across seeds42/7/21. Local-only models are single deterministic runs. These are pipeline comparisons with differing training objectives and tuning budgets, not one controlled ablation.

| Pipeline | Precision | Recall | F1 | AP | Evidence |
| --- | --- | --- | --- | --- | --- |
| Original local-only GB | 0.8845 | 0.5299 | 0.6627 | 0.6207 | [G1](#g1) |
| Regularized local-only GB | 0.8013 | 0.5833 | 0.6752 | 0.6506 | [E6](#e6) |
| Local + supervised GraphSAGE | 0.6316 | 0.5362 | 0.5781 | 0.5997 | [E1](#e1) |
| Local + undirected supervised GCN | 0.6212 | 0.5765 | 0.5924 | 0.6248 | [E2](#e2) |
| Local + initial directed supervised GCN | 0.7160 | 0.5639 | 0.6240 | 0.6222 | [E3](#e3) |
| Directed GCN, revised stopping | 0.7023 | 0.5508 | 0.6165 | 0.6073 | [E4](#e4) |
| Directed GCN, architecture-grid selection | 0.7066 | 0.5592 | 0.6217 | 0.6248 | [E5](#e5) |
| Directed GCN, regularized GB | 0.7526 | 0.5503 | 0.6350 | 0.6211 | [E6](#e6) |
| Self-supervised GCN + initial GB | 0.8378 | 0.5765 | 0.6829 | 0.6292 | [S1](#s1) |
| Matched local control for initial self-supervised hybrid | 0.8243 | 0.5755 | 0.6778 | 0.6289 | [S1](#s1) |
| Self-supervised GCN + GB, depth3/lr0.01/400 | 0.8446 | 0.5760 | 0.6848 | 0.6406 | [S2](#s2) |
| Self-supervised GCN + GB, latest depth4/400 selection | 0.8086 | 0.5812 | 0.6762 | 0.6502 | [S3](#s3) |

### Interpreting the self-supervised gain correctly

- The first matched-settings comparison is F1 **0.6778 local-only vs0.6829 hybrid**. AP is nearly unchanged (0.6289→0.6292). Hybrid seed F1 values0.6772/0.6944/0.6771 show the average gain is mainly from seed7; two seeds slightly trail the matched control. The control was added after the initial result, so this remains exploratory.
- Tuning only the hybrid's GB selected depth3/lr0.01/400 and yielded mean test F1 **0.6848**. The previous matched control no longer matches those settings; local-only was not retrained in this follow-up, as requested.
- The next depth×iterations grid selected **depth4/400**, using validation F1 **0.9077** versus depth3/400 **0.9056**. Its test F1 fell to **0.6762**, while AP rose to **0.6502**. More iterations did not consistently help.
- **Do not call0.6848 the final independently selected test result.** It is the higher observed test F1 of an earlier validation-selected stage. The latest grid selected depth4/400. Choosing the older configuration now because of test F1 is test-informed selection and must be labeled accordingly.
- Neither small mean gains nor individual-seed wins establish statistical significance. No formal significance or uncertainty analysis supporting superiority has been performed.

### Configuration register for report tables

| Role | GB depth / learning rate / iterations / minimum leaf / L2 | Representation / selection status |
|---|---|---|
| Original reference | 2 /0.01 /400 /100 /0 |93 local; preserved historical reference |
| Regularized local reference |5 /0.01 /400 /200 /10 |93 local; selected in conditional regularization grid |
| Initial matched local control |3 /0.005 /400 /200 /10 |93 local; control for initial self-supervised hybrid |
| Regularized supervised directed hybrid |3 /0.005 /400 /200 /10 |93 local +16 supervised embeddings; three seeds |
| Initial self-supervised hybrid |3 /0.005 /400 /200 /10 |93 local +16 link-trained embeddings; three seeds |
| Earlier self-supervised GB-grid selection |3 /0.01 /400 /200 /10 |Highest observed mean test F1 among these highlighted hybrid stages; not latest selection |
| Latest self-supervised depth/iteration selection |4 /0.01 /400 /200 /10 |Latest validation-selected configuration |

Common GB settings: `max_leaf_nodes=None`, `class_weight=None`, `early_stopping=False`, `random_state=42`. GNN/autoencoder seeds are separate from the fixed GB seed. Encoder models and GB thresholds are saved per seed.

Sources: [S1](#s1), [S2](#s2), [S3](#s3), [S4](#s4), [S6](#s6), [S7](#s7), [S8](#s8); [27_gradient_boost_directed_gcn_embeddings.ipynb](../notebooks/27_gradient_boost_directed_gcn_embeddings.ipynb) and [28_gradient_boost_self_supervised_embeddings.ipynb](../notebooks/28_gradient_boost_self_supervised_embeddings.ipynb).

## 7. Temporal findings: the persistent limitation

- Labeled illicit prevalence is **11.53%** over early combined validation30–39, **5.69%** over test40–49, **10.38%** in40–42 (467/4,497), and **2.53%** in43–49 (169/6,687).
- The40–42 versus43–49 grouping was motivated by observed results; it is descriptive, not a pre-specified change-point test. Individual snapshots45 and46 contain only5 and2 known illicit transactions, so single-step metrics can be unstable.
- SVM diagnostics distinguish two problems: early-test ranking can be informative while a validation threshold yields poor recall; in later snapshots, AP near prevalence and ROC-AUC near0.5 show that threshold adjustment alone will not solve the ranking problem.
- Latest self-supervised depth4 hybrid: early-period mean F1 **0.8508**; late period **0 TP /55.33 FP**, F1 **0**. Original local-only: late **1 TP /31 FP**. Regularized depth5 local-only: late **1 TP /61 FP**.
- Thus a respectable pooled test score does not imply reliable coverage across time. Include timestamp and pooled early/late results alongside the main table.
- **Hypotheses, not established causes:** feature/covariate changes, changing class-conditional patterns, unknown-label selection bias, inherited hyperparameters, or score/threshold transfer could contribute. These experiments do not establish an external event, causal mechanism, or a particular concept-drift subtype.

Sources: [T1](#t1), [T2](#t2), [T3](#t3), [S5](#s5); [12_one_class_svm.ipynb](../notebooks/12_one_class_svm.ipynb).

## 8. Reporting limitations and claims to avoid

1. Repeated test inspection means exploratory results, not a fresh final holdout. Frozen thresholds per run do not remove adaptive model-selection bias across the study.
2. Later validation was reused for many grids. A higher35–39 score may reflect selection pressure; it is not guaranteed temporal robustness.
3. Known labels are a subset of transactions. Results describe labeled evaluation rows; unknowns are not verified negatives, and full-population fraud performance is not established.
4. Graph context assumes complete snapshots. Do not claim online detection, causal direction effects, or access to future snapshot edges at prediction time in a real deployment.
5. Cross-family pipelines differ in training populations, preprocessing, features and tuning budgets. Distinguish paired feature comparisons from broader benchmark tables.
6. AP/F1 improvements are not interchangeable. Preserve precision, recall and false-positive counts; do not cite encoder link AP as illicit-class AP.
7. Report seed means and ranges, not the best seed as a selected model. Seed variability is not a formal confidence interval.
8. Supervised training embeddings were not out-of-fold. Self-supervised training reconstruction used observed training edges in message passing, with held-out edges removed for checkpoint evaluation; these assumptions belong in Methods.
9. Some runs reached epoch caps. Do not equate hitting a cap with convergence. Larger/deeper is not uniformly better in the tested grids.
10. No retained Random Forest experiment is part of this comparison. Isolation Forest is not Random Forest. Do not include planned or deleted work as completed evidence.
11. The original paper's split/features and other publications' protocols can differ. External results need separate source verification and protocol matching before inclusion; this consolidation is grounded in local project evidence, not a literature review.

### Comparison with the original Elliptic paper

Comparison with Weber et al., *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics* (2019). This is a comparison of findings, **not a matched benchmark or reproduction**.

| Aspect | Original paper | Our project |
|---|---|---|
| Evaluation protocol | Train 1–34; test 35–49. | Train 1–29; tuning/selection 30–39; test 40–49. Repeated test inspection makes the study exploratory. |
| Strong attribute-based baseline | Random Forest with all supplied features: illicit F1 **0.788**; GCN **0.628**, Skip-GCN **0.705**. | Regularized **Local-only GB**: F1 **0.6752**, AP **0.6506**; stronger than our supervised embedding pipelines. |
| Tree classifier + embeddings | All-feature Random Forest + GCN: F1 **0.796**, versus **0.788** without embeddings. | **GB + self-supervised GCN**: mean F1 **0.6848**, AP **0.6406**. Observed F1 is higher than local-only GB, but AP is lower. |
| Graph-derived attributes | Supplied neighborhood aggregates improved the tested attribute-based classifiers. | Four structural features improved F1 in five model families, but GB ignored them. Custom neighbor summaries did not improve the structural-feature pipelines. These representations differ from supplied aggregates. |
| Temporal deterioration | Reports poor performance after timestamp 43, associated with a dark-market shutdown; repeatedly retrained Random Forest also struggled. | Selected self-supervised hybrid detected **0 of 169** known illicit transactions in 43–49 in each seed. Similar timing does not independently establish the cause. |
| Feature definition | Local inputs include the timestamp; all-feature inputs add 72 supplied aggregates. | Retained local inputs are 93 attributes, excluding timestamp and ID; structural features and learned embeddings are separate additions. |

**Interpretation:** Both studies find strong tree-based baselines and difficult temporal generalization. Our small observed hybrid F1 gain does not demonstrate superiority over the paper or a reliable improvement over local-only GB. The reported depth-3 hybrid was chosen for highest observed mean test F1 across configurations; its three-seed mean is not an ensemble or a best-seed result. The two embedding comparisons also differ in classifier, encoder objective, input features, and tuning history.

Paper evidence: [Table 1 and experimental protocol](https://arxiv.org/html/1908.02591#S4), [feature definitions](https://arxiv.org/html/1908.02591#S2), and [discussion](https://arxiv.org/html/1908.02591#S5). Our evidence: [structural-feature comparisons](#5-graph-construction-and-feature-comparisons), [embedding results](#6-gnns-and-gb-embedding-experiments), and [temporal findings](#7-temporal-findings-the-persistent-limitation).

## 9. Suggested submission structure and remaining work

**Report structure:** research question → dataset/audit → temporal protocol and training populations → attribute-only experiments → paired structural features → neighbor summaries → supervised/self-supervised embeddings → temporal failure analysis → limitations/conclusions.

**Figures/tables to prepare from saved outputs:**

- Schema and temporal split diagram; labels/prevalence per step.
- Distribution/correlation/KS examples from the audit, with feature anonymity and exploration scope stated.
- Paired local-versus-structural F1 and AP plots across six families.
- Separate GB/embedding comparison, showing all seeds and stage-specific selection status.
- Precision–recall and timestamp curves for a frozen shortlist; annotate the sparse late illicit counts.
- A concise experiment inventory appendix rather than placing every grid in the main narrative.

**Remaining decisions/work (not performed here):** agree a report shortlist and how to label historical versus latest selections; produce figures; independently rerun/clean the chosen pipelines under `src` only when instructed; verify literature citations; package the report and slides. A fresh untouched external/later dataset would be needed for new independent confirmation. Do not silently manufacture one from the already inspected test period.

**Draft conclusion:** Graph structural information substantially improved some anomaly/one-class pipelines, but its benefits depended on model, feature representation, scoring direction and operating point. Strong supervised local-feature GB was difficult to improve. Self-supervised directed embeddings produced small exploratory F1 gains in some configurations, while broad temporal generalization—especially after step42—remained unresolved.

## 10. Notebook map and evidence index

The document is a readable consolidation, not a replacement for raw metrics or manifests. Local data/results are ignored by Git and may not travel with a checkout. Notebook Git filtering also removes saved outputs; reproduce outputs in SLT-local when preparing a distributable submission. Treat source paths below as local evidence, not public downloadable links.

| Notebooks | Scope |
| --- | --- |
| 01 | Download, schema/integrity audit, distributions, redundancy, class/temporal shifts |
| 02–09 | Isolation Forest baselines, diagnostics, reduction, reversal, sampling and frozen tests |
| 10–11 | LOF populations, neighbors, scaling/reduction, distances/PCA |
| 12–15 | SVM, autoencoder, logistic regression and GB attribute baselines/tuning |
| 16 | Structural, neighbor-summary and directed-topology construction |
| 17–22 | Per-family local-versus-graph and neighbor comparisons |
| 23 | Cross-family saved-results summary |
| 24 | GraphSAGE classifier, training duration, architecture and aggregation |
| 25–26 | GB + GraphSAGE / undirected GCN embeddings |
| 27 | Directed supervised GCN, stopping, architecture grid, GB tuning |
| 28 | Self-supervised link embeddings, matched control and GB grids |

### Notebook links

- [01_download_and_audit.ipynb](../notebooks/01_download_and_audit.ipynb)
- [02_isolation_forest_baseline.ipynb](../notebooks/02_isolation_forest_baseline.ipynb)
- [03_isolation_forest_diagnostics.ipynb](../notebooks/03_isolation_forest_diagnostics.ipynb)
- [04_isolation_forest_correlation_reduction.ipynb](../notebooks/04_isolation_forest_correlation_reduction.ipynb)
- [05_isolation_forest_reversed_validation.ipynb](../notebooks/05_isolation_forest_reversed_validation.ipynb)
- [06_isolation_forest_frozen_test.ipynb](../notebooks/06_isolation_forest_frozen_test.ipynb)
- [07_isolation_forest_licit_sample_sizes.ipynb](../notebooks/07_isolation_forest_licit_sample_sizes.ipynb)
- [08_isolation_forest_licit_all_features_sample_sizes.ipynb](../notebooks/08_isolation_forest_licit_all_features_sample_sizes.ipynb)
- [09_isolation_forest_sample_sizes_test.ipynb](../notebooks/09_isolation_forest_sample_sizes_test.ipynb)
- [10_lof.ipynb](../notebooks/10_lof.ipynb)
- [11_lof_mixed_training.ipynb](../notebooks/11_lof_mixed_training.ipynb)
- [12_one_class_svm.ipynb](../notebooks/12_one_class_svm.ipynb)
- [13_autoencoder.ipynb](../notebooks/13_autoencoder.ipynb)
- [14_logistic_regression.ipynb](../notebooks/14_logistic_regression.ipynb)
- [15_gradient_boosted_trees.ipynb](../notebooks/15_gradient_boosted_trees.ipynb)
- [16_graph_construction.ipynb](../notebooks/16_graph_construction.ipynb)
- [17_gradient_boost_graph_features.ipynb](../notebooks/17_gradient_boost_graph_features.ipynb)
- [18_svm_graph_features.ipynb](../notebooks/18_svm_graph_features.ipynb)
- [19_autoencoder_graph_features.ipynb](../notebooks/19_autoencoder_graph_features.ipynb)
- [20_isolation_forest_graph_features.ipynb](../notebooks/20_isolation_forest_graph_features.ipynb)
- [21_lof_graph_features.ipynb](../notebooks/21_lof_graph_features.ipynb)
- [22_logistic_regression_graph_features.ipynb](../notebooks/22_logistic_regression_graph_features.ipynb)
- [23_graph_comparison_summary.ipynb](../notebooks/23_graph_comparison_summary.ipynb)
- [24_graphsage.ipynb](../notebooks/24_graphsage.ipynb)
- [25_gradient_boost_graphsage_embeddings.ipynb](../notebooks/25_gradient_boost_graphsage_embeddings.ipynb)
- [26_gradient_boost_gcn_embeddings.ipynb](../notebooks/26_gradient_boost_gcn_embeddings.ipynb)
- [27_gradient_boost_directed_gcn_embeddings.ipynb](../notebooks/27_gradient_boost_directed_gcn_embeddings.ipynb)
- [28_gradient_boost_self_supervised_embeddings.ipynb](../notebooks/28_gradient_boost_self_supervised_embeddings.ipynb)

### Saved evidence

<a id="a1"></a>**A1:** [data/processed/audit/audit_summary.json](../data/processed/audit/audit_summary.json)

<a id="a2"></a>**A2:** [data/processed/audit/exploration/training_feature_summary.csv](../data/processed/audit/exploration/training_feature_summary.csv)

<a id="a3"></a>**A3:** [data/processed/audit/exploration/high_correlation_pairs.csv](../data/processed/audit/exploration/high_correlation_pairs.csv)

<a id="a4"></a>**A4:** [data/processed/audit/exploration/training_class_differences.csv](../data/processed/audit/exploration/training_class_differences.csv)

<a id="a5"></a>**A5:** [data/processed/audit/exploration/train_validation_shift.csv](../data/processed/audit/exploration/train_validation_shift.csv)

<a id="a6"></a>**A6:** [data/processed/audit/split_counts.csv](../data/processed/audit/split_counts.csv)

<a id="m1"></a>**M1:** [results/metrics/isolation_forest_reversed_reduced/validation_comparison.csv](../results/metrics/isolation_forest_reversed_reduced/validation_comparison.csv)

<a id="m2"></a>**M2:** [results/metrics/lof_pca/validation_comparison.csv](../results/metrics/lof_pca/validation_comparison.csv)

<a id="m3"></a>**M3:** [results/metrics/lof_pca_cosine/validation_comparison.csv](../results/metrics/lof_pca_cosine/validation_comparison.csv)

<a id="m4"></a>**M4:** [results/metrics/lof_pca_scree/run_manifest.json](../results/metrics/lof_pca_scree/run_manifest.json)

<a id="g1"></a>**G1:** [results/metrics/graph_comparison_summary/family_mean_metrics.csv](../results/metrics/graph_comparison_summary/family_mean_metrics.csv)

<a id="g2"></a>**G2:** [results/metrics/neighbor_comparison_summary/test_f1.csv](../results/metrics/neighbor_comparison_summary/test_f1.csv)

<a id="g3"></a>**G3:** [data/processed/graph/manifest.json](../data/processed/graph/manifest.json)

<a id="g4"></a>**G4:** [results/metrics/gradient_boosted_trees_directed_test/test_comparison.csv](../results/metrics/gradient_boosted_trees_directed_test/test_comparison.csv)

<a id="g5"></a>**G5:** [results/metrics/gradient_boosted_trees_directed/feature_split_counts.csv](../results/metrics/gradient_boosted_trees_directed/feature_split_counts.csv)

<a id="e1"></a>**E1:** [results/metrics/gradient_boosted_trees_graphsage_test/mean_comparison.csv](../results/metrics/gradient_boosted_trees_graphsage_test/mean_comparison.csv)

<a id="e2"></a>**E2:** [results/metrics/gradient_boosted_trees_gcn_test/mean_comparison.csv](../results/metrics/gradient_boosted_trees_gcn_test/mean_comparison.csv)

<a id="e3"></a>**E3:** [results/metrics/gradient_boosted_trees_directed_gcn_test/pipeline_comparison.csv](../results/metrics/gradient_boosted_trees_directed_gcn_test/pipeline_comparison.csv)

<a id="e4"></a>**E4:** [results/metrics/gradient_boosted_trees_directed_gcn_stopping_test/mean_comparison.csv](../results/metrics/gradient_boosted_trees_directed_gcn_stopping_test/mean_comparison.csv)

<a id="e5"></a>**E5:** [results/metrics/directed_gcn_grid_test/mean_comparison.csv](../results/metrics/directed_gcn_grid_test/mean_comparison.csv)

<a id="e6"></a>**E6:** [results/metrics/directed_gcn_gb_regularization_test/mean_comparison.csv](../results/metrics/directed_gcn_gb_regularization_test/mean_comparison.csv)

<a id="s1"></a>**S1:** [results/metrics/self_supervised_gcn_gb_test/comparison_with_matched_control.csv](../results/metrics/self_supervised_gcn_gb_test/comparison_with_matched_control.csv)

<a id="s2"></a>**S2:** [results/metrics/self_supervised_gcn_gb_grid_test/mean_comparison.csv](../results/metrics/self_supervised_gcn_gb_grid_test/mean_comparison.csv)

<a id="s3"></a>**S3:** [results/metrics/self_supervised_gcn_gb_depth_iterations_test/mean_comparison.csv](../results/metrics/self_supervised_gcn_gb_depth_iterations_test/mean_comparison.csv)

<a id="s4"></a>**S4:** [results/metrics/self_supervised_gcn_gb_depth_iterations/run_manifest.json](../results/metrics/self_supervised_gcn_gb_depth_iterations/run_manifest.json)

<a id="s5"></a>**S5:** [results/metrics/self_supervised_gcn_gb_depth_iterations_test/period_means.csv](../results/metrics/self_supervised_gcn_gb_depth_iterations_test/period_means.csv)

<a id="s6"></a>**S6:** [results/metrics/self_supervised_gcn/summary.csv](../results/metrics/self_supervised_gcn/summary.csv)

<a id="s7"></a>**S7:** [results/metrics/self_supervised_gcn/run_manifest.json](../results/metrics/self_supervised_gcn/run_manifest.json)

<a id="s8"></a>**S8:** [results/metrics/self_supervised_gcn_gb_test/test_comparison.csv](../results/metrics/self_supervised_gcn_gb_test/test_comparison.csv)

<a id="t1"></a>**T1:** [results/metrics/directed_gcn_gb_regularization_test/period_means.csv](../results/metrics/directed_gcn_gb_regularization_test/period_means.csv)

<a id="t2"></a>**T2:** [results/metrics/gradient_boosted_trees_graph_test/metrics_by_period.csv](../results/metrics/gradient_boosted_trees_graph_test/metrics_by_period.csv)

<a id="t3"></a>**T3:** [results/metrics/one_class_svm_temporal_diagnostics](../results/metrics/one_class_svm_temporal_diagnostics)

### Editorial notes

- Earlier notebook/README status statements such as “not yet evaluated” may be historical and superseded by later cells. This document distinguishes those stages rather than rewriting the experiment history.
- No README, notebook, model, source module or Git history was changed for this consolidation. No models were fitted and no new test evaluation was run.

<!-- GENERATED_FIGURE_GALLERY -->

## 11. Figures for the report (6 December 2026)

Generated by [notebook 29](../notebooks/29_report_figures.ipynb) from saved histories, predictions and model artifacts. No training or threshold tuning was run. Seven main figures and ten additional figure exports are available; selected comparisons, candidates, and optional diagnostics are distinguished below. All exports are provided as 300-dpi PNG and vector PDF. These are report assets, not a drafted final report.

### Main figures

#### 01_dataset_temporal_split: Dataset coverage and temporal split

![Dataset coverage and temporal split](figures/01_dataset_temporal_split.png)

Stacked counts show known licit, known illicit, and unknown-label transactions at all 49 timestamps. Counts include all nodes; unknowns are not treated as licit. Dashed boundaries show the later experimental protocol: training 1–29, tuning 30–34, later validation/selection 35–39, and test 40–49. Early experiments pooled 30–39 for validation.

[PDF](figures/01_dataset_temporal_split.pdf) · [PNG](figures/01_dataset_temporal_split.png)

#### 02_audit_evidence: Representative audit findings

![Representative audit findings](figures/02_audit_evidence.png)

Correlation matrix is from the saved seeded training sample. The right panel ranks the top 10 of 93 local features by the saved training-set KS statistic comparing known licit and illicit transactions (unknown labels excluded). Larger KS indicates greater class-distribution separation, not predictive accuracy; these strongest differences are not representative of every feature. Temporal shift is presented separately in supplements A8–A10. No test observations enter this figure. These descriptive differences do not establish causality. Feature identities remain anonymized.

[PDF](figures/02_audit_evidence.pdf) · [PNG](figures/02_audit_evidence.png)

#### 03_methodology: Methodology overview

![Methodology overview](figures/03_methodology.png)

Conceptual diagram of the implemented comparisons. It summarizes the later split protocol, not a claim that every historical run used identical selection rules. Supervised GNNs use known labels for loss; self-supervised encoders use link reconstruction. All final GB classifiers use known training classes.

[PDF](figures/03_methodology.pdf) · [PNG](figures/03_methodology.png)

#### 04_structural_comparison: Local attributes versus local + structural features

![Local attributes versus local + structural features](figures/04_structural_comparison.png)

Within-family paired experiments. Annotations are absolute metric differences. Autoencoder large markers are means; small points retain all three seeds. Training populations and preprocessing differ across families. F1 gains do not necessarily imply AP gains.

[PDF](figures/04_structural_comparison.pdf) · [PNG](figures/04_structural_comparison.png)

#### 05_encoder_learning_curves: Training histories and validation selection metrics

![Training histories and validation selection metrics](figures/05_encoder_learning_curves.png)

Training loss and checkpoint-selection AP across epochs for all three seeds. The supervised GraphSAGE and directed GCN panels show illicit-detection AP on tuning timestamps 30–34. The self-supervised GCN panel shows link-prediction AP on balanced held-out links/non-links within training timestamps 1–29; this is a different task and its AP is not directly comparable with illicit-detection AP. Stars mark selected checkpoints and crosses mark final training epochs. These encoder histories do not show downstream GB or test performance. The same encoders are reused across later GB grids.

[PDF](figures/05_encoder_learning_curves.pdf) · [PNG](figures/05_encoder_learning_curves.png)

#### 06_pipeline_comparison_pr: GB/embedding comparison and precision–recall curves

![GB/embedding comparison and precision–recall curves](figures/06_pipeline_comparison_pr.png)

One configuration per GB pipeline is shown. Local-only GB uses the regularized configuration. At the requested reporting choice, self-supervised GCN + GB uses depth 3, learning rate 0.01, 400 iterations, minimum leaf size 200 and L2=10: the configuration with the highest observed mean test F1 (0.6848), rather than the later validation-selected depth-4 configuration. This configuration choice is test-informed and does not constitute independent holdout confirmation. Diamonds show means across seeds (one run for local-only GB); min–max bars describe seed variability, not confidence intervals, and no best seed is selected. PR curves show individual seeds from the same configurations with their frozen operating points; no thresholds are optimized here. Differences across pipelines include model settings and selection history.

[PDF](figures/06_pipeline_comparison_pr.pdf) · [PNG](figures/06_pipeline_comparison_pr.png)

#### 07_temporal_generalization: Per-timestamp detection and class support

![Per-timestamp detection and class support](figures/07_temporal_generalization.png)

Models match Figure 06: regularized local-only GB, IF with structural features, and the depth-3 self-supervised GCN + GB configuration selected for highest observed mean test F1. The latter reporting choice is test-informed. Bands show the three embedding seeds’ min–max, not confidence intervals. Shading marks descriptive period 43–49, chosen after observing temporal deterioration. Steps 45 and 46 have only 5 and 2 known illicit nodes. Curves are computed from saved predictions; all cutoffs remain fixed. These plots locate performance deterioration in time but do not establish its cause.

[PDF](figures/07_temporal_generalization.pdf) · [PNG](figures/07_temporal_generalization.png)

### Selected supplementary comparisons

#### A1_validation_heatmaps: Validation hyperparameter grids

![Validation hyperparameter grids](figures/A1_validation_heatmaps.png)

The outlined cell is each grid’s validation-F1 winner. These are different sequential experiments, not a joint hyperparameter search; 35–39 is a selection set. Shared color limits support comparison. Outlines mark validation winners only. The depth-3 model used in Figures 06–07 was chosen for reporting by highest observed test F1; it is not the winner of the later depth-by-iterations validation grid.

[PDF](figures/A1_validation_heatmaps.pdf) · [PNG](figures/A1_validation_heatmaps.png)

#### A2_confusion_matrices: Test confusion matrices

![Test confusion matrices](figures/A2_confusion_matrices.png)

Configurations match Figures 06–07, including the test-informed choice of the depth-3 GB + self-supervised GCN model. Numbers are counts with row-normalized percentages. Each seed has its own panel; fractional mean confusion counts are avoided. The rare illicit class is visible despite high true-negative counts.

[PDF](figures/A2_confusion_matrices.pdf) · [PNG](figures/A2_confusion_matrices.png)

### Training-analysis candidate

#### A5_gb_learning_curves: GB loss and AP versus boosting iteration

![GB loss and AP versus boosting iteration](figures/A5_gb_learning_curves.png)

Configurations match Figures 06–07, including the test-informed depth-3 hybrid choice. Staged predictions from saved 400-tree models reconstruct true training/tuning/later log loss and AP. Test is excluded. The hybrid panel shows fixed seed 42 for illustration, not a best-seed selection; main figures retain all seeds. Later 35–39 was used for model selection. No iteration or threshold is newly selected from these curves.

[PDF](figures/A5_gb_learning_curves.pdf) · [PNG](figures/A5_gb_learning_curves.png)

### Additional temporal-audit candidates

#### A8_local_temporal_shift_heatmap: Temporal shift: all local features

![Temporal shift: all local features](figures/A8_local_temporal_shift_heatmap.png)

All 93 local features in original column order. Each cell is the two-sample Kolmogorov–Smirnov (KS) statistic between all transactions at that timestamp and all transactions in pooled training timestamps 1–29. Both distributions include licit, illicit and unknown-label transactions. Values range from 0 to 1; larger values indicate greater marginal distribution differences. The dashed boundary separates validation (30–39) and test (40–49). Test comparisons are descriptive only: they do not select features or tune models. Marginal shifts do not establish predictive importance or the cause of errors.

[PDF](figures/A8_local_temporal_shift_heatmap.pdf) · [PNG](figures/A8_local_temporal_shift_heatmap.png)

#### A9_local_temporal_shift_summary: Temporal shift: median and IQR

![Temporal shift: median and IQR](figures/A9_local_temporal_shift_summary.png)

Median and 25th–75th percentiles of the 93 feature-wise KS statistics at all timestamps 1–49, relative to the fixed pooled training distribution (1–29), using all transactions. Training timestamps contribute to their own reference distribution, so these overlapping comparisons describe within-training variation and may attenuate differences; validation and test timestamps do not overlap the reference. Dashed lines mark the train/validation and validation/test boundaries. KS is the maximum absolute gap between two empirical cumulative distribution functions, not a p-value or percentage of anomalous transactions. The band describes variation across features, not a confidence interval or uncertainty over model runs. The median summarizes typical marginal shift and can hide changes concentrated in a small subset of features. These descriptive test-period diagnostics do not change any model, threshold, or feature selection.

[PDF](figures/A9_local_temporal_shift_summary.pdf) · [PNG](figures/A9_local_temporal_shift_summary.png)

#### A10_all_feature_temporal_shift_summary: Temporal shift: local versus aggregate versus all features

![Temporal shift: local versus aggregate versus all features](figures/A10_all_feature_temporal_shift_summary.png)

Median and interquartile range (25th–75th percentiles) of feature-wise KS statistics at timestamps 1–49, shown separately for the 93 local features, 72 supplied aggregate features, and all 165 features. Each timestamp is compared with pooled training timestamps 1–29 using all transactions, including unknown labels. Training comparisons overlap the reference. The bands describe variation across features, not statistical confidence intervals. The combined panel weights every feature equally and can conceal differences between groups; correlated features are not independent evidence. These are descriptive comparisons, not feature selection or significance tests. Aggregate-feature shifts may help interpret the supplied data but cannot explain errors in models that never use those features. Test-period observations do not tune models.

[PDF](figures/A10_all_feature_temporal_shift_summary.pdf) · [PNG](figures/A10_all_feature_temporal_shift_summary.png)

### Neighbor-summary comparison (table replaces A4 chart)

Test F1 at the tested within-family settings. Autoencoder values are three-seed means. These neighbor summaries differ from the 72 supplied aggregate features.

| Model | Local + structural | Local + neighbor means | Local + structural + neighbor means |
|---|---:|---:|---:|
| Autoencoder | 0.5683 | 0.3123 | 0.3223 |
| Gradient boosting | 0.6627 | 0.6623 | 0.6623 |
| Isolation Forest | 0.6306 | 0.2661 | 0.1861 |
| LOF | 0.1846 | 0.0448 | 0.0458 |
| Logistic regression | 0.4537 | 0.3241 | 0.3095 |
| SVM | 0.6067 | 0.2725 | 0.2712 |

### Optional and supplementary-only diagnostics

These exports are retained for reference, rather than embedded in the main report shortlist.

- **Isolation Forest inverse ranking** — Optional: explains the licit-only reversed Isolation Forest approach. [PDF](figures/A3_if_score_reversal.pdf) · [PNG](figures/A3_if_score_reversal.png)
- **Neighbor-summary comparison** — Archived chart: comparison is summarized in the table above. [PDF](figures/A4_neighbor_comparison.pdf) · [PNG](figures/A4_neighbor_comparison.png)
- **Directed GCN early-stopping diagnostic** — Supplementary only: supervised direction-aware GCN early-stopping investigation. [PDF](figures/A6_early_stopping.pdf) · [PNG](figures/A6_early_stopping.png)
- **Autoencoder monitoring curves** — Supplementary only: autoencoder monitoring history. [PDF](figures/A7_autoencoder_monitoring.pdf) · [PNG](figures/A7_autoencoder_monitoring.png)

Detailed source paths and SHA-256 hashes: [figure manifest](figures/figure_manifest.json). Derived data: [GB learning curves](figures/gb_staged_learning_curves.csv) [temporal metrics](figures/temporal_plot_data.csv), [local-feature shift values](figures/local_temporal_shift.csv), and [shift summary](figures/local_temporal_shift_summary.csv). [All-feature shift values](figures/all_feature_temporal_shift.csv) and [group summaries](figures/all_feature_temporal_shift_summary.csv) are also saved. Source datasets/results remain local-only; exported figures can be shared with the report.
