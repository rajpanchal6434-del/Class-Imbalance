# Cross-Dataset Generalization of Machine Learning Intrusion Detection Under Class Imbalance

SENG 5070 · Group 05 · Raj Panchal, Johnson Amoah
Run mode: **FULL (final)**. Every result below comes from `results/metrics/` produced by `Cross_Dataset_IDS_Research.ipynb` with `SAMPLE_MODE = False`, random seed 42. This report replaces the earlier preliminary (sample-mode) results. Bracketed numbers such as [1] refer to the References at the end.

## 1. Introduction

A network intrusion detection system (IDS) monitors traffic and raises an alert when it sees signs of an attack. Signature-based systems match traffic against rules written for known attacks, so they miss attacks for which no rule exists. Machine learning offers an alternative: a model learns, from labelled examples of normal and malicious network flows, which patterns of flow statistics indicate an attack. Many studies report that such models detect attacks almost perfectly, often with accuracy and F1 scores above 0.99 on public benchmark datasets.

Two problems limit how far these results can be trusted in practice.

The first is **how models are evaluated**. Most studies train and test a model on two parts of the same dataset. Both parts were recorded on the same network, at the same time, with the same attack tools, so a high score shows that the model learned that dataset. It does not show that the model will work on traffic from another network. Studies that trained on one benchmark and tested on another have found that strong within-dataset results often do not transfer [1].

The second is **class imbalance**. In real networks, and in most benchmarks, normal traffic far outnumbers attacks. A model can therefore reach high accuracy while missing many attacks. And because normal traffic is so plentiful, even a small false-positive rate produces a large number of false alarms for analysts [4]. Class weighting and resampling are common responses to imbalance [9], but it is not clear whether they help a model detect attacks on a network it was not trained on.

This project studies both problems together. We train supervised models on one dataset, CIC-IDS2017 [2], and test them, without any retraining or tuning, on a second dataset recorded on a different network a year later, CSE-CIC-IDS2018 [3]. We compare training on the natural class distribution with class-weighted training. The study addresses three research questions:

1. **RQ1:** How does performance change when a model is tested on a different dataset?
2. **RQ2:** How does class imbalance affect attack detection and false alarms?
3. **RQ3:** Does class-weighted training improve attack detection on the separate dataset?

Logistic Regression serves as the baseline and Random Forest [15] as the stronger comparison model; XGBoost [16] is added as an extra model. All models use the same 65 flow features, which have the same definitions in both datasets, and binary labels (normal or attack). We report attack precision, recall, F1, false-positive rate and confusion-matrix counts, not accuracy alone.

The main contributions of this report are:
- a leakage-controlled comparison of within-dataset and cross-dataset performance using the full datasets: about 1.76 million training flows and all 11.5 million unique CSE-CIC-IDS2018 flows;
- a direct comparison of natural and class-weighted training on both datasets, measured in missed attacks and false alarms;
- a validity check showing that the drop across datasets comes from differences between the networks, not from a faulty feature mapping;
- a documented, reproducible pipeline: the notebook, result tables, figures and trained models are publicly available.

The rest of the report is organised as follows. Section 2 reviews related work. Section 3 describes the data and experimental setup. Sections 4 and 5 present the within-dataset and cross-dataset results. Section 6 answers the research questions, Section 7 concludes, and Section 8 discusses limitations.

## 2. Literature Review

### 2.1 Machine learning for network intrusion detection

Machine learning has been studied for network intrusion detection for more than two decades. Its appeal is that a model can learn the statistical patterns of attacks from data instead of relying on hand-written rules. Sommer and Paxson [5] argued, however, that intrusion detection is harder for machine learning than many other tasks, for four main reasons: the cost of errors is high, real network traffic is very diverse, model outputs are hard to explain to operators, and realistic evaluation is difficult. They warned that good results in a laboratory "closed world" may not survive real deployment. More recently, Arp et al. [6] reviewed machine learning in computer security research and found recurring pitfalls. These include sampling bias, data snooping (information from the test set influencing training), the base-rate fallacy, unsuitable performance measures and evaluation only in the lab. Several of these pitfalls apply directly to IDS benchmarks and shaped the design of this study.

### 2.2 Benchmark datasets

Progress in ML-based intrusion detection depends on public datasets. Early work relied on KDD Cup 99 and its successor NSL-KDD. Tavallaee et al. [7] showed that KDD Cup 99 contains a large number of redundant records, which inflate reported performance. They released NSL-KDD to reduce this problem, but its traffic is now decades old. Ring et al. [8] surveyed network-based intrusion detection datasets and found that they differ widely in format, features, labelling and realism, which makes results hard to compare across datasets.

The Canadian Institute for Cybersecurity created CIC-IDS2017 [2] to provide more modern and realistic traffic. It records five days of benign background traffic, generated from profiles of user behaviour, together with common attacks: brute force, denial of service, DDoS, web attacks, infiltration, botnet and port scans. Each flow is described by about 80 statistical features extracted with the CICFlowMeter tool. CSE-CIC-IDS2018 [3] was produced by the same institute with the Communications Security Establishment, on a much larger network hosted on Amazon Web Services. It uses the same CICFlowMeter feature definitions and a partly overlapping set of attacks. Because both datasets share a feature extractor, they are a natural pair for cross-dataset testing.

Both datasets have known quality problems. Engelen et al. [10] analysed CIC-IDS2017 and found errors in flow construction and labelling caused by the feature extraction tool, and showed that these errors change classifier results. Liu et al. [11] reported that such errors are present in both CIC-IDS2017 and CSE-CIC-IDS2018. These findings mean that some labels in both datasets are noisy, a limitation that applies to this study as well.

### 2.3 Cross-dataset generalization

The closest work to this project is the study by D'hooge et al. [1]. They compared twelve supervised algorithms on CIC-IDS2017 and CSE-CIC-IDS2018, focusing on attack classes present in both datasets (DoS and botnet traffic). Their results question the assumption that strong performance within one dataset implies strong performance on another. This finding, that a high intra-dataset score is not evidence of a generally useful detector, is the starting point for our RQ1. Our study extends it with the full datasets, every attack type mapped to a binary label, and a direct comparison of natural and class-weighted training. Sarhan et al. [12] noted that different datasets use different feature sets, which prevents fair comparison, and proposed a common NetFlow-based feature set to support evaluation across datasets.

From a machine learning point of view, this is the problem of **dataset shift**: the training and test data come from different distributions [13], [14]. Moreno-Torres et al. [13] distinguish covariate shift (the inputs change), prior-probability shift (the class proportions change) and concept shift (the relationship between inputs and labels changes). A move from one network to another can cause all three. The typical values of flow features change, the share of attacks changes, and the same attack name can produce different traffic when another tool or setting is used.

### 2.4 Class imbalance and evaluation measures

He and Garcia [9] reviewed learning from imbalanced data. Standard classifiers trained on skewed data favour the majority class, and accuracy becomes misleading because a model that always predicts the majority class already scores highly. Common remedies change either the data or the learning algorithm. Data-level methods include oversampling the minority class, for example with SMOTE [17], and undersampling the majority class. Cost-sensitive learning, such as class weighting, makes errors on the minority class cost more during training. Class weighting leaves the data unchanged, so there is no risk of synthetic samples leaking into the test set.

Imbalance also affects how results should be reported. Saito and Rehmsmeier [18] showed that precision–recall measures are more informative than accuracy or ROC curves when the positive class is rare. For intrusion detection, Axelsson [4] described the base-rate fallacy: because attacks are rare compared with normal traffic, even a low false-positive rate produces many false alarms per real attack. This is why this study reports attack precision, recall, F1 and the false-positive rate, and treats accuracy only as a secondary measure.

### 2.5 Research gap

Prior work has shown that intrusion detection models trained on one dataset often fail on another [1]. Separate work has shown that class imbalance distorts both training and evaluation [9], [18]. Less attention has been paid to how the two interact: whether class-weighted training, which helps within one dataset, also helps a model detect attacks on a network it has never seen. This project addresses that question directly. We compare natural and class-weighted training on both a held-out part of the source dataset and the full target dataset. We report missed attacks and false alarms, not accuracy alone. We also control for data leakage by removing duplicates before splitting, fitting preprocessing on training data only and never tuning on the target dataset, and we check with a diagnostic model that the feature mapping is valid.

## 3. What was run

| Item | Value |
|---|---|
| Training data | CIC-IDS2017, 2,830,743 raw rows → 2,520,966 after cleaning (308,381 exact duplicates + 1,396 contradictory-label rows removed) |
| Split (stratified, after dedup) | train 1,764,676 (70%) · validation 378,145 (15%) · 2017 test 378,145 (15%), 16.87% attacks in each |
| Cross-dataset test | **All** of CSE-CIC-IDS2018: 16,232,943 rows read → **11,515,489 unique flows** (4,717,454 duplicates removed, 29.1%); 1,352,073 attacks (11.74%) |
| Features | 65 shared features (Experiment B: 64, without `Destination Port`) |
| Models | Logistic Regression (baseline), Random Forest (200 trees, max depth 20), XGBoost on GPU (300 trees) |
| Strategies | natural vs class-weighted (`class_weight="balanced"`; XGBoost `scale_pos_weight = 4.93`) |
| Tuning | small grid on the 2017 **validation** set only, selected by attack F1 (LR C=10 natural / C=1 weighted; XGB depth 10) |
| Leakage controls | imputer/scaler fitted on 2017 train only; 2018 never used for training, tuning or thresholds; overlap of 2018 with 2017 train: 2,360 rows (0.02%) |
| Runtime | about 42 minutes on a laptop (12 cores, RTX 2050); 2018 was read, cleaned and tested in 13 minutes |

2018 was tested **chunk by chunk** (250,000 rows at a time): each chunk is cleaned, deduplicated against all earlier rows (64-bit row fingerprints), predicted by every model, and added to running confusion-matrix counts. The metrics are identical to testing the whole table at once, while memory stays low.

## 4. Within-dataset results (2017 held-out test, 378,145 flows)

| Model | Strategy | Precision | Recall | F1 | FPR | Missed attacks | False alarms |
|---|---|---|---|---|---|---|---|
| Logistic Regression | natural | 0.868 | 0.881 | 0.874 | 2.72% | 7,598 | 8,565 |
| Logistic Regression | class-weighted | 0.784 | 0.977 | 0.870 | 5.46% | 1,491 | 17,168 |
| Random Forest | natural | 0.999 | 0.996 | 0.998 | 0.028% | 228 | 89 |
| Random Forest | class-weighted | 0.996 | 0.999 | 0.998 | 0.079% | 49 | 247 |
| XGBoost | natural | 0.998 | 0.999 | **0.999** | 0.034% | 81 | 107 |
| XGBoost | class-weighted | 0.997 | 1.000 | 0.998 | 0.066% | 26 | 207 |
| RF, no port | natural | 0.998 | 0.995 | 0.996 | 0.039% | 348 | 124 |
| RF, no port | class-weighted | 0.996 | 0.998 | 0.997 | 0.081% | 121 | 255 |

The tree models are almost perfect inside 2017. This is an **optimistic upper bound**: the split is random, so near-identical flows from the same attack session appear in both train and test.

## 5. Cross-dataset results (all 11,515,489 unique 2018 flows)

| Model | Strategy | Accuracy | Precision | Recall | F1 | FPR | Attacks caught (of 1,352,073) | False alarms |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | natural | 0.866 | 0.373 | 0.203 | 0.263 | 4.56% | 275,144 | 463,339 |
| Logistic Regression | class-weighted | 0.833 | 0.321 | **0.383** | **0.350** | 10.77% | 518,464 | 1,094,472 |
| Random Forest | natural | 0.884 | 0.864 | 0.013 | 0.026 | 0.028% | 17,789 | 2,809 |
| Random Forest | class-weighted | 0.884 | 0.900 | 0.014 | 0.029 | 0.021% | 19,597 | 2,175 |
| XGBoost | natural | 0.890 | 0.944 | 0.071 | 0.132 | 0.056% | 95,619 | 5,657 |
| XGBoost | class-weighted | 0.889 | 0.921 | 0.062 | 0.116 | 0.071% | 83,497 | 7,177 |
| RF, no port | natural | 0.883 | 0.731 | 0.011 | 0.022 | 0.054% | 14,931 | 5,496 |
| RF, no port | class-weighted | 0.884 | 0.769 | 0.014 | 0.027 | 0.054% | 18,285 | 5,504 |

**Accuracy is misleading here.** A model that labels every flow "normal" would score 88.26% accuracy on 2018. The Random Forests reach 88.4% while missing 98.6% of attacks.

### Generalization gap (attack F1 on 2017 test − attack F1 on 2018)

| Model | Natural | Class-weighted |
|---|---|---|
| Logistic Regression | 0.874 → 0.263 (gap 0.611) | 0.870 → 0.350 (gap 0.520) |
| Random Forest | 0.998 → 0.026 (gap 0.972) | 0.998 → 0.029 (gap 0.969) |
| XGBoost | 0.999 → 0.132 (gap 0.867) | 0.998 → 0.116 (gap 0.882) |

### Recall per 2018 attack type

| 2018 attack | Flows | LR nat | LR weighted | RF nat | RF weighted | XGB nat | XGB weighted |
|---|---|---|---|---|---|---|---|
| DDoS attacks-LOIC-HTTP | 575,012 | 0.199 | 0.438 | 0.002 | 0.000 | 0.000 | 0.001 |
| DDOS attack-HOIC | 198,861 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| DoS attacks-Hulk | 145,199 | 0.825 | 0.826 | 0.001 | 0.002 | 0.026 | 0.039 |
| Bot | 144,535 | 0.001 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 |
| Infilteration | 140,610 | 0.145 | 0.187 | 0.000 | 0.000 | 0.001 | 0.001 |
| SSH-Bruteforce | 94,048 | 0.016 | **0.998** | 0.000 | 0.000 | 0.792 | 0.641 |
| DoS attacks-GoldenEye | 41,392 | 0.189 | 0.364 | 0.226 | 0.285 | 0.182 | 0.181 |
| DoS attacks-Slowloris | 9,712 | 0.942 | 0.962 | 0.758 | 0.760 | 0.967 | 0.964 |
| DDOS attack-LOIC-UDP | 1,730 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Brute Force -Web | 553 | 0.038 | 0.038 | 0.000 | 0.000 | 0.000 | 0.000 |
| Brute Force -XSS | 228 | 0.000 | 0.000 | 0.000 | 0.000 | 0.456 | 0.456 |
| SQL Injection | 84 | 0.000 | 0.000 | 0.000 | 0.024 | 0.000 | 0.000 |
| DoS attacks-SlowHTTPTest | 55 | 1.000 | 1.000 | 0.000 | 0.000 | 0.818 | 0.945 |
| FTP-BruteForce | 54 | 1.000 | 1.000 | 0.000 | 0.000 | 0.796 | 0.926 |

### Validity check: is the drop real, or a feature-mapping bug?

A diagnostic Random Forest was trained **on 2018 itself** (70% of a random 8% sample; 645,162 rows) with the same 65 mapped features and tested on the other 30%:

| Model | Tested on | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|
| RF trained on 2018 (diagnostic) | 2018 held-out 30% | 0.989 | 0.905 | **0.945** | 0.13% |
| RF trained on 2017 (main model) | the same 2018 rows | 0.857 | 0.013 | 0.026 | 0.03% |

The same features separate attacks from normal traffic very well within 2018. So the mapping works, and the collapse comes from **dataset shift** between the two captures. The unit check supports this: median `Init_Win_bytes_forward` is 251 in 2017 train vs 8,192 in 2018, and median `Flow Duration` is 50,608 vs 622,760 µs. This diagnostic model was never used to tune the main models.

## 6. Answers to the research questions

**RQ1: How does performance change on a different dataset?**
It collapses. Every model loses most of its attack F1 (gaps 0.52–0.97). The strongest models within 2017 (Random Forest, XGBoost, F1 ≈ 0.998) generalize **worst**: on 2018 they stay quiet (FPR < 0.1%) but catch only 1–7% of attacks. The simplest model, Logistic Regression, keeps the most F1 (0.26–0.35), at the cost of many more false alarms. High within-dataset scores did not predict cross-dataset performance.

**RQ2: How does class imbalance affect detection and false alarms?**
Within 2017, natural training already detects most attacks. Class weighting trades false alarms for recall. For LR, recall rises from 0.881 to 0.977 (missed attacks 7,598 → 1,491) while FPR doubles (2.7% → 5.5%) and F1 is flat. For RF and XGBoost the effect is tiny (missed attacks 228 → 49 and 81 → 26, with false alarms roughly ×2–3). On 2018, the imbalance that matters is the shift itself: the tree models label almost everything "normal", so their precision stays high while recall is near zero.

**RQ3: Does class weighting help on the separate dataset?**
Only for Logistic Regression. LR weighting raises 2018 recall from 0.203 to 0.383 (+243,320 attacks caught) and F1 from 0.263 to 0.350, but FPR rises from 4.6% to 10.8% (+631,133 false alarms). For Random Forest it changes almost nothing (F1 0.026 → 0.029). For XGBoost it slightly hurts (F1 0.132 → 0.116). Class weighting is not a fix for cross-dataset shift: it moves the decision boundary within the space the model learned from 2017, and most 2018 attacks fall outside that space.

**Destination Port (Experiment B).** Removing the port barely changes 2017 results (RF F1 0.998 → 0.996) and does not improve 2018 (0.026 → 0.022 natural). The port is not the reason for the poor transfer.

## 7. Conclusion

**Models trained on one network's traffic do not reliably detect attacks on a different network, and class weighting does not fix this.**

1. **Doing well inside one dataset tells you little about a new network.** Every model scores well on held-out 2017 data (F1 0.87 for LR, about 0.998 for RF and XGBoost) and loses most of that on 2018 (F1 gaps 0.52–0.97). The ranking flips. The strongest 2017 models (RF, XGBoost) do worst on 2018, catching 1–7% of attacks, while the simplest model, Logistic Regression, keeps the most. The likely reason is that the tree models learned very specific patterns of the 2017 network, while the linear model learned broader ones.
2. **Class imbalance mostly sets the trade-off between missed attacks and false alarms.** On 2017, weighting cuts LR's missed attacks by 80% (7,598 → 1,491) but doubles its false-alarm rate (2.7% → 5.5%). For RF and XGBoost the effect is small, because they already catch almost everything on 2017. On 2018, the larger problem is the change in traffic, not the imbalance.
3. **Class weighting is not a fix for a new network.** It helps only LR on 2018 (recall 0.20 → 0.38, F1 0.26 → 0.35) and raises its false-alarm rate to 10.8%, over a million false alarms. It changes almost nothing for RF and slightly hurts XGBoost. Weighting shifts how cautious a model is within what it learned from 2017; it cannot teach it what unfamiliar 2018 attacks look like.
4. **The drop is real, not a bug.** An RF trained on 2018 itself with the same 65 features reaches F1 0.945. The features work on 2018; the two networks' traffic simply looks different (for example, typical connection settings and flow durations).
5. **Accuracy is misleading for this problem.** On 2018, the RF scores 88% accuracy while missing 98.6% of attacks, and labelling every flow "normal" would already score 88.3%. Recall, precision, F1 and the false-alarm rate show what actually happened.

**What this means in practice.** An IDS trained on a public benchmark should not be deployed on a different network without testing it on that network. Models should be judged by how well they work on another dataset, not only on a test split of the same one. Fixing the problem will likely need data from the new network (retraining, fine-tuning or domain adaptation); reweighting the training data alone is not enough.

The limitations below (optimistic 2017 scores, one seed, fixed threshold, RF depth 20, noisy 2018 labels, small attack types) do not change this conclusion: the drop is very large and consistent across all models.

## 8. Limitations (read before citing these numbers)

- **Optimistic 2017 scores:** a random split puts near-duplicate flows from one attack session in both train and test. A day split is impossible because each 2017 attack type appears in only one session.
- **Feature equivalence is assumed:** the 2017 and 2018 CSVs come from different CICFlowMeter versions and setups. The validity check shows the features are informative within 2018, but not that they are measured identically.
- **Label quality:** 2018 labels (for example `Infilteration`) are known to be noisy, and both datasets have documented CICFlowMeter artefacts.
- **Single run:** one random seed, a fixed threshold of 0.5 and no confidence intervals. Small 2018 attack classes (fewer than 1,000 flows) give unstable recall.
- **Random Forest depth 20:** chosen so the full run fits in 16 GB RAM. The earlier sample run also tried unlimited depth, and Random Forest still caught under 4% of 2018 attacks, so the picture is the same.
- **Binary task, offline evaluation:** these are not deployment-ready detectors.

## 9. Change from the preliminary results

The earlier sample run (300k 2017 rows; 150k rows per 2018 file) gave the same picture: LR weighted best on 2018 (F1 0.383 → now 0.350), trees near zero (RF 0.070 → now 0.026), within-2018 diagnostic ≈ 0.85 (now 0.945). The full run uses each 2018 day in its true proportion. The sample took the same number of rows from every file, which over-represented small attack days.

## 10. Files

- Tables: `results/metrics/` (`within_dataset_results.csv`, `cross_dataset_results.csv`, `generalization_gap.csv`, `class_weighting_effect_2017.csv` / `_2018.csv`, `per_attack_recall_2017_test.csv` / `_2018.csv`, `validity_check_within_2018.csv`, `validation_model_selection.csv`, `dataset_2018_files.csv`, `dataset_2018_labels.csv`, `experiment_config.json`, `final_summary.txt`)
- Figures: `results/figures/` (confusion matrices for 2017 test and 2018, model comparison per dataset, generalization gap, natural vs weighted, recall and FPR comparisons, RF feature importance)
- Trained models: `results/models/` (8 fitted pipelines, about 49 MB). Load one with `joblib.load(...)` and call `.predict()`; no retraining needed.

## References

[1] L. D'hooge, T. Wauters, B. Volckaert, and F. De Turck, "Inter-dataset generalization strength of supervised machine learning methods for intrusion detection," *J. Inf. Secur. Appl.*, vol. 54, art. 102564, 2020, doi: 10.1016/j.jisa.2020.102564.

[2] I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, "Toward generating a new intrusion detection dataset and intrusion traffic characterization," in *Proc. 4th Int. Conf. Inf. Syst. Secur. Privacy (ICISSP)*, 2018, pp. 108–116.

[3] Canadian Institute for Cybersecurity, "CSE-CIC-IDS2018 dataset," University of New Brunswick, 2018. [Online]. Available: https://www.unb.ca/cic/datasets/ids-2018.html

[4] S. Axelsson, "The base-rate fallacy and the difficulty of intrusion detection," *ACM Trans. Inf. Syst. Secur.*, vol. 3, no. 3, pp. 186–205, 2000.

[5] R. Sommer and V. Paxson, "Outside the closed world: On using machine learning for network intrusion detection," in *Proc. IEEE Symp. Secur. Privacy*, 2010, pp. 305–316.

[6] D. Arp et al., "Dos and don'ts of machine learning in computer security," in *Proc. 31st USENIX Secur. Symp.*, 2022, pp. 3971–3988.

[7] M. Tavallaee, E. Bagheri, W. Lu, and A. A. Ghorbani, "A detailed analysis of the KDD CUP 99 data set," in *Proc. IEEE Symp. Comput. Intell. Secur. Defense Appl. (CISDA)*, 2009.

[8] M. Ring, S. Wunderlich, D. Scheuring, D. Landes, and A. Hotho, "A survey of network-based intrusion detection data sets," *Comput. Secur.*, vol. 86, pp. 147–167, 2019.

[9] H. He and E. A. Garcia, "Learning from imbalanced data," *IEEE Trans. Knowl. Data Eng.*, vol. 21, no. 9, pp. 1263–1284, 2009.

[10] G. Engelen, V. Rimmer, and W. Joosen, "Troubleshooting an intrusion detection dataset: The CICIDS2017 case study," in *Proc. IEEE Secur. Privacy Workshops (SPW)*, 2021, pp. 7–12.

[11] L. Liu, G. Engelen, T. Lynar, D. Essam, and W. Joosen, "Error prevalence in NIDS datasets: A case study on CIC-IDS-2017 and CSE-CIC-IDS-2018," in *Proc. IEEE Conf. Commun. Netw. Secur. (CNS)*, 2022, pp. 254–262, doi: 10.1109/CNS56114.2022.9947235.

[12] M. Sarhan, S. Layeghy, and M. Portmann, "Towards a standard feature set for network intrusion detection system datasets," *Mobile Netw. Appl.*, vol. 27, pp. 357–370, 2022.

[13] J. G. Moreno-Torres, T. Raeder, R. Alaiz-Rodríguez, N. V. Chawla, and F. Herrera, "A unifying view on dataset shift in classification," *Pattern Recognit.*, vol. 45, no. 1, pp. 521–530, 2012.

[14] J. Quiñonero-Candela, M. Sugiyama, A. Schwaighofer, and N. D. Lawrence, Eds., *Dataset Shift in Machine Learning*. Cambridge, MA, USA: MIT Press, 2009.

[15] L. Breiman, "Random forests," *Mach. Learn.*, vol. 45, no. 1, pp. 5–32, 2001.

[16] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discov. Data Min.*, 2016, pp. 785–794.

[17] N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, "SMOTE: Synthetic minority over-sampling technique," *J. Artif. Intell. Res.*, vol. 16, pp. 321–357, 2002.

[18] T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets," *PLoS ONE*, vol. 10, no. 3, art. e0118432, 2015.
