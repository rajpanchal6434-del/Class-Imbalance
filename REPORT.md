# Results Report: Cross-Dataset IDS Under Class Imbalance (full run)

SENG 5070 · Group 05 · Raj Panchal, Johnson Amoah
Run mode: **FULL (final)**. Every number below comes from `results/metrics/` produced by `Cross_Dataset_IDS_Research.ipynb` with `SAMPLE_MODE = False`, random seed 42. This report replaces the earlier preliminary (sample-mode) results.

## 1. What was run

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

## 2. Within-dataset results (2017 held-out test, 378,145 flows)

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

## 3. Cross-dataset results (all 11,515,489 unique 2018 flows)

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

## 4. Answers to the research questions

**RQ1: How does performance change on a different dataset?**
It collapses. Every model loses most of its attack F1 (gaps 0.52–0.97). The strongest models within 2017 (Random Forest, XGBoost, F1 ≈ 0.998) generalize **worst**: on 2018 they stay quiet (FPR < 0.1%) but catch only 1–7% of attacks. The simplest model, Logistic Regression, keeps the most F1 (0.26–0.35), at the cost of many more false alarms. High within-dataset scores did not predict cross-dataset performance.

**RQ2: How does class imbalance affect detection and false alarms?**
Within 2017, natural training already detects most attacks. Class weighting trades false alarms for recall. For LR, recall rises from 0.881 to 0.977 (missed attacks 7,598 → 1,491) while FPR doubles (2.7% → 5.5%) and F1 is flat. For RF and XGBoost the effect is tiny (missed attacks 228 → 49 and 81 → 26, with false alarms roughly ×2–3). On 2018, the imbalance that matters is the shift itself: the tree models label almost everything "normal", so their precision stays high while recall is near zero.

**RQ3: Does class weighting help on the separate dataset?**
Only for Logistic Regression. LR weighting raises 2018 recall from 0.203 to 0.383 (+243,320 attacks caught) and F1 from 0.263 to 0.350, but FPR rises from 4.6% to 10.8% (+631,133 false alarms). For Random Forest it changes almost nothing (F1 0.026 → 0.029). For XGBoost it slightly hurts (F1 0.132 → 0.116). Class weighting is not a fix for cross-dataset shift: it moves the decision boundary within the space the model learned from 2017, and most 2018 attacks fall outside that space.

**Destination Port (Experiment B).** Removing the port barely changes 2017 results (RF F1 0.998 → 0.996) and does not improve 2018 (0.026 → 0.022 natural). The port is not the reason for the poor transfer.

## 5. Conclusion

**Models trained on one network's traffic do not reliably detect attacks on a different network, and class weighting does not fix this.**

1. **Doing well inside one dataset tells you little about a new network.** Every model scores well on held-out 2017 data (F1 0.87 for LR, about 0.998 for RF and XGBoost) and loses most of that on 2018 (F1 gaps 0.52–0.97). The ranking flips. The strongest 2017 models (RF, XGBoost) do worst on 2018, catching 1–7% of attacks, while the simplest model, Logistic Regression, keeps the most. The likely reason is that the tree models learned very specific patterns of the 2017 network, while the linear model learned broader ones.
2. **Class imbalance mostly sets the trade-off between missed attacks and false alarms.** On 2017, weighting cuts LR's missed attacks by 80% (7,598 → 1,491) but doubles its false-alarm rate (2.7% → 5.5%). For RF and XGBoost the effect is small, because they already catch almost everything on 2017. On 2018, the larger problem is the change in traffic, not the imbalance.
3. **Class weighting is not a fix for a new network.** It helps only LR on 2018 (recall 0.20 → 0.38, F1 0.26 → 0.35) and raises its false-alarm rate to 10.8%, over a million false alarms. It changes almost nothing for RF and slightly hurts XGBoost. Weighting shifts how cautious a model is within what it learned from 2017; it cannot teach it what unfamiliar 2018 attacks look like.
4. **The drop is real, not a bug.** An RF trained on 2018 itself with the same 65 features reaches F1 0.945. The features work on 2018; the two networks' traffic simply looks different (for example, typical connection settings and flow durations).
5. **Accuracy is misleading for this problem.** On 2018, the RF scores 88% accuracy while missing 98.6% of attacks, and labelling every flow "normal" would already score 88.3%. Recall, precision, F1 and the false-alarm rate show what actually happened.

**What this means in practice.** An IDS trained on a public benchmark should not be deployed on a different network without testing it on that network. Models should be judged by how well they work on another dataset, not only on a test split of the same one. Fixing the problem will likely need data from the new network (retraining, fine-tuning or domain adaptation); reweighting the training data alone is not enough.

The limitations below (optimistic 2017 scores, one seed, fixed threshold, RF depth 20, noisy 2018 labels, small attack types) do not change this conclusion: the drop is very large and consistent across all models.

## 6. Limitations (read before citing these numbers)

- **Optimistic 2017 scores:** a random split puts near-duplicate flows from one attack session in both train and test. A day split is impossible because each 2017 attack type appears in only one session.
- **Feature equivalence is assumed:** the 2017 and 2018 CSVs come from different CICFlowMeter versions and setups. The validity check shows the features are informative within 2018, but not that they are measured identically.
- **Label quality:** 2018 labels (for example `Infilteration`) are known to be noisy, and both datasets have documented CICFlowMeter artefacts.
- **Single run:** one random seed, a fixed threshold of 0.5 and no confidence intervals. Small 2018 attack classes (fewer than 1,000 flows) give unstable recall.
- **Random Forest depth 20:** chosen so the full run fits in 16 GB RAM. The earlier sample run also tried unlimited depth, and Random Forest still caught under 4% of 2018 attacks, so the picture is the same.
- **Binary task, offline evaluation:** these are not deployment-ready detectors.

## 7. Change from the preliminary results

The earlier sample run (300k 2017 rows; 150k rows per 2018 file) gave the same picture: LR weighted best on 2018 (F1 0.383 → now 0.350), trees near zero (RF 0.070 → now 0.026), within-2018 diagnostic ≈ 0.85 (now 0.945). The full run uses each 2018 day in its true proportion. The sample took the same number of rows from every file, which over-represented small attack days.

## 8. Files

- Tables: `results/metrics/` (`within_dataset_results.csv`, `cross_dataset_results.csv`, `generalization_gap.csv`, `class_weighting_effect_2017.csv` / `_2018.csv`, `per_attack_recall_2017_test.csv` / `_2018.csv`, `validity_check_within_2018.csv`, `validation_model_selection.csv`, `dataset_2018_files.csv`, `dataset_2018_labels.csv`, `experiment_config.json`, `final_summary.txt`)
- Figures: `results/figures/` (confusion matrices for 2017 test and 2018, model comparison per dataset, generalization gap, natural vs weighted, recall and FPR comparisons, RF feature importance)
- Trained models: `results/models/` (8 fitted pipelines, about 49 MB). Load one with `joblib.load(...)` and call `.predict()`; no retraining needed.
