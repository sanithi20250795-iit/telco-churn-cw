# CM2604 Machine Learning – Coursework Part 01: Telco Customer Churn

KNN, Logistic Regression and Random Forest on the Telco Customer Churn dataset (7,043 customers, 26.5% churn).
Run the notebooks **in this order** (`./run_all.sh` does it for you); each one saves files the next one reads.
Keep the folder structure (`notebooks/`, `data/`, `results/`, `models/`) and `churn_utils.py` in the project root.

| # | Notebook | What it does | Writes |
|---|----------|--------------|--------|
| 01 | `01_eda` | EDA on the **raw** data, before any cleaning (Task 1). Finds every data-quality problem. | – |
| 02 | `02_data_cleaning` | Fixes the problems found in 01 with fixed row-wise rules. | `data/telco_clean.csv` |
| 03 | `03_feature_engineering` | Six row-wise engineered features + a test proving they cannot leak. | `data/telco_features.csv` |
| 04 | `04_split_preprocessing_leakage` | Stratified split, leak-free preprocessing design, **data-leakage audit and demonstrations**. | `data/train.csv`, `data/test.csv` |
| 05 | `05_model_knn` | Baseline (A) → tuned (B) → threshold, CV + test, importance. | `results/knn_*`, `models/knn.joblib` |
| 06 | `06_model_logistic_regression` | same | `results/logistic_regression_*` |
| 07 | `07_model_random_forest` | same | `results/random_forest_*` |
| 08 | `08_model_comparison` | Both settings side by side, ROC/PR, bootstrap CIs, lift, calibration, importance. | `results/all_models_results.csv` |
| 09 | `09_ablation_experiments` | Did feature engineering help? class weights vs threshold? (training data only) | `results/ablation_*.csv` |
| 10 | `10_fairness_audit` | Group metrics with confidence intervals, sensitivity test, **Task 3 ethics + post-deployment plan**. | `results/fairness_*.csv` |

`churn_utils.py` holds the shared helpers (pipelines, metrics, threshold choice, bootstrap).
`report_appendix/source_code.txt` is all source code as **plain text** for the report appendix.

## Data-leakage safeguards (where each one lives)
| Risk | Safeguard | Where |
|---|---|---|
| Scaler / imputer / encoder fitted on test rows | They are inside a scikit-learn `Pipeline`, refitted on the training part of every CV fold | `churn_utils.make_pipeline`, 04, 05–07 |
| Cleaning / feature engineering using other rows | Only fixed row-wise rules; a test proves features are identical when computed on a subset | 02, 03 §3 |
| Target or ID among the inputs | `Churn` removed, `customerID` dropped, assertion + target-leak demonstration | 04 §5 |
| Hyper-parameters tuned on test data | `GridSearchCV` on training folds only; test set first used in each model notebook's final section | 05–07 |
| Decision threshold tuned on test data | Chosen from out-of-fold **training** predictions | 05–07 §4 |
| Model / feature decisions on test data | Permutation importance on a training sample; ablations by cross-validation on training data | 05–07, 09 |
| Duplicate customers across the split | Counted (8 of 1,409 test rows) | 04 §6 |
| Snapshot / time leakage | Cannot be removed with this data – stated as a limitation | 04 §7 |

Measured effect of scaling before cross-validation: ≈ 0.0001 ROC-AUC (negligible for a scaler, but the safeguard is free).

## Headline results (held-out test set, 1,409 customers)
| Model | Setting | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|---|
| KNN | Baseline | 0.50 | 0.768 | 0.569 | 0.521 | 0.544 | 0.774 | 0.514 |
| KNN | Tuned | 0.50 | 0.797 | 0.623 | 0.596 | 0.609 | 0.834 | 0.610 |
| KNN | Tuned + threshold | 0.42 | 0.768 | 0.549 | 0.709 | 0.618 | 0.834 | 0.610 |
| Logistic Regression | Baseline | 0.50 | 0.798 | 0.651 | 0.519 | 0.577 | 0.842 | 0.637 |
| Logistic Regression | Tuned | 0.50 | 0.803 | 0.668 | 0.511 | 0.579 | 0.842 | 0.635 |
| Logistic Regression | Tuned + threshold | 0.29 | 0.749 | 0.519 | 0.770 | 0.620 | 0.842 | 0.635 |
| Random Forest | Baseline | 0.50 | 0.791 | 0.633 | 0.508 | 0.564 | 0.824 | 0.619 |
| Random Forest | Tuned | 0.50 | 0.800 | 0.673 | 0.479 | 0.559 | 0.844 | 0.658 |
| Random Forest | Tuned + threshold | 0.31 | 0.767 | 0.543 | 0.770 | 0.637 | 0.844 | 0.658 |

Differences between Logistic Regression and Random Forest are within sampling noise (paired bootstrap, Notebook 08); both beat KNN in ROC-AUC.
Engineered features did not measurably improve the models (Notebook 09). Seniors are wrongly flagged about twice as often (Notebook 10).

## Mapping to the lecturer's labs
Split → `fit_transform` on train / `transform` on test (KNN lab) is implemented inside the pipeline for every CV fold; stratified 80/20 split, K-fold CV and `GridSearchCV` follow the KNN/diabetes tutorial, but tuning is done on the training split only (the tutorial's `fit(X, y)` on all data is a teaching shortcut); `confusion_matrix`/`classification_report` ideas are extended with ROC, PR and F1; one-hot encoding is used instead of `LabelEncoder` for unordered categories.

Dataset: IBM Telco Customer Churn sample data (public; also on Kaggle). Student: Sanithi Dissanayake – CM2604 (2026/2027).
