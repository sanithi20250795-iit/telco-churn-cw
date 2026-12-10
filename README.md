# Telco Customer Churn Prediction

**CM2604 Machine Learning, Coursework Part 01** | Informatics Institute of Technology / Robert Gordon University
Author: Sanithi Dissanayake (2522851 / 20250795)

Binary classification of customer churn on the IBM Telco Customer Churn dataset (7,043 customers, 26.5% churn), comparing **K-Nearest Neighbours**, **Logistic Regression** and **Random Forest**. The project covers EDA, leakage-safe preprocessing, hyperparameter tuning, threshold selection, ablation experiments and a fairness audit.

## Quick start

```bash
git clone https://github.com/sanithi20250795-iit/telco-churn-cw.git
cd telco-churn-cw

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

./run_all.sh                       # runs all 10 notebooks in order (about 10 minutes)
```

On Windows, run `./run_all.sh` from Git Bash, or open the notebooks in Jupyter or VS Code and run them in order 01 to 10.

The raw dataset is already included in `data/Telco-Customer-Churn.csv` (also on [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)). Results are reproducible because the random seed is fixed at 42.

## Repository structure

```
.
├── notebooks/            10 notebooks, run in order 01 to 10
├── churn_utils.py        Shared helpers: pipelines, metrics, threshold choice, bootstrap
├── data/                 Raw dataset and the files written by notebooks 02 to 04
├── results/              Saved tables (metrics, ablations, fairness, importances)
├── models/               Fitted pipelines (.joblib) for the three tuned models
├── report_appendix/      source_code.txt: all source code as plain text
├── run_all.sh            Re-runs every notebook in order
└── requirements.txt
```

Keep this folder structure and leave `churn_utils.py` in the project root, because the notebooks import it.

## Notebooks

Each notebook saves files that the next one reads, so run them in this order.

| # | Notebook | What it does | Writes |
|---|----------|--------------|--------|
| 01 | `01_eda` | EDA on the **raw** data, before any cleaning (Task 1). Finds every data-quality problem. | – |
| 02 | `02_data_cleaning` | Fixes the problems found in 01 with fixed row-wise rules. | `data/telco_clean.csv` |
| 03 | `03_feature_engineering` | Six row-wise engineered features, plus a test proving they cannot leak. | `data/telco_features.csv` |
| 04 | `04_split_preprocessing_leakage` | Stratified split, leak-free preprocessing design, leakage audit and demonstrations. | `data/train.csv`, `data/test.csv` |
| 05 | `05_model_knn` | Baseline (A), tuned (B), then threshold; CV and test results, importance. | `results/knn_*`, `models/knn.joblib` |
| 06 | `06_model_logistic_regression` | Same steps for Logistic Regression. | `results/logistic_regression_*`, `models/logistic_regression.joblib` |
| 07 | `07_model_random_forest` | Same steps for Random Forest. | `results/random_forest_*`, `models/random_forest.joblib` |
| 08 | `08_model_comparison` | Both settings side by side, ROC/PR, bootstrap CIs, gain, calibration, importance. | `results/all_models_results.csv` |
| 09 | `09_ablation_experiments` | Did feature engineering help? Class weights versus threshold? (training data only) | `results/ablation_*.csv` |
| 10 | `10_fairness_audit` | Group metrics with confidence intervals, sensitivity test, ethics and post-deployment plan (Task 3). | `results/fairness_*.csv` |

## Method summary

| Stage | What was done |
|---|---|
| Cleaning | 11 blank `TotalCharges` (tenure 0) set to 0; `customerID` dropped; `Churn` encoded 1/0 |
| Features | `tenure_group`, `num_services`, `avg_monthly_spend`, `charge_diff`, `auto_pay`, `has_family` |
| Preprocessing | Median imputation, standardisation (KNN and LR), one-hot encoding: 24 inputs become 48 features |
| Tuning | `GridSearchCV`, stratified 5-fold, ROC-AUC, whole pipeline searched, training data only |
| Selected | KNN: k = 101, uniform, Manhattan. LR: C = 0.1, L1. RF: max depth 7, min leaf 10, 200 trees |
| Threshold | F1-maximising cut-off from out-of-fold **training** predictions |
| Evaluation | Accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrices, bootstrap CIs, gain, calibration |
| Ethics | `gender` excluded from inputs; fairness audit by gender and senior-citizen status |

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
| Random Forest | Tuned + threshold | 0.31 | 0.767 | 0.543 | 0.770 | **0.637** | **0.844** | **0.658** |

- Differences between Logistic Regression and Random Forest are within sampling noise (paired bootstrap, Notebook 08); both beat KNN in ROC-AUC.
- Engineered features did not measurably improve the models (Notebook 09).
- Senior citizens are wrongly flagged about twice as often as other customers (Notebook 10).

## Data-leakage safeguards

| Risk | Safeguard | Where |
|---|---|---|
| Scaler, imputer or encoder fitted on test rows | Inside a scikit-learn `Pipeline`, refitted on the training part of every CV fold | `churn_utils.make_pipeline`, 04, 05–07 |
| Cleaning or feature engineering using other rows | Only fixed row-wise rules; a test proves features are identical when computed on a subset | 02, 03 |
| Target or ID among the inputs | `Churn` removed, `customerID` dropped, assertion and target-leak demonstration | 04 |
| Hyperparameters tuned on test data | `GridSearchCV` on training folds only; test set first used in each model notebook's final section | 05–07 |
| Decision threshold tuned on test data | Chosen from out-of-fold training predictions | 05–07 |
| Model or feature decisions on test data | Permutation importance on a training sample; ablations by cross-validation on training data | 05–07, 09 |
| Duplicate customers across the split | Counted (8 of 1,409 test rows) | 04 |
| Snapshot or time leakage | Cannot be removed with this data; stated as a limitation | 04 |

Measured effect of scaling before cross-validation: about 0.0001 ROC-AUC (negligible for a scaler, but the safeguard is free).

## Notes

- `models/*.joblib` were saved with the scikit-learn version in `requirements.txt`. If loading fails on another version, re-run notebooks 05 to 07.
- Notebooks 01 to 10 were run with the settings above; re-running them overwrites the files in `results/`, `models/` and `data/`.

## Dataset and acknowledgements

IBM Telco Customer Churn sample data (public; also on Kaggle), used for educational purposes only. Generative AI (Claude, Anthropic) was used under the permitted "Full AI" category; see Appendix B of the report.
