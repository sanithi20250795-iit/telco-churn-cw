# CM2604 Machine Learning – Coursework Part 01: Telco Customer Churn

This project compares K-Nearest Neighbours (KNN), Logistic Regression and Random Forest for binary customer-churn prediction.

**Author:** Sanithi Dissanayake (RGU 2522851 / IIT 20250795) | **Module:** CM2604 Machine Learning, 2026/2027  
**Repository:** https://github.com/sanithi20250795-iit/telco-churn-cw  
**Dataset:** [IBM Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), copy in `data/`

## Run order

Run the notebooks in order from the `notebooks/` folder. The shell script runs the complete workflow:

```bash
./run_all.sh
```

| # | Notebook | Purpose |
|---|---|---|
| 01 | `01_eda` | Explore raw data, data quality, churn rates, numeric distributions and feature relationships. |
| 02 | `02_data_cleaning` | Apply the documented data-cleaning rules. |
| 03 | `03_feature_engineering` | Create and check row-wise engineered features. |
| 04 | `04_split_preprocessing_leakage` | Split data, preprocess inside pipelines and demonstrate leakage risks. |
| 05 | `05_model_knn` | Train and tune KNN; compare baseline and tuned models. |
| 06 | `06_model_logistic_regression` | Train and tune Logistic Regression; inspect coefficients. |
| 07 | `07_model_random_forest` | Train and tune Random Forest; inspect built-in feature importance. |
| 08 | `08_model_comparison` | Compare test metrics, ROC/PR curves, confusion matrices and cumulative gains. |
| 09 | `09_ablation_experiments` | Optional training-only checks of feature engineering and class weights. |
| 10 | `10_fairness_audit` | Compare group error rates and document development ethics and post-deployment monitoring. |

Keep the project folder structure (`notebooks/`, `data/`, `results/`, `models/`) and `churn_utils.py` together.

## Main modelling decisions

- The three algorithms are KNN, Logistic Regression and Random Forest.
- Baseline and tuned settings are compared.
- Hyper-parameters are selected using GridSearchCV and stratified five-fold cross-validation on training data.
- All models use the same probability threshold: **0.5**.
- The held-out test set is used for final evaluation.
- Preprocessing is placed inside a scikit-learn Pipeline so that it is fitted on training folds only.
- KNN has no built-in feature-importance measure; Logistic Regression coefficients and Random Forest built-in feature importance are used where available.
- EDA compares group churn rates directly; it does not use chi-square testing or Cramér's V.
- Model comparison does not use bootstrap confidence intervals, paired bootstrap tests or calibration curves.
- Fairness analysis reports observed group recall and false-positive rates without bootstrap intervals.

## Headline tuned test results (threshold = 0.5)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| KNN | 0.797 | 0.623 | 0.596 | 0.609 | 0.834 | 0.610 |
| Logistic Regression | 0.803 | 0.668 | 0.511 | 0.579 | 0.842 | 0.635 |
| Random Forest | 0.800 | 0.673 | 0.479 | 0.559 | 0.844 | 0.658 |

These are the stored held-out test results from the supplied fitted models, recalculated using the common 0.5 threshold. Re-running the notebooks retrains the models and may produce small differences depending on the installed library versions.

## Data leakage safeguards

- Imputation, scaling and encoding are fitted inside the model pipeline.
- Cleaning and feature engineering use fixed row-wise rules.
- The target and customer identifier are not model inputs.
- Hyper-parameter tuning uses training folds only.
- The held-out test set is reserved for final evaluation.
- Fairness checks use the test-set predictions at the common 0.5 threshold.

## Limitations

- The dataset is a single static snapshot with no dates, so time-based validation was not possible. Churners' `tenure` stops at departure, which may inflate the tenure signal.
- Results use one stratified train/test split. No confidence intervals or significance tests were used, so small gaps between models (for example ROC-AUC 0.842 versus 0.844) should not be over-interpreted.
- Search grids are limited, and the engineered features add little.
- Senior customers have higher false-positive rates in all three models. Predictions should support only helpful retention actions, with human review.
- Class weights were tested in cross-validation only, not on the test set.

## Use of generative AI

This coursework is in the module's "5: Full AI" category. I used ChatGPT (OpenAI) and Claude (Anthropic) to support planning, review of the coursework structure, checking consistency between the report and implementation, suggesting code corrections and improving presentation. I reviewed the suggestions, ran all code myself and remain responsible for the implementation, results and submission. Full details are in Appendix B of the report.

## Notes

- `run_all.sh` executes notebooks in sequence and may take several minutes.
- Use the Python packages listed in `requirements.txt`.
- Saved `.joblib` models are version-sensitive. If a scikit-learn version warning appears, run the notebooks from the beginning to recreate the models in the installed environment.


