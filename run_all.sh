#!/usr/bin/env bash
# Re-runs the whole project in order (about 10 minutes on one CPU core).
set -e
cd "$(dirname "$0")/notebooks"
for nb in 01_eda 02_data_cleaning 03_feature_engineering 04_split_preprocessing_leakage \
          05_model_knn 06_model_logistic_regression 07_model_random_forest \
          08_model_comparison 09_ablation_experiments 10_fairness_audit; do
  echo "Running $nb ..."
  jupyter nbconvert --to notebook --execute --inplace "$nb.ipynb"
done
