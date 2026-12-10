"""Shared helpers for the CM2604 Telco churn project.

Everything that is *fitted from data* (imputer, scaler, encoder, classifier, threshold)
is created here as part of an sklearn Pipeline, so it is always fitted on training rows only.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score, precision_recall_curve)

SEED = 42
TARGET = "Churn"
SENSITIVE = ["gender"]                     # kept in the data for the fairness audit, never a model input
ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
ENGINEERED_NUM = ["num_services", "avg_monthly_spend", "charge_diff"]
ENGINEERED_CAT = ["tenure_group", "auto_pay", "has_family"]
ENGINEERED = ENGINEERED_NUM + ENGINEERED_CAT
BASE_NUM = ["tenure", "MonthlyCharges", "TotalCharges"]


def get_paths():
    """Project folders; works when Jupyter is started in /notebooks or in the project root."""
    root = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
    paths = {"ROOT": root, "DATA": root / "data", "RESULTS": root / "results", "MODELS": root / "models"}
    for key in ("DATA", "RESULTS", "MODELS"):
        paths[key].mkdir(exist_ok=True)
    return paths


def cv_splitter():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def load_split(data_dir):
    """Readable (un-scaled, un-encoded) train / test frames written by notebook 04."""
    return pd.read_csv(Path(data_dir) / "train.csv"), pd.read_csv(Path(data_dir) / "test.csv")


def feature_lists(df, use_engineered=True, drop=()):
    """Numeric / categorical model-input columns. `gender` and the target are never included."""
    banned = set(SENSITIVE) | {TARGET} | set(drop)
    if not use_engineered:
        banned |= set(ENGINEERED)
    num = [c for c in BASE_NUM + ENGINEERED_NUM if c in df.columns and c not in banned]
    cat = [c for c in df.columns if c not in num and c not in banned]
    return num, cat


def make_preprocessor(num_cols, cat_cols, scale=True):
    """Median imputation (+ standardisation) for numbers, one-hot encoding for categories.
    NOT fitted here: it is fitted inside a Pipeline, on the training part of each fold only."""
    num_steps = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num_cols),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), cat_cols)])


def make_pipeline(clf, num_cols, cat_cols, scale=True):
    return Pipeline([("prep", make_preprocessor(num_cols, cat_cols, scale)), ("clf", clf)])


SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1", "roc_auc": "roc_auc",
           "pr_auc": "average_precision"}
METRIC_LABELS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1",
                 "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}


def metric_dict(y_true, score, threshold=0.5):
    """All metrics for probabilities `score` at a decision threshold."""
    pred = (np.asarray(score) >= threshold).astype(int)
    return {"accuracy": accuracy_score(y_true, pred), "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred), "f1": f1_score(y_true, pred),
            "roc_auc": roc_auc_score(y_true, score), "pr_auc": average_precision_score(y_true, score)}


def best_f1_threshold(y_true, score):
    """Threshold that maximises F1. Call it ONLY with out-of-fold training predictions, never with test data."""
    p, r, t = precision_recall_curve(y_true, score)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[np.nanargmax(f1)])


def bootstrap_ci(y_true, score, fn, n=1000, seed=SEED, alpha=0.05):
    """Percentile bootstrap CI of fn(y_true, score) over test rows."""
    rng = np.random.RandomState(seed)
    y_true, score = np.asarray(y_true), np.asarray(score)
    vals = []
    for _ in range(n):
        i = rng.randint(0, len(y_true), len(y_true))
        if y_true[i].min() == y_true[i].max():
            continue
        vals.append(fn(y_true[i], score[i]))
    return np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])


def cv_means(res, prefix="test_"):
    """Mean of every metric from sklearn.model_selection.cross_validate(...)."""
    return {k: float(np.mean(res[f"{prefix}{k}"])) for k in SCORING}
