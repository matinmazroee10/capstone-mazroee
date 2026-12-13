"""Small, testable pieces: validate, split, build pipelines, compare, evaluate, summarize, monitor.

Nothing in this file trains or saves anything when it is imported.
"""
import hashlib

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .config import (CATEGORICAL, COLUMN_ORDER, CV_FOLDS, FEATURES, ID_COLUMN, LIMITS,
                     MACHINE_TYPES, NUMERIC, SEED, TARGET, TEST_SIZE)


def file_sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


# ---------- 1. validation ----------
def validate_data(frame):
    """Check the data contract. Raise ValueError if it's broken; return audit numbers if it's fine.
    Missing PREDICTORS are allowed (the pipeline fills them). Missing IDs or targets are not."""
    if list(frame.columns) != COLUMN_ORDER:
        raise ValueError(f"Expected columns {COLUMN_ORDER}")
    if frame[ID_COLUMN].isna().any() or frame[ID_COLUMN].duplicated().any():
        raise ValueError("record_id must be present and unique")
    if frame[TARGET].isna().any() or set(frame[TARGET].unique()) != {0, 1}:
        raise ValueError("needs_service must only contain 0 and 1, with no missing values")
    for column, (low, high) in LIMITS.items():
        values = pd.to_numeric(frame[column], errors="raise").dropna()
        if not np.isfinite(values).all() or not values.between(low, high).all():
            raise ValueError(f"{column} has a value outside {low} to {high}")
    if not set(frame["machine_type"].dropna()) <= set(MACHINE_TYPES):
        raise ValueError("machine_type has an unknown category")
    return {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "missing": {k: int(v) for k, v in frame.isna().sum().items()},
        "duplicate_rows_ignoring_id": int(frame.drop(columns=ID_COLUMN).duplicated().sum()),
        "target_counts": {str(k): int(v) for k, v in frame[TARGET].value_counts().sort_index().items()},
        "observed_ranges": {c: [float(frame[c].min()), float(frame[c].max())] for c in NUMERIC},
    }


# ---------- 2. split ----------
def split_data(frame):
    """One protected, stratified 75/25 split. The 25% is only used once at the very end."""
    train, test = train_test_split(frame, test_size=TEST_SIZE, stratify=frame[TARGET], random_state=SEED)
    assert set(train[ID_COLUMN]).isdisjoint(test[ID_COLUMN])
    return train.copy(), test.copy()


# ---------- 3. pipelines and candidates ----------
def build_pipeline(estimator):
    """Fill missing values, scale numbers, one-hot the category, then the model.
    Because this is one Pipeline, all of these are fit only on training folds."""
    numbers = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    category = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                         ("encode", OneHotEncoder(handle_unknown="ignore"))])
    prep = ColumnTransformer([("numeric", numbers, NUMERIC), ("category", category, CATEGORICAL)])
    return Pipeline([("preprocess", prep), ("model", estimator)])


def candidate_models():
    """Dummy + three families (logistic, tree, random forest = ensemble).
    The list order is also the tie-break order (simpler models first)."""
    models = [
        ("dummy_prior", DummyClassifier(strategy="prior")),
        ("logistic_C0.1", LogisticRegression(C=0.1, max_iter=2000)),
        ("logistic_C1", LogisticRegression(C=1.0, max_iter=2000)),
        ("tree_depth3", DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=SEED)),
        ("tree_depth6", DecisionTreeClassifier(max_depth=6, min_samples_leaf=10, random_state=SEED)),
        ("forest_leaf2", RandomForestClassifier(n_estimators=150, min_samples_leaf=2, random_state=SEED, n_jobs=1)),
        ("forest_leaf10", RandomForestClassifier(n_estimators=150, min_samples_leaf=10, random_state=SEED, n_jobs=1)),
    ]
    return [(name, build_pipeline(model)) for name, model in models]


def compare_candidates(train):
    """Every candidate gets the SAME 3 training folds. The test set is never passed in."""
    folds = list(StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED).split(train[FEATURES], train[TARGET]))
    rows = []
    for order, (name, pipeline) in enumerate(candidate_models()):
        scores = cross_val_score(pipeline, train[FEATURES], train[TARGET], cv=folds, scoring="roc_auc")
        rows.append({"candidate": name, "order": order,
                     "fold_1": float(scores[0]), "fold_2": float(scores[1]), "fold_3": float(scores[2]),
                     "mean_cv_roc_auc": float(scores.mean()), "sd_cv_roc_auc": float(scores.std())})
    table = pd.DataFrame(rows)
    winner = table.sort_values(["mean_cv_roc_auc", "order"], ascending=[False, True]).iloc[0]["candidate"]
    return table, str(winner)


# ---------- 4. evaluation ----------
def evaluation_report(model, X, y, threshold):
    probability = model.predict_proba(X)[:, list(model.classes_).index(1)]
    prediction = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {"n": int(len(y)), "positive_cases": int(np.sum(y)), "threshold": threshold,
            "roc_auc": float(roc_auc_score(y, probability)), "accuracy": float(accuracy_score(y, prediction)),
            "precision": float(precision_score(y, prediction, zero_division=0)),
            "recall": float(recall_score(y, prediction, zero_division=0)),
            "f1": float(f1_score(y, prediction, zero_division=0)),
            "log_loss": float(log_loss(y, probability, labels=[0, 1])),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


# ---------- 5. dashboard numbers (training rows only) ----------
def summarize_training(train):
    stats = {}
    for column in NUMERIC:
        s = train[column]
        stats[column] = {"count": int(s.count()), "missing": int(s.isna().sum()), "mean": round(float(s.mean()), 2),
                         "sd": round(float(s.std()), 2), "min": round(float(s.min()), 2),
                         "median": round(float(s.median()), 2), "max": round(float(s.max()), 2)}
    counts, edges = np.histogram(train["temperature_c"].dropna(), bins=8)
    by_type = train.groupby("machine_type")[TARGET].agg(["count", "mean"])
    return {
        "rows": int(len(train)),
        "class_counts": {str(k): int(v) for k, v in train[TARGET].value_counts().sort_index().items()},
        "positive_rate": round(float(train[TARGET].mean()), 4),
        "numeric": stats,
        "temperature_histogram": {"counts": counts.tolist(), "edges": [round(float(e), 2) for e in edges]},
        "service_rate_by_machine_type": {k: {"rows": int(r["count"]), "rate": round(float(r["mean"]), 4)}
                                         for k, r in by_type.iterrows()},
        "population": "Training partition (900 rows) of a fictional equipment simulation",
    }


# ---------- 6. monitoring ----------
def monitor_numeric(reference, current):
    """Compare a current batch to the training reference. Flag a feature if its mean moves more than
    0.5 reference SDs, or its missing rate changes by more than 5 percentage points."""
    rows = []
    for column in NUMERIC:
        ref, cur = reference[column], current[column]
        sd = float(ref.std(ddof=0))
        shift = float((cur.mean() - ref.mean()) / sd) if sd > 0 else None
        missing_change = float(cur.isna().mean() - ref.isna().mean())
        rows.append({"feature": column, "reference_mean": round(float(ref.mean()), 3),
                     "current_mean": round(float(cur.mean()), 3), "standardized_mean_shift": round(shift, 3),
                     "missing_rate_change": round(missing_change, 3),
                     "review_flag": bool(abs(shift) > 0.5 or abs(missing_change) > 0.05)})
    return pd.DataFrame(rows)
