from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .evaluation import evaluate_search, fit_search
from .tables import aligned_target


def load_feature_class_target(
    feature_csv: str | Path,
    target_csv: str | Path,
    id_column: str,
    target_column: str,
    allowed_labels: list[str] | None = None,
):
    features, targets = aligned_target(feature_csv, target_csv, id_column, target_column)
    if allowed_labels is not None:
        keep = targets.isin(allowed_labels)
        features, targets = features.loc[keep], targets.loc[keep]
    if targets.empty:
        raise ValueError("No eligible classification labels remain.")
    return (
        features.to_numpy(dtype=float), targets.to_numpy(dtype=str),
        features.index.tolist(), features.columns.tolist(),
    )


def split_classification_dataset(X, y, test_size=0.2, random_state=111):
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def resolve_classification_cv(cv: int, y_train) -> int:
    if cv < 2:
        raise ValueError("Cross-validation requires at least two folds.")
    label_counts = pd.Series(y_train).value_counts()
    if len(label_counts) < 2:
        raise ValueError("Classification requires at least two classes in the training split.")
    min_count = int(label_counts.min())
    if min_count < 2:
        raise ValueError(
            "At least one class has fewer than 2 training samples, so cross-validation cannot run."
        )
    return min(cv, min_count)


def classification_metrics(y_true, y_pred, labels: list[str] | None = None):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "confusion_matrix": cm.tolist(),
        "labels": labels or sorted(pd.unique(np.concatenate([y_true, y_pred])).tolist()),
    }


def print_classification_metrics(label, metrics):
    print(
        f"{label} -> "
        f"accuracy: {metrics['accuracy']:.6f}  "
        f"balanced_accuracy: {metrics['balanced_accuracy']:.6f}  "
        f"macro_f1: {metrics['macro_f1']:.6f}"
    )


def _run_classifier(
    estimator,
    param_grid,
    *,
    feature_csv,
    target_csv,
    id_column,
    target_column,
    allowed_labels=None,
    test_size=0.2,
    random_state=111,
    cv=5,
    n_jobs=-1,
):
    X, y, ids, feature_names = load_feature_class_target(
        feature_csv=feature_csv,
        target_csv=target_csv,
        id_column=id_column,
        target_column=target_column,
        allowed_labels=allowed_labels,
    )
    print("Feature columns:", len(feature_names))
    print("Matched samples:", len(y))
    print("Class distribution:", pd.Series(y).value_counts().to_dict())

    train_idx, test_idx, y_train, _ = split_classification_dataset(
        np.arange(len(y)), y, test_size=test_size, random_state=random_state
    )
    effective_cv = resolve_classification_cv(cv, y_train)
    folds = list(StratifiedKFold(n_splits=effective_cv).split(train_idx, y_train))
    min_fold = min(len(train) for train, _ in folds)
    for grid in param_grid:
        if "knn__n_neighbors" in grid:
            # Tiny fixtures can have fewer training rows than every requested k.
            grid["knn__n_neighbors"] = [k for k in grid["knn__n_neighbors"] if k <= min_fold] or [1]
    search = fit_search(
        estimator, param_grid, X[train_idx], y_train, feature_names, folds, n_jobs, "accuracy"
    )
    labels = allowed_labels or sorted(pd.unique(y).tolist())
    result = evaluate_search(
        search, X, y, ids, train_idx, test_idx, folds,
        partial(classification_metrics, labels=labels), random_state,
    )
    print_classification_metrics("Train", result["train_metrics"])
    print_classification_metrics("Test", result["test_metrics"])
    result["class_distribution"] = pd.Series(y).value_counts().to_dict()
    result["target_column"] = target_column
    return result


def run_rf_classifier(
    feature_csv="output_n/number.csv",
    target_csv="OPV_exp_data.csv",
    id_column="No.",
    target_column="label",
    allowed_labels=None,
    test_size=0.2,
    random_state=111,
    cv=5,
    n_jobs=-1,
    quick=False,
):
    if quick:
        param_grid = [{
            "max_depth": [6, 10],
            "max_features": ["sqrt"],
            "n_estimators": [50, 100],
        }]
    else:
        param_grid = [{
            "max_depth": [4, 6, 10, 20],
            "max_features": ["sqrt", "log2"],
            "n_estimators": [50, 100, 200],
        }]
    return _run_classifier(
        RandomForestClassifier(random_state=random_state),
        param_grid,
        feature_csv=feature_csv,
        target_csv=target_csv,
        id_column=id_column,
        target_column=target_column,
        allowed_labels=allowed_labels,
        test_size=test_size,
        random_state=random_state,
        cv=cv,
        n_jobs=n_jobs,
    )


def run_knn_classifier(
    feature_csv="output_n/number.csv",
    target_csv="OPV_exp_data.csv",
    id_column="No.",
    target_column="label",
    allowed_labels=None,
    test_size=0.2,
    random_state=111,
    cv=5,
    n_jobs=-1,
    quick=False,
):
    if quick:
        param_grid = [{
            "knn__n_neighbors": [3, 5, 7],
            "knn__weights": ["uniform", "distance"],
        }]
    else:
        param_grid = [{
            "knn__n_neighbors": [3, 5, 7, 9, 11],
            "knn__weights": ["uniform", "distance"],
        }]
    estimator = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier()),
    ])
    return _run_classifier(
        estimator,
        param_grid,
        feature_csv=feature_csv,
        target_csv=target_csv,
        id_column=id_column,
        target_column=target_column,
        allowed_labels=allowed_labels,
        test_size=test_size,
        random_state=random_state,
        cv=cv,
        n_jobs=n_jobs,
    )


def run_svm_classifier(
    feature_csv="output_n/number.csv",
    target_csv="OPV_exp_data.csv",
    id_column="No.",
    target_column="label",
    allowed_labels=None,
    test_size=0.2,
    random_state=111,
    cv=5,
    n_jobs=-1,
    quick=False,
):
    if quick:
        param_grid = [{
            "svc__C": [1, 2, 10],
            "svc__gamma": [1e-4, 1e-3],
        }]
    else:
        param_grid = [{
            "svc__C": [0.5, 1, 2, 10, 50],
            "svc__gamma": [1e-5, 1e-4, 1e-3, 1e-2],
        }]
    estimator = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel="rbf", random_state=random_state)),
    ])
    return _run_classifier(
        estimator,
        param_grid,
        feature_csv=feature_csv,
        target_csv=target_csv,
        id_column=id_column,
        target_column=target_column,
        allowed_labels=allowed_labels,
        test_size=test_size,
        random_state=random_state,
        cv=cv,
        n_jobs=n_jobs,
    )


def run_mlp_classifier(
    feature_csv="output_n/number.csv",
    target_csv="OPV_exp_data.csv",
    id_column="No.",
    target_column="label",
    allowed_labels=None,
    test_size=0.2,
    random_state=111,
    cv=5,
    n_jobs=-1,
    quick=False,
):
    if quick:
        param_grid = [{
            "mlp__hidden_layer_sizes": [(64,), (128,)],
            "mlp__alpha": [1e-4, 1e-3],
        }]
    else:
        param_grid = [{
            "mlp__hidden_layer_sizes": [(64,), (128,), (128, 64)],
            "mlp__alpha": [1e-5, 1e-4, 1e-3],
        }]
    estimator = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(max_iter=1000, random_state=random_state)),
    ])
    return _run_classifier(
        estimator,
        param_grid,
        feature_csv=feature_csv,
        target_csv=target_csv,
        id_column=id_column,
        target_column=target_column,
        allowed_labels=allowed_labels,
        test_size=test_size,
        random_state=random_state,
        cv=cv,
        n_jobs=n_jobs,
    )


def main(**kwargs):
    run_rf_classifier(**kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a classifier on PUFp features.")
    parser.add_argument("--feature-csv", default="output_n/number.csv")
    parser.add_argument("--target-csv", default="OPV_exp_data.csv")
    parser.add_argument("--id-column", default="No.")
    parser.add_argument("--target-column", default="label")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=111)
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    main(
        feature_csv=args.feature_csv,
        target_csv=args.target_csv,
        id_column=args.id_column,
        target_column=args.target_column,
        test_size=args.test_size,
        random_state=args.random_state,
        cv=args.cv,
        n_jobs=args.n_jobs,
        quick=args.quick,
    )
