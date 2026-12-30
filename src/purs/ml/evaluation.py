"""Train-only PU vocabulary fitting and reproducible held-out predictions."""

import warnings

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline


class TrainingPUColumns(TransformerMixin, BaseEstimator):
    """Integer headers are PU indices in ring_total_list. Named scalars always survive."""

    def __init__(self, feature_names):
        self.feature_names = feature_names

    def fit(self, X, y=None):
        self.pu_ = np.array([str(name).isdigit() for name in self.feature_names], dtype=bool)
        seen = np.any(X != 0, axis=0)
        if not np.any(seen):
            raise ValueError("The training split has no nonzero features in any sample.")
        self.keep_ = ~self.pu_ | seen
        return self

    def transform(self, X):
        # Keep the original feature ordering, including nonzero constant columns.
        return np.ascontiguousarray(X[:, self.keep_])

    def empty_ids(self, X, ids):
        if not self.pu_.any():
            return []
        empty = ~np.any(X[:, self.pu_ & self.keep_] != 0, axis=1)
        return ids[empty].tolist()

    def coverage(self, X, ids):
        unseen = self.pu_ & ~self.keep_
        columns = np.asarray(self.feature_names)[unseen]
        present = X[:, unseen] != 0
        by_id = {
            ids[i]: columns[present[i]].tolist() for i in np.flatnonzero(present.any(axis=1))
        }
        return {
            "unseen_pu_count": int(present.any(axis=0).sum()),
            "unseen_sample_count": len(by_id),
            "unseen_by_id": by_id,
            "empty_pu_ids": self.empty_ids(X, ids),
        }


def fit_search(estimator, grid, X, y, feature_names, folds, n_jobs, scoring):
    """Grid search receives training rows only. Refit also learns its own vocabulary."""
    pipeline = Pipeline([("pu", TrainingPUColumns(feature_names)), ("model", estimator)])
    prefixed = [{"model__" + key: values for key, values in item.items()} for item in grid]
    return GridSearchCV(
        pipeline, prefixed, scoring=scoring, cv=folds, n_jobs=n_jobs, error_score="raise"
    ).fit(X, y)


def search_record(search, X_train, X_test, train_ids, test_ids, folds):
    selector = search.best_estimator_.named_steps["pu"]
    scores = [
        float(search.cv_results_[f"split{i}_test_score"][search.best_index_])
        for i in range(len(folds))
    ]
    if search.scoring == "neg_mean_absolute_error":
        scores = [-score for score in scores]
        metric = "MAE"
    else:
        metric = search.scoring

    # GridSearchCV discards the fold estimators. Reconstruct the exact masks from
    # the same explicit row indices, independently of the held-out test set.
    cv_folds = []
    for train_idx, val_idx in folds:
        fold = TrainingPUColumns(selector.feature_names).fit(X_train[train_idx])
        cv_folds.append({
            "validation_ids": train_ids[val_idx].tolist(),
            "train_pu_count": int((fold.pu_ & fold.keep_).sum()),
            **fold.coverage(X_train[val_idx], train_ids[val_idx]),
        })
    test = selector.coverage(X_test, test_ids)
    empty_train = selector.empty_ids(X_train, train_ids)
    empty_validation = sum(len(fold["empty_pu_ids"]) for fold in cv_folds)
    if empty_train or test["empty_pu_ids"] or empty_validation:
        warnings.warn(
            "No in-vocabulary PU for "
            f"{len(empty_train)} train, {len(test['empty_pu_ids'])} test and "
            f"{empty_validation} CV validation rows. Rows retained, see pu_coverage.",
            UserWarning,
        )
    return {
        "feature_count": int(selector.keep_.sum()),
        "input_feature_count": len(selector.feature_names),
        "best_params": {k.removeprefix("model__"): v for k, v in search.best_params_.items()},
        "cv_metric": metric,
        "cv_score": float(np.mean(scores)),
        "cv_scores": scores,
        "pu_coverage": {
            "train_pu_columns": np.asarray(selector.feature_names)[selector.pu_ & selector.keep_].tolist(),
            "train_empty_pu_ids": empty_train,
            **{"test_" + key: value for key, value in test.items()},
            "cv_folds": cv_folds,
        },
    }


def evaluate_search(search, X, y, ids, train_idx, test_idx, folds, metrics, random_state):
    train_ids, test_ids = np.asarray(ids)[train_idx], np.asarray(ids)[test_idx]
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    pred_train, pred_test = search.predict(X_train), search.predict(X_test)
    record = search_record(search, X_train, X_test, train_ids, test_ids, folds)
    print("Best params:", record["best_params"])
    print("Training CV", record["cv_metric"], record["cv_score"])
    return {
        **record,
        "sample_count": len(y),
        "random_state": random_state,
        "train_ids": train_ids.tolist(),
        "test_ids": test_ids.tolist(),
        "train_true": y_train.tolist(),
        "test_true": y_test.tolist(),
        "train_predictions": pred_train.tolist(),
        "test_predictions": pred_test.tolist(),
        "train_metrics": metrics(y_train, pred_train),
        "test_metrics": metrics(y_test, pred_test),
    }
