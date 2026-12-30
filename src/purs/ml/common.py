import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split

from .evaluation import evaluate_search, fit_search
from .tables import aligned_target


def load_feature_target(
    feature_csv="output_n/number.csv",
    target_csv="OPV_exp_data.csv",
    id_column="No.",
    target_column="PCE_max(%)",
):
    features, targets = aligned_target(feature_csv, target_csv, id_column, target_column)
    y = pd.to_numeric(targets, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(y).all():
        raise ValueError("Regression targets must be finite.")
    return features.to_numpy(dtype=float), y, features.index.tolist(), features.columns.tolist()


def split_dataset(X, y, test_size=0.2, random_state=111):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def resolve_cv(cv, train_size):
    if cv < 2:
        raise ValueError("Cross-validation requires at least two folds.")
    if train_size < 2:
        raise ValueError(
            "The training split contains fewer than 2 samples, so cross-validation cannot run. "
            "Increase the dataset size or reduce the test split."
        )
    return min(cv, train_size)


def regression_metrics(y_true, y_pred):
    # Undefined statistics stay JSON null, particularly for one-sample test sets.
    variable = len(y_true) > 1 and np.ptp(y_true) > 0
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)) if variable else None,
        "CC": float(np.corrcoef(y_true, y_pred)[0, 1]) if variable and np.ptp(y_pred) > 0 else None,
    }


def print_metrics(label, metrics):
    text = "  ".join(
        f"{key}: {value:.6f}" if value is not None else f"{key}: undefined"
        for key, value in metrics.items()
    )
    print(f"{label} -> {text}")


def plot_predictions(y_train, y_pred_train, y_test, y_pred_test, ylabel, output_path=None, *, xlabel="Observed"):
    if not output_path:
        return
    values = np.concatenate([y_train, y_pred_train, y_test, y_pred_test])
    pad = float(np.ptp(values)) * 0.05 or max(1, abs(float(values[0]))) * 0.05
    limits = (values.min() - pad, values.max() + pad)
    fig, ax = plt.subplots(figsize=(6, 6))
    try:
        ax.plot(y_train, y_pred_train, "o", label="Train", alpha=0.65)
        ax.plot(y_test, y_pred_test, "o", label="Test", alpha=0.75)
        ax.plot(limits, limits, "--", color="0.3", linewidth=1, zorder=0)
        ax.set(xlim=limits, ylim=limits, xlabel=xlabel, ylabel=ylabel, aspect="equal")
        ax.legend()
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)


def run_regression(
    estimator, grid, model_label, feature_csv, target_csv, id_column, target_column,
    test_size, random_state, cv, n_jobs, output_plot, target_label, *, shuffle_cv=False,
):
    X, y, ids, names = load_feature_target(feature_csv, target_csv, id_column, target_column)
    train_idx, test_idx, _, _ = split_dataset(np.arange(len(y)), y, test_size, random_state)
    splitter = KFold(
        n_splits=resolve_cv(cv, len(train_idx)), shuffle=shuffle_cv,
        random_state=random_state if shuffle_cv else None,
    )
    folds = list(splitter.split(train_idx))
    search = fit_search(
        estimator, grid, X[train_idx], y[train_idx], names, folds, n_jobs, "neg_mean_absolute_error"
    )
    result = evaluate_search(
        search, X, y, ids, train_idx, test_idx, folds, regression_metrics, random_state
    )
    print_metrics("Train", result["train_metrics"])
    print_metrics("Test", result["test_metrics"])
    target_label = target_label or {
        "max_mobility": "Maximum mobility (cm² V⁻¹ s⁻¹)",
        "ue": "Electron mobility (cm² V⁻¹ s⁻¹)",
        "uh": "Hole mobility (cm² V⁻¹ s⁻¹)",
    }.get(target_column, target_column)
    result["target_column"] = target_column
    result["target_label"] = target_label
    plot_predictions(
        result["train_true"], result["train_predictions"], result["test_true"], result["test_predictions"],
        f"{model_label} predicted {target_label}", output_plot, xlabel=f"Observed {target_label}",
    )
    return result
