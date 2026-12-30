import argparse
import itertools

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics.pairwise import linear_kernel, rbf_kernel, laplacian_kernel
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .evaluation import fit_search

from .common import run_regression


def make_kernel(X1, X2, kernel, gamma):
    if kernel == "linear":
        return linear_kernel(X1, X2)
    if kernel == "rbf":
        return rbf_kernel(X1, X2, gamma=gamma)
    if kernel == "laplacian":
        return laplacian_kernel(X1, X2, gamma=gamma)
    raise ValueError(f"Unsupported kernel: {kernel}")


class _KernelRidge(RegressorMixin, BaseEstimator):
    """Retain the original direct kernel solve and reuse its fitted coefficients."""

    def __init__(self, kernel="rbf", gamma=1e-4, alpha=1e-4):
        self.kernel = kernel
        self.gamma = gamma
        self.alpha = alpha

    def fit(self, X, y):
        self.X_train_ = X
        matrix = make_kernel(X, X, self.kernel, self.gamma)
        self.dual_coef_ = np.linalg.solve(matrix + self.alpha * np.eye(len(X)), y)
        return self

    def predict(self, X):
        return make_kernel(X, self.X_train_, self.kernel, self.gamma) @ self.dual_coef_


def fit_predict_kernel_ridge(X_train, y_train, X_eval, kernel, gamma, alpha):
    return _KernelRidge(kernel, gamma, alpha).fit(X_train, y_train).predict(X_eval)


def _kernel_grid(kernels, gammas, alphas):
    # Preserve the original tie order (kernel, gamma, alpha).
    return [
        {"krr__kernel": [kernel], "krr__gamma": [gamma], "krr__alpha": [alpha]}
        for kernel, gamma, alpha in itertools.product(kernels, gammas, alphas)
    ]


def _kernel_estimator():
    return Pipeline([("scaler", StandardScaler()), ("krr", _KernelRidge())])


def search_params(X_train, y_train, kernels, gammas, alphas, cv, random_state, feature_names=None):
    folds = list(KFold(n_splits=cv, shuffle=True, random_state=random_state).split(X_train))
    if feature_names is None:
        feature_names = list(range(X_train.shape[1]))
    search = fit_search(
        _kernel_estimator(), _kernel_grid(kernels, gammas, alphas),
        X_train, y_train, feature_names, folds, 1, "neg_mean_absolute_error",
    )
    return {k.removeprefix("model__krr__"): v for k, v in search.best_params_.items()}


def run_krr(
    feature_csv="output_n/number.csv",
    target_csv="OPV_exp_data.csv",
    id_column="No.",
    target_column="PCE_max(%)",
    test_size=0.2,
    random_state=111,
    cv=5,
    n_jobs=-1,
    output_plot=None,
    quick=False,
    target_label=None,
):
    if quick:
        kernels = ["rbf"]
        gammas = [1e-4, 1e-3]
        alphas = [1e-4, 1e-2]
    else:
        kernels = ["rbf", "laplacian", "linear"]
        gammas = list((1 / 2 ** np.arange(5, 18, 1.0)) ** 2)
        alphas = list(2 ** np.arange(-40, 0, 1.0))

    result = run_regression(
        _kernel_estimator(), _kernel_grid(kernels, gammas, alphas), "KRR",
        feature_csv, target_csv, id_column, target_column, test_size, random_state,
        cv, n_jobs, output_plot, target_label, shuffle_cv=True,
    )
    result["best_params"] = {k.removeprefix("krr__"): v for k, v in result["best_params"].items()}
    return result


def main(**kwargs):
    run_krr(**kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a Kernel Ridge regressor on OPV PUFp features.")
    parser.add_argument("--feature-csv", default="output_n/number.csv")
    parser.add_argument("--target-csv", default="OPV_exp_data.csv")
    parser.add_argument("--id-column", default="No.")
    parser.add_argument("--target-column", default="PCE_max(%)")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=111)
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--output-plot", default=None)
    parser.add_argument("--target-label", default=None, help="Target name and units for both axes.")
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
        output_plot=args.output_plot,
        target_label=args.target_label,
        quick=args.quick,
    )
