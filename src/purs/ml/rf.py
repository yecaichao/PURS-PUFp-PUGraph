import argparse

from sklearn.ensemble import RandomForestRegressor

from .common import run_regression


def run_rf(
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
        tuned_parameters = [{
            "max_depth": [6, 10],
            "max_features": ["sqrt"],
            "n_estimators": [50, 100],
        }]
    else:
        param_range = [2, 6, 8, 10, 20, 30, 40, 50]
        tuned_parameters = [{
            "max_depth": param_range,
            "max_features": [1.0, "sqrt", "log2"],
            "n_estimators": list(range(5, 200, 5)),
        }]

    return run_regression(
        RandomForestRegressor(random_state=random_state), tuned_parameters, "Random Forest",
        feature_csv, target_csv, id_column, target_column, test_size, random_state,
        cv, n_jobs, output_plot, target_label,
    )


def main(**kwargs):
    run_rf(**kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a Random Forest regressor on OPV PUFp features.")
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
