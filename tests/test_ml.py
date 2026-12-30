"""Small, deterministic checks for sample alignment and training-only evaluation."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd


HAS_ML = all(importlib.util.find_spec(name) for name in ("sklearn", "matplotlib"))


@unittest.skipUnless(HAS_ML, "requires ML dependencies")
class MLTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.features = self.root / "number.csv"
        self.targets = self.root / "targets.csv"
        self.features.write_text(",0\n001,4\n1,8\n", encoding="utf-8")
        self.targets.write_text("id,y,label\n1,12,p\n001,10,n\n", encoding="utf-8")

    def test_lexical_ids_keep_feature_order(self):
        from purs.ml.common import load_feature_target
        from purs.ml.classification import load_feature_class_target

        X, y, ids, _ = load_feature_target(self.features, self.targets, "id", "y")
        self.assertEqual(ids, ["001", "1"])
        self.assertEqual(X[:, 0].tolist(), [4, 8])
        self.assertEqual(y.tolist(), [10, 12])
        _, labels, class_ids, _ = load_feature_class_target(self.features, self.targets, "id", "label")
        self.assertEqual(class_ids, ids)
        self.assertEqual(labels.tolist(), ["n", "p"])

    def test_bad_ids_and_nonfinite_values_cannot_be_silently_dropped(self):
        from purs.ml.common import load_feature_target
        from purs.ml.classification import load_feature_class_target

        for rows in ("1,1,n\n1,3,p", "1,1,n\n ,3,p", "1,1,n\n2,3,tie"):
            with self.subTest(rows=rows):
                self.targets.write_text("id,y,label\n" + rows, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "sample ID"):
                    load_feature_target(self.features, self.targets, "id", "y")
                with self.assertRaisesRegex(ValueError, "sample ID"):
                    load_feature_class_target(self.features, self.targets, "id", "label", ["n", "p"])
        self.targets.write_text("id,y\n1,10\n001,inf\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "finite"):
            load_feature_target(self.features, self.targets, "id", "y")
        self.features.write_text(",0\n1,3\n1,9\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_feature_target(self.features, self.targets, "id", "y")

    def test_fusion_never_loses_base_rows(self):
        from purs.ml.feature_fusion import build_standard_scalar_feature_table, combine_feature_tables

        self.targets.write_text("sample_id,mu\n1,4\n001,5\n", encoding="utf-8")
        scalars = build_standard_scalar_feature_table(self.targets, feature_columns=["mu"])
        combined = combine_feature_tables(self.features, [scalars], require_exact_ids=True)
        self.assertEqual(combined.index.tolist(), ["001", "1"])
        self.assertEqual(combined["mu"].tolist(), [5, 4])
        with self.assertRaisesRegex(ValueError, "mismatch"):
            combine_feature_tables(self.features, [scalars.iloc[:1]])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            combine_feature_tables(self.features, [pd.concat([scalars, scalars])])
        self.targets.write_text("sample_id,mu\n001,4\n001,5\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            build_standard_scalar_feature_table(self.targets, feature_columns=["mu"])

    def test_mask_retains_named_scalars_and_seen_constant_pus(self):
        from purs.ml.evaluation import TrainingPUColumns

        select = TrainingPUColumns(["0", "1", "homo", "mu"])
        select.fit(np.array([[0, 2, 0, 4]]))
        self.assertEqual(select.transform(np.array([[9, 1, -5, 3]])).tolist(), [[1, -5, 3]])
        with self.assertRaisesRegex(ValueError, "no nonzero features"):
            select.fit(np.zeros((2, 4)))

    def test_extreme_scalar_in_one_row_cannot_rescale_other_rows(self):
        from purs.ml.feature_fusion import build_standard_scalar_feature_table

        ordinary = pd.Series([-2.0, 4.0, 1e12])
        mixed = pd.Series([*ordinary, 1e200, -1e200])
        pd.DataFrame({"sample_id": range(5), "mu": mixed}).to_csv(self.targets, index=False)
        raw = build_standard_scalar_feature_table(self.targets, feature_columns=["mu"])
        self.assertEqual(raw["mu"].tolist(), mixed.tolist())
        stabilized = build_standard_scalar_feature_table(
            self.targets, feature_columns=["mu"], compress_extremes=True
        )["mu"]
        self.assertEqual(stabilized.iloc[:3].tolist(), ordinary.tolist())
        self.assertTrue(np.isfinite(stabilized.to_numpy(dtype=np.float32)).all())
        self.assertGreater(stabilized.iloc[3], 1e12)
        self.assertAlmostEqual(stabilized.iloc[4], -stabilized.iloc[3])

    def test_unseen_pus_excluded_in_each_fold_and_test(self):
        from purs.ml.svm import run_svm

        ids = [f"{i:03d}" for i in range(10)]
        table = pd.DataFrame(np.eye(len(ids)), index=ids)
        table["constant"] = 0
        table.to_csv(self.features)
        pd.DataFrame({"id": ids, "y": range(len(ids))}).to_csv(self.targets, index=False)

        def run():
            with self.assertWarnsRegex(UserWarning, "No in-vocabulary PU"):
                return run_svm(self.features, self.targets, "id", "y", cv=2, n_jobs=1, quick=True)

        first = run()
        self.assertEqual(first["feature_count"], 9)
        self.assertEqual(first["input_feature_count"], 11)
        self.assertEqual(first["cv_metric"], "MAE")
        self.assertAlmostEqual(first["cv_score"], np.mean(first["cv_scores"]))
        self.assertEqual(first["test_true"], list(map(int, first["test_ids"])))
        coverage = first["pu_coverage"]
        self.assertEqual(coverage["test_unseen_pu_count"], 2)
        self.assertEqual(coverage["test_empty_pu_ids"], first["test_ids"])
        for fold in coverage["cv_folds"]:
            self.assertEqual(fold["train_pu_count"], 4)
            self.assertEqual(fold["unseen_sample_count"], 4)
            self.assertEqual(set(fold["validation_ids"]), set(fold["unseen_by_id"]))
        # Changing only out-of-vocabulary counts cannot change any prediction.
        table.loc[first["test_ids"]] *= 10000
        table.to_csv(self.features)
        second = run()
        self.assertEqual(first["test_predictions"], second["test_predictions"])
        self.assertEqual(first["cv_scores"], second["cv_scores"])
        json.dumps(first, allow_nan=False)

    def test_ties_filtered_after_alignment_and_knn_handles_small_folds(self):
        from purs.ml.classification import run_knn_classifier

        ids = [f"{i:02d}" for i in range(7)]
        pd.DataFrame({"0": range(1, 8)}, index=ids).to_csv(self.features)
        pd.DataFrame({"id": ids, "label": ["n"] * 3 + ["p"] * 3 + ["tie"]}).to_csv(self.targets, index=False)
        result = run_knn_classifier(
            self.features, self.targets, "id", "label", ["n", "p"], test_size=1/3,
            cv=2, n_jobs=1, quick=True,
        )
        self.assertEqual(result["best_params"]["knn__n_neighbors"], 1)
        self.assertEqual(result["cv_metric"], "accuracy")
        self.assertEqual(sorted(result["train_ids"] + result["test_ids"]), ids[:-1])
        self.assertEqual(len(result["test_predictions"]), 2)
        json.dumps(result, allow_nan=False)

    def test_prediction_axes_use_target_and_cover_data(self):
        from matplotlib.figure import Figure
        from purs.ml.krr import run_krr

        self.features.write_text(",0\n001,4\n1,8\n3,1\n", encoding="utf-8")
        self.targets.write_text("id,max_mobility\n1,2\n001,1\n3,125\n", encoding="utf-8")
        output = self.root / "pred.png"
        with mock.patch.object(Figure, "savefig", autospec=True, side_effect=Figure.savefig) as save:
            result = run_krr(
                self.features, self.targets, "id", "max_mobility",
                cv=2, n_jobs=1, quick=True, output_plot=output,
            )
        self.assertIsNone(result["test_metrics"]["R2"])
        self.assertIsNone(result["test_metrics"]["CC"])
        self.assertTrue(output.is_file())
        ax = save.call_args.args[0].axes[0]
        for label in (ax.get_xlabel(), ax.get_ylabel()):
            self.assertIn("cm² V⁻¹ s⁻¹", label)
        self.assertGreater(ax.get_xlim()[1], 125)
        self.assertEqual(ax.get_xlim(), ax.get_ylim())

    @unittest.skipUnless(importlib.util.find_spec("rdkit"), "requires fingerprint dependencies")
    def test_selection_ignores_better_test_scores_even_on_cv_ties(self):
        import runpy

        script = Path(__file__).resolve().parents[1] / "scripts/run_paper54_classification_baseline.py"
        select = runpy.run_path(str(script))["select_by_cv"]
        candidates = {
            "pufp": {
                "a": {"cv_metric": "accuracy", "cv_score": 0.8, "test_metrics": {"accuracy": 0.5}},
                "b": {"cv_metric": "accuracy", "cv_score": 0.7, "test_metrics": {"accuracy": 1.0}},
                "c": {"cv_metric": "accuracy", "cv_score": 0.8, "test_metrics": {"accuracy": 0.9}},
            },
        }
        self.assertEqual(select(candidates)["model"], "a")
