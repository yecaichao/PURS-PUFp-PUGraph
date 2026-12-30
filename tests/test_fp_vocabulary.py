import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from purs.core.outputs import STANDARD_OUTPUT_FILES
from purs.core.units import SCHEME
from purs.fingerprint.build import PUFpVocabulary, build_pufp


class VocabularyTests(unittest.TestCase):
    def test_save_load_keeps_columns_and_rejects_modified_or_foreign_keys(self):
        train = ["C/C=C/C", r"C/C=C\C", "CC"]
        vocab = PUFpVocabulary().fit(train)
        self.assertEqual(SCHEME, "legacy-brackets-repaired-v1")
        self.assertEqual(len(vocab.units), 3)
        self.assertEqual(vocab.units, PUFpVocabulary().fit(reversed(train)).units)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vocabulary.json"
            vocab.save(path)
            frozen = PUFpVocabulary.load(path)
            np.testing.assert_array_equal(frozen.transform([train[1]]), vocab.transform(train)[1:2])
            with self.assertRaisesRegex(ValueError, "Unseen"):
                frozen.transform(["CCO"])
            payload = json.loads(path.read_text(encoding="utf8"))
            for invalid in (dict(payload, units=payload["units"][::-1]),
                            dict(payload, scheme="other-scheme"), dict(payload, units=[]), {}):
                path.write_text(json.dumps(invalid), encoding="utf8")
                with self.assertRaises(ValueError):
                    PUFpVocabulary.load(path)

    def test_known_and_unknown_repetitions_and_invalid_batches(self):
        vocab = PUFpVocabulary().fit_units([["CC"], ["NN"]])
        rows = [["NN", "NN", "OO", "OO"], ["CC", "OO"], ["OO"]]
        counts, missing = vocab.transform_units(iter(rows), unknown="report")
        self.assertEqual(counts.tolist(), [[0, 2], [1, 0], [0, 0]])
        self.assertEqual(missing, [{"OO": 2}, {"OO": 1}, {"OO": 1}])
        self.assertEqual(vocab.units, ("CC", "NN"))
        with self.assertRaises(ValueError):
            vocab.transform_units(rows, unknown="ignore")
        with self.assertRaises(ValueError):
            vocab.transform("CC")
        with self.assertRaises(ValueError):
            PUFpVocabulary().fit([])
        with self.assertRaises(ValueError):
            PUFpVocabulary(["C", "C"])
        with self.assertRaises(TypeError):
            vocab.index["CC"] = 1

    def test_batch_export_does_not_refit_on_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            train, test = base / "train.csv", base / "test.csv"
            train.write_text("sample_id,smiles\n1,CC\n2,CN\n", encoding="utf8")
            test.write_text("sample_id,smiles\n001,CN\n002,CCO\n", encoding="utf8")
            learned = build_pufp(train, output_dir=base / "train", strict=True)
            path = learned["vocabulary_json"]
            original_bytes = path.read_bytes()
            with self.assertRaises(ValueError):
                build_pufp(test, output_dir=base / "reject", vocabulary=path)
            out = base / "test"
            result = build_pufp(test, output_dir=out, vocabulary=path, unknown="report")
            for filename in STANDARD_OUTPUT_FILES:
                self.assertTrue((out / filename).is_file(), filename)
            self.assertEqual(path.read_bytes(), original_bytes)
            self.assertEqual(PUFpVocabulary.load(result["vocabulary_json"]).units, ("CC", "CN"))
            self.assertEqual(result["unseen_samples"], 1)
            self.assertEqual(result["zero_fingerprint_count"], 1)
            manifest = pd.read_csv(result["sample_manifest_csv"], dtype=str)
            self.assertEqual(manifest["sample_id"].tolist(), ["001", "002"])
            self.assertEqual(json.loads(manifest.loc[1, "unseen_units"]), {"CCO": 1})
            for name in ("number", "one_hot", "node_matrix"):
                table = pd.read_csv(out / (name + ".csv"), dtype=str, keep_default_na=False)
                self.assertEqual(table.iloc[:, 0].tolist(), ["001", "002"])
                self.assertEqual(table.iloc[:, 1:].astype(int).values.tolist(), [[0, 1], [0, 0]])
            types = pd.read_csv(out / "type_frame.csv", dtype=str, keep_default_na=False)
            self.assertEqual(types.iloc[:, 0].tolist(), ["001", "002"])
            self.assertEqual(types.iloc[1, 1], "unknown")
