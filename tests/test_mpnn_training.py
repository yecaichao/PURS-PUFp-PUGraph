"""Prepare/fit integration and failure cases for the optional PU-MPNN backend."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from purs.graph.pu_mpnn.prepare import run_prepare
from purs.graph.pu_mpnn.train import batches, load_prepared


class BatchTests(unittest.TestCase):
    def test_remainder_not_lost_or_counted_twice(self):
        order = np.array([4, 8, 6, 3, 2])
        parts = list(batches(order, 4))
        self.assertTrue(all(len(idx) == 4 for idx, count in parts))
        actual = np.concatenate([idx[:count] for idx, count in parts])
        np.testing.assert_array_equal(actual, order)


@unittest.skipUnless(importlib.util.find_spec("sparse"), "requires sparse")
class PreparedTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.source = self.folder / "in.csv"
        self.source.write_text(
            "sample_id,smiles,ue\n001,CC,0.1\n1,CO,0.5\n03,CN,2\n"
            "4,CCO,0\n5,c1ccccc1-c1ccccc1,6\n6,CCCC,10\n7,CCN,1\n", encoding="utf-8")
        self.graphs = self.folder / "data.pkl"

    def prepare(self):
        return run_prepare(self.source, self.graphs, target_column="ue", target_unit="cm^2 V^-1 s^-1")

    def test_unlabeled_refused(self):
        run_prepare(self.source, self.graphs)
        with self.assertRaisesRegex(ValueError, "target column"):
            load_prepared(self.graphs)

    def test_reordered_manifest_or_corrupt_pkl_refused_before_deserialization(self):
        prep = self.prepare()
        path = prep["manifest_json"]
        original = path.read_text(encoding="utf-8")
        changed = json.loads(original)
        changed["sample_ids"].reverse()
        path.write_text(json.dumps(changed), encoding="utf-8")
        with patch("purs.graph.pu_mpnn.train.pickle.loads", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "order"):
                load_prepared(self.graphs)
            path.write_text(original, encoding="utf-8")
            with self.graphs.open("ab") as stream:
                stream.write(b"bad")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_prepared(self.graphs)

    @unittest.skipUnless(importlib.util.find_spec("tensorflow"), "requires TensorFlow 2.15")
    def test_fit_partial_batches_lexical_ids_and_train_only_scaler(self):
        self.prepare()
        out = self.folder / "model"
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(sys.path)
        env["CUDA_VISIBLE_DEVICES"] = ""
        cmd = [sys.executable, "-m", "purs.graph.pu_mpnn.train", "--input-pkl", str(self.graphs),
               "--output-dir", str(out), "--batch-size", "4", "--epochs", "1"]
        result = subprocess.run(cmd, env=env, capture_output=True, cwd=self.folder)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))
        info = json.loads((out / "training.json").read_text(encoding="utf-8"))
        p = pd.read_csv(out / "predictions.csv", dtype={"sample_id": str})
        rows = pd.read_csv(self.source, dtype={"sample_id": str})
        tr, te = train_test_split(np.arange(len(rows)), test_size=0.2, random_state=111)
        self.assertEqual(p.sample_id.tolist(), rows.sample_id.tolist())
        self.assertEqual(set(te), set(p.index[p.split == "test"]))
        self.assertEqual(info["history"][0]["trained_rows"], len(tr))
        self.assertEqual(info["model"]["n_node"], 2)
        self.assertAlmostEqual(info["scaler"]["mean"], rows.ue.iloc[tr].mean())
        self.assertAlmostEqual(info["scaler"]["scale"], rows.ue.iloc[tr].std(ddof=0))
        self.assertTrue(np.isfinite(p.predicted).all())
        mae = (p.predicted.iloc[te] - rows.ue.iloc[te]).abs().mean()
        self.assertAlmostEqual(info["metrics"]["test"]["mae"], mae)
        self.assertTrue((out / "model.ckpt.index").is_file())
