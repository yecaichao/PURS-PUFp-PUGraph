"""PU graph integrity, reproducibility, optional labels and prepare-only contract."""

import importlib.util
import json
from pathlib import Path
import pickle
import tempfile
import unittest

import numpy as np
import pandas as pd
import yaml

from purs.graph.builders import build_pugraph, predict_pugraph, train_pugraph
from purs.graph.dataset import read_graph_table
from purs.graph.features import build_graph_dist_from_csv, featurize
from purs.graph.pu_mpnn.prepare import build_release_check_csv, run_prepare


HAS_GN = all(importlib.util.find_spec(m) for m in ("torch", "torchgraphs", "torch_scatter"))
HAS_SPARSE = importlib.util.find_spec("sparse") is not None


class GraphIntegrityTests(unittest.TestCase):
    def setUp(self):
        context = tempfile.TemporaryDirectory()
        self.addCleanup(context.cleanup)
        self.root = Path(context.name)
        self.csv = self.root / "source.csv"
        self.csv.write_text(
            "sample_id,smiles,mobility\n007,C,1.23\n7,CC,2.34\nNA,c1ccccc1OCCCCC,3.45\n"
            "1.0,CCCCCCOc1ccc(OCCCCCC)cc1,4.56\n", encoding="utf-8")
        self.raw = self.root / "unlabeled.csv"
        self.raw.write_text("sample_id,smiles\n007,C\nNA,c1ccccc1OCCCCC\n", encoding="utf-8")

    def test_local_features_reverse_consistently(self):
        f = featurize("c1ccccc1OCCCCC")
        self.assertEqual(f.nodes.shape, (2, 167))
        self.assertEqual(f.edges.shape, (2, 8))
        self.assertEqual(set(zip(f.senders, f.receivers)), {(0, 1), (1, 0)})
        np.testing.assert_array_equal(f.edges[0, :2], f.edges[1, :2])
        np.testing.assert_array_equal(f.edges[0, 2:5], f.edges[1, 5:])
        np.testing.assert_array_equal(f.edges[0, 5:], f.edges[1, 2:5])
        np.testing.assert_allclose(sorted(f.edges[0, [2, 5]] * 118), [6, 8])
        np.testing.assert_array_equal(f.nodes, featurize("CCCCCOc1ccccc1").nodes)
        self.assertEqual(featurize("*CC*").edges.shape, (0, 8))

    def test_short_chain_keeps_legacy_unit_and_long_chain_uses_parent_bond(self):
        from purs.core.units import decompose
        # The short side chain is not a separate unit under the bracket rules.
        short = featurize("CCOc1ccccc1")
        self.assertEqual(short.graph.unit_smiles, ("CCOc1ccccc1",))
        self.assertEqual(short.edges.shape, (0, 8))
        parent = "CCCCCCOc1ccc(OCCCCCC)cc1"
        pu = decompose(parent)
        f = featurize(parent)
        self.assertEqual(f.graph.atom_groups, pu.atom_groups)
        self.assertEqual(f.graph.unit_smiles, pu.unit_smiles)
        self.assertEqual(f.graph.edges, pu.edges)
        for k, (i, j, a, b) in enumerate(pu.edges):
            self.assertEqual((f.senders[2*k], f.receivers[2*k]), (i, j))
            self.assertIn(a, pu.atom_groups[i])
            self.assertIn(b, pu.atom_groups[j])
            self.assertIsNotNone(pu.mol.GetBondBetweenAtoms(a, b))
            for col, idx in ((2, a), (5, b)):
                atom = pu.mol.GetAtomWithIdx(idx)
                np.testing.assert_allclose(f.edges[2*k, col:col+3], [
                    atom.GetAtomicNum()/118, atom.GetDegree(), atom.GetIsAromatic()])

    def test_strict_alignment_and_targets(self):
        df, schema = read_graph_table(self.csv, target_column="mobility", target_unit="cm²/(V s)")
        self.assertEqual(df["Compound ID"].tolist(), ["007", "7", "NA", "1.0"])
        self.assertEqual(schema["target_unit"], "cm²/(V s)")
        for rows, message in [
            ("01,C,1\n01,CC,2", "Duplicate"),
            ("01,C,inf", "non-finite"),
            ("01,C,", "Missing"),
            ("01,C,not_numeric", "non-finite"),
            (",C,25", "Missing"),
        ]:
            self.csv.write_text("sample_id,smiles,target\n" + rows + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, message):
                build_pugraph(self.csv, self.root / "graph")

    def test_missing_labels_never_replaced(self):
        work = build_release_check_csv(self.raw, self.root / "work.csv")
        self.assertEqual(work.columns.tolist(), ["name", "smiles"])
        result = build_pugraph(self.raw, self.root / "graph")
        self.assertEqual(train_pugraph(result["pu_mpnn_prepare_yaml"])["operation"], "prepare_only")
        cfg = yaml.safe_load(result["pu_gn_exp_train_yaml"].read_text(encoding="utf-8"))
        cfg["mode"] = "execute"
        path = self.root / "run.yaml"
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "target"):
            train_pugraph(path)
        result["graph_input_csv"].write_text("Compound ID,smiles\n7,C\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changed since build"):
            train_pugraph(path)

    @unittest.skipUnless(HAS_GN, "requires graph extras")
    def test_reload_and_singleton_batch(self):
        import torch
        import torchgraphs as tg
        from purs.graph.pu_gn_exp.polymer_unit.networks import SolubilityGN
        g = build_graph_dist_from_csv(self.raw)
        self.assertEqual(g["NA"].num_edges, 2)
        self.raw.write_text("sample_id,smiles\nNA,*CC*\n", encoding="utf-8")
        g = build_graph_dist_from_csv(self.raw)
        self.assertEqual(list(g), ["NA"])
        self.assertEqual(g["NA"].num_edges, 0)
        batch = tg.GraphBatch.from_graphs(list(g.values()))
        net = SolubilityGN(1, True, 16, 0.25, "sum")
        self.assertIsInstance(net.hidden.hidden_0.node_dropout, tg.NodeDropout)
        self.assertIsInstance(net.hidden.hidden_0.global_dropout, tg.GlobalDropout)
        self.assertEqual(net.hidden.hidden_0.edge_dropout.function.p, 0.25)
        self.assertTrue(torch.isfinite(net(batch).global_features).all())
        with self.assertRaisesRegex(ValueError, "dropout"):
            SolubilityGN(1, True, 16, 50, "sum")

    @unittest.skipUnless(HAS_GN, "requires graph extras")
    def test_replay_and_external_splits(self):
        from purs.graph.pu_gn_exp.polymer_unit.dataset import split_rows
        df, _ = read_graph_table(self.csv)
        groups, splits = split_rows(df, seed=111)
        self.assertEqual(groups, split_rows(df, seed=111)[0])
        self.assertNotEqual(groups["train"], [0, 1])
        path = self.root / "split.csv"
        splits.to_csv(path, index=False)
        self.assertEqual(split_rows(df, split_csv=path)[0], groups)
        reversed_table = df.iloc[::-1].reset_index(drop=True)
        pd.testing.assert_frame_equal(split_rows(reversed_table, split_csv=path)[1], splits)
        path.write_text("sample_id,split\n7,test\nNA,train\n007,val\n1.0,train\n", encoding="utf-8")
        self.assertEqual(split_rows(df, split_csv=path)[0], {"train": [2, 3], "val": [0], "test": [1]})
        path.write_text("sample_id,split\n007,train\nNA,val\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "match"):
            split_rows(df, split_csv=path)

    @unittest.skipUnless(HAS_GN, "requires graph extras")
    def test_fitted_model_roundtrip_unlabeled_csv(self):
        from purs.graph.pu_gn_exp.polymer_unit.train import train
        result = build_pugraph(self.csv, self.root / "build", target_column="mobility", target_unit="cm²/(V s)")
        cfg = yaml.safe_load(result["pu_gn_exp_train_yaml"].read_text(encoding="utf-8"))
        out = Path(cfg["output_dir"])
        summary = train(cfg)
        self.assertEqual(summary["seed"], 111)
        val = pd.read_csv(out / "val_predictions.csv", dtype={"sample_id": str}, keep_default_na=False)
        self.assertEqual(set(val["target_column"]), {"mobility"})
        split = pd.read_csv(out / "split_ids.csv", dtype=str, keep_default_na=False)
        self.assertEqual(val["sample_id"].tolist(), split.loc[split.split == "val", "sample_id"].tolist())
        cfg["split_csv"] = str(out / "split_ids.csv")
        cfg["output_dir"] = str(self.root / "replay")
        train(cfg)
        self.assertEqual((out / "val_predictions.csv").read_bytes(),
                         (self.root / "replay" / "val_predictions.csv").read_bytes())
        val[["sample_id", "smiles"]].to_csv(self.raw, index=False)
        pred = predict_pugraph(out / "experiment.latest.yaml", self.raw, self.root / "pred")
        table = pd.read_csv(pred["predictions_csv"], dtype=str, keep_default_na=False)
        self.assertEqual(set(table["target_unit"]), {"cm²/(V s)"})
        self.assertEqual(table["sample_id"].tolist(), val["sample_id"].tolist())
        self.assertNotIn("actual", table.columns)
        np.testing.assert_allclose(table["prediction"].astype(float), val["prediction"], atol=1e-6)

    @unittest.skipUnless(HAS_SPARSE, "requires sparse")
    def test_mpnn_preserves_order_and_shared_features(self):
        result = run_prepare(self.csv, self.root / "图" / "graph.pkl",
                             target_column="mobility", target_unit="cm²/(V s)")
        with result["output_pkl"].open("rb") as stream:
            dv, de, dp, dy, smiles = pickle.load(stream)
        manifest = json.loads(result["manifest_json"].read_text(encoding="utf-8"))
        self.assertEqual(manifest["sample_ids"], ["007", "7", "NA", "1.0"])
        self.assertEqual(manifest["target_unit"], "cm²/(V s)")
        self.assertEqual(manifest["operation"], "prepare_only")
        self.assertEqual(len(smiles), len(dy))
        np.testing.assert_allclose(dy.ravel(), [1.23, 2.34, 3.45, 4.56])
        f = featurize("c1ccccc1OCCCCC")
        np.testing.assert_array_equal(dv.todense()[2, :2], f.nodes)
        np.testing.assert_array_equal(de.todense()[2, f.senders, f.receivers], f.edges)
        self.assertEqual(dp[3].max(), 2)
        result = run_prepare(self.raw, self.root / "test.pkl")
        with result["output_pkl"].open("rb") as stream:
            self.assertIsNone(pickle.load(stream)[3])
        work_before = result["release_check_csv"].read_bytes()
        self.raw.write_text("sample_id,smiles\nbroken,C(\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "broken"):
            run_prepare(self.raw, self.root / "bad.pkl")
        self.assertFalse((self.root / "bad.pkl").exists())
        self.assertEqual(result["release_check_csv"].read_bytes(), work_before)


if __name__ == "__main__":
    unittest.main()
