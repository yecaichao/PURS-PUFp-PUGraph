from pathlib import Path
import tempfile
import unittest

import pandas as pd

from purs.core.classify import build_ring_dataframe, build_type_frame, classify_ring_type, contains_sulfur
from purs.core.recognize import load_input_records
from purs.core.smiles import normalize_smiles_text
from purs.data.osc_tasks import _safe_is_valid_smiles


class FingerprintInputTests(unittest.TestCase):
    def test_directional_smiles_and_missing_input(self):
        smiles = r"C/C=C\C"
        self.assertEqual(normalize_smiles_text(f" {smiles} "), smiles)
        self.assertTrue(_safe_is_valid_smiles(smiles))
        for invalid in (None, "", " ", "CC junk"):
            self.assertFalse(_safe_is_valid_smiles(invalid))

    def test_reserved_suffixes_and_non_numeric_identifiers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.csv"
            path.write_text("source,sample_id,smiles\nX,A,CC\nX,A,CO\nX,A-1,CN\nX,001,CCC\nX,NA,CCF\n",
                            encoding="utf-8-sig")
            self.assertEqual(load_input_records(path)[1], ["A", "A-2", "A-1", "001", "NA"])
            for header in ("sample_id,sample_id,smiles", "sample_id,smiles,SMILES", "unknown,smiles"):
                path.write_text(header + "\n", encoding="utf8")
                with self.assertRaises(ValueError):
                    load_input_records(path)

    def test_rings_are_not_isotope_or_atom_map_digits(self):
        self.assertEqual(classify_ring_type("[13CH4:27]"), "acyclic")
        self.assertEqual(classify_ring_type("C%10CCCCC%10"), "single")
        self.assertEqual(classify_ring_type("c1ccc2ccccc2c1"), "fused_or_bridged")
        self.assertEqual(classify_ring_type("C1CCC2(CC1)CCCC2"), "spiro")
        self.assertEqual(classify_ring_type("c1ccc(-c2ccccc2)cc1"), "separate_rings")
        self.assertEqual(contains_sulfur("[Se]"), "NO")
        self.assertEqual(contains_sulfur("C[SiH3]"), "NO")
        self.assertEqual(contains_sulfur("c1ccsc1"), "YES")

    def test_classification_preserves_identifiers_and_matches_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ring_total_list.csv"
            path.write_text(",0\n0,CBr\n1,[NH4+]\n", encoding="utf8")
            units = build_ring_dataframe(path)
            self.assertEqual(units.loc[0, "boron"], "NO")
            self.assertEqual(units.loc[0, "bromine"], "YES")
            self.assertEqual(units.loc[1, "charge"], 1)
            idx = Path(tmp) / "index_data.csv"
            idx.write_text(",0,1\n001,1,none\nNA,0,unknown\n", encoding="utf8")
            labels = build_type_frame(idx, units)
            self.assertEqual(labels.index.tolist(), ["001", "NA"])
            self.assertEqual(labels.loc["NA", "0"], "acyclic-Br")
            self.assertTrue(pd.isna(labels.loc["001", "1"]))
            idx.write_text(",0\n001,2\n", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "vocabulary index"):
                build_type_frame(idx, units)
