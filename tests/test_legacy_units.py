"""Regression checks for the released bracket grammar, including failed units."""
from collections import Counter
import csv
from pathlib import Path
import unittest
import json
import tempfile

from rdkit import Chem
from purs.core.units import decompose
from purs.core.recognize import recognize_units

TABLE = Path(__file__).resolve().parents[1]/"data/testing/opecm_paper54_tasks.csv"


class LegacyUnitRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TABLE.open(encoding="utf-8-sig", newline="") as f:
            cls.data = {int(r["sample_id"]):r["smiles"] for r in csv.DictReader(f)}

    def split(self,k):
        return decompose(self.data[k])

    def test_never_split_by_generic_ring_linker_rule(self):
        # A linker stays inside its enclosing branch. It is not a third unit.
        self.assertEqual(Counter(decompose("c1ccccc1Oc1ccccc1").unit_smiles),
                         Counter(["Cc1ccccc1","Oc1ccccc1"]))
        self.assertEqual(Counter(decompose("c1ccccc1CCc1ccccc1").unit_smiles),
                         Counter(["Cc1ccccc1","CCc1ccccc1"]))

    def test_five_and_six_character_prefix_threshold(self):
        self.assertEqual(len(decompose("CCCCc1ccccc1").unit_smiles),1)
        self.assertEqual(Counter(decompose("CCCCCc1ccccc1").unit_smiles),
                         Counter(["CCCCC","c1ccccc1"]))

    def test_empty_and_missing_root(self):
        for k in [202,240,307,393,394,395,4,10,321,399]:
            with self.subTest(sample_id=k):
                g = self.split(k)
                self.assertTrue(g.unit_smiles)
                self.assertTrue(any(u.GetRingInfo().NumRings() for u in map(Chem.MolFromSmiles,g.unit_smiles)))
        self.assertEqual(len(self.split(321).unit_smiles),2)
        self.assertEqual(len(self.split(393).unit_smiles),1)

    def test_aromatic_n_and_two_digit_closure(self):
        for k in (6,27,30,371):
            self.assertTrue(any("[nH]" in key for key in self.split(k).unit_smiles))
        g = self.split(55)
        self.assertIn("%10",g.layout_smiles)
        self.assertEqual(len(g.unit_smiles),4)
        self.assertEqual(sum(u.GetRingInfo().NumRings() for u in map(Chem.MolFromSmiles,g.unit_smiles)),
                         g.mol.GetRingInfo().NumRings())

    def test_ions_and_distinct_thiophene_groupings(self):
        a,b = self.split(220),self.split(221)
        self.assertNotEqual(Counter(a.unit_smiles),Counter(b.unit_smiles))
        self.assertIn(11,map(len,a.atom_groups))
        self.assertIn(10,map(len,b.atom_groups))
        for g in (a,b):
            self.assertEqual(len(g.atom_groups),8)
            self.assertEqual(sum(map(len,g.atom_groups)),73)
            self.assertEqual(g.unit_smiles.count("C"*12),2)
            core, = [n for n,key in enumerate(g.unit_smiles) if "[B-]" in key and "[N+]" in key]
            self.assertEqual(len(g.atom_groups[core]),15)
            self.assertEqual(g.unit_smiles[core].count("F"),2)
            self.assertEqual(Chem.GetFormalCharge(Chem.MolFromSmiles(g.unit_smiles[core])),0)
            self.assertNotIn("C"*13,g.unit_smiles)

    def test_retain_real_branches_and_bracket_atoms(self):
        for k,sym in [(93,"Ge"),(208,"Si"),(440,"Si"),(207,"O"),(626,"O"),(639,"O")]:
            g = self.split(k)
            n = sum(a.GetSymbol()==sym for key in g.unit_smiles for a in Chem.MolFromSmiles(key).GetAtoms())
            self.assertGreater(n,0)
            self.assertEqual(n,sum(a.GetSymbol()==sym for a in g.mol.GetAtoms()))
        self.assertEqual(self.split(573).unit_smiles.count("C"*16),2)
        self.assertEqual(self.split(574).unit_smiles.count("C"*17),2)

    def test_stereo_trace_and_cut_orders(self):
        self.assertNotEqual(decompose("C/C=C/C").unit_smiles,decompose("C/C=C\\C").unit_smiles)
        g = self.split(275)
        self.assertTrue(any(g.mol.GetBondBetweenAtoms(a,b).GetBondType()==Chem.BondType.DOUBLE
                            for _,_,a,b in g.edges))
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)/"input.csv"
            p.write_text("sample_id,smiles\n275,"+self.data[275]+"\n",encoding="utf8")
            result = recognize_units(p,output_dir=temp,strict=True)
            with result["sample_manifest_csv"].open(encoding="utf8",newline="") as f:
                row = next(csv.DictReader(f))
            self.assertTrue(any(b["order"]=="DOUBLE" for b in json.loads(row["cut_bonds"])))
            self.assertEqual(sorted(i for part in json.loads(row["key_to_parent"]) for i in part if i is not None),
                             list(range(g.mol.GetNumAtoms())))

    def test_explicit_attachments_and_invalid_input(self):
        self.assertEqual(len(decompose("[*:1]c1ccc([*:2])cc1").unit_smiles),1)
        for bad in ["", "CC junk", "CC.CN","***","c1cc"]:
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                decompose(bad)

    def test_no_silent_removal_in_historical_helpers(self):
        from purs.core import structure_identity as F
        self.assertEqual(F.make_smi("(-c1ccc([B-](F)(F)F)cc1)"),"c1ccc([B-](F)(F)F)cc1")
        self.assertEqual(F.make_smi("C/C=C/C"),"C/C=C/C")
        self.assertEqual(F.bratch_in_string("CCCCCCCCc1ccccc1"),("c1ccccc1",["CCCCCCCC"]))
        self.assertEqual(F.bratch_in_string("CCCCCCCC[SiH]1CCCC1"),("[SiH]1CCCC1",["CCCCCCCC"]))
        cp, br = [[0,1]], {"a":["CCCCCC"]}
        with self.assertRaisesRegex(ValueError,"Rejected PU"):
            F.make_con({"a":[[0,1],"]1"]},cp,br)
        self.assertEqual(cp,[[0,1]])
        self.assertEqual(br,{"a":["CCCCCC"]})

    def test_same_molecule_input_order(self):
        for k in [4,55,101,220,221,275,440]:
            g = self.split(k)
            rev = Chem.RenumberAtoms(g.mol,list(reversed(range(g.mol.GetNumAtoms()))))
            h = decompose(Chem.MolToSmiles(rev,canonical=False))
            self.assertEqual(g.canonical_smiles,h.canonical_smiles)
            self.assertEqual(g.atom_groups,h.atom_groups)
            self.assertEqual(g.edges,h.edges)


if __name__=="__main__":
    unittest.main()
