#!/usr/bin/env python
# coding: utf-8

import argparse
from pathlib import Path

import pandas as pd


# The flags retain the original CSV columns while using chemical symbols rather
# than substrings. In particular, Se/Si do not imply S, and Br does not imply B.
ELEMENTS = {
    "sulfur": "S", "selenium": "Se", "silicon": "Si", "oxygen": "O",
    "nitrogen": "N", "chlorine": "Cl", "fluorine": "F", "bromine": "Br",
    "boron": "B", "germanium": "Ge", "phosphorus": "P",
}


def _describe(smiles):
    from rdkit import Chem

    params = Chem.SmilesParserParams()
    params.parseName = False
    mol = Chem.MolFromSmiles(smiles, params)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError(f"Invalid unit {smiles!r}")
    rings = [set(r) for r in mol.GetRingInfo().AtomRings()]
    shared = max((len(r & other) for i, r in enumerate(rings) for other in rings[:i]), default=0)
    if not rings:
        ring_type = "acyclic"
    elif len(rings) == 1:
        ring_type = "single"
    elif shared >= 2:
        ring_type = "fused_or_bridged"
    elif shared:
        ring_type = "spiro"
    else:
        ring_type = "separate_rings"
    elements = {atom.GetSymbol() for atom in mol.GetAtoms()}
    row = dict(smiles=smiles, ring_type=ring_type)
    row.update({key: yes_no(symbol in elements) for key, symbol in ELEMENTS.items()})
    row.update(ring_count=len(rings), charge=Chem.GetFormalCharge(mol))
    row["polymer_type"] = "-".join([ring_type, *sorted(elements - {"H", "C", "*"})])
    return row


def classify_ring_type(smiles):
    return _describe(smiles)["ring_type"]


def contains_sulfur(smiles):
    return _describe(smiles)["sulfur"]


def yes_no(flag):
    return "YES" if flag else "NO"


def type_judge(row):
    """Compatibility helper for existing classification tables."""
    if "smiles" in row:
        return _describe(row["smiles"])["polymer_type"]
    elements = sorted(symbol for key, symbol in ELEMENTS.items() if row.get(key) == "YES")
    return "-".join([row["ring_type"], *elements])


def build_ring_dataframe(ring_total_list_path):
    units = pd.read_csv(ring_total_list_path, index_col=0, keep_default_na=False)
    if units.shape[1] != 1 or units.index.has_duplicates or units.empty:
        raise ValueError("Expected one unit per unique vocabulary index")
    smiles = units.iloc[:, 0].astype(str)
    return pd.DataFrame([_describe(s) for s in smiles], index=units.index).rename_axis("index")


def build_type_frame(index_data_path, ring_df):
    # Setting the index *after* parsing prevents numeric conversion of IDs like 001.
    frame = pd.read_csv(index_data_path, dtype=str, keep_default_na=False)
    frame = frame.set_index(frame.columns[0]).rename_axis("sample_id")
    if frame.index.has_duplicates or (frame.index == "").any():
        raise ValueError("Expected one non-empty identifier per sample")

    def map_polymer_type(value):
        if value in ("none", ""):
            return None
        if value == "unknown":
            return value
        if not value.isdecimal() or int(value) not in ring_df.index:
            raise ValueError(f"Unknown vocabulary index {value!r}")
        return ring_df.loc[int(value), "polymer_type"]

    return frame.apply(lambda column: column.map(map_polymer_type))


def classify_units(ring_total_list_path="ring_total_list.csv", index_data_path="index_data.csv", output_dir="."):
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if not Path(ring_total_list_path).exists():
        raise FileNotFoundError(f"Missing required input file: {ring_total_list_path}")
    if not Path(index_data_path).exists():
        raise FileNotFoundError(f"Missing required input file: {index_data_path}")

    ring_df = build_ring_dataframe(ring_total_list_path)
    type_frame = build_type_frame(index_data_path, ring_df)
    ring_df.to_csv(output_dir / "ring_df.csv")
    type_frame.to_csv(output_dir / "type_frame.csv")
    return {
        "output_dir": output_dir,
        "ring_count": len(ring_df),
    }


def main(ring_total_list_path="ring_total_list.csv", index_data_path="index_data.csv", output_dir="."):
    result = classify_units(
        ring_total_list_path=ring_total_list_path,
        index_data_path=index_data_path,
        output_dir=output_dir,
    )
    print(f"Classified units: {result['ring_count']}")
    print(f"Output directory: {result['output_dir']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify polymer units into PUFp categories.")
    parser.add_argument("--ring-total-list", default="ring_total_list.csv", help="Path to ring_total_list.csv")
    parser.add_argument("--index-data", default="index_data.csv", help="Path to index_data.csv")
    parser.add_argument("--output-dir", default=".", help="Directory used to store generated csv files.")
    args = parser.parse_args()
    main(args.ring_total_list, args.index_data, args.output_dir)
