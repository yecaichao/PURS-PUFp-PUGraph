"""Validate graph inputs without coercing sample identifiers or relabeling targets."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from purs.core.recognize import detect_smiles_column

GRAPH_TARGET_CANDIDATES = (
    "graph_target", "PCE_max", "PCE_max(%)", "PCE/%", "target", "regression_target",
)
ID_CANDIDATES = ("sample_id", "Compound ID", "name", "Name", "id", "ID", "No.", "No")


def detect_target_column(columns):
    candidates = [key for key in GRAPH_TARGET_CANDIDATES if key in columns]
    if len(candidates) > 1 and set(candidates) != {"graph_target", "regression_target"}:
        raise ValueError(f"Ambiguous target columns {candidates}, specify target_column")
    return candidates[0] if candidates else None


def read_text_table(path):
    with Path(path).expanduser().open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        header = next(rows, None)
        if not header or len(header) != len(set(header)):
            raise ValueError(f"Missing or duplicate CSV headers: {path}")
        records = []
        for row in rows:
            if len(row) != len(header):
                raise ValueError(f"Wrong number of fields at line {rows.line_num}: {path}")
            records.append(row)
    if not records:
        raise ValueError(f"No data in CSV: {path}")
    return pd.DataFrame(records, columns=header)


def validate_ids(ids):
    if ids.str.strip().eq("").any():
        raise ValueError("Missing sample ID")
    duplicated = ids.str.strip().duplicated()
    if duplicated.any():
        raise ValueError(f"Duplicate sample ID: {ids[duplicated].iloc[0]!r}")


def read_graph_table(input_csv, name_column=None, smiles_column=None, target_column=None,
                     target_unit=None, *, infer_target=True, allow_empty_smiles=False):
    """Return normalized graph data and its schema. Unknown units remain unspecified."""
    df = read_text_table(input_csv)
    name_column = name_column or next((key for key in ID_CANDIDATES if key in df), None)
    smiles_column = smiles_column or detect_smiles_column(list(df.columns))
    if target_column is None and infer_target:
        target_column = detect_target_column(df.columns)
    if target_unit is not None and (not isinstance(target_unit, str) or not target_unit.strip() or not target_column):
        raise ValueError("target_unit requires a target column and a non-empty unit string")
    columns = [name_column, smiles_column]
    if target_column is not None:
        if target_column in {"Compound ID", "smiles"}:
            raise ValueError("Target collides with normalized ID or SMILES column")
        columns.append(target_column)
    if len(columns) != len(set(columns)) or not all(key in df for key in columns):
        raise ValueError(f"Missing or overlapping ID, SMILES or target column: {columns}")
    table = df[columns].copy()
    table.columns = ["Compound ID", "smiles", *columns[2:]]
    validate_ids(table["Compound ID"])
    if not allow_empty_smiles and table["smiles"].str.strip().eq("").any():
        raise ValueError("Missing SMILES")
    if target_column is not None:
        values = pd.to_numeric(table[target_column], errors="coerce").astype(float)
        invalid = ~np.isfinite(values)
        if invalid.any():
            sample_id = table.loc[invalid, "Compound ID"].iloc[0]
            raise ValueError(f"Missing or non-finite target {target_column!r} for ID {sample_id!r}")
        table[target_column] = values
    return table, {
        "name_column": name_column, "smiles_column": smiles_column,
        "target_column": target_column, "target_unit": target_unit,
    }


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_graph_input_csv(input_csv, output_dir, name_column=None, smiles_column=None,
                          target_column=None, exclude_ids=None, target_unit=None):
    output_dir = Path(output_dir).expanduser().resolve()
    graph_input_csv = output_dir / "graph_input.csv"
    source = Path(input_csv).expanduser().resolve()
    if source == graph_input_csv:
        raise ValueError("Choose a different output directory to preserve the input CSV")
    graph_df, schema = read_graph_table(
        source, name_column, smiles_column, target_column, target_unit,
        allow_empty_smiles=bool(exclude_ids),
    )
    exclude_ids = [str(item) for item in (exclude_ids or [])]
    if exclude_ids:
        if set(exclude_ids).difference(graph_df["Compound ID"]):
            raise ValueError("Excluded ID not present in source CSV")
        graph_df = graph_df.loc[~graph_df["Compound ID"].isin(exclude_ids)]
    if graph_df.empty or graph_df["smiles"].str.strip().eq("").any():
        raise ValueError("No valid samples or missing SMILES in graph dataset")
    output_dir.mkdir(parents=True, exist_ok=True)
    graph_df.to_csv(graph_input_csv, index=False)
    manifest = {
        "input_csv": str(source), "input_sha256": file_sha256(source),
        "graph_input_csv": str(graph_input_csv), "graph_input_sha256": file_sha256(graph_input_csv),
        "row_count": len(graph_df), **schema,
        "normalized_columns": graph_df.columns.tolist(), "excluded_ids": exclude_ids,
    }
    manifest_path = output_dir / "graph_dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return {**manifest, "graph_input_csv": graph_input_csv, "manifest_json": manifest_path}
