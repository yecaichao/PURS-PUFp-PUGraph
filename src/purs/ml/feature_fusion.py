from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .tables import align_to_samples, numeric_features, read_features, read_sample_table, validated_ids


CANONICAL_RAW_COLUMNS = [
    "No.",
    "SMILES",
    "InchI",
    "ue/cm2·V-1·s-1",
    "uh/cm2·V-1·s-1",
    "PCE/%",
    "epsilon/F·m-1",
    "-HOMO/eV",
    "-LUMO/eV",
    "Eg/eV",
    "alpha",
    "mu",
]

DEFAULT_RAW_FEATURE_COLUMNS = [
    "-HOMO/eV",
    "-LUMO/eV",
    "Eg/eV",
]

DEFAULT_STANDARD_SCALAR_COLUMNS = [
    "homo",
    "lumo",
    "eg",
    "alpha",
    "mu",
]

MAX_SAFE_FEATURE_MAGNITUDE = 1e12


def clean_numeric_series(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip()
    cleaned = cleaned.str.replace(r"(?<=\d)\.$", "", regex=True)
    cleaned = cleaned.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    return pd.to_numeric(cleaned, errors="coerce")


def stabilize_extreme_numeric_series(series: pd.Series, max_safe_magnitude: float = MAX_SAFE_FEATURE_MAGNITUDE) -> pd.Series:
    """Compress only extreme values, without letting one held-out row rescale the training set."""
    if not np.isfinite(max_safe_magnitude) or max_safe_magnitude <= 0:
        raise ValueError("The descriptor compression threshold must be positive and finite.")
    magnitudes = series.astype(float).abs()
    extreme = magnitudes > max_safe_magnitude
    if not extreme.any():
        return series
    # Continue the identity function with a monotone log tail for e.g. RDKit Ipc.
    values = series.astype(float)
    values.loc[extreme] = np.sign(values.loc[extreme]) * max_safe_magnitude * (
        1.0 + np.log(magnitudes.loc[extreme] / max_safe_magnitude)
    )
    return values


def load_opecm_raw_table(raw_csv: str | Path) -> pd.DataFrame:
    raw_df = read_sample_table(raw_csv)
    if len(raw_df.columns) != len(CANONICAL_RAW_COLUMNS):
        raise ValueError(
            f"Expected {len(CANONICAL_RAW_COLUMNS)} OPECM raw columns, found {len(raw_df.columns)}."
        )
    raw_df.columns = CANONICAL_RAW_COLUMNS
    raw_df["sample_id"] = raw_df["No."]
    return raw_df


def build_opecm_raw_feature_table(
    raw_csv: str | Path,
    output_csv: str | Path | None = None,
    feature_columns: list[str] | None = None,
) -> pd.DataFrame:
    raw_df = load_opecm_raw_table(raw_csv)
    selected_columns = feature_columns or DEFAULT_RAW_FEATURE_COLUMNS
    feature_df = raw_df[["sample_id", *selected_columns]].copy()
    for column in selected_columns:
        feature_df[column] = clean_numeric_series(feature_df[column])
    feature_df = numeric_features(feature_df.set_index("sample_id"), raw_csv)

    if output_csv is not None:
        output_path = Path(output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        feature_df.to_csv(output_path)

    return feature_df


def build_opecm_descriptor_feature_table(
    descriptor_csv: str | Path,
    output_csv: str | Path | None = None,
    *,
    compress_extremes: bool = False,
) -> pd.DataFrame:
    """Preserve raw descriptor values unless log-tail compression is requested."""
    descriptor_df = read_sample_table(descriptor_csv, "No")
    descriptor_df["sample_id"] = descriptor_df["No"]

    reserved_columns = {"No", "SMILES", "sample_id"}
    feature_columns = [column for column in descriptor_df.columns if column not in reserved_columns]
    feature_df = descriptor_df[["sample_id", *feature_columns]].copy()
    for column in feature_columns:
        feature_df[column] = pd.to_numeric(feature_df[column], errors="coerce")
        if compress_extremes:
            feature_df[column] = stabilize_extreme_numeric_series(feature_df[column])
    feature_df = numeric_features(feature_df.set_index("sample_id"), descriptor_csv)

    if output_csv is not None:
        output_path = Path(output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        feature_df.to_csv(output_path)

    return feature_df


def build_standard_scalar_feature_table(
    input_csv: str | Path,
    output_csv: str | Path | None = None,
    feature_columns: list[str] | None = None,
    *,
    compress_extremes: bool = False,
) -> pd.DataFrame:
    """Preserve raw scalar values unless log-tail compression is requested."""
    source_df = read_sample_table(input_csv, "sample_id")
    selected_columns = feature_columns or DEFAULT_STANDARD_SCALAR_COLUMNS
    required_columns = ["sample_id", *selected_columns]
    missing_columns = [column for column in required_columns if column not in source_df.columns]
    if missing_columns:
        raise KeyError(f"Missing columns in standard sample table: {missing_columns}")

    feature_df = source_df[required_columns].copy()
    for column in selected_columns:
        feature_df[column] = pd.to_numeric(feature_df[column], errors="coerce")
        if compress_extremes:
            feature_df[column] = stabilize_extreme_numeric_series(feature_df[column])
    feature_df = numeric_features(feature_df.set_index("sample_id"), input_csv)

    if output_csv is not None:
        output_path = Path(output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        feature_df.to_csv(output_path)

    return feature_df


def combine_feature_tables(
    base_feature_csv: str | Path,
    extra_feature_tables: list[pd.DataFrame] | list[str | Path],
    output_csv: str | Path | None = None,
    *,
    require_exact_ids: bool = False,
) -> pd.DataFrame:
    """Preserve every base ID, optionally requiring exact supplementary coverage."""
    combined = read_features(base_feature_csv)
    for table in extra_feature_tables:
        if isinstance(table, (str, Path)):
            extra_df = read_features(table)
        else:
            extra_df = table.copy()
            extra_df.index = validated_ids(extra_df.index, "supplementary features")
            extra_df.columns = extra_df.columns.map(str)
            extra_df = numeric_features(extra_df, "supplementary features")
        extra_df = align_to_samples(
            combined.index, extra_df, "supplementary features", require_exact=require_exact_ids
        )
        combined = pd.concat([combined, extra_df], axis=1, verify_integrity=True)

    if output_csv is not None:
        output_path = Path(output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(output_path)

    return combined
