"""One-to-one, string-preserving sample alignment for ML inputs."""

from __future__ import annotations

import csv
from pathlib import Path
import warnings

import numpy as np
import pandas as pd


def validated_ids(values, source):
    ids = pd.Index(values)
    if ids.empty or ids.isna().any():
        raise ValueError(f"{source}: missing sample ID or empty table.")
    ids = ids.map(str).str.strip()
    if (ids == "").any():
        raise ValueError(f"{source}: missing sample ID.")
    if ids.has_duplicates:
        raise ValueError(f"{source}: duplicate sample IDs: {ids[ids.duplicated()].unique()[:5].tolist()}")
    return ids


def read_sample_table(path, id_column=None):
    """Keep IDs lexical even when every value looks like an integer."""
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        fields = next(csv.reader(handle), [])
    if not fields or len(fields) != len(set(fields)):
        raise ValueError(f"{path}: empty or duplicate CSV headers.")
    # Setting index_col during parsing can turn '001' into 1 even with dtype=str.
    data = pd.read_csv(path, dtype=str, skip_blank_lines=False, keep_default_na=False)
    if not isinstance(data.index, pd.RangeIndex):
        raise ValueError(f"{path}: unexpected extra CSV fields.")
    id_column = data.columns[0] if id_column is None else id_column
    if id_column not in data:
        raise KeyError(f"Missing id column in {path}: {id_column}")
    data[id_column] = validated_ids(data[id_column], path)
    return data


def numeric_features(frame, source):
    if frame.shape[1] == 0:
        raise ValueError(f"{source}: the feature table contains 0 columns.")
    if frame.columns.has_duplicates:
        raise ValueError(f"{source}: duplicate feature columns.")
    frame = frame.apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError(f"{source}: missing or non-finite feature values.")
    return frame


def read_features(path):
    frame = read_sample_table(path)
    id_column = frame.columns[0]
    frame = frame.set_index(id_column)
    if id_column == "Unnamed: 0":
        frame.index.name = None
    return numeric_features(frame, path)


def align_to_samples(ids, table, source, *, require_exact=True):
    missing = ids.difference(table.index)
    extra = table.index.difference(ids)
    if len(missing) or (require_exact and len(extra)):
        raise ValueError(
            f"{source}: sample ID mismatch, {len(missing)} missing {missing[:5].tolist()}, "
            f"{len(extra)} extra {extra[:5].tolist()}."
        )
    if len(extra):
        warnings.warn(f"{source}: excluding {len(extra)} supplementary IDs outside the base table.", UserWarning)
    return table.reindex(ids)


def aligned_target(feature_csv, target_csv, id_column, target_column):
    features = read_features(feature_csv)
    targets = read_sample_table(target_csv, id_column).set_index(id_column)
    if target_column not in targets:
        raise KeyError(f"Missing target column in target csv: {target_column}")
    if target_column in features.columns or id_column in features.columns:
        raise ValueError("The feature table includes the target or sample ID as a predictor.")
    aligned = align_to_samples(features.index, targets[target_column], target_csv)
    if aligned.isna().any() or (aligned.str.strip() == "").any():
        raise ValueError(f"{target_csv}: missing target values in {target_column}.")
    return features, aligned.str.strip()
