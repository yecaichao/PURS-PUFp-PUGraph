"""One-to-one table, target, and graph alignment for PU-GN."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from purs.graph.dataset import read_graph_table, read_text_table, validate_ids
from purs.graph.features import build_graph_dist_from_csv, iter_graph_features


def load_graph_dist(path):
    return build_graph_dist_from_csv(path)


class SolubilityDataset(torch.utils.data.Dataset):
    def __init__(self, path, target_column=None, target_unit=None, *, labeled=True,
                 name_column=None, smiles_column=None):
        self.path = Path(path).expanduser().resolve()
        self.df, self.schema = read_graph_table(
            self.path, name_column, smiles_column, target_column if labeled else None,
            target_unit if labeled else None, infer_target=labeled,
        )
        self.ids = self.df["Compound ID"].tolist()
        self.labels = None
        if labeled:
            if self.schema["target_column"] is None:
                raise ValueError("A target column with finite labels is required for training")
            self.labels = torch.tensor(self.df[self.schema["target_column"]].values, dtype=torch.float32)
            if not torch.isfinite(self.labels).all():
                raise ValueError("Labels exceed the float32 range")
        self.graph_dist = {sid: f.to_torchgraph() for sid, f in iter_graph_features(self.df)}
        if list(self.graph_dist) != self.ids:
            raise ValueError("Graph and input IDs are misaligned")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, item):
        graph = self.graph_dist[self.ids[item]]
        return graph if self.labels is None else (graph, self.labels[item])


def split_rows(frame, seed=111, train_fraction=0.7, split_csv=None):
    """Return indices grouped by split and an auditable ID table, including any reserved test rows."""
    ids = frame["Compound ID"]
    validate_ids(ids)
    if len(ids) < 2:
        raise ValueError("Need at least two rows for train and validation")
    if split_csv is None:
        if not 0 < train_fraction < 1:
            raise ValueError("Training fraction must be between 0 and 1")
        order = np.random.default_rng(seed).permutation(len(ids))
        cut = max(1, min(len(ids)-1, int(len(ids) * train_fraction)))
        groups = {"train": order[:cut].tolist(), "val": order[cut:].tolist(), "test": []}
    else:
        supplied = read_text_table(split_csv)
        if not {"sample_id", "split"} <= set(supplied.columns):
            raise ValueError("split_csv must contain sample_id,split")
        validate_ids(supplied["sample_id"])
        if set(supplied["sample_id"]) != set(ids):
            raise ValueError("External split IDs do not exactly match graph IDs")
        # Keep the supplied within-split order, so a saved split reproduces the
        # same shuffled mini-batches even if the input table is reordered.
        row_by_id = {sid: pos for pos, sid in enumerate(ids)}
        order = [row_by_id[sid] for sid in supplied["sample_id"]]
        if "smiles" in supplied and supplied["smiles"].tolist() != frame.iloc[order]["smiles"].tolist():
            raise ValueError("External split SMILES mismatch")
        labels = supplied["split"].str.strip().str.lower().replace({"validation": "val", "valid": "val"})
        if not labels.isin(["train", "val", "test"]).all():
            raise ValueError("Supported split values are train, val and test")
        groups = {key: [i for i, label in zip(order, labels) if label == key] for key in ("train", "val", "test")}
        if not groups["train"] or not groups["val"]:
            raise ValueError("Both train and val must have at least one sample")
    rows = [(ids.iloc[i], frame["smiles"].iloc[i], key) for key, idx in groups.items() for i in idx]
    return groups, pd.DataFrame(rows, columns=["sample_id", "smiles", "split"])
