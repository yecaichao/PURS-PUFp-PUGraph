"""Predict one property on a labeled or unlabeled CSV with the saved PU-GN."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torchgraphs as tg
import yaml

from purs.graph.dataset import file_sha256
from purs.graph.features import FEATURE_SCHEMA
from .dataset import SolubilityDataset
from .networks import SolubilityGN


def predict(experiment_path, input_csv, output_dir, name_column=None, smiles_column=None):
    experiment = Path(experiment_path).expanduser().resolve()
    cfg = yaml.safe_load(experiment.read_text(encoding="utf-8"))
    if cfg.get("feature_schema") != FEATURE_SCHEMA or not cfg.get("target_column"):
        raise ValueError("Expected a trained PU-GN experiment with a matching graph schema and target")
    # A copied experiment directory remains usable after the original run is removed.
    checkpoint = Path(cfg["model"]["state_dict"])
    candidates = (experiment.parent / "checkpoints" / checkpoint.name, experiment.parent / checkpoint.name,
                  experiment.parent / "model.latest.pt", checkpoint)
    weights = next((p for p in candidates if p.is_file() and file_sha256(p) == cfg["model"]["sha256"]), None)
    if weights is None:
        raise ValueError("Model checkpoint is missing or its SHA-256 does not match the experiment")
    model = SolubilityGN(**cfg["model"]["kwargs"])
    model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    model.eval()
    dataset = SolubilityDataset(input_csv, labeled=False, name_column=name_column, smiles_column=smiles_column)
    loader = torch.utils.data.DataLoader(dataset, shuffle=False, batch_size=cfg["session"]["batch_size"],
                                         collate_fn=tg.GraphBatch.collate)
    predictions = []
    with torch.no_grad():
        for graphs in loader:
            predictions.extend(model(graphs).global_features.reshape(-1).tolist())
    if len(predictions) != len(dataset) or not np.isfinite(predictions).all():
        raise ValueError("Non-finite or misaligned predictions")
    table = dataset.df.rename(columns={"Compound ID": "sample_id"})
    table["target_column"] = cfg["target_column"]
    table["target_unit"] = cfg.get("target_unit")
    table["prediction"] = predictions
    dest = Path(output_dir).expanduser().resolve() / "predictions.csv"
    if dest == dataset.path:
        raise ValueError("Predictions would overwrite the input CSV")
    dest.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(dest, index=False)
    return {"predictions_csv": dest, "sample_count": len(dataset),
            "target_column": cfg["target_column"], "target_unit": cfg.get("target_unit")}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", dest="experiment_path", required=True)
    parser.add_argument("--data", dest="input_csv", required=True)
    parser.add_argument("--output", dest="output_dir", required=True)
    parser.add_argument("--name-column")
    parser.add_argument("--smiles-column")
    print(predict(**vars(parser.parse_args(argv)))["predictions_csv"])


if __name__ == "__main__":
    main()
