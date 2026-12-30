"""Train the PU-GN scalar regressor with an explicit, reproducible holdout."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchgraphs as tg
import yaml

from purs.graph.dataset import file_sha256
from purs.graph.features import EDGE_COLUMNS, FEATURE_SCHEMA

from .dataset import SolubilityDataset, split_rows
from .networks import SolubilityGN
from .saver import Saver


def _evaluate(model, dataset, indices, loader, device):
    model.eval()
    predictions = []
    with torch.no_grad():
        for graphs, _ in loader:
            values = model(graphs.to(device)).global_features.reshape(-1)
            predictions.extend(values.cpu().tolist())
    if len(predictions) != len(indices) or not np.isfinite(predictions).all():
        raise ValueError("Non-finite or misaligned validation predictions")
    target = dataset.schema["target_column"]
    frame = dataset.df.iloc[indices]
    actual = frame[target].to_numpy(dtype=np.float64)
    error = np.asarray(predictions) - actual
    ids = frame["Compound ID"].tolist()
    graphs = [dataset.graph_dist[key] for key in ids]
    rows = pd.DataFrame({
        "sample_id": ids, "smiles": frame["smiles"].tolist(),
        "target_column": target, "target_unit": dataset.schema["target_unit"],
        "actual": actual, "prediction": predictions, "residual": error,
        "squared_error": error**2, "absolute_error": np.abs(error),
        "nodes": [g.num_nodes for g in graphs], "directed_edges": [g.num_edges for g in graphs],
    })
    tss = np.sum((actual - actual.mean())**2)
    metrics = {
        "target_mse": float(np.mean(error**2)),
        "target_mae": float(np.mean(np.abs(error))),
        "target_rmse": float(np.sqrt(np.mean(error**2))),
        "target_r2": float(1 - np.sum(error**2)/tss) if tss > 0 else None,
    }
    return rows, metrics


def train(cfg):
    cfg = deepcopy(cfg)
    if cfg.get("feature_schema", FEATURE_SCHEMA) != FEATURE_SCHEMA:
        raise ValueError("Graph feature schema mismatch")
    session = cfg["session"]
    data = session.setdefault("data", {})
    path = Path(data.get("path") or cfg["data_csv"]).expanduser().resolve()
    if cfg.get("data_csv") and path != Path(cfg["data_csv"]).expanduser().resolve():
        raise ValueError("data_csv and session.data.path mismatch")
    digest = file_sha256(path)
    if cfg.get("input_sha256", digest) != digest:
        raise ValueError("Graph input CSV has changed since build. Rebuild the graph configuration.")
    seed = int(session.get("seed", 111))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    session["seed"] = seed
    device = torch.device(session.get("device", "cpu"))
    dataset = SolubilityDataset(path, cfg.get("target_column"), cfg.get("target_unit"),
                                name_column=cfg.get("name_column"), smiles_column=cfg.get("smiles_column"))
    cfg.update(dataset.schema, input_sha256=digest, feature_schema=FEATURE_SCHEMA)
    fraction = float(data.get("train", 0.7))
    if not np.isclose(fraction + float(data.get("val", 1-fraction)), 1):
        raise ValueError("Training and validation fractions must sum to 1")
    split_csv = cfg.get("split_csv") or data.get("split_csv")
    groups, splits = split_rows(dataset.df, seed, fraction, split_csv)
    epochs, batch = int(session["epochs"]), int(session["batch_size"])
    if min(epochs, batch) < 1:
        raise ValueError("epochs and batch_size must be positive")
    loaders = {
        key: torch.utils.data.DataLoader(
            torch.utils.data.Subset(dataset, groups[key]), batch_size=batch, shuffle=key == "train",
            generator=torch.Generator().manual_seed(seed), collate_fn=tg.GraphBatch.collate,
        ) for key in ("train", "val")
    }
    if cfg["model"]["fn"] not in {"polymer_unit.networks.SolubilityGN", SolubilityGN.__module__ + ".SolubilityGN"}:
        raise ValueError("Expected SolubilityGN model")
    if cfg["optimizer"]["fn"] != "torch.optim.Adam":
        raise ValueError("Expected torch.optim.Adam optimizer")
    if cfg["model"].get("state_dict") or cfg["optimizer"].get("state_dict"):
        raise ValueError("Training requires a fresh config. For inference use predict_pugraph.")
    model = SolubilityGN(**cfg["model"]["kwargs"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), **cfg["optimizer"].get("kwargs", {}))
    losses = session.get("losses", {})
    mse_weight = float(losses.get("solubility", 1))
    l1 = float(losses.get("l1", 0))
    if mse_weight <= 0 or l1 < 0:
        raise ValueError("MSE weight must be positive and L1 weight nonnegative")
    output_dir = Path(cfg["output_dir"]).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    split_path = output_dir / "split_ids.csv"
    if split_csv and Path(split_csv).expanduser().resolve() == split_path:
        raise ValueError("Choose an output directory distinct from the supplied split")
    splits.to_csv(split_path, index=False)
    cfg.update(split_ids_csv=str(split_path), split_ids_sha256=file_sha256(split_path))
    saver = Saver(output_dir)
    history = []
    for epoch in range(1, epochs+1):
        model.train()
        total_squared_error = 0.
        for graphs, targets in loaders["train"]:
            optimizer.zero_grad()
            predictions = model(graphs.to(device)).global_features.reshape(-1)
            mse = torch.nn.functional.mse_loss(predictions, targets.to(device))
            loss = mse_weight * mse
            if l1:
                loss = loss + l1 * sum(p.abs().sum() for p in model.parameters())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            total_squared_error += float(mse.detach()) * len(targets)
        rows, summary = _evaluate(model, dataset, groups["val"], loaders["val"], device)
        history.append({"epoch": epoch, "train_mse": total_squared_error / len(groups["train"]),
                        "val_mse": summary["target_mse"]})
        if epoch == epochs or "every epoch" in session.get("checkpoint", {}).get("when", []):
            cfg["epoch"] = epoch
            saver.save(model, cfg, optimizer, suffix=f"e{epoch:04d}")
    summary.update(
        target_column=dataset.schema["target_column"], target_unit=dataset.schema["target_unit"],
        seed=seed, epochs=epochs, input_sha256=digest, split_ids_sha256=cfg["split_ids_sha256"],
        split_method="external" if split_csv else "seeded_random", feature_schema=FEATURE_SCHEMA,
        edge_columns=EDGE_COLUMNS, num_train_graphs=len(groups["train"]),
        num_validation_graphs=len(groups["val"]), num_reserved_test_graphs=len(groups["test"]),
    )
    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
    rows.to_csv(output_dir / "val_predictions.csv", index=False)
    (output_dir / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print("Target MSE:", summary["target_mse"])
    print("Target MAE:", summary["target_mae"])
    print("Target RMSE:", summary["target_rmse"])
    print("Target R2:", summary["target_r2"])
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    args = parser.parse_args(argv)
    train(yaml.safe_load(args.experiment.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
