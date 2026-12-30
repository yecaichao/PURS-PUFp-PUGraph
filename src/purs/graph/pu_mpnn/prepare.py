"""Prepare PU-MPNN tensors only. Labels are optional and never synthesized."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from rdkit import Chem

from purs.graph.dataset import file_sha256, read_graph_table
from purs.graph.features import EDGE_COLUMNS, FEATURE_SCHEMA, iter_graph_features


def _release_table(src_csv, limit, name_column, smiles_column, target_column, target_unit):
    frame, schema = read_graph_table(src_csv, name_column, smiles_column, target_column, target_unit)
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        frame = frame.head(limit)
    frame = frame.rename(columns={"Compound ID": "name", schema["target_column"]: "target"})
    return frame, schema


def build_release_check_csv(src_csv, dst_csv, limit=None, *, name_column=None, smiles_column=None,
                            target_column=None, target_unit=None):
    src_csv, dst_csv = Path(src_csv).resolve(), Path(dst_csv).resolve()
    if src_csv == dst_csv:
        raise ValueError("Work CSV must be distinct from source")
    frame, _ = _release_table(src_csv, limit, name_column, smiles_column, target_column, target_unit)
    dst_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(dst_csv, index=False)
    return frame


def _hops(features):
    """Shortest paths in the undirected PU graph, in inter-unit bonds."""
    n = len(features.nodes)
    dist = np.full((n, n), np.inf, dtype=np.float32)
    np.fill_diagonal(dist, 0)
    dist[features.senders, features.receivers] = 1
    for k in range(n):
        dist = np.minimum(dist, dist[:, [k]] + dist[[k], :])
    if not np.isfinite(dist).all():
        raise ValueError("Disconnected PU graph")
    return dist


def _write_graphs(table, schema, source, work_csv, sdf_path, out_path):
    import sparse

    frame = table.rename(columns={"name": "Compound ID"})
    samples = list(iter_graph_features(frame))
    n_max = max(len(f.nodes) for _, f in samples)
    n_samples = len(samples)
    nodes = np.zeros((n_samples, n_max, 167), dtype=np.int8)
    edges = np.zeros((n_samples, n_max, n_max, len(EDGE_COLUMNS)), dtype=np.float32)
    proximity = np.zeros((n_samples, n_max, n_max), dtype=np.float32)
    labels = frame[["target"]].to_numpy(dtype=np.float64) if "target" in frame else None
    smiles = []
    counts = []
    manifest_path = out_path.with_suffix(".manifest.json")
    if len({source, sdf_path, out_path, manifest_path}) != 4 or work_csv in {sdf_path, out_path, manifest_path}:
        raise ValueError("CSV, SDF, pickle and manifest paths must be distinct")
    for path in (sdf_path, out_path, work_csv):
        path.parent.mkdir(parents=True, exist_ok=True)
    if work_csv != source:
        table.to_csv(work_csv, index=False)
    with sdf_path.open("w", encoding="utf-8", newline="\n") as stream:
        for i, (sample_id, f) in enumerate(samples):
            n = len(f.nodes)
            counts.append(n)
            nodes[i, :n] = f.nodes
            edges[i, f.senders, f.receivers] = f.edges
            proximity[i, :n, :n] = _hops(f)
            smiles.append(f.graph.canonical_smiles)
            mol = Chem.Mol(f.graph.mol)
            mol.SetProp("_Name", sample_id)
            stream.write(Chem.MolToMolBlock(mol))
            stream.write("$$$$\n")

    dv = sparse.COO.from_numpy(nodes)
    de = sparse.COO.from_numpy(edges)
    with out_path.open("wb") as stream:
        pickle.dump([dv, de, proximity, labels, np.asarray(smiles)], stream)
    shapes = {"DV": dv.shape, "DE": de.shape, "DP": proximity.shape,
              "DY": labels.shape if labels is not None else None}
    manifest = {
        **schema, "operation": "prepare_only", "feature_schema": FEATURE_SCHEMA,
        "edge_columns": EDGE_COLUMNS, "proximity": "unit_graph_shortest_path_bonds",
        "input_csv": str(source), "input_sha256": file_sha256(source),
        "release_check_csv": str(work_csv), "release_check_sha256": file_sha256(work_csv),
        "output_pkl": str(out_path), "output_sha256": file_sha256(out_path),
        "sdf_path": str(sdf_path), "sample_count": n_samples, "shapes": shapes,
        "sample_ids": frame["Compound ID"].tolist(), "node_counts": counts,
        "directed_edge_counts": [len(f.edges) for _, f in samples],
        "skipped_empty_graph_count": 0, "skipped_empty_graphs": [],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return {**manifest, "output_pkl": out_path, "sdf_path": sdf_path, "manifest_json": manifest_path}


def build_graph_pkl(csv_path, sdf_path, out_path, *, name_column=None, smiles_column=None,
                    target_column=None, target_unit=None):
    source = Path(csv_path).expanduser().resolve()
    frame, schema = _release_table(source, None, name_column, smiles_column, target_column, target_unit)
    return _write_graphs(frame, schema, source, source, Path(sdf_path).resolve(), Path(out_path).resolve())


def run_prepare(input_csv, output_pkl, work_csv=None, sdf_path=None, limit=None, *,
                name_column=None, smiles_column=None, target_column=None, target_unit=None):
    source = Path(input_csv).expanduser().resolve()
    out = Path(output_pkl).expanduser().resolve()
    work = Path(work_csv).expanduser().resolve() if work_csv else out.with_name("release_check.csv")
    sdf = Path(sdf_path).expanduser().resolve() if sdf_path else out.with_suffix(".sdf")
    if len({source, work, sdf, out, out.with_suffix(".manifest.json")}) != 5:
        raise ValueError("Input and output paths must be distinct")
    frame, schema = _release_table(source, limit, name_column, smiles_column, target_column, target_unit)
    result = _write_graphs(frame, schema, source, work, sdf, out)
    return {**result, "input_csv": source, "release_check_csv": work}


def build_parser():
    parser = argparse.ArgumentParser(description="Prepare PU-MPNN tensors only (no training).")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-pkl", required=True)
    for option in ("work-csv", "sdf-path", "name-column", "smiles-column", "target-column", "target-unit"):
        parser.add_argument("--" + option)
    parser.add_argument("--limit", type=int)
    return parser


def main(argv=None):
    result = run_prepare(**vars(build_parser().parse_args(argv)))
    print("prepare_only saved", result["output_pkl"])
    print("manifest", result["manifest_json"])
    print("shapes", result["shapes"])


if __name__ == "__main__":
    main()
