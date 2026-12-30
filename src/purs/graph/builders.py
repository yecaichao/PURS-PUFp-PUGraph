"""Public build, prepare, train and prediction entry points."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import warnings

import pandas as pd
import yaml

from purs.core.recognize import recognize_units
from purs.graph.dataset import build_graph_input_csv, file_sha256, read_graph_table, read_text_table
from purs.graph.features import EDGE_COLUMNS, FEATURE_SCHEMA


def _load_pu_gn_exp_template():
    path = Path(__file__).resolve().parent / "pu_gn_exp" / "polymer_unit" / "train.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _path(value):
    return Path(value).expanduser().resolve()


def _write_yaml(path, config):
    path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")


def build_pugraph(input_csv, output_dir=".", name_column=None, smiles_column=None, strict=False,
                  target_column=None, target_unit=None, seed=111, split_csv=None):
    output_dir = _path(output_dir)
    frame, schema = read_graph_table(input_csv, name_column, smiles_column, target_column, target_unit,
                                     allow_empty_smiles=True)
    core_dir = output_dir / "core"
    core = recognize_units(input_csv=input_csv, name_column=schema["name_column"],
                           smiles_column=schema["smiles_column"], output_dir=core_dir, strict=strict)
    skipped = pd.read_csv(core["skipped_records_csv"], dtype=str, keep_default_na=False)
    skipped_ids = [frame["Compound ID"].iloc[int(k)-1] for k in skipped["row_number"]]
    if skipped_ids:
        warnings.warn(f"Excluded {len(skipped_ids)} rejected SMILES. See {core['skipped_records_csv']}",
                      UserWarning, stacklevel=2)
    accepted = frame.loc[~frame["Compound ID"].isin(skipped_ids)]
    trace = read_text_table(core["sample_manifest_csv"])
    if (accepted["Compound ID"].str.strip().tolist() != trace["sample_id"].tolist()
            or accepted["smiles"].str.strip().tolist() != trace["smiles"].tolist()):
        raise ValueError("Core graph and source IDs or SMILES are misaligned")
    data = build_graph_input_csv(input_csv, output_dir, exclude_ids=skipped_ids, **schema)
    common = {
        "mode": "command_only", "data_csv": str(data["graph_input_csv"]),
        "input_sha256": data["graph_input_sha256"], "feature_schema": FEATURE_SCHEMA,
        "target_column": data["target_column"], "target_unit": target_unit,
    }
    gn_path = output_dir / "pu_gn_exp_train.yaml"
    gn = _load_pu_gn_exp_template()
    gn.update(common, backend="pu_gn_exp", operation="train", output_dir=str(output_dir / "runs" / "pu_gn_exp"))
    if split_csv:
        gn["split_csv"] = str(_path(split_csv))
    session = gn["session"]
    session["seed"] = int(seed)
    if len(accepted) <= 8:
        session["epochs"] = 1
    session["batch_size"] = min(len(accepted), session["batch_size"])
    session["data"]["path"] = gn["data_csv"]
    _write_yaml(gn_path, gn)
    mpnn_path = output_dir / "pu_mpnn_prepare.yaml"
    mpnn = dict(common, backend="pu_mpnn", operation="prepare_only",
                output_pkl=str(output_dir / "pu_mpnn" / "genwl3.pkl"))
    _write_yaml(mpnn_path, mpnn)
    manifest_path = output_dir / "graph_build_manifest.json"
    result = {
        "output_dir": output_dir, "core_output_dir": core_dir, "graph_input_csv": data["graph_input_csv"],
        "dataset_manifest_json": data["manifest_json"], "build_manifest_json": manifest_path,
        "pu_gn_exp_train_yaml": gn_path, "pu_mpnn_prepare_yaml": mpnn_path,
        "pu_mpnn_train_yaml": mpnn_path,  # compatibility key, operation is strictly prepare_only
        "sample_count": len(accepted), "skipped_count": len(skipped_ids),
        "target_column": data["target_column"], "target_unit": target_unit,
    }
    manifest = dict(result, input_csv=str(_path(input_csv)), processed_samples=len(accepted),
                    skipped_rows=len(skipped_ids), skipped_ids=skipped_ids, edge_columns=EDGE_COLUMNS,
                    feature_schema=FEATURE_SCHEMA, pu_mpnn_operation="prepare_only")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return result


def train_pugraph(config_path):
    config_path = _path(config_path)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    backend = cfg.get("backend", "pu_gn_exp")
    mode = cfg.get("mode", "command_only")
    if backend not in {"pu_gn_exp", "pu_mpnn"} or mode not in {"execute", "command_only"}:
        raise ValueError(f"Unsupported graph backend or mode: {backend}, {mode}")
    operation = "prepare_only" if backend == "pu_mpnn" else "train"
    if cfg.get("operation", operation) != operation:
        raise ValueError(f"{backend} supports {operation} only")
    data_path = cfg.get("session", {}).get("data", {}).get("path")
    source = cfg.get("data_csv") or data_path
    if not source:
        raise ValueError(f"Graph config {config_path} must define data_csv")
    source = _path(source)
    if data_path and _path(data_path) != source:
        raise ValueError("data_csv and session.data.path mismatch")
    if not source.is_file():
        raise FileNotFoundError(f"Missing graph input CSV: {source}")
    if cfg.get("input_sha256") and file_sha256(source) != cfg["input_sha256"]:
        raise ValueError("Graph input CSV has changed since build. Rebuild the graph configuration.")
    if cfg.get("feature_schema", FEATURE_SCHEMA) != FEATURE_SCHEMA:
        raise ValueError("Graph feature schema mismatch")
    executable = cfg.get("python_executable") or sys.executable
    result = dict(backend=backend, mode=mode, operation=operation, executed=False,
                  data_csv=str(source), workdir=Path.cwd())
    if backend == "pu_gn_exp":
        if mode == "execute":
            _, schema = read_graph_table(source, cfg.get("name_column"), cfg.get("smiles_column"),
                                         cfg.get("target_column"), cfg.get("target_unit"))
            if not schema["target_column"]:
                raise ValueError("Training requires a target column with finite labels")
        command = [executable, "-m", "purs.graph.pu_gn_exp.polymer_unit.train", "--experiment", str(config_path)]
    else:
        if not cfg.get("output_pkl"):
            raise ValueError(f"Graph config {config_path} must define output_pkl")
        out = _path(cfg["output_pkl"])
        work = out.with_name("release_check.csv")
        sdf = out.with_suffix(".sdf")
        command = [executable, "-m", "purs.graph.pu_mpnn.prepare", "--input-csv", str(source),
                   "--output-pkl", str(out), "--work-csv", str(work), "--sdf-path", str(sdf)]
        for key in ("name_column", "smiles_column", "target_column", "target_unit", "limit"):
            if cfg.get(key) is not None:
                command.extend(["--" + key.replace("_", "-"), str(cfg[key])])
        result.update(output_pkl=str(out), release_check_csv=str(work), sdf_path=str(sdf),
                      manifest_json=str(out.with_suffix(".manifest.json")),
                      notes="PU-MPNN preparation only. No model is trained.")
    result["command"] = command
    if mode == "execute":
        env = dict(os.environ)
        src = str(Path(__file__).resolve().parents[2])
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [src, env.get("PYTHONPATH")]))
        env["PYTHONIOENCODING"] = "utf-8"
        completed = subprocess.run(command, env=env, capture_output=True, encoding="utf-8", errors="replace")
        if completed.returncode:
            raise RuntimeError(f"{backend} {operation} failed:\n{completed.stderr}")
        result.update(executed=True, stdout=completed.stdout, stderr=completed.stderr)
    return result


def predict_pugraph(experiment_path, input_csv, output_dir, name_column=None, smiles_column=None):
    from purs.graph.pu_gn_exp.polymer_unit.predict import predict
    return predict(experiment_path, input_csv, output_dir, name_column, smiles_column)
