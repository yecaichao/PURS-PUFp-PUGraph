"""CPU regression with the historical PU-MPNN architecture and a masked training loop.

Run this module in its own process (TensorFlow 2.15, v1 graph mode). Only use
trusted local files from run_prepare, including the associated CSVs and manifest.
A checksum detects accidental changes; it cannot make an untrusted pickle safe.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from purs.graph.dataset import file_sha256, read_graph_table
from purs.graph.features import EDGE_COLUMNS, FEATURE_SCHEMA


SEED = 111
TEST_SIZE = 0.2
LEARNING_RATE = 0.001


def load_prepared(input_pkl):
    """Check the exact table, IDs, target, tensor schema and fixed padding width."""
    path = Path(input_pkl).expanduser().resolve()
    sidecar = path.with_suffix(".manifest.json")
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    if (meta.get("operation") != "prepare_only" or meta.get("feature_schema") != FEATURE_SCHEMA
            or meta.get("edge_columns") != list(EDGE_COLUMNS)
            or meta.get("proximity") != "unit_graph_shortest_path_bonds"
            or meta.get("skipped_empty_graph_count") != 0):
        raise ValueError("Expected a current, complete run_prepare manifest and feature schema")
    if not meta.get("target_column") or not meta.get("shapes", {}).get("DY"):
        raise ValueError("Training requires run_prepare with a target column")
    if path != Path(meta["output_pkl"]).resolve():
        raise ValueError("Input PKL path differs from the prepare manifest")
    source, work = Path(meta["input_csv"]), Path(meta["release_check_csv"])
    if source.resolve() == work.resolve():
        raise ValueError("Expected distinct source and work CSVs from run_prepare")
    for csv, key in ((source, "input_sha256"), (work, "release_check_sha256")):
        if file_sha256(csv) != meta[key]:
            raise ValueError(f"CSV checksum mismatch: {csv}")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != meta["output_sha256"]:
        raise ValueError("PKL checksum mismatch")

    n = meta["sample_count"]
    if n < 2:
        raise ValueError("Need at least two labeled samples")
    frame, _ = read_graph_table(source, meta["name_column"], meta["smiles_column"],
                                meta["target_column"], meta["target_unit"])
    frame = frame.head(n)  # run_prepare supports a prefix limit
    rows, _ = read_graph_table(work, "name", "smiles", "target")
    ids = rows["Compound ID"].tolist()
    if (len(ids) != n or ids != meta["sample_ids"] or ids != frame["Compound ID"].tolist()
            or rows["smiles"].tolist() != frame["smiles"].tolist()):
        raise ValueError("Sample ID or SMILES order differs between manifest and CSVs")
    dv, de, dp, dy, smiles = pickle.loads(payload)
    counts = np.asarray(meta["node_counts"])
    if counts.shape != (n,) or counts.min() < 1 or counts.dtype.kind not in "iu":
        raise ValueError("Invalid node counts")
    width = int(counts.max())
    shapes = dict(DV=[n, width, 167], DE=[n, width, width, len(EDGE_COLUMNS)],
                  DP=[n, width, width], DY=[n, 1])
    if (meta["shapes"] != shapes or dy is None
            or any(list(x.shape) != shapes[k] for k, x in zip(shapes, (dv, de, dp, dy)))):
        raise ValueError("Tensor dimensions do not match the fixed prepare schema")
    if (not np.array_equal(dy[:, 0], frame[meta["target_column"]].to_numpy())
            or not np.allclose(dy[:, 0], rows["target"].to_numpy(), rtol=1e-14, atol=0)):
        raise ValueError("Target values or order differ from the prepared CSVs")
    canonical = [Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in rows["smiles"]]
    if not np.array_equal(smiles, canonical):
        raise ValueError("PKL SMILES not aligned with the source IDs")
    nodes, edges = (np.asarray(x.todense(), dtype=np.float32) for x in (dv, de))
    hops = np.asarray(dp, dtype=np.float32)
    if not all(np.isfinite(x).all() for x in (nodes, edges, hops, dy)):
        raise ValueError("Non-finite features or labels")
    active = np.arange(width)[None, :] < counts[:, None]
    # Model._MP derives the node mask from the MACCS bits, so all-zero real
    # nodes cannot be silently passed to this version of the architecture.
    if not np.array_equal(nodes.max(axis=-1) > 0, active):
        raise ValueError("Node mask disagrees with manifest counts or includes a zero MACCS vector")
    adjacent = edges.any(axis=-1)
    valid = active[:, :, None] & active[:, None, :]
    if (not np.array_equal(adjacent, hops == 1) or hops[~valid].any()
            or not np.array_equal(adjacent.sum(axis=(1, 2)), meta["directed_edge_counts"])):
        raise ValueError("Edge/proximity inconsistency or nonzero padding")
    return meta, (nodes, edges, hops[..., None]), dy


def batches(indices, batch_size):
    """Repeat the last index as padding and assign zero weight to all copies."""
    for start in range(0, len(indices), batch_size):
        part = indices[start:start + batch_size]
        yield np.pad(part, (0, batch_size - len(part)), mode="edge"), len(part)


def _model_class():
    # The archived MPNN.py uses an absolute "from util import ...".
    # Resolve it locally without adding a directory to the interpreter path.
    from .legacy import util
    old = sys.modules.get("util")
    sys.modules["util"] = util
    try:
        from .legacy.MPNN import Model
        return Model
    finally:
        if old is None:
            sys.modules.pop("util", None)
        else:
            sys.modules["util"] = old


def _fit(arrays, train, labels, options, epochs, out):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
    os.environ["TF_NUM_INTEROP_THREADS"] = "1"
    os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
    import tensorflow.compat.v1 as tf
    from tensorflow.keras.utils import set_random_seed

    Model = _model_class()
    size = options["batch_size"]
    nodes, edges, hops = arrays
    rng = np.random.RandomState(SEED)
    with tf.Graph().as_default(), warnings.catch_warnings(), rdBase.BlockLogs():
        set_random_seed(SEED)
        tf.set_random_seed(SEED)
        model = Model(**options)
        with model.sess as sess:
            weights = tf.placeholder(tf.float32, [size], name="valid_samples")
            error = tf.square(model.Y_pred[:, 0] - model.Y[:, 0])
            loss = tf.reduce_sum(error * weights) / tf.reduce_sum(weights)
            step = tf.train.AdamOptimizer(LEARNING_RATE).minimize(loss)
            params = sum(int(np.prod(v.shape.as_list())) for v in tf.trainable_variables())
            saver = tf.train.Saver(var_list=tf.trainable_variables(), save_relative_paths=True)
            sess.run(tf.global_variables_initializer())

            def feed(idx, training):
                return {model.node: nodes[idx], model.edge: edges[idx],
                        model.proximity: hops[idx], model.trn_flag: training}

            history = []
            for _ in range(epochs):
                total, seen = 0.0, 0
                for idx, count in batches(rng.permutation(train), size):
                    inputs = feed(idx, True)
                    inputs[model.Y] = labels[idx]
                    inputs[weights] = (np.arange(size) < count).astype(np.float32)
                    _, value = sess.run([step, loss], feed_dict=inputs)
                    if not np.isfinite(value):
                        raise ValueError("Non-finite training loss")
                    total += float(value) * count
                    seen += count
                history.append({"trained_rows": seen, "standardized_batch_mse": total / seen})

            # No validation or selection on the test set. Save the final epoch.
            tensors = {k: getattr(model, k).name for k in ("node", "edge", "proximity", "trn_flag", "Y_pred")}
            checkpoint = out / "model.ckpt"
            saver.save(sess, checkpoint.as_posix())
            saver.restore(sess, checkpoint.as_posix())
            pred = np.concatenate([
                sess.run(model.Y_pred, feed_dict=feed(idx, False))[:count]
                for idx, count in batches(np.arange(len(nodes)), size)
            ])
    return pred, dict(tensorflow=tf.__version__, tensors=tensors, parameter_count=params,
                      history=history, checkpoint=checkpoint.name)


def run_training(input_pkl, output_dir, epochs=2, batch_size=16, dim_h=8, n_mpnn_step=2):
    if min(epochs, batch_size, dim_h, n_mpnn_step) < 1:
        raise ValueError("Epochs, dimensions, message steps and batch size must be positive")
    path = Path(input_pkl).expanduser().resolve()
    out = Path(output_dir).expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose a new or empty output directory: {out}")
    meta, arrays, targets = load_prepared(path)
    train, test = train_test_split(np.arange(len(targets)), test_size=TEST_SIZE, random_state=SEED)
    scaler = StandardScaler().fit(targets[train])
    labels = np.zeros_like(targets, dtype=np.float32)
    labels[train] = scaler.transform(targets[train])
    # Both message and readout means use the padded width as denominator.
    options = dict(n_node=arrays[0].shape[1], dim_node=167, dim_edge=len(EDGE_COLUMNS),
                   dim_atom=19, dim_y=1, dim_h=dim_h, n_mpnn_step=n_mpnn_step,
                   dr=0.1, batch_size=batch_size, useGPU=False)
    out.mkdir(parents=True, exist_ok=True)
    raw, model_info = _fit(arrays, train, labels, options, epochs, out)
    pred = scaler.inverse_transform(raw.astype(np.float64)).ravel()
    if not np.isfinite(pred).all() or pred.shape != (len(targets),):
        raise ValueError("Missing or invalid predictions")
    observed = targets.ravel()
    table = pd.DataFrame({"sample_id": meta["sample_ids"], "split": "train"})
    table.loc[test, "split"] = "test"
    table["split_order"] = 0
    table.loc[train, "split_order"] = np.arange(len(train))
    table.loc[test, "split_order"] = np.arange(len(test))
    table.to_csv(out / "split.csv", index=False)
    table.assign(observed=observed, predicted=pred, residual=pred-observed).to_csv(
        out / "predictions.csv", index=False)
    metrics = {}
    for split, idx in (("train", train), ("test", test)):
        y, p = observed[idx], pred[idx]
        metrics[split] = dict(count=len(idx), mae=mean_absolute_error(y, p),
                              rmse=np.sqrt(mean_squared_error(y, p)),
                              r2=r2_score(y, p) if len(y) > 1 and np.ptp(y) > 0 else None)
    summary = {
        "operation": "mpnn_train_final_epoch", "seed": SEED, "test_size": TEST_SIZE,
        "target_column": meta["target_column"], "target_unit": meta["target_unit"],
        "feature_schema": FEATURE_SCHEMA, "edge_columns": EDGE_COLUMNS,
        "proximity": meta["proximity"], "model": options, **model_info,
        "padding": "Keep n_node and batch_size fixed for this checkpoint.",
        "epochs": epochs, "loss": "masked_mse", "optimizer": "Adam",
        "learning_rate": LEARNING_RATE, "inference_dropout": False,
        "scaler": {"fit": "train", "mean": scaler.mean_[0], "scale": scaler.scale_[0]},
        "metrics": metrics, "metrics_space": "original target units",
        "input_sha256": meta["input_sha256"], "pkl_sha256": meta["output_sha256"],
        "manifest_sha256": file_sha256(path.with_suffix(".manifest.json")),
        "trainer_sha256": file_sha256(__file__),
        "model_sha256": file_sha256(Path(__file__).parent / "legacy" / "MPNN.py"),
        "output_sha256": {f.name: file_sha256(f) for f in sorted(out.iterdir()) if f.is_file()},
    }
    (out / "training.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-pkl", required=True, help="Trusted labeled PKL produced by run_prepare")
    parser.add_argument("--output-dir", required=True, help="New or empty output directory")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dim-h", type=int, default=8)
    parser.add_argument("--n-mpnn-step", type=int, default=2)
    result = run_training(**vars(parser.parse_args(argv)))
    print(json.dumps(result["metrics"], allow_nan=False))


if __name__ == "__main__":
    main()
