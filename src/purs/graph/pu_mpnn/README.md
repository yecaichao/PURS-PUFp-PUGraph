# PU-MPNN preparation

The unified operation is `prepare_only`. The generated `pu_mpnn_prepare.yaml` can be run with `purs graph train --config <path>` after setting `mode: execute`. The compatibility key `pu_mpnn_train_yaml` in Python points to that same prepare configuration. This path creates no trained TensorFlow model.

To prepare tensors directly, run the following command from an installed environment.

```bash
python -m purs.graph.pu_mpnn.prepare \
  --input-csv output/graph/graph_input.csv \
  --target-column ue --target-unit 'cm² V⁻¹ s⁻¹' \
  --output-pkl output/graph/pu_mpnn/genwl3.pkl
```

Use a separate output directory for each dataset. The pickle contains a five-element list in source row order.

| Item | Meaning |
| --- | --- |
| DV | Sparse MACCS features with shape (samples, max_nodes, 167) |
| DE | Sparse directed edge features with shape (samples, max_nodes, max_nodes, 8) |
| DP | Shortest path lengths in PU bonds, with zero padding |
| DY | Original numerical labels of shape (samples, 1), or None for unlabeled input |
| Dsmi | Canonical SMILES in the same order |

`genwl3.manifest.json` contains original IDs, per-row node and directed edge counts, target name, unit, hashes and feature ordering. Read the node counts to distinguish padded rows. The path lengths come from the PU graph and have no physical length unit. The SDF is a structure export, independent of the edge descriptors and distances. Refer to the PU-GN README for the shared feature schema.

The optional `--limit` selects an explicit prefix. Invalid IDs, missing values in a selected target and failed graph conversion raise errors. Omitting the target on an unlabeled input produces a two-column work CSV. Only load trusted pickle files.

Use `purs.graph.pu_mpnn.prepare` to share the same polymer units with PU-GN. The standalone preprocessing tools in `legacy/API.py` and `legacy_mpnn_adapter` use separate input conventions. See the [reference notes](legacy/readme.txt) before using those tools.

## Explicit CPU training

Use a separate Python process with TensorFlow CPU 2.15.1. Run
`python -m purs.graph.pu_mpnn.train --input-pkl output/graph/pu_mpnn/genwl3.pkl --output-dir output/mpnn_fit --epochs 2`.
Keep the trusted local manifest, input and work CSVs at their original paths. The trainer checks the schema and hashes, uses a training-only label scaler, masks the final incomplete batch and reports final-epoch predictions in original units. Default training uses a small 8-dimensional hidden state and two message-passing steps. Store the trained padding width and batch size with any checkpoint.
