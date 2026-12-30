# PU-GN regression

Use `purs graph build` to generate `graph_input.csv` and `pu_gn_exp_train.yaml`. Set `--target-column` to the exact measured property and `--target-unit` to its unit. The normalized CSV keeps string IDs in `Compound ID`, structures in `smiles`, and the original target heading. Unspecified units remain unknown. The build manifest lists any rejected input rows. Use `--strict` to require all rows to pass.

The two graph workflows call `purs.core.units.decompose`. Each PU node contains all 167 RDKit MACCS positions, including the unused bit at position 0. A cut has two directions. Each directed edge stores the following eight values in order, calculated on the canonical parent before cutting.

1. Conjugation of the cut bond.
2. Whether both endpoint atoms belong to rings.
3. Sender atomic number divided by 118.
4. Sender explicit degree.
5. Sender aromaticity.
6. Receiver atomic number divided by 118.
7. Receiver explicit degree.
8. Receiver aromaticity.

The node MACCS keys use the same capped unit SMILES as the maintained PURS bracket rules. A virtual carbon cap can therefore affect a node key. The endpoints of an edge always come from the uncut parent. For example, the short side chain in `CCOc1ccccc1` stays with its ring. A single unit has zero edges. The model adds no periodic link. The feature schema is `purs-legacy-pu-maccs167-directed8-v1`. Retrain models built with 0.1.0 before using these features.

## Running a model

Inspect the generated YAML, set `mode: execute` and run `purs graph train --config <path>`. The default CPU run uses Adam and a seeded 70/30 random train/validation split. Set `session.seed` to change the seed. Use probabilities in [0, 1) for `model.kwargs.dropout`. Edge, node and global dropout act on their own features during training.

For an external split, pass `--split-csv` when building or set `split_csv` in the YAML. Supply one row per ID with columns `sample_id,split`. Use `train` and `val`. Optional `test` rows are held out from training and validation. If present, the `smiles` column must match. Row order within each split is preserved. A random split does not ensure structurally distinct train and validation sets. Use an externally grouped split for that purpose.

The output directory contains `split_ids.csv`, epoch losses in `training_history.csv`, final-epoch `val_predictions.csv`, `metrics_summary.json`, `experiment.latest.yaml`, model weights and optimizer state. Residuals are prediction minus actual. MAE and RMSE use the original target units. MSE uses squared units. R² is null for a constant or singleton validation set.

Use `purs graph predict --experiment <run>/experiment.latest.yaml --input-csv <input.csv> --output-dir <directory>` on a CSV containing only IDs and SMILES. The predictor checks the feature schema and model checksum, then writes `predictions.csv` in input order. Use a distinct output directory for each run.
