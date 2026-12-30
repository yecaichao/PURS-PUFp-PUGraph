# Change log

## 0.1.1

### Polymer units and graphs

- Keep the original PURS bracket, ring-closure and long-branch criteria. Include previously missed outer intervals and read multi-digit ring labels as single tokens.
- Cut actual parent bonds to avoid duplicating the first ring atom in a side chain. Preserve charged atoms, bracketed elements, real methyl groups and stereochemical information in the parent trace.
- Record the parent atom indices of each unit, virtual carbon caps and inter-unit bonds in `sample_manifest.csv`. Report a failed sample instead of silently discarding one of its units.
- Use the same decomposition for PUFp, PU-GN and the maintained PU-MPNN workflow. Represent each inter-unit bond with two directed edges. Single-unit graphs have no artificial self-loops.

### Training and migration

Regenerate fingerprints and graph inputs before retraining. Previous feature indices and graph checkpoints are incompatible. Fit the PU vocabulary on the training subset, save it and apply it unchanged to held-out data. The table-wide vocabulary in the example is useful for inspecting coverage.

The evaluation workflows check sample identifiers, fit preprocessing on training data and select models by training cross-validation. Graph inputs retain the target name and can record its unit.

### OPECM validation

The [standard example](data/testing/opecm_paper54_tasks.csv) contains the same 573 input records as 0.1.0. With Python 3.9 and RDKit 2022.09.5, all 63 records previously flagged by the structure audit passed the atom, bond, charge and ring checks. The original 3,073 candidate intervals were retained. The counts below use the full table.

| Measure | 0.1.0 | 0.1.1 |
| --- | ---: | ---: |
| Nonempty count fingerprints | 567 | 573 |
| Distinct PU types | 451 | 443 |
| PU occurrences | 3,668 | 3,800 |
| Distinct count fingerprints | 559 | 569 |
| Nonempty PU-GN graphs | 572 | 573 |

Samples 220 and 221 remain distinguishable in both representations. Four pairs still share count fingerprints. Among those pairs, 142 and 232 also have identical PU-GN input graphs up to node permutation. Structural coverage alone does not establish better property prediction.
