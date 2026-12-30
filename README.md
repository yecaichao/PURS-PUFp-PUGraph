# PURS-PUFp-PUGraph

<img width="886" height="580" alt="image" src="https://github.com/user-attachments/assets/90747922-0dba-4197-b3a6-b6fef30e9ca7" />

PURS-PUFp-PUGraph brings three tools for polymer informatics into one Python package. PURS identifies polymer units (PUs) from SMILES. PUFp counts the units, and PUGraph represents their connections for graph learning. Both workflows use the same assignment of atoms to units.

## Installation

From the repository root, install the package in a separate Python environment.

```bash
python -m pip install -e .
purs --version
```

For graph training, install the optional dependencies with `python -m pip install -e ".[all]"`. The [environment files](environments/) provide additional setup examples. The [PU-GN](src/purs/graph/pu_gn_exp/README.md) and [PU-MPNN](src/purs/graph/pu_mpnn/README.md) guides describe each graph workflow.

## Generate fingerprints

The [OPECM example](examples/opecm_standard_demo/) uses 573 polymer records. Choose a fresh output directory for each run.

```bash
purs fingerprint --input-csv data/testing/opecm_paper54_tasks.csv --name-column sample_id --smiles-column smiles --output-dir output/pufp --strict
```

Open `number.csv` for PU counts and `ring_total_list.csv` for the corresponding units. Use `sample_manifest.csv` to trace a unit back to its parent atoms and bonds. Virtual carbon caps have no parent atom index.

For prediction, fit the vocabulary on training rows only. Supply the saved file with `--vocabulary output/train/vocabulary.json` when transforming held-out rows. The default rejects unseen units. Use `--unknown report` to record them in the manifest and count only known units.

**Migrating from 0.1.0.** Version 0.1.1 retains the bracket and ring-closure rules and repairs atom assignment, fragment handling and graph construction. Regenerate the vocabulary, fingerprints and graph features, then retrain models. See the [change log and validation summary](CHANGELOG.md) for details.

## Run the standard example

```bash
python scripts/run_opecm_osc_unified_example.py --output-dir output/opecm_standard_demo
```

Add `--execute-graphs` to run the configured graph steps. The unified PU-MPNN step prepares tensors. Its [training command](src/purs/graph/pu_mpnn/README.md#explicit-cpu-training) runs separately.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Minimal Repository Structure

```text
PURS-PUFp-PUGraph/
  src/purs/                    package source code
  examples/opecm_standard_demo single public example
  data/testing/                standard sample table
  docs/                        minimal package docs
  scripts/                     runnable helper scripts
  tests/                       internal regression checks
```

## Documentation

- `examples/README.md`
- `docs/package_architecture_zh.md`

## License

This project is released under the MIT License. See `LICENSE`.

## References

Please cite the relevant papers when using these tools and data in your research.

[1] Xiumin Liu, Xinyue Zhang, Yabei Wu, Xuehai Ju, Caichao Ye*, Wenqing Zhang*. OPECM: A comprehensive dataset for organic polymer energy conversion materials enabling data-driven interpretative analysis. Phys. Rev. Mater., 2025, 9, 125405.  
[2] Xinyue Zhang, Ye Sheng, Xiumin Liu, Jiong Yang, William A. Goddard III, Caichao Ye*, Wenqing Zhang*. Polymer-unit Graph: Advancing Interpretability in Graph Neural Network Machine Learning for Organic Polymer Semiconductor Materials. J. Chem. Theory Comput., 2024, 20(7), 2908-2920.  
[3] Xinyue Zhang, Genwang Wei, Ye Sheng, Wenjun Bai, Jiong Yang, Wenqing Zhang*, Caichao Ye*. Polymer-Unit Fingerprint (PUFp): An Accessible Expression of Polymer Organic Semiconductors for Machine Learning. ACS Appl. Mater. Interfaces, 2023, 15(17), 21537–21548.  
[4] Xiumin Liu, Xinyue Zhang, Ye Sheng, Zihe Zhang, Pan Xiong*, Xuehai Ju*, Junwu Zhu, Caichao Ye*. Advancing Organic Photovoltaic Materials by Machine Learning-Driven Design with Polymer-Unit Fingerprints. npj Comput. Mater., 2025, 11, 107.  
[5] Caichao Ye, Tao Feng, Weishu Liu*, Wenqing Zhang*. Functional Unit: A New Perspective on Materials Science Research Paradigms. Acc. Mater. Res., 2025, 6(8), 914-920.
