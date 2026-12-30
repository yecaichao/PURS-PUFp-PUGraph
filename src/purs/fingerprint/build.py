"""Fingerprint-building entry points."""

from __future__ import annotations

from purs.core.classify import classify_units
from purs.core.recognize import recognize_units
from purs.fingerprint.vocabulary import PUFpVocabulary

__all__ = ["build_pufp", "PUFpVocabulary"]


def build_pufp(input_csv, name_column=None, smiles_column=None, output_dir=".", strict=False,
               vocabulary=None, unknown="error"):
    """Build count and presence tables, optionally applying an existing vocabulary.

    Fit on training samples only. Pass that vocabulary object or JSON file to
    subsequent calls. With unknown="report", see sample_manifest.csv for omitted
    units and their counts. Default behavior is to fail on unseen units.
    """
    recognize_result = recognize_units(
        input_csv=input_csv,
        name_column=name_column,
        smiles_column=smiles_column,
        output_dir=output_dir,
        strict=strict,
        vocabulary=vocabulary,
        unknown=unknown,
    )
    classify_result = classify_units(
        ring_total_list_path=recognize_result["output_dir"] / "ring_total_list.csv",
        index_data_path=recognize_result["output_dir"] / "index_data.csv",
        output_dir=recognize_result["output_dir"],
    )
    return {**recognize_result, **classify_result}
