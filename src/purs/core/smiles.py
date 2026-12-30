"""SMILES preprocessing utilities for PURS core."""

from __future__ import annotations


def normalize_smiles_text(smiles: str) -> str:
    """Strip external whitespace only. Slashes encode double-bond geometry."""
    if not isinstance(smiles, str):
        raise ValueError("missing_smiles")
    return smiles.strip()
