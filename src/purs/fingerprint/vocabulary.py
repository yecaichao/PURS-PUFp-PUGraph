"""Fitted, scheme-specific PUFp columns for reproducible inference."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
import warnings

import numpy as np
from rdkit import rdBase

from purs.core.units import SCHEME, decompose


def _batch(values):
    if isinstance(values, (str, bytes)):
        raise ValueError("Expected a sequence of samples, not a single string")
    return values


def _unit_keys(units):
    keys = tuple(_batch(units))
    if any(not isinstance(u, str) or not u or u.strip() != u for u in keys):
        raise ValueError("Invalid vocabulary entry")
    return keys


class PUFpVocabulary:
    """Fit on the training rows once, then transform without changing the columns."""

    def __init__(self, units=()):
        keys = _unit_keys(units)
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate vocabulary entries")
        self._units = keys
        self._index = {u: i for i, u in enumerate(keys)}
        self._rdkit = rdBase.rdkitVersion

    @property
    def units(self):
        return self._units

    @property
    def index(self):
        return MappingProxyType(self._index)

    def fit(self, smiles):
        return self.fit_units(decompose(s).unit_smiles for s in _batch(smiles))

    def fit_units(self, samples):
        """Sort unit keys so training file order cannot change the feature indices."""
        keys = {unit for row in _batch(samples) for unit in _unit_keys(row)}
        if not keys:
            raise ValueError("Cannot fit an empty vocabulary")
        self.__init__(sorted(keys))
        return self

    def transform(self, smiles, unknown="error"):
        """Return counts, or (counts, per-row unseen counts) with unknown='report'."""
        return self.transform_units((decompose(s).unit_smiles for s in _batch(smiles)), unknown)

    def transform_units(self, samples, unknown="error"):
        if unknown not in ("error", "report"):
            raise ValueError("unknown must be 'error' or 'report'")
        if not self.units:
            raise ValueError("Fit or load a vocabulary first")
        rows = list(_batch(samples))
        counts = np.zeros((len(rows), len(self.units)), dtype=np.int32)
        missing = []
        for i, row in enumerate(rows):
            absent = {}
            for key, count in Counter(_unit_keys(row)).items():
                column = self._index.get(key)
                if column is None:
                    absent[key] = count
                else:
                    counts[i, column] = count
            if absent and unknown == "error":
                raise ValueError(f"Unseen units in row {i + 1}: {absent}")
            missing.append(absent)
        return (counts, missing) if unknown == "report" else counts

    @property
    def digest(self):
        data = json.dumps([SCHEME, self.units], separators=(",", ":"))
        return hashlib.sha256(data.encode("utf-8")).hexdigest()

    def save(self, path):
        if not self.units:
            raise ValueError("Cannot save an empty vocabulary")
        payload = dict(scheme=SCHEME, rdkit=self._rdkit, units=self.units, sha256=self.digest)
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if (not isinstance(payload, dict) or payload.get("scheme") != SCHEME
                or not isinstance(payload.get("units"), list)
                or not isinstance(payload.get("rdkit"), str) or not payload["rdkit"]):
            raise ValueError("Incompatible or corrupted vocabulary")
        vocab = cls(payload["units"])
        if not vocab.units or payload.get("sha256") != vocab.digest:
            raise ValueError("Incompatible or corrupted vocabulary")
        vocab._rdkit = payload["rdkit"]
        if vocab._rdkit != rdBase.rdkitVersion:
            warnings.warn("RDKit version differs from the fitted vocabulary; check canonicalization",
                          UserWarning, stacklevel=2)
        return vocab
