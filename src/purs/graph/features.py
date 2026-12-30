"""Shared PU features. No dataset-wide vocabulary, conformer or graph cache."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import MACCSkeys

from purs.core.units import decompose

EDGE_COLUMNS = (
    "conjugated", "both_in_rings",
    "sender_atomic_number_over_118", "sender_degree", "sender_aromatic",
    "receiver_atomic_number_over_118", "receiver_degree", "receiver_aromatic",
)
FEATURE_SCHEMA = "purs-legacy-pu-maccs167-directed8-v1"


@dataclass(frozen=True)
class GraphFeatures:
    graph: Any
    nodes: np.ndarray
    edges: np.ndarray
    senders: np.ndarray
    receivers: np.ndarray

    def to_torchgraph(self):
        import torch
        import torchgraphs as tg
        return tg.Graph(
            node_features=torch.from_numpy(self.nodes),
            edge_features=torch.from_numpy(self.edges),
            senders=torch.from_numpy(self.senders),
            receivers=torch.from_numpy(self.receivers),
        )


def featurize(smiles: str) -> GraphFeatures:
    """Generate exactly two directed messages per inter-unit bond."""
    graph = decompose(smiles)
    if not graph.unit_smiles or len(graph.atom_groups) != len(graph.unit_smiles):
        raise ValueError("Expected a non-empty set of units aligned with atom groups")
    nodes = np.empty((len(graph.unit_smiles), 167), dtype=np.float32)
    for i, unit in enumerate(graph.unit_smiles):
        fragment = Chem.MolFromSmiles(unit)
        if fragment is None:
            raise ValueError(f"Unparseable unit {i}: {unit!r}")
        nodes[i] = np.asarray(MACCSkeys.GenMACCSKeys(fragment), dtype=np.float32)

    edges = np.empty((2 * len(graph.edges), len(EDGE_COLUMNS)), dtype=np.float32)
    senders = np.empty(len(edges), dtype=np.int64)
    receivers = np.empty_like(senders)
    seen = set()
    for k, (i, j, a, b) in enumerate(graph.edges):
        pair = (min(i, j), max(i, j))
        if pair in seen or i == j or pair[0] < 0 or pair[1] >= len(nodes):
            raise ValueError(f"Invalid or duplicate inter-unit edge: {pair}")
        seen.add(pair)
        bond = graph.mol.GetBondBetweenAtoms(a, b)
        if bond is None or a not in graph.atom_groups[i] or b not in graph.atom_groups[j]:
            raise ValueError(f"Bond {(a, b)} does not connect units {(i, j)}")
        atom_a = graph.mol.GetAtomWithIdx(a)
        atom_b = graph.mol.GetAtomWithIdx(b)
        flags = (bond.GetIsConjugated(), atom_a.IsInRing() and atom_b.IsInRing())
        src = (atom_a.GetAtomicNum() / 118.0, atom_a.GetDegree(), atom_a.GetIsAromatic())
        dst = (atom_b.GetAtomicNum() / 118.0, atom_b.GetDegree(), atom_b.GetIsAromatic())
        edges[2*k] = [*flags, *src, *dst]
        edges[2*k + 1] = [*flags, *dst, *src]
        senders[2*k:2*k+2] = i, j
        receivers[2*k:2*k+2] = j, i
    return GraphFeatures(graph, nodes, edges, senders, receivers)


def iter_graph_features(frame):
    """Yield features in exact table order, identifying the row on failure."""
    for sample_id, smiles in frame[["Compound ID", "smiles"]].itertuples(index=False, name=None):
        try:
            features = featurize(smiles)
        except Exception as exc:
            raise ValueError(f"Cannot construct graph for ID {sample_id!r}: {exc}") from exc
        yield sample_id, features


def build_graph_dist_from_csv(file_name, name_column=None, smiles_column=None):
    """Build a fresh torchgraphs dictionary, keyed by unique string IDs."""
    from purs.graph.dataset import read_graph_table
    frame, _ = read_graph_table(file_name, name_column, smiles_column, infer_target=False)
    return {sid: features.to_torchgraph() for sid, features in iter_graph_features(frame)}
