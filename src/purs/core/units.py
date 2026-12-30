"""Original PURS bracket/closure rules with source-atom bookkeeping.

Label candidates on the legacy canonical traversal, then cut the actual parent
bonds. A virtual carbon used by the historical C-substitution convention is
recorded separately. Indices always address MolFromSmiles(canonical_smiles).
"""
from __future__ import annotations
import ast
from collections import Counter
from dataclasses import dataclass
import re

from rdkit import Chem, rdBase
from .structure_identity import get_bracket_index, pairing

SCHEME = "legacy-brackets-repaired-v1"
_ATOM_OR_RING = re.compile(r"\[[^]]+\]|Br|Cl|[BCNOPSFIbcnops*]|%\(\d+\)|%\d\d|\d")


@dataclass(frozen=True)
class UnitGraph:
    mol: Chem.Mol
    unit_smiles: tuple[str, ...]
    atom_groups: tuple[tuple[int, ...], ...]
    edges: tuple[tuple[int, int, int, int], ...]
    key_to_parent: tuple[tuple[int | None, ...], ...]
    cut_rules: tuple[str, ...]
    canonical_smiles: str
    layout_smiles: str
    intervals: tuple[tuple[int, int], ...]


def _tokens(text):
    """A bracket atom is a single token, including charge, isotope and atom map."""
    atoms, rings = [], []
    for token in _ATOM_OR_RING.finditer(text):
        if token[0][0] in "%0123456789":
            rings.append((token.start(),token.end(),token[0]))
        else:
            atoms.append(token.start())
    return atoms, rings


def _layout(mol):
    # Direction slashes never enter the legacy length threshold. Only the
    # traversal copy loses E/Z; export and fragment the stereochemical parent.
    traversal = Chem.Mol(mol)
    for bond in traversal.GetBonds():
        bond.SetBondDir(Chem.BondDir.NONE)
        bond.SetStereo(Chem.BondStereo.STEREONONE)
    text = Chem.MolToSmiles(traversal)
    order = ast.literal_eval(traversal.GetProp("_smilesAtomOutputOrder"))
    atoms, rings = _tokens(text)
    if len(atoms) != len(order):
        raise ValueError("unrecognized_canonical_atom_token")
    return text, dict(zip(atoms,order)), rings


def _intervals(text, rings):
    """0.1.0 rigin_type_classify, counting a %nn closure exactly once.

    Include the root even on a single path through the parentheses tree.
    No nested subdivision inside a selected ring-free branch.
    """
    left,right,idx = get_bracket_index(text)
    pairs = pairing(text,idx,left,right)
    selected = {(0,len(text)-1):"root"}
    branches = []
    atoms = _tokens(text)[0]
    for a,b in sorted(pairs[:-1]):
        labels = Counter(k for p,_,k in rings if a < p < b)
        if not any(text[p] != "*" and not text.startswith("[*",p) for p in atoms if a<p<b):
            continue
        if labels and all(v % 2 == 0 for v in labels.values()):
            selected[a,b] = "closed"
        elif not labels and b-a+1 > 6 and not any(i<a<b<j for i,j in branches):
            branches.append((a,b))
            selected[a,b] = "branch"
    return selected


def _bond(mol,a,b):
    bond = mol.GetBondBetweenAtoms(a,b)
    if not bond or bond.IsInRing():
        raise ValueError("invalid_legacy_boundary")
    return bond.GetIdx()


def _ends(mol, text, order, cuts, stage):
    """Legacy bratch_in_string threshold, mapped to intact atom boundaries."""
    atoms, rings = _tokens(text)
    if len(atoms)!=len(order):
        raise ValueError("candidate_atom_count_mismatch")
    if not rings:
        return
    start, end = rings[0][0], rings[-1][1]
    real = [(p,i) for p,i in zip(atoms,order) if i is not None]
    if len(text[:start])>=6 and "[C]" not in text[:start]:
        # s[:start] used to copy the first ring atom to the chain as well.
        # Keep that atom only in the ring. '[Si]' must never become ']'.
        head = [i for p,i in real if p<start]
        if len(head)>1:
            ring, prefix = head[-1],set(head[:-1])
            incoming = [a.GetIdx() for a in mol.GetAtomWithIdx(ring).GetNeighbors() if a.GetIdx() in prefix]
            if len(incoming)==1 and any(mol.GetAtomWithIdx(i).GetAtomicNum() for i in prefix):
                k = _bond(mol, incoming[0], ring)
                cuts.setdefault(k, (stage+"_prefix", set()))
    if len(text[end:])>=6 and "[C]" not in text[end:]:
        tail = {i for p,i in real if p>=end}
        body = {i for p,i in real if p<end}
        links = [(i,a.GetIdx()) for i in tail for a in mol.GetAtomWithIdx(i).GetNeighbors()
                 if a.GetIdx() in body]
        # Several short substituents such as (CO)CO are not one connected
        # chain. Keep them together with the ring instead of dropping both.
        if len(links)==1 and any(mol.GetAtomWithIdx(i).GetAtomicNum() for i in tail):
            k = _bond(mol,*links[0])
            cuts.setdefault(k, (stage+"_suffix", set()))


def _plan(mol):
    text, positions, rings = _layout(mol)
    intervals = _intervals(text, rings)
    cuts, children = {}, {pair:[] for pair in intervals}
    for a,b in list(intervals)[1:]:
        owner = min((pair for pair in intervals if pair[0]<a<b<pair[1]),key=lambda x:x[1]-x[0])
        children[owner].append((a,b))
        members = set(i for p,i in positions.items() if a<p<b)
        links = [(i,j.GetIdx()) for i in members for j in mol.GetAtomWithIdx(i).GetNeighbors()
                 if j.GetIdx() not in members]
        if len(links)!=1:
            raise ValueError("ambiguous_bracket_boundary")
        child,parent = links[0]
        caps = {parent}
        if re.match(r"-?C(?=[1-9%])",text[a+1:b]):  # link_c
            caps.add(child)
        cuts[_bond(mol,child,parent)] = (intervals[a,b],caps)
    for a,b in intervals:
        # Use the old (C) replacement only for branch length and ordering.
        # The substituted atom has no index in the source molecule.
        cursor = a + int(a>0)
        pieces, order = [],[]
        for l,r in sorted(children[a,b])+[(b+int(a==0),None)]:
            pieces.append(text[cursor:l])
            order.extend(i for p,i in positions.items() if cursor<=p<l)
            if r is not None:
                pieces.append("(C)")
                order.append(None)
                cursor = r+1
        candidate = re.sub(r"\[[^]]+\]|-",lambda m: "" if m[0]=="-" else m[0],"".join(pieces)).lstrip("=")
        if re.match(r"C(?=[1-9%])",candidate):
            candidate = "C"+candidate
            order.insert(0,None)
        _ends(mol, candidate, order, cuts, "raw")
    return text,tuple(sorted(intervals)),cuts


def _render(mol, cuts):
    n = mol.GetNumAtoms()
    ids = sorted(cuts)
    parts = (Chem.FragmentOnBonds(mol,ids,addDummies=True,dummyLabels=[(0,0)]*len(ids))
             if ids else Chem.Mol(mol))
    for i in range(n):
        parts.GetAtomWithIdx(i).SetIntProp("_pursSource",i)
    # A virtual C on the stereochemical side of a boundary prevents an
    # explicitly drawn [H]/C= from masquerading as a mapped parent atom.
    # bratch_amend removed (C) in detached chains. Remove only placeholders,
    # never a real methyl. Double bonds require an unsaturated carbon cap.
    stereo_links = set()
    for bond in mol.GetBonds():
        if bond.GetStereo()!=Chem.BondStereo.STEREONONE:
            for endpoint,ref in zip((bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()),bond.GetStereoAtoms()):
                stereo_links.add((endpoint,mol.GetBondBetweenAtoms(endpoint,ref).GetIdx()))
    for group in Chem.GetMolFrags(parts):
        has_ring = any(i<n and mol.GetAtomWithIdx(i).IsInRing() for i in group)
        for i in group:
            if i<n:
                continue
            cap = parts.GetAtomWithIdx(i)
            src = cap.GetNeighbors()[0].GetIdx()
            k = ids[(i-n)//2]
            as_c = ((src,k) in stereo_links or (src in cuts[k][1] and has_ring) or
                    mol.GetBondWithIdx(k).GetBondType()!=Chem.BondType.SINGLE)
            cap.SetAtomicNum(6 if as_c else 1)
            cap.SetNoImplicit(not as_c)
    Chem.SanitizeMol(parts)
    parts = Chem.RemoveHs(parts)
    result = []
    for frag in Chem.GetMolFrags(parts,asMols=True,sanitizeFrags=True):
        key = Chem.MolToSmiles(frag,isomericSmiles=True)
        order = ast.literal_eval(frag.GetProp("_smilesAtomOutputOrder"))
        mapping = tuple(a.GetIntProp("_pursSource") if a.HasProp("_pursSource") else None
                        for a in (frag.GetAtomWithIdx(i) for i in order))
        group = tuple(sorted(i for i in mapping if i is not None))
        if not group:
            raise ValueError("empty_real_unit")
        result.append((group,key,mapping))
    return sorted(result)


def decompose(smiles: str) -> UnitGraph:
    if not isinstance(smiles,str) or not smiles.strip():
        raise ValueError("missing_smiles")
    with rdBase.BlockLogs():
        params = Chem.SmilesParserParams()
        params.parseName = False
        parent = Chem.MolFromSmiles(smiles.strip(),params)
        if parent is None or not parent.GetNumAtoms():
            raise ValueError("rdkit_parse_failed")
        canonical = Chem.MolToSmiles(parent,isomericSmiles=True)
        mol = Chem.MolFromSmiles(canonical)
    if mol is None:
        raise ValueError("canonical_roundtrip_failed")
    if len(Chem.GetMolFrags(mol))!=1:
        raise ValueError("disconnected_input_requires_explicit_component_policy")
    if not any(a.GetAtomicNum() for a in mol.GetAtoms()):
        raise ValueError("no_real_atoms")
    if any(a.GetAtomicNum()==0 and a.GetDegree()!=1 for a in mol.GetAtoms()):
        raise ValueError("attachment_point_must_be_terminal")
    text,intervals,cuts = _plan(mol)
    rows = _render(mol,cuts)
    first = len(cuts)
    # Like 0.1.0, check the ends a second time after canonicalization.
    for group,key,mapping in rows:
        if any(mol.GetAtomWithIdx(i).IsInRing() for i in group):
            _ends(mol,key.replace("/","").replace("\\",""),mapping,cuts,"canonical")
    if len(cuts)!=first:
        rows = _render(mol,cuts)
    groups,keys,mappings = map(tuple,zip(*rows))
    if sorted(i for g in groups for i in g)!=list(range(mol.GetNumAtoms())):
        raise ValueError("atom_partition_failed")
    internal = 0
    for group,key,mapping in rows:
        unit = Chem.MolFromSmiles(key)
        if unit is None or unit.GetNumAtoms()!=len(mapping):
            raise ValueError("unreadable_unit: "+key)
        for atom,origin in zip(unit.GetAtoms(),mapping):
            if origin is None:
                if atom.GetAtomicNum()!=6 or atom.GetDegree()!=1 or atom.GetFormalCharge():
                    raise ValueError("invalid_carbon_cap")
                continue
            old = mol.GetAtomWithIdx(origin)
            if (old.GetAtomicNum(),old.GetIsotope(),old.GetFormalCharge())!=(
                    atom.GetAtomicNum(),atom.GetIsotope(),atom.GetFormalCharge()):
                raise ValueError("changed_element_or_charge")
        for bond in unit.GetBonds():
            x,y = mapping[bond.GetBeginAtomIdx()],mapping[bond.GetEndAtomIdx()]
            if x is None or y is None:
                continue
            src = mol.GetBondBetweenAtoms(x,y)
            if src is None or src.GetBondType()!=bond.GetBondType():
                raise ValueError("internal_bond_mismatch")
            internal += 1
    labels = {a:i for i,g in enumerate(groups) for a in g}
    edges = []
    for k,(rule,_) in cuts.items():
        bond = mol.GetBondWithIdx(k)
        a,b = bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()
        i,j = labels[a],labels[b]
        if i==j:
            raise ValueError("cut_did_not_separate_units")
        edges.append((i,j,a,b,rule) if i<j else (j,i,b,a,rule))
    if len(edges)!=len(groups)-1 or internal+len(edges)!=mol.GetNumBonds():
        raise ValueError("bond_partition_failed")
    edges.sort()
    return UnitGraph(mol,keys,groups,tuple(e[:4] for e in edges),mappings,
                     tuple(e[4] for e in edges),canonical,text,intervals)
