"""Legacy-bracket PURS recognition, sample trace and PUFp exports."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase

from .smiles import normalize_smiles_text as normalize_smiles
from .units import SCHEME, decompose
from purs.fingerprint.vocabulary import PUFpVocabulary


def parse_smiles_safely(smiles):
    normalized = normalize_smiles(smiles)
    with rdBase.BlockLogs():
        params = Chem.SmilesParserParams()
        params.parseName = False
        mol = Chem.MolFromSmiles(normalized,params)
    if not mol or not mol.GetNumAtoms():
        return None, normalized, "rdkit_parse_failed"
    return mol, normalized, None


def detect_name_column(fieldnames):
    for candidate in ["sample_id","Compound ID","name","Name","No.","No","ID","id"]:
        if candidate in fieldnames:
            return candidate
    raise ValueError("No supported sample identifier; specify --name-column")


def detect_smiles_column(fieldnames):
    candidates = [k for k in ["smiles","SMILES","n(SMILES)","p(SMILES)"] if k in fieldnames]
    if len(candidates) != 1:
        raise ValueError("Expected one SMILES column; specify --smiles-column")
    return candidates[0]


def _records(csv_path,name_column,smiles_column):
    with open(csv_path, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames
        if not fields or any(not c.strip() for c in fields) or len(fields)!=len(set(fields)):
            raise ValueError("Missing or ambiguous CSV headers")
        name_column = name_column or detect_name_column(fields)
        smiles_column = smiles_column or detect_smiles_column(fields)
        if name_column not in fields or smiles_column not in fields or name_column==smiles_column:
            raise ValueError("Missing or conflicting name and SMILES columns")
        rows = []
        for number,r in enumerate(reader,1):
            if None in r or any(v is None for v in r.values()):
                raise ValueError(f"CSV field count mismatch in data row {number}")
            rows.append((r[name_column].strip(),r[smiles_column].strip()))
    reserved = {x for x,_ in rows}
    used = set()
    next_suffix = Counter()
    good, skipped = [], []
    for i,(name,s) in enumerate(rows,1):
        try:
            if not name:
                raise ValueError("missing_name")
            graph = decompose(s)
        except (ValueError,RuntimeError) as exc:
            skipped.append(dict(row_number=i,name=name,smiles=s,normalized_smiles=s,reason=str(exc)))
            continue
        key = name
        if name in used:
            while key in used or key in reserved:
                next_suffix[name] += 1
                key = f"{name}-{next_suffix[name]}"
        used.add(key)
        good.append((i,name,key,s,graph))
    return good,skipped,name_column,smiles_column,len(rows)


def load_input_records(csv_path,name_column=None,smiles_column=None):
    records,skipped,n,s,total = _records(csv_path,name_column,smiles_column)
    return [r[4].canonical_smiles for r in records],[r[2] for r in records],n,s,skipped,total


def build_neighbor_data(smi_list,name_list):
    if len(name_list)!=len(smi_list) or len(name_list)!=len(set(name_list)):
        raise ValueError("Each molecule requires a unique sample ID")
    units, graphs = set(), {}
    for key,s in zip(name_list,smi_list):
        g = decompose(s)
        units.update(g.unit_smiles)
        nodes = {str(i):dict(self=u,left_neighbor={},right_neighbor={}) for i,u in enumerate(g.unit_smiles)}
        for i,j,_,_ in g.edges:
            nodes[str(i)]["right_neighbor"][str(j)] = g.unit_smiles[j]
            nodes[str(j)]["left_neighbor"][str(i)] = g.unit_smiles[i]
        graphs[key] = nodes
    return sorted(units),graphs


def _export(records, dest, vocab, unknown):
    keys = [r[2] for r in records]
    samples = [r[4].unit_smiles for r in records]
    counts, missing = vocab.transform_units(samples, unknown="report")
    unknown_count = sum(sum(d.values()) for d in missing)
    if unknown not in ("error","report"):
        raise ValueError("unknown must be 'error' or 'report'")
    if unknown_count and unknown == "error":
        raise ValueError(f"{unknown_count} unseen units; set unknown='report' for a per-sample record")
    max_nodes = max(map(len,samples))
    width = len(vocab.units)
    pd.DataFrame({"smiles":vocab.units}).to_csv(dest/"ring_total_list.csv")
    pd.DataFrame(counts,index=keys).to_csv(dest/"number.csv")
    pd.DataFrame((counts>0).astype('uint8'),index=keys).to_csv(dest/"one_hot.csv")
    vocab.save(dest/"vocabulary.json")
    traces = []
    indices = []
    adj = np.zeros((len(records),max_nodes,max_nodes),dtype=np.uint8)
    # Stream the large, mostly zero, flattened (unit, node) matrices.
    with (dest/"node_matrix.csv").open("w",newline="",encoding="utf8") as out:
        writer = csv.writer(out)
        writer.writerow(["",*range(width*max_nodes)])
        for row,(row_number,name,key,raw,g) in enumerate(records):
            u = g.unit_smiles
            matrix = np.zeros((width,max_nodes),dtype=np.uint8)
            idx = ["none"]*max_nodes
            for j,unit in enumerate(u):
                code = vocab.index.get(unit)
                if code is not None:
                    matrix[code,j] = 1
                idx[j] = "unknown" if code is None else code
            indices.append(idx)
            writer.writerow([key,*matrix.ravel().tolist()])
            for i,j,_,_ in g.edges:
                adj[row,i,j] = adj[row,j,i] = 1
            cut_bonds = []
            for _,_,a,b in g.edges:
                bond = g.mol.GetBondBetweenAtoms(a,b)
                cut_bonds.append(dict(start=bond.GetBeginAtomIdx(),end=bond.GetEndAtomIdx(),
                                      order=str(bond.GetBondType()),stereo=str(bond.GetStereo()),
                                      stereo_atoms=list(bond.GetStereoAtoms())))
            traces.append(dict(row_number=row_number,source_id=name,sample_id=key,smiles=raw,
                               canonical_smiles=g.canonical_smiles,unit_count=len(u),atom_count=g.mol.GetNumAtoms(),
                               bond_count=g.mol.GetNumBonds(),charge=Chem.GetFormalCharge(g.mol),
                               units=json.dumps(u),atom_groups=json.dumps(g.atom_groups),cuts=json.dumps(g.edges),cut_bonds=json.dumps(cut_bonds),
                               layout_smiles=g.layout_smiles,bracket_intervals=json.dumps(g.intervals),
                               cut_rules=json.dumps(g.cut_rules),key_to_parent=json.dumps(g.key_to_parent),
                               virtual_carbons=sum(m.count(None) for m in g.key_to_parent),
                               unseen_count=sum(missing[row].values()),unseen_units=json.dumps(missing[row])))
    pd.DataFrame(traces).to_csv(dest/"sample_manifest.csv",index=False)
    pd.DataFrame(indices,index=keys).to_csv(dest/"index_data.csv")
    pd.DataFrame(adj.reshape(len(keys),-1),index=keys).to_csv(dest/"adjacent_matrix.csv")
    return dict(unseen_occurrences=unknown_count,unseen_samples=sum(bool(d) for d in missing),
                zero_fingerprint_count=int(np.sum(counts.sum(axis=1)==0)))


def recognize_units(input_csv="OPV_exp_data.csv", name_column=None, smiles_column=None, output_dir=".",
                    strict=False, vocabulary=None, unknown="error"):
    dest = Path(output_dir).expanduser().resolve()
    dest.mkdir(parents=True,exist_ok=True)
    records,skipped,n,s,total = _records(input_csv,name_column,smiles_column)
    skipped_path = dest/"skipped_records.csv"
    pd.DataFrame(skipped,columns=["row_number","name","smiles","normalized_smiles","reason"]).to_csv(skipped_path,index=False)
    summary_path = dest/"run_summary.json"
    summary = dict(input_csv=str(Path(input_csv).resolve()),input_sha256=hashlib.sha256(Path(input_csv).read_bytes()).hexdigest(),
                   scheme=SCHEME,rdkit=rdBase.rdkitVersion,name_column=n,smiles_column=s,total_rows=total,
                   skipped_rows=len(skipped),processed_samples=len(records),strict_mode=bool(strict),
                   renamed_ids=sum(r[1]!=r[2] for r in records),skipped_records_csv=str(skipped_path),
                   recognized_unique_units=len({u for r in records for u in r[4].unit_smiles}))
    try:
        if skipped and strict:
            raise ValueError(f"Strict mode is enabled and {len(skipped)} rows were skipped. See {skipped_path}")
        if not records:
            raise ValueError("No usable molecules. See "+str(skipped_path))
        if vocabulary is None:
            vocab = PUFpVocabulary().fit_units(r[4].unit_smiles for r in records)
        else:
            vocab = vocabulary if isinstance(vocabulary, PUFpVocabulary) else PUFpVocabulary.load(vocabulary)
        summary.update(_export(records,dest,vocab,unknown))
        summary.update(status="completed",vocabulary_size=len(vocab.units),vocabulary_sha256=vocab.digest,
                       vocabulary_mode="fit" if vocabulary is None else "transform")
    except Exception as exc:
        summary.update(status="failed_due_to_skipped_rows" if skipped and strict else "failed",error=str(exc))
        raise
    finally:
        summary_path.write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf8")
    return dict(output_dir=dest,name_column=n,smiles_column=s,sample_count=len(records),
                unit_count=summary["recognized_unique_units"],total_rows=total,skipped_count=len(skipped),
                skipped_records_csv=skipped_path,run_summary_json=summary_path,
                sample_manifest_csv=dest/"sample_manifest.csv",vocabulary_json=dest/"vocabulary.json",
                unseen_samples=summary["unseen_samples"],zero_fingerprint_count=summary["zero_fingerprint_count"])


def main(input_csv="OPV_exp_data.csv", name_column=None, smiles_column=None, output_dir=".", strict=False):
    return recognize_units(input_csv,name_column,smiles_column,output_dir,strict)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv")
    parser.add_argument("--output-dir",required=True)
    parser.add_argument("--smiles-column")
    parser.add_argument("--name-column")
    parser.add_argument("--strict",action="store_true")
    print(recognize_units(**vars(parser.parse_args())))
