#!/usr/bin/env python
"""List EVERY molecule that appears in ANY downloaded OpenADMET file.

Usage:  python -I collect_openadmet_molecules.py <data/openadmet> <out.csv>

"All OpenADMET datasets are test data" is enforced on the molecule level: a structure that
occurs anywhere in an OpenADMET release -- labelled endpoint tables, single-concentration
screens, blinded challenge sets, the pKa set, MS profiling lists -- may not appear in train,
for any endpoint. Matching is on the connectivity block of the InChIKey (ik14), so
stereoisomers, racemates and salt forms of a test compound are removed as well.
"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd

from chem import standardize_many

RAW, OUT = sys.argv[1], sys.argv[2]
SMILES_COLS = ("smiles", "cxsmiles", "standardized_smiles", "cxsmiles (cdd compatible)")
rec = []
for path in sorted(glob.glob(f"{RAW}/*/*")):
    ext = os.path.splitext(path)[1].lower()
    if ext not in (".csv", ".tsv", ".parquet"):
        continue
    if ext == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, sep="\t" if ext == ".tsv" else ",", dtype=str, low_memory=False)
    cols = [c for c in df.columns if c.lower() in SMILES_COLS]
    rel = os.path.relpath(path, RAW)
    if not cols:
        print(f"  (no structure column) {rel}")
        continue
    for c in cols:
        u = df[c].dropna().astype(str).unique()
        rec.append(pd.DataFrame({"smiles_orig": u, "file": rel}))
        print(f"  {len(u):6d} unique structures  {rel} [{c}]")

allm = pd.concat(rec, ignore_index=True)
uniq = allm["smiles_orig"].drop_duplicates().tolist()
std = pd.DataFrame(standardize_many(uniq))
std["smiles_orig"] = uniq
# For the purge list a structure only needs an InChIKey; molecules rejected for size / elements
# by the curation filter still get a key when RDKit can parse them.
from rdkit import Chem  # noqa: E402

def loose_ik14(smi):
    try:
        m = Chem.MolFromSmiles(smi)
        return Chem.MolToInchiKey(m)[:14] if m is not None else None
    except Exception:
        return None

miss = std["ik14"].isna()
std.loc[miss, "ik14"] = [loose_ik14(s) for s in std.loc[miss, "smiles_orig"]]
allm = allm.merge(std[["smiles_orig", "ik14", "inchikey", "smiles_std", "ok", "reason"]], on="smiles_orig", how="left")
allm["dataset"] = allm["file"].str.split("/").str[0]
out = (allm.dropna(subset=["ik14"]).groupby("ik14")
       .agg(inchikey=("inchikey", "first"), smiles_std=("smiles_std", "first"),
            datasets=("dataset", lambda s: ";".join(sorted(set(s)))), n_files=("file", "nunique"))
       .reset_index())
out.to_csv(OUT, index=False)
print(f"\nunparseable structures: {int(allm['ik14'].isna().sum())}")
print(f"unique OpenADMET molecules (ik14): {len(out)}  ->  {OUT}")
print(allm.dropna(subset=['ik14']).groupby('dataset')['ik14'].nunique().to_string())
