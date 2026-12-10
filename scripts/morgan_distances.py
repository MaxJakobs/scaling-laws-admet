#!/usr/bin/env python
"""Similarity of each held-out compound to the nearest compound of the training pool (figures 2 and 3).

Usage: python -I scripts/morgan_distances.py <results_dir>
Distance = 1 - Tanimoto similarity (Morgan radius 2, 2048 bits) to the nearest compound of training_pool.parquet
(any endpoint). Writes <results_dir>/distances.parquet (columns smiles, morgan).
"""
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
R = sys.argv[1]
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
fp = lambda smiles: [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]  # noqa: E731
ref = fp(pd.read_parquet(f"{R}/training_pool.parquet").smiles_std)
q = pd.read_parquet(f"{R}/heldout_compounds.parquet").smiles_std.drop_duplicates().tolist()
print(f"{len(q)} held-out compounds against {len(ref)} training compounds", flush=True)
d = np.array([1 - max(DataStructs.BulkTanimotoSimilarity(f, ref)) for f in fp(q)])
pd.DataFrame({"smiles": q, "morgan": d}).to_parquet(f"{R}/distances.parquet", index=False)
print("median similarity", round(float(np.median(1 - d)), 3), "| wrote", f"{R}/distances.parquet")
