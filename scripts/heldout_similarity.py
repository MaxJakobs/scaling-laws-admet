#!/usr/bin/env python
"""How far is each test set from the training pool? Nearest-neighbour similarity per endpoint.

Usage: python -I scripts/heldout_similarity.py <processed_dir> <results_dir>
  <results_dir> holds training_pool.parquet and heldout_compounds*.parquet (run_multitask.py --tables-only, or the
  table the training run wrote).
For every endpoint and test set (chembl_random, chembl_later, and the OpenADMET test compounds: pooled and per
source): for each test compound with a value, the highest Tanimoto similarity (Morgan radius 2, 2048 bits) to
  nn_endpoint   a training-pool compound that has a value for the same endpoint
  nn_any        any training-pool compound (the multitask model sees all of them)
and the median over the test compounds, plus the share below 0.4 (usually a different chemical series).
At most 1,500 test compounds per set are used (a fixed random sample). No model involved.
Writes <results_dir>/heldout_similarity.csv.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from endpoints import ORDER  # noqa: E402

P, R = sys.argv[1], sys.argv[2]
CAP = 1500
pool = pd.read_parquet(f"{R}/training_pool.parquet")
hf = f"{R}/heldout_compounds.parquet" if os.path.exists(f"{R}/heldout_compounds.parquet") else f"{R}/heldout_compounds_local.parquet"
held = pd.read_parquet(hf)
EPS = [e for e in ORDER if e in pool.columns]
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
fp = lambda smiles: [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]      # noqa: E731
pool_fp = fp(pool.smiles_std)                                        # a plain list: numpy would unpack the bit vectors
rng = np.random.RandomState(0)


def nearest(query_smiles, ref):
    q = list(pd.unique(pd.Series(query_smiles).dropna()))
    if len(q) > CAP:
        q = list(rng.choice(q, CAP, replace=False))
    ref = list(ref)
    return np.array([max(DataStructs.BulkTanimotoSimilarity(f, ref)) for f in fp(q)]), len(q)


out = []
for ep in EPS:
    has = pool[ep].notna().to_numpy()
    sets = [(hs, held.smiles_std[(held.held_set == hs) & held[ep].notna()]) for hs in held.held_set.unique()]   # incl. biogen if held out
    t = pd.read_csv(f"{P}/test/{ep}.csv", usecols=["test_set", "smiles_std", "usable"])
    t = t[t.usable & t.smiles_std.notna()]
    sets += [("pooled", t.smiles_std)] + [(ts, g.smiles_std) for ts, g in t.groupby("test_set")]
    for name, smiles in sets:
        if len(smiles) < 20:
            continue
        a, n = nearest(smiles, [pool_fp[i] for i in np.flatnonzero(has)])
        b, _ = nearest(smiles, pool_fp) if name in ("chembl_random", "chembl_later", "pooled") else (np.array([np.nan]), 0)
        out.append(dict(endpoint=ep, test_set=name, compounds=int(pd.Series(smiles).nunique()), used=n, train_with_value=int(has.sum()),
                        nn_endpoint=float(np.median(a)), below04_endpoint=float((a < .4).mean()), nn_any=float(np.median(b)),
                        below04_any=float((b < .4).mean()) if len(b) > 1 else np.nan))
    print(ep, flush=True)
t = pd.DataFrame(out)
t.round(4).to_csv(f"{R}/heldout_similarity.csv", index=False)
pd.set_option("display.width", 220)
pd.set_option("display.max_rows", 200)
print(t.round(3).to_string(index=False))
print("wrote", f"{R}/heldout_similarity.csv")
