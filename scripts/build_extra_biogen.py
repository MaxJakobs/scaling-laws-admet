#!/usr/bin/env python
"""Training records from the Biogen ADME release (Fang et al., J. Chem. Inf. Model. 2023), which is NOT in ChEMBL.

Usage:  python -I build_extra_biogen.py <biogen_adme.csv> <openadmet_all_molecules.csv> <processed_dir>
Writes  <processed_dir>/train_extra/biogen/<endpoint>.csv  for hlm_clint, rlm_clint and ksol, one row per compound:
  smiles_std, inchikey, ik14, value, unit, y (log10), exact, curated_ok, source

How the columns of the release are mapped
  LOG HLM_CLint / LOG RLM_CLint (mL/min/kg)  ->  hlm_clint / rlm_clint in uL/min/mg microsomal protein.
      The release gives clearance scaled to body weight. The scaling is not stated in the file; it is read off the
      data: the lowest reportable value is 4.74 mL/min/kg in human and 10.66 in rat, i.e. the SAME in-vitro value
      (5.27 uL/min/mg) under the standard factors 45 mg protein/g liver x 20 g liver/kg (human, 0.90) and
      x 45 g liver/kg (rat, 2.025). Those factors are used. On the compounds also measured in ChEMBL assays the
      converted values agree with the curated sets within 0.05 (human) and 0.36 (rat, 10 compounds) log units.
      Values AT the lower limit (31% of HLM, 11% of RLM) are "less than" results: exact = False.
  LOG SOLUBILITY PH 6.8 (ug/mL)  ->  ksol in uM (via molecular weight). pH 6.8 is outside the curated window
      (7.2-7.6), so curated_ok = False: these records enter the uncurated training sets only.
  MDR1-MDCK efflux ratio, human and rat plasma protein binding: no matching OpenADMET test endpoint, not used.

How it is used here: run_multitask.py takes the exact values (not at the assay limit) as the 'biogen' test set and
removes every Biogen compound from the training pool.
Leakage guard: every compound that is an OpenADMET molecule (same connectivity) is removed, as for ChEMBL.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from chem import standardize_many

SRC, OA, P = sys.argv[1], sys.argv[2], sys.argv[3]
SCALE = {"hlm_clint": 0.90, "rlm_clint": 2.025}            # mL/min/kg per uL/min/mg (see above)
COLS = {"hlm_clint": "LOG HLM_CLint (mL/min/kg)", "rlm_clint": "LOG RLM_CLint (mL/min/kg)", "ksol": "LOG SOLUBILITY PH 6.8 (ug/mL)"}
UNIT = {"hlm_clint": "uL/min/mg", "rlm_clint": "uL/min/mg", "ksol": "uM"}

b = pd.read_csv(SRC)
s = pd.DataFrame(standardize_many(b["SMILES"].tolist()))
for c in ("ok", "smiles_std", "inchikey", "ik14", "mw"):
    b[c] = s[c].to_numpy()
oa = set(pd.read_csv(OA).ik14)
out = f"{P}/train_extra/biogen"
os.makedirs(out, exist_ok=True)
print(f"Biogen release: {len(b):,} compounds; structure rejected: {int((~b.ok.astype(bool)).sum())}; OpenADMET molecules (removed): {int(b.ik14.isin(oa).sum())}")
for ep, col in COLS.items():
    d = b[b[col].notna() & b.ok.astype(bool)].copy()
    n_all = len(d)
    d = d[~d.ik14.isin(oa)]
    raw = 10 ** d[col]
    if ep == "ksol":
        d["value"] = raw * 1000.0 / d.mw                                  # ug/mL -> uM
        d["exact"], d["curated_ok"] = True, False
    else:
        d["value"] = raw / SCALE[ep]
        d["exact"] = d[col] > b[col].min() + 1e-6                         # the lower limit of the assay is a "<" result
        d["curated_ok"] = True
    d["y"] = np.log10(d["value"])
    g = (d.groupby("inchikey")
          .agg(smiles_std=("smiles_std", "first"), ik14=("ik14", "first"), value=("value", "median"), y=("y", "mean"),
               exact=("exact", "all"), curated_ok=("curated_ok", "all"))
          .reset_index())
    g["unit"], g["source"] = UNIT[ep], "Biogen ADME release (Fang et al. 2023)"
    g = g[["smiles_std", "inchikey", "ik14", "value", "unit", "y", "exact", "curated_ok", "source"]].sort_values("inchikey")
    g.round({"value": 4, "y": 4}).to_csv(f"{out}/{ep}.csv", index=False)
    print(f"  {ep:10s} {n_all:5,} values -> {len(g):5,} compounds after the leakage guard; exact {int(g.exact.sum()):5,}; "
          f"for the curated sets {int((g.exact & g.curated_ok).sum()):5,}; y range {g.y.min():.2f} .. {g.y.max():.2f} (median {g.y.median():.2f})")
