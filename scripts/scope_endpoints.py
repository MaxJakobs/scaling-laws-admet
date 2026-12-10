#!/usr/bin/env python
"""Keep only the endpoints that have enough training data to be worth modelling.

Usage:  python -I scope_endpoints.py <processed_dir>

Run after build_test_sets.py and chembl_curate.py. An endpoint stays in scope when its CURATED
training set has at least MIN_TRAIN compounds (endpoints.py). The uncurated set contains every
curated compound, so it qualifies as well, and both versions stay comparable on the same endpoints.

Endpoints below the threshold are set aside, not deleted:
  - their per-endpoint files (train curated incl. the censored side table, train uncurated, test)
    move to <processed_dir>/out_of_scope/<same sub-folder>/
  - their rows leave train_all.parquet / test_all.parquet and are kept in
    out_of_scope/<sub-folder>/<same file name>

The step is reversible and idempotent: every run first puts everything back, then applies the
current threshold. The OpenADMET purge list is NOT affected -- molecules of a set-aside endpoint
are still OpenADMET molecules and stay out of train.

Writes <processed_dir>/endpoint_scope.csv (counts and decision for every endpoint).
"""
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd

from endpoints import ENDPOINTS, MIN_TRAIN, ORDER

P = sys.argv[1]
OOS = f"{P}/out_of_scope"
ALL = {"train_curated": "train_all.parquet", "train_uncurated": "train_all.parquet", "test": "test_all.parquet"}
PER_ENDPOINT = {"train_curated": ("{ep}.csv", "{ep}_censored.csv"), "train_uncurated": ("{ep}.csv",), "test": ("{ep}.csv",)}


def in_order(df):
    return df.assign(_o=df["endpoint"].map(ORDER.index)).sort_values("_o", kind="stable").drop(columns="_o").reset_index(drop=True)


# ---- 1. undo a previous run -----------------------------------------------------------------
for sub, allf in ALL.items():
    d = f"{OOS}/{sub}"
    if not os.path.isdir(d):
        continue
    if os.path.exists(f"{d}/{allf}"):
        main, back = pd.read_parquet(f"{P}/{sub}/{allf}"), pd.read_parquet(f"{d}/{allf}")
        back = back[~back["endpoint"].isin(set(main["endpoint"]))]   # main was rebuilt since: already complete
        if len(back):
            in_order(pd.concat([main, back], ignore_index=True)).to_parquet(f"{P}/{sub}/{allf}", index=False)
        os.remove(f"{d}/{allf}")
    for f in os.listdir(d):
        if os.path.exists(f"{P}/{sub}/{f}"):
            os.remove(f"{d}/{f}")                                    # stale copy: a freshly built file exists
        else:
            shutil.move(f"{d}/{f}", f"{P}/{sub}/{f}")
    os.rmdir(d)
if os.path.isdir(OOS) and not os.listdir(OOS):
    os.rmdir(OOS)

# ---- 2. count and decide --------------------------------------------------------------------
full = {sub: pd.read_parquet(f"{P}/{sub}/{allf}") for sub, allf in ALL.items()}
rows = []
for ep in ORDER:
    c = full["train_curated"][full["train_curated"]["endpoint"] == ep]
    u = full["train_uncurated"][full["train_uncurated"]["endpoint"] == ep]
    t = full["test"][full["test"]["endpoint"] == ep]
    cf = f"{P}/train_curated/{ep}_censored.csv"
    rows.append(dict(endpoint=ep, label=ENDPOINTS[ep]["label"], unit=ENDPOINTS[ep]["unit"],
                     n_train_curated=len(c), n_train_curated_tier1=int((c["tier"] == 1).sum()),
                     n_train_uncurated=len(u), n_censored_only=len(pd.read_csv(cf)) if os.path.exists(cf) else 0,
                     n_test_rows=len(t), n_test_usable=int(t["usable"].sum()),
                     test_sets=";".join(sorted(t["test_set"].unique())),
                     min_train=MIN_TRAIN, in_scope=len(c) >= MIN_TRAIN))
scope = pd.DataFrame(rows)
scope.to_csv(f"{P}/endpoint_scope.csv", index=False)
out = set(scope.loc[~scope["in_scope"], "endpoint"])

# ---- 3. set the others aside ----------------------------------------------------------------
if out:
    for sub, allf in ALL.items():
        os.makedirs(f"{OOS}/{sub}", exist_ok=True)
        df = full[sub]
        gone = df["endpoint"].isin(out)
        df[gone].to_parquet(f"{OOS}/{sub}/{allf}", index=False)
        df[~gone].to_parquet(f"{P}/{sub}/{allf}", index=False)
        for ep in sorted(out):
            for pat in PER_ENDPOINT[sub]:
                f = pat.format(ep=ep)
                if os.path.exists(f"{P}/{sub}/{f}"):
                    shutil.move(f"{P}/{sub}/{f}", f"{OOS}/{sub}/{f}")

pd.set_option("display.width", 200)
print(f"minimum curated training compounds per endpoint: {MIN_TRAIN:,}\n")
print(scope[["endpoint", "n_train_curated", "n_train_curated_tier1", "n_train_uncurated", "n_test_usable", "in_scope"]].to_string(index=False))
print(f"\nin scope: {int(scope['in_scope'].sum())} endpoints | set aside in {OOS}: {', '.join(e for e in ORDER if e in out) or 'none'}")
