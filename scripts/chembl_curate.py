#!/usr/bin/env python
"""Build TWO ChEMBL training sets per endpoint from one and the same candidate pool.

Usage:
  python -I chembl_curate.py <extract_dir> <openadmet_all_molecules.csv> <out_dir> [endpoint ...]

Both versions share
  - the candidate pool (rules.py `candidates`: activity type + obvious matrix / target keyword)
  - the structure key (chem.py) and the canonical unit (endpoints.py)
  - the leakage guards: (a) records deposited by the ASAP programme, which produced one of the
    test sets, are never used; (b) every compound that occurs anywhere in an OpenADMET release
    is removed (connectivity InChIKey, so stereoisomers and salts go too)
so that they differ ONLY in data-quality curation.

UNCURATED  (<out_dir>/train_uncurated) -- ChEMBL taken at face value
  every candidate record with a number and a unit that maps literally onto the canonical unit
  (rules.py `naive`); qualifiers ('<', '>') ignored, no assay reading, no ChEMBL validity flags,
  no plausibility limits, any parseable structure; arithmetic mean of y per compound.

CURATED    (<out_dir>/train_curated)
  each candidate record gets exactly one status: 'accepted', or the FIRST reason, in this fixed
  order, why it is not used:
    1 assay:<reason>             the assay is not this endpoint (species, matrix, pH, direction, ...)
    2 excluded_source:ASAP       leakage guard (a)
    3 chembl_flag:<...>          ChEMBL data_validity_comment / potential_duplicate
    4 no_numeric_value
    5 <endpoint-specific>        e.g. qHTS outcome not 'Active'
    6 unit:<reason>              published unit cannot be mapped without guessing
    7 relation_missing / censored:<rel>   only exact values are averaged
    8 out_of_range               outside the plausibility window (<= 0 for ratio-scale endpoints)
    9 structure:<reason>         no structure, mixture, organometallic, inorganic, too small / large
   10 assay_median_implausible   assay of >=5 compounds whose median is off-scale (unit error)
   11 assay_offset_vs_consensus  whole assay disagrees with all other assays on shared compounds
  accepted records are reduced to one value per compound:
    - re-reported values (same compound, same number) count once
    - median within an assay, then median across all accepted assays (`y`); the median over the
      tier-1 assays alone is kept alongside (`y_tier1`) for strict use
    - compounds without a consensus are DROPPED, not averaged: the majority of a compound's assays
      must lie within max_spread/2 of their median (for two assays: |difference| <= max_spread)
    - leakage guard (b)

Outputs
  train_curated/<endpoint>.csv, train_uncurated/<endpoint>.csv   one row per compound
  train_curated/<endpoint>_censored.csv   optional side table: compounds with ONLY censored but
                                        otherwise clean results, as bounds on y (not in the main set)
  train_curated/train_all.parquet, train_uncurated/train_all.parquet
  train_*/_purged_openadmet_molecules.csv   the compounds leakage guard (b) removed, with the endpoints
                                        they are labelled test molecules for (NOT part of the train set)
  audit/<endpoint>_activities.parquet   every candidate record: curated status, both values
  audit/<endpoint>_assays.csv           every candidate assay: decision, reason, tier, counts
  audit/<endpoint>_removed_compounds.csv  curated compounds dropped for conflict / OpenADMET overlap
  audit/funnel.csv                      step-by-step counts, both versions
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from chem import standardize
from endpoints import ENDPOINTS, ORDER
from rules import RULES

EXTRACT, PURGE, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
WANTED = sys.argv[4:] or ORDER
FULL = len(WANTED) == len(ORDER)
for sub in ("train_curated", "train_uncurated", "audit"):
    os.makedirs(f"{OUT}/{sub}", exist_ok=True)

EXCLUDED_SOURCES = {"ASAP": "excluded_source:ASAP"}
BLANK_RELATION_IS_EXACT = {"ASTRAZENECA"}
OK_MOLECULE_TYPES = {"Small molecule", "Unknown"}
ASSAY_MEDIAN_MIN_N = 5
OFFSET_MIN_SHARED, OFFSET_MAX = 3, 0.75
STRUCT_COLS = ["smiles_std", "inchikey", "ik14", "mw", "n_heavy"]

# ------------------------------------------------------------------------------------------
pools = {"AP": pd.read_parquet(f"{EXTRACT}/activities_AP.parquet"),
         "targets": pd.read_parquet(f"{EXTRACT}/activities_targets.parquet")}
mols = pd.read_parquet(f"{EXTRACT}/molecules.parquet")
mols["smiles_in"] = mols["parent_smiles"].fillna(mols["tested_smiles"])
mols["parent_mw_freebase"] = mols["parent_mw_freebase"].fillna(mols["tested_full_mwt"])
mols["parent_chembl_id"] = mols["parent_chembl_id"].fillna(mols["mol_chembl_id"])
mols = mols[["molregno", "mol_chembl_id", "parent_chembl_id", "molecule_type", "smiles_in", "parent_mw_freebase"]]
purge_tab = pd.read_csv(PURGE)
purge = set(purge_tab["ik14"])
# which endpoints a purged molecule is actually a labelled test row for (lets single-task users
# restore compounds that are test molecules only for OTHER endpoints)
_t = os.path.join(os.path.dirname(PURGE), "test_all.parquet")
test_eps = (pd.read_parquet(_t, columns=["endpoint", "ik14"]).dropna().drop_duplicates()
            .groupby("ik14")["endpoint"].agg(set).to_dict() if os.path.exists(_t) else {})
oa_sets = purge_tab.set_index("ik14")["datasets"].to_dict()

CACHE = f"{OUT}/audit/_structure_cache.parquet"
std_cache = {}
if os.path.exists(CACHE):
    std_cache = {r["smiles_in"]: r for r in pd.read_parquet(CACHE).to_dict("records")}
MISSING = dict(parsed=False, ok=False, reason="no_structure", smiles_std=None, inchikey=None, ik14=None,
               mw=np.nan, n_heavy=np.nan)


def standardize_cached(smiles_series):
    new = [s for s in pd.unique(smiles_series.dropna()) if s not in std_cache]
    for s in new:
        d = standardize(s)
        d["smiles_in"] = s
        std_cache[s] = d
    if new:
        pd.DataFrame(list(std_cache.values())).to_parquet(CACHE, index=False)
    return pd.DataFrame([std_cache.get(s, MISSING) for s in smiles_series], index=smiles_series.index)


def first_reason(status, mask, reason):
    """Assign `reason` where no earlier reason applies."""
    m = np.asarray(mask, dtype=bool) & (status == "")
    status[m] = reason if isinstance(reason, str) else np.asarray(reason, dtype=object)[m]


def alive_counts(status, df):
    m = status == ""
    return int(m.sum()), int(df.loc[m, "assay_id"].nunique())


def leave_one_assay_out_offsets(rec):
    """Per assay: median deviation of its values from the median of all OTHER assays, on shared compounds."""
    cols = ["assay_id", "n_shared", "offset"]
    pa = rec.groupby(["inchikey", "assay_id"], as_index=False)["y"].median()
    pa = pa[pa.groupby("inchikey")["assay_id"].transform("size") >= 2]
    if pa.empty:
        return pd.DataFrame(columns=cols)
    out = []
    for _, g in pa.groupby("inchikey"):
        ys, ids = g["y"].to_numpy(), g["assay_id"].to_numpy()
        for i in range(len(g)):
            out.append((ids[i], ys[i] - np.median(np.delete(ys, i))))
    dev = pd.DataFrame(out, columns=["assay_id", "dev"])
    return dev.groupby("assay_id")["dev"].agg(n_shared="size", offset="median").reset_index()


def joined(s):
    return ";".join(sorted(set(s.dropna().astype(str))))


def clean_desc(desc):
    """Lower-case; drop PubChem's '[Related pubchem assays: ...]' tail, which names OTHER assays
    (counterscreens, primary screens) and must not drive the decision for this one."""
    return re.sub(r"\[related pubchem assays.*$", "", (desc or "").lower()).strip()


def censored_side_table(df, spec, is_log, exact_keys, bad_assays):
    """Clean but censored records ('<', '>') as per-compound bounds on y, for compounds that have no
    exact curated value. Never mixed into the main table; for censored-regression / weak labels."""
    v = df["value"].to_numpy(float)
    m = (df["status"].str.startswith("censored:") & df["parsed"] & df["struct_reason"].eq("")
         & (df["molecule_type"].isna() | df["molecule_type"].isin(OK_MOLECULE_TYPES))
         & ~df["assay_id"].isin(bad_assays)).to_numpy(dtype=bool)
    m = m & np.isfinite(v) & (v >= spec["lo"]) & (v <= spec["hi"])
    c = df[m].copy()
    cols = ["inchikey", "smiles_std", "ik14", "bound", "y_lower", "y_upper", "n_records", "tier"]
    if c.empty:
        return pd.DataFrame(columns=cols)
    # does the canonical value fall when the published number rises (pIC50, % bound -> % unbound)?
    probe = c.copy()
    probe["standard_value"] = probe["standard_value"] * 0.999
    falls = np.asarray(spec["convert"](probe)[0], dtype=float) > c["value"].to_numpy(float)
    y = np.log10(c["value"].to_numpy(float)) if is_log else c["value"].to_numpy(float)
    greater = c["relation_used"].isin([">", ">=", ">>"]).to_numpy()
    lower_bound = greater ^ falls                      # True: y > bound, False: y < bound
    c["y_lower"] = np.where(lower_bound, y, np.nan)
    c["y_upper"] = np.where(~lower_bound, y, np.nan)
    c = c[c["relation_used"].isin([">", ">=", ">>", "<", "<=", "<<"])]
    g = (c.groupby("inchikey").agg(smiles_std=("smiles_std", "first"), ik14=("ik14", "first"),
                                   y_lower=("y_lower", "max"), y_upper=("y_upper", "min"),
                                   n_records=("activity_id", "size"), tier=("tier", "min")).reset_index())
    g = g[~g["inchikey"].isin(exact_keys) & ~g["ik14"].isin(purge)]
    g = g[~(g["y_lower"].notna() & g["y_upper"].notna() & (g["y_lower"] > g["y_upper"]))]   # contradictory bounds
    g["bound"] = np.where(g["y_lower"].notna() & g["y_upper"].notna(), "interval", np.where(g["y_lower"].notna(), "y>", "y<"))
    g[["y_lower", "y_upper"]] = g[["y_lower", "y_upper"]].round(4)
    return g[cols]


funnel, train_c, train_u, purged_c, purged_u, summary = [], [], [], [], [], []
for ep in WANTED:
    spec, meta = RULES[ep], ENDPOINTS[ep]
    pool = pools[spec["pool"]]
    df = pool[spec["candidates"](pool)].merge(mols, on="molregno", how="left").reset_index(drop=True)
    is_log = meta["log"]
    Fc = [("candidate records", len(df), df["assay_id"].nunique())]
    Fu = [("candidate records", len(df), df["assay_id"].nunique())]

    excl_src = df["src_short_name"].isin(EXCLUDED_SOURCES).to_numpy()
    has_num = df["standard_value"].notna().to_numpy()

    # ---- structures (one pass, used by both versions) --------------------------------------
    need = has_num
    std = standardize_cached(df.loc[need, "smiles_in"]) if need.any() else pd.DataFrame(columns=list(MISSING))
    for c in STRUCT_COLS:
        df[c] = pd.Series(std[c], index=df.index) if len(std) else None
    df["parsed"] = pd.Series(std["parsed"], index=df.index).fillna(False).astype(bool) if len(std) else False
    df["struct_reason"] = pd.Series(std["reason"], index=df.index).fillna("no_structure") if len(std) else "no_structure"

    # =========================== UNCURATED ==================================================
    vn = np.asarray(spec["naive"](df), dtype=float) if len(df) else np.array([])
    with np.errstate(divide="ignore", invalid="ignore"):
        yn = np.log10(np.where(vn > 0, vn, np.nan)) if is_log else vn
    df["value_naive"], df["y_naive"] = vn, yn
    step = ~excl_src
    Fu.append(("after leakage guard: ASAP deposition", int(step.sum()), int(df.loc[step, "assay_id"].nunique())))
    step = step & has_num & np.isfinite(yn)
    Fu.append(("with a number in a literally mappable unit", int(step.sum()), int(df.loc[step, "assay_id"].nunique())))
    step = step & df["parsed"].to_numpy()
    Fu.append(("with a parseable structure  = records used", int(step.sum()), int(df.loc[step, "assay_id"].nunique())))
    df["in_uncurated"] = step
    U = df[step]
    cens = U["standard_relation"].notna() & U["standard_relation"].ne("=")
    unc = (U.assign(_c=cens.to_numpy()).groupby("inchikey")
            .agg(smiles_std=("smiles_std", "first"), ik14=("ik14", "first"), mw=("mw", "first"),
                 y=("y_naive", "mean"), y_min=("y_naive", "min"), y_max=("y_naive", "max"),
                 n_measurements=("activity_id", "size"), n_assays=("assay_id", "nunique"),
                 n_docs=("doc_chembl_id", "nunique"), frac_censored=("_c", "mean"),
                 sources=("src_short_name", joined), year_min=("year", "min"), year_max=("year", "max"),
                 mol_chembl_ids=("parent_chembl_id", joined)).reset_index())
    Fu.append(("compounds", len(unc), None))
    unc_purged = unc[unc["ik14"].isin(purge)].copy()
    unc = unc[~unc["ik14"].isin(purge)].copy()
    Fu.append(("FINAL compounds (leakage guard: OpenADMET molecules removed)", len(unc), None))

    # =========================== CURATED ====================================================
    keys = df.drop_duplicates(["assay_id", "standard_type"])
    dec = {(r["assay_id"], r["standard_type"]): spec["assay_rule"](clean_desc(r["assay_desc"]), r)
           for r in keys.to_dict("records")}
    d = [dec[k] for k in zip(df["assay_id"], df["standard_type"])]
    df["assay_ok"] = pd.Series([x[0] for x in d], index=df.index, dtype=bool)
    df["assay_note"] = pd.Series([x[1] for x in d], index=df.index, dtype=object)
    df["tier"] = pd.Series([x[2] for x in d], index=df.index, dtype=int)

    status = np.full(len(df), "", dtype=object)
    first_reason(status, ~df["assay_ok"], ("assay:" + df["assay_note"].astype(str)).to_numpy(dtype=object))
    Fc.append(("after assay-level rules", *alive_counts(status, df)))
    first_reason(status, excl_src, df["src_short_name"].map(EXCLUDED_SOURCES).to_numpy(dtype=object))
    Fc.append(("after leakage guard: ASAP deposition", *alive_counts(status, df)))
    dvc = df["data_validity_comment"]
    first_reason(status, dvc.notna() & (dvc != "Manually validated"), ("chembl_flag:" + dvc.fillna("")).to_numpy(dtype=object))
    first_reason(status, df["potential_duplicate"] == 1, "chembl_flag:potential_duplicate")
    first_reason(status, ~has_num, "no_numeric_value")
    if "activity_filter" in spec and len(df):
        why = np.asarray(spec["activity_filter"](df), dtype=object)
        first_reason(status, why != "", why)
    Fc.append(("after ChEMBL flags / missing values / outcome filter", *alive_counts(status, df)))

    value, why = spec["convert"](df) if len(df) else (np.array([]), np.array([], dtype=object))
    df["value"] = value
    why = np.asarray(why, dtype=object)
    first_reason(status, why != "", np.array(["unit:" + w for w in why], dtype=object))
    Fc.append(("after unit conversion", *alive_counts(status, df)))

    # A missing qualifier is NOT assumed to mean '='. The one verifiable exception is the AstraZeneca
    # deposition, which marks every out-of-range result with '<' / '>' and leaves exact results blank.
    rel = df["standard_relation"].fillna("missing")
    rel = rel.mask((rel == "missing") & df["src_short_name"].isin(BLANK_RELATION_IS_EXACT), "=")
    df["relation_used"] = rel
    first_reason(status, rel.eq("missing"), "relation_missing")
    first_reason(status, rel.ne("="), ("censored:" + rel).to_numpy(dtype=object))
    Fc.append(("after dropping censored / unqualified values", *alive_counts(status, df)))

    v = df["value"].to_numpy(float)
    first_reason(status, ~np.isfinite(v) | (v < spec["lo"]) | (v > spec["hi"]), "out_of_range")
    with np.errstate(divide="ignore", invalid="ignore"):
        df["y"] = np.log10(np.where(v > 0, v, np.nan)) if is_log else v
    Fc.append(("after plausibility window", *alive_counts(status, df)))

    sbad = df["struct_reason"].ne("") | ~df["parsed"]
    first_reason(status, sbad, ("structure:" + df["struct_reason"].replace("", "no_structure")).to_numpy(dtype=object))
    mt = df["molecule_type"]
    first_reason(status, mt.notna() & ~mt.isin(OK_MOLECULE_TYPES),
                 ("structure:molecule_type_" + mt.fillna("").str.replace(" ", "_")).to_numpy(dtype=object))
    Fc.append(("after structure checks", *alive_counts(status, df)))

    n_med_flag, badm = 0, []
    if "med_lo" in spec:
        g = df.loc[status == ""].groupby("assay_id")["y"].agg(["size", "median"])
        badm = g[(g["size"] >= ASSAY_MEDIAN_MIN_N) & ((g["median"] < spec["med_lo"]) | (g["median"] > spec["med_hi"]))].index
        n_med_flag = len(badm)
        first_reason(status, df["assay_id"].isin(set(badm)), "assay_median_implausible")
    off = leave_one_assay_out_offsets(df.loc[status == "", ["inchikey", "assay_id", "y"]])
    flagged = off[(off["n_shared"] >= OFFSET_MIN_SHARED) & (off["offset"].abs() > OFFSET_MAX)]
    first_reason(status, df["assay_id"].isin(set(flagged["assay_id"])), "assay_offset_vs_consensus")
    status[status == ""] = "accepted"
    df["status"] = status
    acc = df[df["status"] == "accepted"].copy()
    Fc.append(("after assay-level sanity checks  = accepted exact records", len(acc), acc["assay_id"].nunique()))

    acc["y_r"] = acc["y"].round(3)
    acc = acc.sort_values(["year", "activity_id"], na_position="last").drop_duplicates(["inchikey", "y_r"])
    # one value per (compound, assay), then the median over all accepted assays of the compound
    half = spec["max_spread"] / 2 + 1e-9
    pa = acc.groupby(["inchikey", "assay_id"]).agg(y=("y", "median"), tier=("tier", "min")).reset_index()
    pa["within"] = (pa["y"] - pa.groupby("inchikey")["y"].transform("median")).abs() <= half
    stat = pa.groupby("inchikey").agg(y=("y", "median"), y_min=("y", "min"), y_max=("y", "max"),
                                      n_assays=("y", "size"), agreement=("within", "mean"))
    stat = stat.join(pa[pa["tier"] == 1].groupby("inchikey")["y"].agg(y_tier1="median", n_assays_tier1="size"))
    stat["n_assays_tier1"] = stat["n_assays_tier1"].fillna(0).astype(int)
    info = acc.groupby("inchikey").agg(
        smiles_std=("smiles_std", "first"), ik14=("ik14", "first"), mw=("mw", "first"), tier=("tier", "min"),
        n_measurements=("activity_id", "size"), n_docs=("doc_chembl_id", "nunique"), sources=("src_short_name", joined),
        year_min=("year", "min"), year_max=("year", "max"), mol_chembl_ids=("parent_chembl_id", joined),
        assay_chembl_ids=("assay_chembl_id", joined), doc_chembl_ids=("doc_chembl_id", joined))
    comp = stat.join(info).reset_index()
    comp["spread"] = (comp["y_max"] - comp["y_min"]).round(4)
    Fc.append(("compounds", len(comp), None))
    # A compound is kept when the majority of its independent assays lie within max_spread/2 of their
    # median. For two assays this is exactly |difference| <= max_spread; for a reference drug with 30
    # assays one stray lab no longer removes it, while a compound split between two camps still goes.
    conflict = comp["agreement"] < 0.5
    comp["agreement"] = comp["agreement"].round(3)
    comp["y_tier1"] = comp["y_tier1"].round(4)
    overlap = comp["ik14"].isin(purge)
    comp["removed"] = np.where(conflict, "conflicting_replicates", np.where(overlap, "in_openadmet_release", ""))
    Fc.append(("after dropping conflicting replicates", int((~conflict).sum()), None))
    cur = comp[comp["removed"] == ""].copy()
    cur_purged = comp[comp["removed"] == "in_openadmet_release"].copy()
    Fc.append(("FINAL compounds (leakage guard: OpenADMET molecules removed)", len(cur), None))

    # ---- write -----------------------------------------------------------------------------
    for t in (cur, unc, cur_purged, unc_purged):
        t["endpoint"], t["unit"] = ep, meta["unit"]
        t["value"] = (np.power(10.0, t["y"].astype(float)) if is_log else t["y"].astype(float)).round(5)
        t["y"] = t["y"].astype(float).round(4)
    for t in (unc, unc_purged):
        t["spread"] = (t["y_max"] - t["y_min"]).round(4)
        t["frac_censored"] = t["frac_censored"].round(3)
        t["in_curated"] = t["inchikey"].isin(set(cur["inchikey"]) | set(cur_purged["inchikey"]))
    for t in (cur_purged, unc_purged):
        t["openadmet_releases"] = t["ik14"].map(oa_sets)
        t["labelled_test_endpoints"] = t["ik14"].map(lambda k: ";".join(sorted(test_eps.get(k, []))))
        t["is_test_molecule_for_this_endpoint"] = t["ik14"].map(lambda k: ep in test_eps.get(k, ()))
    ccols = ["endpoint", "smiles_std", "inchikey", "ik14", "value", "unit", "y", "tier", "y_tier1", "n_measurements",
             "n_assays", "n_assays_tier1", "agreement", "n_docs", "spread", "sources", "year_min", "year_max", "mw", "mol_chembl_ids", "assay_chembl_ids",
             "doc_chembl_ids"]
    ucols = ["endpoint", "smiles_std", "inchikey", "ik14", "value", "unit", "y", "n_measurements", "n_assays", "n_docs",
             "spread", "frac_censored", "in_curated", "sources", "year_min", "year_max", "mw", "mol_chembl_ids"]
    extra = ["openadmet_releases", "labelled_test_endpoints", "is_test_molecule_for_this_endpoint"]
    purged_c.append(cur_purged.sort_values("inchikey")[ccols + extra])
    purged_u.append(unc_purged.sort_values("inchikey")[ucols + extra])
    cur = cur.sort_values("inchikey")[ccols]
    unc = unc.sort_values("inchikey")[ucols]
    cur.to_csv(f"{OUT}/train_curated/{ep}.csv", index=False)
    unc.to_csv(f"{OUT}/train_uncurated/{ep}.csv", index=False)
    train_c.append(cur)
    train_u.append(unc)
    comp[comp["removed"] != ""].assign(endpoint=ep).to_csv(f"{OUT}/audit/{ep}_removed_compounds.csv", index=False)
    cens_tab = censored_side_table(df, spec, is_log, set(comp["inchikey"]), set(badm) | set(flagged["assay_id"]))
    cens_tab.insert(0, "endpoint", ep)
    cens_tab.to_csv(f"{OUT}/train_curated/{ep}_censored.csv", index=False)

    keep = ["activity_id", "assay_chembl_id", "doc_chembl_id", "src_short_name", "year", "mol_chembl_id",
            "parent_chembl_id", "standard_type", "standard_relation", "relation_used", "standard_value",
            "standard_units", "pub_units", "activity_comment", "data_validity_comment", "value", "y", "tier", "status",
            "value_naive", "y_naive", "in_uncurated", "smiles_std", "inchikey", "ik14", "assay_desc"]
    df[keep].to_parquet(f"{OUT}/audit/{ep}_activities.parquet", index=False)
    a = (df.assign(accepted=df["status"].eq("accepted"))
           .groupby(["assay_id", "assay_chembl_id", "standard_type"], sort=False)
           .agg(src=("src_short_name", "first"), doc=("doc_chembl_id", "first"), year=("year", "first"),
                assay_ok=("assay_ok", "first"), assay_note=("assay_note", "first"), tier=("tier", "first"),
                n_candidates=("activity_id", "size"), n_accepted=("accepted", "sum"),
                n_in_uncurated=("in_uncurated", "sum"),
                main_status=("status", lambda s: s.value_counts().index[0]), description=("assay_desc", "first"))
           .reset_index().merge(off, on="assay_id", how="left").drop(columns="assay_id")
           .sort_values("n_candidates", ascending=False)) if len(df) else pd.DataFrame()
    a.to_csv(f"{OUT}/audit/{ep}_assays.csv", index=False)

    for ver, F in (("curated", Fc), ("uncurated", Fu)):
        for i, (s, n, na) in enumerate(F):
            funnel.append(dict(endpoint=ep, version=ver, order=i, step=s, n=n, n_assays=na))
    t = cur["tier"].value_counts().to_dict()
    summary.append(dict(endpoint=ep, candidates=len(df), uncurated=len(unc), curated=len(cur),
                        tier1=t.get(1, 0), tier2=t.get(2, 0), curated_censored_only=len(cens_tab)))
    print(f"\n=== {ep}: {meta['label']} [{meta['unit']}]")
    print("  CURATED")
    for s, n, na in Fc:
        print(f"     {s:62s} {n:8,d}" + (f"   ({na:,} assays)" if na is not None else ""))
    print(f"     tier 1: {t.get(1, 0):,}   tier 2: {t.get(2, 0):,}   | dropped compounds: conflict {int(conflict.sum()):,}, "
          f"OpenADMET overlap {int((overlap & ~conflict).sum()):,} | assays dropped: median {n_med_flag}, offset {len(flagged)}")
    top = df.loc[df["status"] != "accepted", "status"].value_counts().head(10)
    print("     top rejection reasons: " + "; ".join(f"{k} {v:,}" for k, v in top.items()))
    print("  UNCURATED")
    for s, n, na in Fu:
        print(f"     {s:62s} {n:8,d}" + (f"   ({na:,} assays)" if na is not None else ""))

suffix = "" if FULL else "_partial"
pd.DataFrame(funnel).to_csv(f"{OUT}/audit/funnel{suffix}.csv", index=False)
if FULL:
    pd.concat(train_c, ignore_index=True).to_parquet(f"{OUT}/train_curated/train_all.parquet", index=False)
    pd.concat(train_u, ignore_index=True).to_parquet(f"{OUT}/train_uncurated/train_all.parquet", index=False)
    pd.concat(purged_c, ignore_index=True).to_csv(f"{OUT}/train_curated/_purged_openadmet_molecules.csv", index=False)
    pd.concat(purged_u, ignore_index=True).to_csv(f"{OUT}/train_uncurated/_purged_openadmet_molecules.csv", index=False)
print("\n" + pd.DataFrame(summary).to_string(index=False))
