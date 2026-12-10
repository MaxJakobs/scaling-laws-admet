#!/usr/bin/env python
"""Turn every OpenADMET release that carries a usable scalar ADMET label into a TEST set.

Usage:  python -I build_test_sets.py <data/openadmet> <out_dir>

Every OpenADMET molecule is test data here -- including the rows OpenADMET itself released
as challenge "train" splits. The original split is preserved in `orig_split`.

Output (long format, one row per molecule x endpoint x test_set):
  endpoint, test_set, mol_id, orig_split, smiles_std, inchikey, ik14,
  relation      '=' exact | '<' / '>' censored (only ExpansionRx raw has these)
  value, unit   in the canonical endpoint unit (see endpoints.py)
  y             modelling target: log10(value) for ratio-scale endpoints, value otherwise
  usable        default evaluation subset: exact, structure OK, y defined, inside the
                assay's tested range, QC pass
  flags         why a row is not `usable`, or caveats on rows that are
  value_native, unit_native, y_se, y_log10p1 (official challenge transform, native units)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from rdkit import Chem

from chem import standardize_many
from endpoints import ENDPOINTS, ORDER

RAW, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
rows = []


def add(endpoint, test_set, mol_id, smiles, value_native, unit_native, value, relation="=",
        orig_split="", y_se=np.nan, flags=()):
    rows.append(dict(endpoint=endpoint, test_set=test_set, mol_id=mol_id, smiles_orig=smiles,
                     value_native=value_native, unit_native=unit_native, value=value,
                     relation=relation, orig_split=orig_split, y_se=y_se,
                     flags=[f for f in flags if f]))


# --------------------------------------------------------------------------------------
# 1. ExpansionRx (Expansion Therapeutics lead-optimisation data; 9 challenge endpoints + RLM)
#    Read from the RAW release so censored values keep their modifier; the '=' subset is
#    verified below to be identical to the "ML-ready" train+test files.
# --------------------------------------------------------------------------------------
# CLint is released scaled to body weight (mL/min/kg). The provider does not publish the
# scaling factors. The censoring limits '< 8.6' (human) and '< 38.0' (mouse) equal
# 9.6 uL/min/mg x 45 mg protein/g liver x {20, 88} g liver/kg, i.e. the common CRO convention
# (45 mg/g; liver weight 20 / 88 / 40 g/kg for human / mouse / rat). A second protocol with
# other limits is mixed in, so the back-conversion below is APPROXIMATE (flagged).
SF = {"hlm_clint": 45 * 20 / 1000.0, "mlm_clint": 45 * 88 / 1000.0, "rlm_clint": 45 * 40 / 1000.0}
EXP = {
    "LogD": ("logd", "log units"),
    "KSOL": ("ksol", "uM"),
    "HLM CLint": ("hlm_clint", "mL/min/kg"),
    "MLM CLint": ("mlm_clint", "mL/min/kg"),
    "RLM CLint": ("rlm_clint", "mL/min/kg"),
    "Caco-2 Permeability Papp A>B": ("caco2_papp_ab", "1e-6 cm/s"),
    "Caco-2 Permeability Efflux": ("caco2_efflux", "ratio"),
    "MPPB": ("mppb_fu", "% unbound"),
    "MBPB": ("mbpb_fu", "% unbound"),
    "MGMB": ("mgmb_fu", "% unbound"),
}
ex_raw = pd.read_csv(f"{RAW}/expansionrx/expansion_data_raw.csv", dtype=str)
ex_tr = pd.read_csv(f"{RAW}/expansionrx/expansion_data_train.csv")
ex_te = pd.read_csv(f"{RAW}/expansionrx/expansion_data_test.csv")
split = {**{n: "train" for n in ex_tr["Molecule Name"]}, **{n: "test" for n in ex_te["Molecule Name"]}}
ml_ready = pd.concat([ex_tr, ex_te]).set_index("Molecule Name")
n_checked = 0
for col, (ep, unit) in EXP.items():
    s = ex_raw[["Molecule Name", "SMILES", col]].dropna(subset=[col])
    for name, smi, txt in s.itertuples(index=False):
        txt = txt.strip()
        rel = txt[0] if txt[0] in "<>" else "="
        v = float(txt.lstrip("<>= "))
        if rel == "=" and col in ml_ready.columns and name in ml_ready.index:
            assert np.isclose(ml_ready.at[name, col], v), (name, col)   # raw '=' == ML-ready
            n_checked += 1
        fl = []
        if ep in SF:
            val = v / SF[ep]
            fl.append("unit_converted_approx")
        else:
            val = v
        add(ep, "expansionrx", name, smi, v, unit, val, rel, split.get(name, "raw_only"), flags=fl)
print(f"ExpansionRx: {n_checked} exact raw values verified identical to the ML-ready files")

# --------------------------------------------------------------------------------------
# 2. ASAP Discovery x Polaris x OpenADMET antiviral ADMET (Bienta assays)
# --------------------------------------------------------------------------------------
ASAP = {"LogD": ("logd", "log units"), "KSOL": ("ksol", "uM"), "HLM": ("hlm_clint", "uL/min/mg"),
        "MLM": ("mlm_clint", "uL/min/mg"), "MDR1-MDCKII": ("mdr1_mdck_papp_ab", "1e-6 cm/s")}
asap = pd.read_csv(f"{RAW}/asap_polaris/ADMET.csv")


def plain_smiles_from_cxsmiles(cx):
    """ASAP structures are CXSMILES with enhanced-stereo groups. A plain SMILES cannot carry
    them, so:  '&' (AND) group on ONE centre = racemate      -> centre made undefined
               '&' group on several centres = racemic, relative config known -> kept as drawn
               'o' (OR) group = single stereoisomer, configuration unknown    -> kept as drawn
    The last two are flagged because the drawn configuration is partly arbitrary."""
    mol = Chem.MolFromSmiles(cx)
    if mol is None:
        return cx.split(" |")[0], []
    fl = []
    for sg in mol.GetStereoGroups():
        atoms = list(sg.GetAtoms())
        if sg.GetGroupType() == Chem.StereoGroupType.STEREO_AND:
            if len(atoms) == 1:
                atoms[0].SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
                fl.append("racemate_stereo_removed")
            else:
                fl.append("racemic_relative_stereo_as_drawn")
        elif sg.GetGroupType() == Chem.StereoGroupType.STEREO_OR:
            fl.append("single_isomer_unknown_config_as_drawn")
    return Chem.MolToSmiles(mol), fl
for col, (ep, unit) in ASAP.items():
    for name, cx, v, st in asap[["Molecule Name", "CXSMILES", col, "Set"]].dropna(subset=[col]).itertuples(index=False):
        smi, fl = plain_smiles_from_cxsmiles(cx)
        add(ep, "asap_polaris", name, smi, v, unit, v, "=", st.lower(), flags=fl)
        rows[-1]["cxsmiles_orig"] = cx

# --------------------------------------------------------------------------------------
# 3. OpenADMET PXR induction challenge (Octant reporter assay): pEC50
#    Curves are run to ~50 uM; a fitted pEC50 below the top dose is an extrapolation.
# --------------------------------------------------------------------------------------
DEFAULT_FLOOR = -np.log10(4.95049505e-05)          # top dose shared by the Octant assays
top = {}
for f in ("pxr-challenge_DRC_plot_data_TRAIN.parquet", "pxr-challenge_DRC_plot_data_TEST_UNBLINDED.parquet"):
    d = pd.read_parquet(f"{RAW}/pxr_challenge/{f}")
    for name, conc in zip(d["Molecule Name"], d["concentration_m"]):
        top[name] = max(top.get(name, 0.0), float(np.max(conc)))
pxr = pd.concat([
    pd.read_csv(f"{RAW}/pxr_challenge/pxr-challenge_TRAIN.csv").assign(orig_split="train"),
    pd.read_csv(f"{RAW}/pxr_challenge/pxr-challenge_TEST_PHASE_1_UNBLINDED.csv").assign(orig_split="test_phase1"),
    pd.read_csv(f"{RAW}/pxr_challenge/pxr-challenge_TEST_PHASE_2_UNBLINDED.csv").assign(orig_split="test_phase2"),
], ignore_index=True)
for name, smi, v, se, sp in pxr[["Molecule Name", "SMILES", "pEC50", "pEC50_std.error (-log10(molarity))", "orig_split"]].itertuples(index=False):
    floor = -np.log10(top[name]) if name in top else DEFAULT_FLOOR
    add("pxr_pec50", "openadmet_pxr", name, smi, v, "-log10(M)", v, "=", sp, se,
        flags=["below_tested_range" if v < floor - 1e-6 else ""])

# --------------------------------------------------------------------------------------
# 4. OpenADMET CYP inhibition challenge (Octant): direct-inhibition pIC50, 4 isoforms
# --------------------------------------------------------------------------------------
cyp = pd.concat([
    pd.read_csv(f"{RAW}/cyp_challenge/cyp-challenge-TRAIN_inhibition.csv").assign(orig_split="train"),
    pd.read_csv(f"{RAW}/cyp_challenge/cyp-challenge-TEST-UNBLINDED_inhibition.csv").assign(orig_split="test"),
], ignore_index=True)
for iso in ("CYP1A2", "CYP2C9", "CYP2D6", "CYP3A4"):
    c = f"{iso}_pIC50_direct_inhibition"
    for name, smi, v, se, sp in cyp[["Molecule_Name", "SMILES", c, c + "_std", "orig_split"]].dropna(subset=[c]).itertuples(index=False):
        add(f"{iso.lower()}_pic50", "openadmet_cyp", name, smi, v, "-log10(M)", v, "=", sp, se,
            flags=["below_tested_range" if v < DEFAULT_FLOOR - 1e-6 else ""])

# --------------------------------------------------------------------------------------
# 5. Octant CYP3A4 inhibition (blog release). 30-min active-enzyme pre-incubation, so the
#    IC50 mixes reversible and time-dependent inhibition: kept as its OWN test set.
# --------------------------------------------------------------------------------------
oc = pd.read_csv(f"{RAW}/octant_cyp_blog/inhibition.tsv", sep="\t").dropna(subset=["CYP3A4_pIC50"])
for r in oc.itertuples(index=False):
    fl = ["preincubation_assay"]
    if r.drc_qc_status != "PASS":
        fl.append("drc_qc_fail")
    if r.plate_qc_status != "PASS":
        fl.append("plate_qc_fail")
    if r.rollover_status == "YES":
        fl.append("rollover")
    if r.activity_status != "YES":
        fl.append("inactive_fit")
    if r.CYP3A4_pIC50 < DEFAULT_FLOOR - 1e-6:
        fl.append("below_tested_range")
    add("cyp3a4_pic50", "octant_cyp3a4_preinc", r.ocnt_batch, r.standardized_smiles, r.CYP3A4_pIC50,
        "-log10(M)", r.CYP3A4_pIC50, "=", "", r.CYP3A4_pIC50_se, flags=fl)

# --------------------------------------------------------------------------------------
# 6. OpenADMET AhR induction (Octant reporter assay): pEC50 from the dose-response tier
# --------------------------------------------------------------------------------------
ahr = pd.read_csv(f"{RAW}/ahr_induction/ahr_drc.csv")
for r in ahr[["OCNT_ID", "SMILES", "pEC50", "pEC50_std.error (-log10(molarity))", "activity_status", "pEC50_below_tested_range"]].itertuples(index=False):
    fl = ["below_tested_range" if r[5] else "", "inactive_fit" if r[4] != "yes" else ""]
    add("ahr_pec50", "openadmet_ahr", r[0], r[1], r[2], "-log10(M)", r[2], "=", "", r[3], flags=fl)

# --------------------------------------------------------------------------------------
# Standardise structures, derive y / usable
# --------------------------------------------------------------------------------------
df = pd.DataFrame(rows)
std = pd.DataFrame(standardize_many(df["smiles_orig"].tolist()))
df = pd.concat([df, std[["smiles_std", "inchikey", "ik14", "mw", "n_heavy"]]], axis=1)
df["unit"] = df["endpoint"].map(lambda e: ENDPOINTS[e]["unit"])
is_log = df["endpoint"].map(lambda e: ENDPOINTS[e]["log"]).to_numpy()

for i, (ok, reason, sflags) in enumerate(zip(std["ok"], std["reason"], std["flags"])):
    if not ok:
        df.at[i, "flags"].append(f"structure_{reason}")
    elif sflags:
        df.at[i, "flags"].extend(sflags.split(";"))

val = df["value"].to_numpy(float)
df["y"] = np.where(is_log, np.where(val > 0, np.log10(np.where(val > 0, val, 1.0)), np.nan), val)
nat = df["value_native"].to_numpy(float)
df["y_log10p1"] = np.where(is_log, np.log10(np.clip(nat, 0, None) + 1), np.nan)
for i in np.flatnonzero(is_log & (val <= 0)):
    df.at[i, "flags"].append("zero_value")
for i in np.flatnonzero(df["relation"].to_numpy() != "="):
    df.at[i, "flags"].append("censored")

BLOCK = ("censored", "zero_value", "below_tested_range", "drc_qc_fail", "plate_qc_fail", "rollover",
         "inactive_fit", "structure_")
df["usable"] = [not any(f.startswith(BLOCK) for f in fl) for fl in df["flags"]]

# Same structure under several IDs inside one test set (separated enantiomers drawn alike, re-registered
# batches). They are distinct official benchmark rows, so they stay usable -- but are flagged.
df["_k"] = df["endpoint"] + "|" + df["test_set"] + "|" + df["inchikey"].fillna("")
dup = df["usable"] & df.duplicated("_k", keep=False) & df["inchikey"].notna()
for i in np.flatnonzero(dup.to_numpy()):
    df.at[i, "flags"].append("shares_structure_with_other_row")
df["qc_flags"] = df["flags"].map(lambda fl: ";".join(dict.fromkeys(fl)))

cols = ["endpoint", "test_set", "mol_id", "orig_split", "smiles_std", "inchikey", "ik14", "relation", "value",
        "unit", "y", "usable", "qc_flags", "value_native", "unit_native", "y_se", "y_log10p1", "mw", "n_heavy",
        "smiles_orig", "cxsmiles_orig"]
df["_o"] = df["endpoint"].map(ORDER.index)
df = df.sort_values(["_o", "test_set", "mol_id"], kind="stable")[cols].reset_index(drop=True)
df.to_parquet(f"{OUT}/test_all.parquet", index=False)
for ep, g in df.groupby("endpoint", sort=False):
    g.to_csv(f"{OUT}/{ep}.csv", index=False)

# every OpenADMET molecule (incl. releases without a usable label) -> used to purge train
mols = df.dropna(subset=["ik14"])[["ik14", "inchikey", "smiles_std", "test_set"]].drop_duplicates()
mols.to_csv(f"{OUT}/_test_molecules_with_labels.csv", index=False)

pd.set_option("display.width", 220)
summ = df.groupby(["endpoint", "test_set"], sort=False).agg(
    rows=("value", "size"), usable=("usable", "sum"),
    censored=("qc_flags", lambda s: s.str.contains("censored").sum()),
    zero=("qc_flags", lambda s: s.str.contains("zero_value").sum()),
    below_range=("qc_flags", lambda s: s.str.contains("below_tested_range").sum()),
    qc_or_inactive=("qc_flags", lambda s: s.str.contains("qc_fail|rollover|inactive_fit").sum()),
    bad_struct=("qc_flags", lambda s: s.str.contains(r"(?:^|;)structure_").sum()),
    dup=("qc_flags", lambda s: s.str.contains("shares_structure").sum()),
    salt=("qc_flags", lambda s: s.str.contains("salt_or").sum()),
).reset_index()
print(summ.to_string(index=False))
print("\nunique test molecules (ik14):", df["ik14"].nunique(), "| rows:", len(df), "| usable:", int(df["usable"].sum()))
print("structure failures:\n", df[df["qc_flags"].str.contains(r"(?:^|;)structure_")][["test_set", "mol_id", "smiles_orig", "qc_flags"]].drop_duplicates("mol_id").to_string(index=False))
print("salts stripped:\n", df[df["qc_flags"].str.contains("salt_or")][["test_set", "mol_id", "smiles_orig", "smiles_std"]].drop_duplicates("mol_id").to_string(index=False))
