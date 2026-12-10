"""Endpoint definitions for curating ChEMBL: which activity records can be training data.

Every endpoint has these parts

  candidates(df)        coarse row selection (activity type, target, obvious matrix keyword).
                        The same pool feeds the CURATED and the UNCURATED training sets.
  assay_rule(desc, r)   decision per ASSAY from its free-text description + structured fields:
                        (ok, reason, tier)
  convert(df)           value -> canonical unit (endpoints.py); NaN + reason when the published
                        unit cannot be mapped without guessing
  naive(df)             what a face-value pull would do with the same rows (uncurated set)
  lo, hi                plausibility window for a single value (canonical unit)
  med_lo, med_hi        window for the MEDIAN of an assay (y units); an assay of >=5 compounds
                        outside it is a unit / orientation error, not chemistry
  max_spread            largest disagreement (y units) tolerated between independent assays of
                        one compound

Tiers
  1  the description explicitly confirms every critical dimension of the endpoint
     (species / matrix / pH / direction / method)
  2  nothing contradicts the endpoint, but ONE critical dimension is not stated
     (or the value is a single-pass qHTS curve fit)
Anything else is rejected with a reason. The rules err on the side of rejecting.

All regexes run on the lower-cased description. Short tokens carry word boundaries on purpose:
an unanchored 'ratio' also matches 'concentration'.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------------------
# shared vocabulary
# ----------------------------------------------------------------------------------------
SPECIES = {
    "human": r"\bhumans?\b|homo sapiens|\bhlm\b",
    "mouse": r"\bmouse\b|\bmice\b|\bmurine\b|mus musculus|\bmlm\b",
    "rat": r"\brats?\b|sprague|wistar|rattus|\brlm\b",
    "dog": r"\bdogs?\b|beagle|canine",
    "monkey": r"monkey|cynomolgus|rhesus|macaque|\bcyno\b|marmoset",
    "other": r"guinea[- ]pig|hamster|rabbit|mini-?pig|\bpigs?\b|porcine|bovine|\bcow\b|\bcat\b|feline|"
             r"\bhorse\b|sheep|zebrafish|trout|chicken",
}
ORGANISM = {"human": "Homo sapiens", "mouse": "Mus musculus", "rat": "Rattus norvegicus"}

# wording that says the VALUE itself is computed ("ratio was calculated from peak areas" is not)
CALCULATED = (r"\bcalculated (?:partition|distribution|log ?[dp]|lipophil|solubility|permeab|values?\b|clearance|"
              r"fraction|property|properties)|(?:log ?[dp]|lipophilicity|solubility|permeability)[\w ,()]{0,25} (?:was|were) "
              r"(?:calculated|computed|predicted|estimated)|\bc ?log ?[dp]\b|\balog ?[dp]\b|\bmlog ?[dp]\b|\bxlog ?p|"
              r"computed|predicted|prediction|in silico|acd/?labs|\bacd\b|chemaxon|marvin|pallas|stardrop|qikprop|"
              r"pipeline pilot|\bmoka\b|percepta|admet predictor|volsurf|chemdraw|theoretical|\bqsar\b|"
              r"estimated (?:solubility|log|permeab)|calculated using|calculated for ph|by calculation|not calculated")

# anything that changes the biology of a transport / metabolism assay
MODULATOR = (r"inhibitor|verapamil|elacridar|gf-?120918|cyclosporin|ko-?143|mk-?571|zosuquidar|ly-?335979|"
             r"quinidine|ritonavir|ketoconazole|probenecid|tariquidar|valspodar|psc-?833|vinblastine|"
             r"novobiocin|fumitremorgin|reserpine|digoxin|rifampi|aminobenzotriazole|\babt\b|cobicistat|"
             r"pre-?treated with|\btreated with|pretreatment with|\b(?!pre\b)\w{3,}[- ]treated\b|"
             r"knock[- ]?(?:out|down)|\bsirna\b|\bshrna\b")

A2B = (r"apical(?: side)?[- ]to[- ](?:the )?baso?-?lateral|apical(?: side)?[- ]to[- ](?:the )?basal|"
       r"\bap[- ]to[- ]bl\b|\ba[- ]to[- ]b\b|\ba-b\b|\ba2b\b|\ba>b\b|\ba/b\b|\bap-bl\b|absorptive|"
       r"mucosal[- ]to[- ]serosal")
B2A = (r"baso?-?lateral(?: side)?[- ]to[- ](?:the )?apical|basal(?: side)?[- ]to[- ](?:the )?apical|"
       r"\bbl[- ]to[- ]ap\b|\bb[- ]to[- ]a\b|\bb-a\b|\bb2a\b|\bb>a\b|\bb/a\b|\bbl-ap\b|secretory|"
       r"serosal[- ]to[- ]mucosal")


def has(pattern: str, text: str) -> bool:
    return re.search(pattern, text) is not None


def species_in(text: str) -> set:
    return {k for k, p in SPECIES.items() if has(p, text)}


def species_ok(desc: str, organism, want: str):
    """Species must be the wanted one in the text AND in ChEMBL's curated assay_organism."""
    found = species_in(desc)
    org = organism if isinstance(organism, str) else None
    if found and found != {want}:
        return False, "species:" + "+".join(sorted(found))
    if org not in (None, "Not specified", ORGANISM[want]):
        return False, f"assay_organism:{org}"
    if not found and org != ORGANISM[want]:
        return False, "species_not_stated"
    return True, ""


def ph_values(desc: str) -> list:
    """All pH values mentioned (also the 'logD7.4' / 'pH7.4' spellings)."""
    vals = re.findall(r"\bph\s*(?:=|of|:|at|value)?\s*(\d{1,2}(?:\.\d+)?)", desc)
    vals += re.findall(r"log ?d\s*\(?\s*(\d\.\d)\b", desc)
    out = []
    for v in vals:
        try:
            f = float(v)
        except ValueError:
            continue
        if 0 <= f <= 14:
            out.append(f)
    return sorted(set(out))


def direction(desc: str) -> str:
    a, b = re.search(A2B, desc), re.search(B2A, desc)
    if a and b:
        return "both_a_first" if a.start() < b.start() else "both_b_first"
    if a:
        return "a2b"
    if b:
        return "b2a"
    return "none"


def presence_only_of(desc: str, allowed: str) -> bool:
    """True when every 'presence of <x>' clause names only allowed things."""
    for m in re.finditer(r"presence of ([^,;]*?)(?= by | at | measured| after| incubated| for | and measured|$)", desc):
        if not has(allowed, m.group(1)):
            return False
    return True


# ----------------------------------------------------------------------------------------
# LogD
# ----------------------------------------------------------------------------------------
LOGD_CHROM = (r"chromatograph|chrom ?log ?d|\bchi\b|retention|capacity factor|\biam\b|immobili[sz]ed|"
              r"rp-?tlc|\btlc\b|micellar|\be ?log ?d\b|\bglog ?d|hydrophobicity index|hydrophobicity assay|"
              r"methanol/ammonium|hplc method|uplc method|chrom_log")
# an actual partition experiment was run
LOGD_SHAKE = (r"shake|shaking|shaken|stirring|vortex|potentiometr|ph-?metric|sirius|incubat|equilibrat|"
              r"after \d+(?:\.\d+)? ?(?:hrs?|mins?)\b|microfluidic|miniaturi[sz]ed|partition(?:ing|ed)? between|"
              r"distribution between|liquid-liquid extraction|sonicat")
LOGD_OCT = r"octanol|octan-1-ol|octonol"
LOGD_LC = r"hplc|uplc|uphlc|\blc\b|lc[-/ ]?ms|reversed?[- ]phase|chromatogra"
LOGD_MS = r"lc[-/ ]?ms|ms/ms|mass spectrom"
LOGD_OTHER_SOLVENT = (r"cyclohexane|chloroform|decane|decadiene|heptane|alkane|butanol|liposom|toluene|"
                      r"erythrocyte|olive oil|membrane|dichloromethane|ethyl acetate|\bhexane|plasma|"
                      r"brain|blood|micelle|\bsds\b")


def logd_rule(desc, r):
    if has(CALCULATED, desc):
        return False, "calculated_value", 0
    if has(LOGD_CHROM, desc):
        return False, "chromatographic_method", 0
    if has(LOGD_OTHER_SOLVENT, desc):
        return False, "non_octanol_system", 0
    if has(r"\bdelta\b|difference between|complex(?:es)?\b", desc):
        return False, "not_a_plain_logd", 0
    phs = ph_values(desc)
    if r["standard_type"] == "LogD7.4" and not phs:
        phs = [7.4]
    if len(phs) > 1:
        return False, "multiple_ph", 0
    if phs and not 7.2 <= phs[0] <= 7.6:
        return False, f"ph_{phs[0]:g}", 0
    if has(LOGD_SHAKE, desc):
        method = 1
    elif has(LOGD_LC, desc):
        # "by HPLC analysis" without a partition step cannot be told apart from a retention-time
        # logD (different scale). Octanol + mass-spec quantification is a partition experiment in
        # all but name, so it is kept one tier down.
        if has(LOGD_OCT, desc) and has(LOGD_MS, desc):
            method = 2
        else:
            return False, "hplc_only_method_ambiguous", 0
    else:
        method = 2
    if not phs:
        if method == 1:
            return True, "ph_not_stated", 2
        return False, "ph_and_method_not_stated", 0
    return True, "" if method == 1 else "method_not_stated", method


def logd_convert(df):
    v = df["standard_value"].to_numpy(float)
    ok = df["standard_units"].isna().to_numpy() | (df["standard_units"] == "pH7.4").to_numpy()
    return np.where(ok, v, np.nan), np.where(ok, "", "unexpected_unit")


# ----------------------------------------------------------------------------------------
# Kinetic solubility (aqueous buffer, pH ~7.4)
# ----------------------------------------------------------------------------------------
SOL_KINETIC = (r"kinetic|nephelometr|turbidimetr|turbidity|light[- ]scatter|\bclnd\b|chemilumin\w* nitrogen|"
               r"dmso stock|from dmso|dmso ?/ ?(?:pbs|phosphate)|multi-?screen|precipitation|high[- ]throughput")
SOL_THERMO_STRONG = r"thermodynamic|equilibrium|solid|crystal|powder|intrinsic|lyophili|\blysa\b|amorphous"
SOL_THERMO_WEAK = r"shake[- ]?flask|saturation|saturated"
SOL_BAD_MEDIUM = (r"fassif|fessif|fasssif|\bsgf\b|\bsif\b|simulated|gastric|intestinal fluid|\bbile|\bhbss\b|hank|"
                  r"culture medium|growth medium|assay medium|cell medium|\bmedia\b|rpmi|dmem|\bmem\b|serum|plasma|"
                  r"\bfbs\b|\bfcs\b|cyclodextrin|captisol|\btween|\bpeg\b|peg-?\d|polyethylene|cremophor|solutol|"
                  r"kolliphor|ethanol|methanol|propylene|glycerol|acetonitrile|octanol|\boil\b|lipid|formulat|vehicle|"
                  r"dextrose|glucose|(?<!tris-)(?<!tris )(?<!tris\.)(?<!tris/)\bhcl\b|hydrochloric|\bnaoh\b|citrate|acetate|krebs|ringer|"
                  r"in dmso\b(?! ?/ ?(?:pbs|phosphate))|100% dmso|\d\d ?% dmso|dimethyl sulfoxide|chloroform|dichloromethane|\bdmf\b|\bthf\b|"
                  r"surfactant|\bsds\b|micell|liposom|albumin|\bbsa\b|\bhsa\b|ionic liquid|supercritical|"
                  r"prodrug|conversion|stability|degradation|pampa|permeab")
SOL_PBS = r"\bd?pbs\b|phosphate[- ]buffer(?:ed)? saline"


def ksol_rule(desc, r):
    if has(CALCULATED, desc):
        return False, "calculated_value", 0
    if has(SOL_BAD_MEDIUM, desc):
        return False, "medium_not_plain_aqueous_buffer", 0
    if has(r"\bsaline\b", desc) and not has(SOL_PBS, desc):
        return False, "medium_not_plain_aqueous_buffer", 0
    if has(r"\bratio\b|\bfold\b|increase|improvement|relative to|compared to", desc):
        return False, "not_an_absolute_solubility", 0
    kinetic = has(SOL_KINETIC, desc)
    if has(SOL_THERMO_STRONG, desc) or (has(SOL_THERMO_WEAK, desc) and not kinetic):
        return False, "thermodynamic_solubility", 0
    phs = ph_values(desc)
    if len(phs) > 1:
        return False, "multiple_ph", 0
    if phs and not 7.2 <= phs[0] <= 7.6:
        return False, f"ph_{phs[0]:g}", 0
    ph_ok = bool(phs) or has(SOL_PBS, desc)
    if ph_ok:
        return (True, "", 1) if kinetic else (True, "kinetic_vs_thermodynamic_not_stated", 2)
    if has(r"\bwater\b", desc) and "buffer" not in desc:
        return False, "unbuffered_water", 0
    if kinetic:
        return True, "ph_not_stated", 2
    return False, "ph_and_method_not_stated", 0


def ksol_convert(df):
    v = df["standard_value"].to_numpy(float)
    u = df["standard_units"].fillna("").to_numpy()
    mw = df["parent_mw_freebase"].to_numpy(float)
    out = np.full(len(df), np.nan)
    why = np.full(len(df), "unit_not_convertible", dtype=object)
    m = u == "nM"
    out[m], why[m] = v[m] / 1000.0, ""
    m = (u == "ug.mL-1") & np.isfinite(mw) & (mw > 0)
    out[m], why[m] = v[m] / mw[m] * 1000.0, ""
    return out, why


# ----------------------------------------------------------------------------------------
# Liver-microsome intrinsic clearance (per mg microsomal protein)
# ----------------------------------------------------------------------------------------
# ChEMBL maps both "uL/min/mg" and "mL/min/g" onto mL.min-1.g-1. The second spelling is used in
# the literature for per-gram-LIVER values (median ~4 vs ~40 for true per-mg-protein data), and
# "mL/min/mg" entries come out 1000x too high. Only published units that are unambiguously
# per mg protein are accepted.
CL_PER_MG_PROTEIN = {"microL/min/mg", "uL/min/mg", "uL/min.mg", "ul min-1 mg-1", "ul/min/mg",
                     "uL/min/mg protein", "uL/mg/min"}
MIC_NOT_LIVER = r"intestin|kidney|renal|\blung|brain|\bgut\b|jejun|duoden|ileum|colon|skin|nasal|placent"
MIC_NOT_MICROSOME = (r"hepatocyte|\bs9\b|s-9|cytosol|recombinant|supersome|bactosome|\bcdna\b|"
                     r"\bcyp ?\d|\bugt ?\d|\bfmo ?\d|\bp450 \d|mitochondri|homogenate|plasma|blood|serum")
MIC_NOT_CLINT = (r"scaled|predicted|hepatic clearance|\bclh\b|extraction ratio|in vivo|blood flow|well[- ]stirred|"
                 r"total clearance|systemic|renal clearance|biliary|\bmg/kg\b|\bdosed?\b|\bpo\b|\biv\b|"
                 r"formation of|metabolite formation|adduct|hydroxylat|demethylat|dealkylat|glucuronid|"
                 r"per gram|per g of|per kg|liver weight|body weight|half[- ]life|\bt1/2\b|remaining|"
                 r"\bkm\b|\bvmax\b|\bratio\b|\bfold\b|relative to")
MIC_UNBOUND = r"unbound|\bfree\b|\bfu\b|binding[- ]corrected|corrected for"
MIC_NO_NADPH = (r"absence of nadph|without nadph|minus nadph|no nadph|nadph[- ]free|absence of cofactor|"
                r"without cofactor|non-?nadph|-nadph|lacking nadph|nadph-independent|absence of nadp")
MIC_OTHER_COFACTOR = (r"udpga|\bugt\b|alamethicin|\bgsh\b|glutathione|\bpaps\b|\bnadh\b|phase 2|phase ii|"
                      r"phase 1 and 2|pmsf|bnpp|bis-?p-?nitrophenyl|\bbsa\b|albumin|brij")
MIC_COFACTOR_OK = r"nadph|nadp\b|nadp\+|cofactor|mgcl|magnesium|glucose-6-phosphate|\bg6p|regenerating|generating"


def make_clint_rule(want):
    def rule(desc, r):
        if "microsom" not in desc:
            return False, "not_microsomes", 0
        if has(MIC_NOT_LIVER, desc) or (isinstance(r["assay_tissue"], str) and r["assay_tissue"] != "Liver"):
            return False, "not_liver_microsomes", 0
        if has(MIC_NOT_MICROSOME, desc):
            return False, "other_enzyme_system_or_matrix", 0
        if has(MIC_NO_NADPH, desc):
            return False, "no_nadph_control", 0
        if has(MIC_UNBOUND, desc):
            return False, "unbound_clint", 0
        if has(MIC_OTHER_COFACTOR, desc):
            return False, "non_standard_cofactor", 0
        if has(MODULATOR, desc):
            return False, "inhibitor_or_pretreatment", 0
        if not presence_only_of(desc, MIC_COFACTOR_OK):
            return False, "presence_of_other_agent", 0
        if has(MIC_NOT_CLINT, desc):
            return False, "not_clint_per_mg_protein", 0
        ok, why = species_ok(desc, r["assay_organism"], want)
        if not ok:
            return False, why, 0
        if has(r"intrinsic|\bcl ?int\b", desc):
            return True, "", 1
        # activity type CL + per-mg-protein unit, but the text only says "clearance" / "stability"
        return True, "not_called_intrinsic_clearance", 2
    return rule


def clint_convert(df):
    v = df["standard_value"].to_numpy(float)
    st = df["standard_type"].to_numpy()
    su = df["standard_units"].fillna("").to_numpy()
    pu = df["pub_units"].fillna("").to_numpy()
    desc = df["assay_desc"].fillna("").str.lower()
    out = np.full(len(df), np.nan)
    why = np.array(["unit_basis_ambiguous:" + (p or s or "none") for p, s in zip(pu, su)], dtype=object)
    m = (st == "CL") & (su == "mL.min-1.g-1") & np.isin(pu, list(CL_PER_MG_PROTEIN))
    out[m], why[m] = v[m], ""
    m = (st == "CLH") & np.isin(su, ["uL/min", "uL/mg/min"]) & desc.str.contains(r"per mg|mg of protein|mg protein").to_numpy()
    out[m], why[m] = v[m], ""
    return out, why


# ----------------------------------------------------------------------------------------
# Cell monolayer permeability (Caco-2, MDR1-MDCK) and Caco-2 efflux ratio
# ----------------------------------------------------------------------------------------
PAPP_UNIT = {"10^-6 cm/s": 1.0, "ucm/s": 1.0, "10'-6 cm/s": 1.0, "1E-6 cm/s": 1.0, "10^-6cm/s": 1.0,
             "10'-6cm/s": 1.0, "nm/s": 0.1, "10'-7 cm/s": 0.1, "10^-7 cm/s": 0.1, "10'-7cm/s": 0.1,
             "10'-5 cm/s": 10.0, "10'-5cm/s": 10.0, "10^-5 cm/s": 10.0, "10^-8cm/s": 0.01, "10'-8cm/s": 0.01}
PERM_OTHER_SYSTEM = (r"pampa|llc-?pk|ht-?29|hct-?\d|\bt84\b|calu|16hbe|\bbbb\b|bmec|hcmec|bcec|everted|ussing|in situ|"
                     r"perfusion|artificial membrane|hexadecane|liposom|\bskin\b|cornea|nasal|rat intestin|"
                     r"jejun|ileum|\bsac\b|tissue")
PERM_NOT_PAPP = (r"efflux ratio|\bratio\b|assessed as [\w %]{0,30}?(?:recovery|mass balance|flux|uptake|accumulation|"
                 r"retention|integrity|teer|resistance|damage)|compound recovery|drug recovery|percent(?:age)? recovery|"
                 r"% recovery|\buptake\b|accumulation|transport rate|% ?transport|percent transport|fraction absorbed|"
                 r"low teer|cytotox|viability|toxicity|\bic50\b|inhibition of|\bkm\b|\bvmax\b|permeability of (?:lucifer|mannitol)")
CACO_VARIANT = r"tc-?7|caco-?2/|co-?culture|\bmtx\b|\bbbe\b|transfect|overexpress|expressing|induced|caco-?2-"
ABSENCE_OF_INHIBITOR = (r"(?:in (?:the )?)?absence of [\w\- ]{0,40}?(?:inhibitors?|verapamil|elacridar|gf-?120918|"
                        r"cyclosporin\w*|ko-?143|zosuquidar|ly-?335979|quinidine|ketoconazole)")


def _papp_common(desc):
    desc = re.sub(ABSENCE_OF_INHIBITOR, " ", desc)      # the control arm of a paired experiment
    if has(CALCULATED, desc):
        return "calculated_value"
    if has(PERM_OTHER_SYSTEM, desc):
        return "other_or_mixed_permeability_system"
    if has(PERM_NOT_PAPP, desc):
        return "not_a_papp_value"
    if has(MODULATOR, desc) or "presence of" in desc or "absence of" in desc:
        return "inhibitor_or_modified_condition"
    return ""


def _direction_tier(desc, std_type=""):
    d = "a2b" if std_type == "Papp A to B (mean)" else direction(desc)
    if d == "a2b":
        return True, "", 1
    if d == "none":
        return True, "direction_not_stated", 2
    if d == "b2a":
        return False, "basolateral_to_apical", 0
    return False, "both_directions_in_one_assay", 0


def caco2_papp_rule(desc, r):
    if not has(r"caco-? ?2", desc):
        return False, "not_caco2", 0
    if "mdck" in desc:
        return False, "other_or_mixed_permeability_system", 0
    bad = _papp_common(desc)
    if bad:
        return False, bad, 0
    if has(CACO_VARIANT, desc):
        return False, "caco2_subclone_or_engineered", 0
    return _direction_tier(desc, r["standard_type"])


MDCK_MDR1 = r"mdr-?1|p-?gp\b|p-?glycoprotein|abcb1|multidrug resistance protein 1\b"
MDCK_NOT_MDR1 = (r"knock[- ]?out|\bko\b|wild[- ]type|parental|mdck(?:-?ii|2)?-?le\b|low[- ]efflux|rrck|bcrp|abcg2|"
                 r"\bmrp\d?|oatp|\boct\d|\bmate\d?|pept\d|bacmam|\boat\d|\bnull\b|deficient|mock|vector")
MDCK_CELLTYPES = {"MDCK-MDR1", "MDR1-MDCKII", "MDCKI-MDR1", "MDCKII-MDR1", "MDCK-II-MDR1"}


def mdr1_mdck_papp_rule(desc, r):
    if "mdck" not in desc:
        return False, "not_mdck", 0
    if has(r"caco-? ?2", desc):
        return False, "other_or_mixed_permeability_system", 0
    bad = _papp_common(desc)
    if bad:
        return False, bad, 0
    if has(MDCK_NOT_MDR1, desc):
        return False, "not_mdr1_transfected_mdck", 0
    cell = r["assay_cell_type"] if isinstance(r["assay_cell_type"], str) else ""
    if not (has(MDCK_MDR1, desc) or cell in MDCK_CELLTYPES):
        return False, "mdr1_expression_not_stated", 0
    if has(r"\bpassive\b|intrinsic permeab", desc):
        return False, "passive_permeability_variant", 0
    return _direction_tier(desc, r["standard_type"])


def papp_convert(df):
    v = df["standard_value"].to_numpy(float)
    u = df["standard_units"].fillna("").to_numpy()
    f = np.array([PAPP_UNIT.get(x, np.nan) for x in u])
    out = v * f
    why = np.where(np.isfinite(f), "", "unit_not_convertible:" + pd.Series(u).replace("", "none").to_numpy())
    # a literal "cm/s" is accepted only when the number really is on that scale (< 1e-3 cm/s);
    # entries like "12 cm/s" are 1e-6 cm/s values that lost their exponent -> not guessed.
    m = np.isin(u, ["cm/s", "cm s-1"]) & (v < 1e-3)
    out[m], why[m] = v[m] * 1e6, ""
    return out, why


def caco2_efflux_rule(desc, r):
    if not has(r"caco-? ?2", desc):
        return False, "not_caco2", 0
    if "mdck" in desc or has(PERM_OTHER_SYSTEM, desc):
        return False, "other_or_mixed_permeability_system", 0
    if has(CALCULATED, desc):
        return False, "calculated_value", 0
    desc = re.sub(ABSENCE_OF_INHIBITOR, " ", desc)
    if has(MODULATOR, desc) or "presence of" in desc or "absence of" in desc:
        return False, "inhibitor_or_modified_condition", 0
    if has(CACO_VARIANT, desc):
        return False, "caco2_subclone_or_engineered", 0
    if has(r"net flux|substrate index|uptake|accumulation|\bauc\b|\bic50\b|selectivity|brain|plasma|recovery|"
           r"\bteer\b|absorption ratio|permeability ratio of .* to (?:propranolol|atenolol|metoprolol)", desc):
        return False, "not_an_efflux_ratio", 0
    d = direction(desc)
    if d in ("both_a_first", "a2b"):
        # "A>B over B>A" is the inverse of an efflux ratio (or a curation slip): not guessed
        return False, "ratio_orientation_a2b_over_b2a", 0
    if "efflux" not in desc and d != "both_b_first":
        return False, "not_an_efflux_ratio", 0
    if d == "both_b_first":
        return True, "", 1
    return True, "orientation_not_spelled_out", 2


def ratio_convert(df):
    v = df["standard_value"].to_numpy(float)
    ok = df["standard_units"].isna().to_numpy()
    return np.where(ok, v, np.nan), np.where(ok, "", "unexpected_unit")


# ----------------------------------------------------------------------------------------
# Binding: mouse plasma / brain homogenate / muscle homogenate  ->  % unbound
# ----------------------------------------------------------------------------------------
BIND_IN_VIVO = (r"mg/kg|\bpo\b|\biv\b|\bip\b|\bsc\b|\bdosed?\b|administ|\bauc\b|\bcmax\b|concentration in|"
                r"\blevels?\b|exposure|\bkp\b|kp,uu|partition coefficient|brain[- ]to[- ]plasma|\bratio\b|"
                r"\bic50\b|\bec50\b|potency|\bshift\b|\bfold\b")
BIND_DILUTED = (r"\d+(?:\.\d+)? ?% (?:pooled |cd-?1 |mouse |human |rat |diluted |v/v )*(?:plasma|serum|brain|homogenate)|"
                r"diluted plasma")
PLASMA_NOT = (r"brain|liver|\blung|microsom|hepatocyte|tissue|homogenate|albumin|\bhsa\b|\bbsa\b|\bmsa\b|\bagp\b|"
              r"glycoprotein|lipoprotein|\bserum\b|whole blood|erythrocyte|red blood|\bcsf\b|cerebrospinal|"
              r"tumou?r|melanin|caseum|transil|muscle|\bheart|kidney|adipose|skin|medium|\bfbs\b")
UNBOUND_WORDS = r"unbound|\bfree\b|\bfu\b|non-?bound|not bound"


def _binding_common(desc, r):
    if has(CALCULATED, desc):
        return "calculated_value"
    if has(BIND_IN_VIVO, desc):
        return "in_vivo_or_derived_quantity"
    if has(BIND_DILUTED, desc):
        return "diluted_matrix"
    # (reference compounds such as verapamil are often named in binding protocols: not a modifier here)
    if has(r"presence of|pre-?treated|infected|tumou?r[- ]bearing|knock[- ]?out|transgenic", desc):
        return "modified_matrix_or_animal"
    ok, why = species_ok(desc, r["assay_organism"], "mouse")
    if not ok:
        return why
    return ""


def mppb_rule(desc, r):
    if "plasma" not in desc:
        return False, "not_plasma", 0
    if has(PLASMA_NOT, desc):
        return False, "other_matrix", 0
    bad = _binding_common(desc, r)
    if bad:
        return False, bad, 0
    if not has(r"binding|bound|unbound|\bfree\b|\bfu\b|\bppb\b", desc):
        return False, "no_binding_wording", 0
    return True, "", 1


def make_tissue_binding_rule(tissue_pat, not_pat):
    def rule(desc, r):
        if not has(tissue_pat, desc):
            return False, "not_this_tissue", 0
        if has(not_pat, desc):
            return False, "other_matrix", 0
        if has(r"transil|lipid|membrane vesicle|\bslice|microdialysis|in vivo|\bcsf\b|interstitial|insoluble", desc):
            return False, "not_homogenate_binding", 0
        bad = _binding_common(desc, r)
        if bad:
            return False, bad, 0
        if not has(r"binding|bound|unbound|\bfree\b|\bfu\b", desc):
            return False, "no_binding_wording", 0
        if has(r"homogenate|dialysis", desc):
            return True, "", 1
        return True, "homogenate_method_not_stated", 2
    return rule


mbpb_rule = make_tissue_binding_rule(r"\bbrain", r"plasma|serum|blood|liver|\blung|microsom|muscle|tumou?r|melanin|albumin")
mgmb_rule = make_tissue_binding_rule(r"muscle", r"plasma|serum|blood|liver|\blung|microsom|brain|tumou?r|melanin|albumin|heart|cardiac|smooth")


def binding_convert(df):
    """-> % unbound.

    ChEMBL stores 'PPB'-type results as % BOUND (standard_units '%').
    'Fu'-type results have NO standard unit: a value published in % has been divided by 100 by
    ChEMBL (pub_units '%' -> standard_value is a fraction), a value published without a unit is
    left as it was printed. For the latter the scale is taken from the assay: any value > 1 means
    the paper printed percentages."""
    v = df["standard_value"].to_numpy(float)
    st = df["standard_type"].fillna("").to_numpy()
    su = df["standard_units"].fillna("").to_numpy()
    pu = df["pub_units"].fillna("").to_numpy()
    desc = df["assay_desc"].fillna("").str.lower()
    says_unbound = desc.str.contains(UNBOUND_WORDS).to_numpy()
    says_pct = desc.str.contains(r"percent|%").to_numpy()
    # largest unit-less Fu value of the assay (NOT the assay's % bound rows, which are always > 1)
    is_unitless_fu = pd.Series(np.isin(st, ["Fu", "Free", "fu", "Free fraction", "Unbound"]) & (su == "") & (pu == ""), index=df.index)
    amax = (df["standard_value"].where(is_unitless_fu).groupby(df["assay_id"]).transform("max").to_numpy(float)
            if len(df) else v)

    out = np.full(len(df), np.nan)
    why = np.full(len(df), "unit_not_convertible", dtype=object)
    bound_type = np.isin(st, ["PPB", "Bound", "Binding", "% bound"])
    unbound_type = np.isin(st, ["Fu", "Free", "fu", "Free fraction", "Unbound"])

    m = bound_type & (su == "%") & ~says_unbound                 # % bound
    out[m], why[m] = 100.0 - v[m], ""
    m = (su == "%") & (unbound_type | (bound_type & says_unbound))  # % unbound, stored as %
    out[m], why[m] = v[m], ""
    m = unbound_type & (su == "") & (pu == "%")                  # published %, ChEMBL made it a fraction
    out[m], why[m] = v[m] * 100.0, ""
    unitless = unbound_type & (su == "") & (pu == "")
    m = unitless & ((amax > 1.0) | says_pct)                     # printed as percentages
    out[m], why[m] = v[m], ""
    m = unitless & (amax <= 1.0) & ~says_pct                     # a fraction
    out[m], why[m] = v[m] * 100.0, ""
    return out, why


# ----------------------------------------------------------------------------------------
# CYP inhibition (direct / reversible), PXR and AhR activation
# ----------------------------------------------------------------------------------------
CYP_TDI = (r"time[- ]dependent|\btdi\b|mechanism[- ]based|inactivat|irreversib|ic50 shift|\bshift\b|k ?inact|"
           r"metabolism[- ]dependent|quasi-irreversible")
CYP_NOT_INHIBITION = (r"ratio of ic50|absence of nadph|without nadph|induction|inducer|activation|activator|"
                      r"mrna|expression level|protein level|hepatocyte|heparg|in vivo|substrate activity|"
                      r"binding affinity|spectral|type ii|docking|predicted|in silico|metabolic stability|"
                      r"selectivity (?:ratio|index)|cytotox|viability")
CYP_SYSTEM = r"recombinant|supersome|bactosome|baculo|\bcdna\b|expressed|microsom|\bhlm\b|human liver"
NONHUMAN = r"\brats?\b|\bmouse\b|\bmice\b|\bdogs?\b|monkey|rabbit|cynomolgus|guinea|porcine|bovine|zebrafish"


def make_cyp_rule(isoform):
    def rule(desc, r):
        src = r["src_short_name"]
        if isinstance(r["variant_id"], (int, float)) and not pd.isna(r["variant_id"]):
            return False, "mutant_enzyme", 0
        if isinstance(r["assay_organism"], str) and r["assay_organism"] not in ("Homo sapiens", "Not specified"):
            return False, f"assay_organism:{r['assay_organism']}", 0
        if src == "PUBCHEM_BIOASSAY":
            if "activator" in desc:
                return False, "activator_screen", 0
            if has(r"cytochrome panel assay|inhibitors and substrates", desc):
                return True, "qhts_curve_fit", 2
            return False, "other_pubchem_assay", 0
        if r["standard_type"] != "IC50":
            return False, "not_ic50", 0
        if has(CYP_TDI, desc):
            return False, "time_dependent_inhibition", 0
        for mins in re.findall(r"pre-?incubat\w*(?: with (?:the )?(?:compound|nadph|inhibitor|enzyme))?(?: for| at)? (\d+) ?mins?", desc):
            if int(mins) >= 20:
                return False, "long_preincubation", 0
        if has(CYP_NOT_INHIBITION, desc):
            return False, "not_direct_enzyme_inhibition", 0
        if has(NONHUMAN, desc):
            return False, "non_human_enzyme_source", 0
        if has(CYP_SYSTEM, desc):
            return True, "", 1
        return True, "enzyme_source_not_stated", 2
    return rule


def pxc50_convert(df):
    v = df["standard_value"].to_numpy(float)
    ok = (df["standard_units"] == "nM").to_numpy() & (v > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = 9.0 - np.log10(np.where(ok, v, np.nan))
    return p, np.where(ok, "", "unit_not_convertible")


def pubchem_active_only(df):
    """PubChem qHTS depositions also carry curve-fit potencies for 'inconclusive' / 'inactive'
    outcomes (shallow or partial curves). Only the depositor's 'Active' calls are used."""
    pc = (df["src_short_name"] == "PUBCHEM_BIOASSAY").to_numpy()
    active = df["activity_comment"].fillna("").str.lower().eq("active").to_numpy()
    return np.where(pc & ~active, "qhts_outcome_not_active", "")


# Probe substrates listed with a nanomolar "IC50" against the isoform that metabolises them are a
# recurring transcription artifact (the reference inhibitor's value filed under the substrate's
# name): their true Km / IC50 are micromolar. ik14 keys are filled in lazily from the SMILES.
CYP_PROBES = {
    "3A4": ["Cc1ncc2n1-c1ccc(Cl)cc1C(c1ccccc1F)=NC2",                                   # midazolam
            "C[C@]12CC[C@H]3[C@@H](CCC4=CC(=O)CC[C@@]43C)[C@@H]1CC[C@@H]2O",              # testosterone
            "COC(=O)C1=C(C)NC(C)=C(C(=O)OC)C1c1ccccc1[N+](=O)[O-]"],                      # nifedipine
    "2D6": ["COc1ccc2c(c1)[C@]13CCCC[C@@H]1[C@H](C2)N(C)CC3",                            # dextromethorphan
            "CCc1cccc2cc(C(O)CNC(C)(C)C)oc12"],                                           # bufuralol
    "2C9": ["OC(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl", "CCCCNC(=O)NS(=O)(=O)c1ccc(C)cc1"],         # diclofenac, tolbutamide
    "1A2": ["CCOc1ccc(NC(C)=O)cc1", "Nc1c2c(nc3ccccc13)CCCC2"],                           # phenacetin, tacrine
}
_probe_keys = {}


def make_cyp_activity_filter(isoform):
    def flt(df):
        if isoform not in _probe_keys:
            from chem import standardize
            _probe_keys[isoform] = {standardize(smi)["ik14"] for smi in CYP_PROBES[isoform]}
        why = np.asarray(pubchem_active_only(df), dtype=object)
        v = df["standard_value"].to_numpy(float)
        probe = df["ik14"].isin(_probe_keys[isoform]).to_numpy() & (v < 500.0)          # IC50 < 0.5 uM
        why[(why == "") & probe] = "probe_substrate_artifact"
        return why
    return flt


NR_NOT_AGONIST = (r"antagonis|inverse agonis|inhibition of|inhibitor|binding affinity|competitive binding|displacement|"
                  r"cell[- ]free|tr-?fret|alpha[- ]?screen|coactivator|co-activator|recruitment|scintillation|gst-tagged|his-tagged|"
                  r"proteoly|electrode|western|presence of|cytosolic|affinity on|cross screening|cytotox|viability")
NR_REPORTER = r"reporter|luciferase|\bluc\b|lucia|transactivation|transcriptional|promoter|dpx-?2|hgpxr|beta-lactamase|\bbla\b|\bseap\b"
NR_AGONIST = r"agonis|activation|activator|activity at|induction"


HOST_CELLS = r"african green monkey|monkey kidney|\bcv-?1\b|\bcos-?[17]\b"


def pxr_rule(desc, r):
    if isinstance(r["assay_organism"], str) and r["assay_organism"] not in ("Homo sapiens", "Not specified"):
        return False, f"assay_organism:{r['assay_organism']}", 0
    if has(NR_NOT_AGONIST, desc):
        return False, "not_cell_based_agonist_readout", 0
    if has(NONHUMAN, re.sub(HOST_CELLS, " ", desc)):
        return False, "non_human_receptor_or_cells", 0
    if has(r"hepatocyte|ls180|ls174|mrna|expression of|protein expression|rhodamine|p-gp induction", desc):
        return False, "downstream_induction_not_reporter", 0
    if has(NR_REPORTER, desc):
        return True, "", 1
    if has(NR_AGONIST, desc):
        return True, "assay_format_not_stated", 2
    return False, "not_an_activation_assay", 0


def ahr_rule(desc, r):
    if isinstance(r["assay_organism"], str) and r["assay_organism"] not in ("Homo sapiens", "Not specified"):
        return False, f"assay_organism:{r['assay_organism']}", 0
    if has(NR_NOT_AGONIST, desc):
        return False, "not_cell_based_agonist_readout", 0
    if has(NONHUMAN + r"|yeast|saccharomyces", re.sub(HOST_CELLS, " ", desc)):
        return False, "non_human_receptor_or_cells", 0
    if has(r"translocation|hoechst|imaging", desc):
        return False, "translocation_not_transactivation", 0
    if has(r"counterscreen", desc):
        return False, "counterscreen", 0
    if has(NR_REPORTER, desc):
        return True, "", 1
    if has(r"erod|ethoxyresorufin|cyp1a1", desc):
        return True, "functional_readout_not_reporter", 2
    if has(NR_AGONIST, desc):
        return True, "assay_format_not_stated", 2
    return False, "not_an_activation_assay", 0


# ----------------------------------------------------------------------------------------
# Face-value conversions for the UNCURATED set: trust ChEMBL's standard_value / standard_units,
# no look at published units, descriptions, qualifiers or assay context.
# ----------------------------------------------------------------------------------------
def naive_identity(df):
    return df["standard_value"].to_numpy(float)


def naive_ksol(df):
    return ksol_convert(df)[0]


def naive_clint(df):                      # mL.min-1.g-1 (and CLH in uL/min) read as uL/min/mg, whatever was published
    v = df["standard_value"].to_numpy(float)
    return np.where(df["standard_units"].isin(["mL.min-1.g-1", "uL/min", "uL/mg/min"]).to_numpy(), v, np.nan)


def naive_papp(df):                       # literal unit conversion, including a literal "cm/s"
    v = df["standard_value"].to_numpy(float)
    u = df["standard_units"].fillna("").to_numpy()
    f = np.array([PAPP_UNIT.get(x, 1e6 if x in ("cm/s", "cm s-1") else np.nan) for x in u])
    return v * f


def naive_binding(df):                    # PPB = % bound, Fu = fraction unless > 1
    v = df["standard_value"].to_numpy(float)
    st = df["standard_type"].fillna("").to_numpy()
    bound = np.isin(st, ["PPB", "Bound", "Binding", "% bound"])
    return np.where(bound, 100.0 - v, np.where(v <= 1.0, v * 100.0, v))


def naive_pxc50(df):
    return pxc50_convert(df)[0]


# ----------------------------------------------------------------------------------------
# registry
# ----------------------------------------------------------------------------------------
def _d(df):
    return df["assay_desc"].fillna("").str.lower()


def _perm_types(df):
    return df["standard_type"].isin(["Papp", "permeability", "Permeability", "Papp A to B (mean)"])


def _bind_types(df):
    return df["standard_type"].isin(["PPB", "Fu", "Free", "Bound", "Binding", "fu", "Free fraction", "Unbound", "% bound"])


def _mouse(df):
    return _d(df).str.contains(r"\bmouse\b|\bmice\b|murine") | (df["assay_organism"] == "Mus musculus")


def _clint_candidates(species):
    pat = SPECIES[species]
    return lambda df: (_d(df).str.contains("microsom")
                       & ((df["standard_type"] == "CL")
                          | ((df["standard_type"] == "CLH") & df["standard_units"].isin(["uL/min", "uL/mg/min"])))
                       & (_d(df).str.contains(pat) | (df["assay_organism"] == ORGANISM[species])))


def _cyp_candidates(tid):
    return lambda df: (df["tid"] == tid) & df["standard_type"].isin(["IC50", "AC50", "Potency"])


_CL = dict(pool="AP", convert=clint_convert, naive=naive_clint, lo=0.1, hi=3000.0, med_lo=0.0, med_hi=3.0, max_spread=1.0)
_PX = dict(pool="targets", convert=pxc50_convert, naive=naive_pxc50, activity_filter=pubchem_active_only,
           lo=3.0, hi=9.0, max_spread=1.0)      # sub-nM "IC50s" against CYPs / PXR / AhR are unit slips

RULES = {
    "logd": dict(pool="AP", candidates=lambda df: df["standard_type"].isin(["LogD", "LogD7.4", "logD"]),
                 assay_rule=logd_rule, convert=logd_convert, naive=naive_identity,
                 lo=-4.0, hi=6.5, med_lo=-3.0, med_hi=5.5, max_spread=1.0),
    "ksol": dict(pool="AP", candidates=lambda df: (df["standard_type"] == "Solubility") & df["standard_units"].isin(["nM", "ug.mL-1"]),
                 assay_rule=ksol_rule, convert=ksol_convert, naive=naive_ksol,
                 lo=1e-3, hi=1e4, med_lo=-1.3, med_hi=3.5, max_spread=1.0),
    "hlm_clint": dict(_CL, candidates=_clint_candidates("human"), assay_rule=make_clint_rule("human")),
    "mlm_clint": dict(_CL, candidates=_clint_candidates("mouse"), assay_rule=make_clint_rule("mouse")),
    "rlm_clint": dict(_CL, candidates=_clint_candidates("rat"), assay_rule=make_clint_rule("rat")),
    "caco2_papp_ab": dict(pool="AP", candidates=lambda df: _perm_types(df) & _d(df).str.contains(r"caco-? ?2"),
                          assay_rule=caco2_papp_rule, convert=papp_convert, naive=naive_papp,
                          lo=1e-3, hi=300.0, med_lo=-1.5, med_hi=1.75, max_spread=1.0),
    "caco2_efflux": dict(pool="AP", candidates=lambda df: df["standard_type"].isin(["Ratio", "Efflux ratio", "ER", "Ratio_Papp"]) & _d(df).str.contains(r"caco-? ?2"),
                         assay_rule=caco2_efflux_rule, convert=ratio_convert, naive=naive_identity,
                         lo=0.05, hi=1000.0, med_lo=-0.3, med_hi=2.7, max_spread=1.0),
    "mdr1_mdck_papp_ab": dict(pool="AP", candidates=lambda df: _perm_types(df) & _d(df).str.contains("mdck"),
                              assay_rule=mdr1_mdck_papp_rule, convert=papp_convert, naive=naive_papp,
                              lo=1e-3, hi=300.0, med_lo=-2.0, med_hi=1.75, max_spread=1.0),
    "mppb_fu": dict(pool="AP", candidates=lambda df: _bind_types(df) & _d(df).str.contains("plasma") & _mouse(df),
                    assay_rule=mppb_rule, convert=binding_convert, naive=naive_binding,
                    lo=1e-3, hi=100.0, med_lo=-1.5, med_hi=1.9, max_spread=1.0),
    "mbpb_fu": dict(pool="AP", candidates=lambda df: _bind_types(df) & _d(df).str.contains(r"\bbrain") & _mouse(df),
                    assay_rule=mbpb_rule, convert=binding_convert, naive=naive_binding,
                    lo=1e-3, hi=100.0, med_lo=-1.5, med_hi=1.9, max_spread=1.0),
    "mgmb_fu": dict(pool="AP", candidates=lambda df: _bind_types(df) & _d(df).str.contains("muscle") & _mouse(df),
                    assay_rule=mgmb_rule, convert=binding_convert, naive=naive_binding,
                    lo=1e-3, hi=100.0, med_lo=-1.5, med_hi=1.9, max_spread=1.0),
    "cyp1a2_pic50": dict(_PX, candidates=_cyp_candidates(12594), assay_rule=make_cyp_rule("1A2"),
                         activity_filter=make_cyp_activity_filter("1A2")),
    "cyp2c9_pic50": dict(_PX, candidates=_cyp_candidates(12911), assay_rule=make_cyp_rule("2C9"),
                         activity_filter=make_cyp_activity_filter("2C9")),
    "cyp2d6_pic50": dict(_PX, candidates=_cyp_candidates(11365), assay_rule=make_cyp_rule("2D6"),
                         activity_filter=make_cyp_activity_filter("2D6")),
    "cyp3a4_pic50": dict(_PX, candidates=_cyp_candidates(17045), assay_rule=make_cyp_rule("3A4"),
                         activity_filter=make_cyp_activity_filter("3A4")),
    "pxr_pec50": dict(_PX, candidates=lambda df: (df["tid"] == 11912) & (df["standard_type"] == "EC50"), assay_rule=pxr_rule),
    "ahr_pec50": dict(_PX, candidates=lambda df: (df["tid"] == 10694) & (df["standard_type"] == "EC50"), assay_rule=ahr_rule),
}
