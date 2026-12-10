"""Endpoint registry shared by the test-set builder and the ChEMBL curation.

`unit`  canonical unit of the `value` column (identical for train and test rows)
`log`   True  -> ratio-scale quantity; modelling target `y` = log10(value); value must be > 0
        False -> already on a log scale (LogD, pIC50, pEC50); `y` = value
"""

ENDPOINTS = {
    # --- physchem -------------------------------------------------------------------
    "logd":              dict(label="LogD (octanol/buffer, pH 7.4)",              unit="log units",   log=False),
    "ksol":              dict(label="Kinetic solubility, aqueous buffer pH ~7.4", unit="uM",          log=True),
    # --- metabolism -----------------------------------------------------------------
    "hlm_clint":         dict(label="Human liver microsome CLint",                unit="uL/min/mg",   log=True),
    "mlm_clint":         dict(label="Mouse liver microsome CLint",                unit="uL/min/mg",   log=True),
    "rlm_clint":         dict(label="Rat liver microsome CLint",                  unit="uL/min/mg",   log=True),
    # --- permeability / efflux --------------------------------------------------------
    "caco2_papp_ab":     dict(label="Caco-2 Papp A>B",                            unit="1e-6 cm/s",   log=True),
    "caco2_efflux":      dict(label="Caco-2 efflux ratio (B>A / A>B)",            unit="ratio",       log=True),
    "mdr1_mdck_papp_ab": dict(label="MDR1-MDCK Papp A>B",                         unit="1e-6 cm/s",   log=True),
    # --- binding --------------------------------------------------------------------
    "mppb_fu":           dict(label="Mouse plasma protein binding",               unit="% unbound",   log=True),
    "mbpb_fu":           dict(label="Mouse brain homogenate binding",             unit="% unbound",   log=True),
    "mgmb_fu":           dict(label="Mouse muscle homogenate binding",            unit="% unbound",   log=True),
    # --- DDI / nuclear receptors ----------------------------------------------------
    "cyp1a2_pic50":      dict(label="CYP1A2 inhibition pIC50",                    unit="-log10(M)",   log=False),
    "cyp2c9_pic50":      dict(label="CYP2C9 inhibition pIC50",                    unit="-log10(M)",   log=False),
    "cyp2d6_pic50":      dict(label="CYP2D6 inhibition pIC50",                    unit="-log10(M)",   log=False),
    "cyp3a4_pic50":      dict(label="CYP3A4 inhibition pIC50",                    unit="-log10(M)",   log=False),
    "pxr_pec50":         dict(label="PXR activation pEC50",                       unit="-log10(M)",   log=False),
    "ahr_pec50":         dict(label="AhR activation pEC50",                       unit="-log10(M)",   log=False),
}

ORDER = list(ENDPOINTS)

# An endpoint is modelled only when its CURATED ChEMBL training set has at least this many
# compounds. Smaller sets cannot support a scaling curve; scope_endpoints.py sets them aside
# (train and test files move to data/processed/out_of_scope/, nothing is deleted).
MIN_TRAIN = 1000
