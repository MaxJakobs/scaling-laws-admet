#!/usr/bin/env python
"""Dump the ChEMBL activity records that could possibly feed an endpoint.

Usage:  python -I chembl_extract.py <chembl_NN.db> <out_dir>

Deliberately BROAD and unfiltered -- every decision about what is kept happens later, in
chembl_curate.py, where it is logged. Two candidate pools:

  activities_AP.parquet       every activity in an assay typed 'A' (ADME) or 'P' (physchem)
  activities_targets.parquet  every activity against the human CYP1A2 / 2C9 / 2D6 / 3A4, PXR
                              and AhR single-protein targets (any assay type)
plus
  molecules.parquet           tested form -> ChEMBL parent structure
  assay_params.parquet        structured assay parameters (pH, concentration, ...) where present
  activity_props.parquet      structured per-activity properties where present
"""
import os
import sqlite3
import sys
import time

import pandas as pd

DB, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)

TARGETS = {  # tid -> endpoint family (human single-protein targets)
    12594: "CYP1A2", 12911: "CYP2C9", 11365: "CYP2D6", 17045: "CYP3A4", 11912: "PXR", 10694: "AHR",
}

SELECT = """
SELECT a.activity_id, a.assay_id, a.doc_id, a.record_id, a.molregno,
       a.standard_type, a.standard_relation, a.standard_value, a.standard_units, a.standard_flag,
       a.type AS pub_type, a.relation AS pub_relation, a.value AS pub_value, a.units AS pub_units,
       a.text_value, a.standard_text_value, a.upper_value, a.standard_upper_value,
       a.activity_comment, a.data_validity_comment, a.potential_duplicate, a.pchembl_value, a.action_type,
       s.chembl_id AS assay_chembl_id, s.description AS assay_desc, s.assay_type, s.assay_test_type,
       s.assay_category, s.assay_organism, s.assay_tax_id, s.assay_strain, s.assay_tissue, s.assay_cell_type,
       s.assay_subcellular_fraction, s.tid, s.relationship_type, s.confidence_score, s.src_id,
       s.src_assay_id, s.bao_format, s.variant_id,
       src.src_short_name,
       d.chembl_id AS doc_chembl_id, d.doc_type, d.year, d.journal, d.pubmed_id, d.doi, d.patent_id,
       d.title AS doc_title,
       t.chembl_id AS target_chembl_id, t.pref_name AS target_name, t.target_type, t.organism AS target_organism
FROM assays s
JOIN activities a ON a.assay_id = s.assay_id
LEFT JOIN source src ON src.src_id = s.src_id
LEFT JOIN docs d ON d.doc_id = a.doc_id
LEFT JOIN target_dictionary t ON t.tid = s.tid
WHERE {where}
"""


def dump(name, where):
    t0 = time.time()
    df = pd.read_sql(SELECT.format(where=where), con)
    df.to_parquet(f"{OUT}/{name}.parquet", index=False)
    print(f"{name}: {len(df):,} activities, {df.assay_id.nunique():,} assays, "
          f"{df.molregno.nunique():,} molregnos  ({time.time() - t0:.0f}s)")
    return df


ap = dump("activities_AP", "s.assay_type IN ('A','P')")
tg = dump("activities_targets", f"s.tid IN ({','.join(map(str, TARGETS))})")

con.execute("CREATE TEMP TABLE cand_assay (assay_id INTEGER PRIMARY KEY)")
con.executemany("INSERT OR IGNORE INTO cand_assay VALUES (?)",
                [(int(i),) for i in set(ap.assay_id) | set(tg.assay_id)])
con.execute("CREATE TEMP TABLE cand_mol (molregno INTEGER PRIMARY KEY)")
con.executemany("INSERT OR IGNORE INTO cand_mol VALUES (?)",
                [(int(i),) for i in set(ap.molregno.dropna()) | set(tg.molregno.dropna())])

params = pd.read_sql("""SELECT p.* FROM assay_parameters p JOIN cand_assay c ON c.assay_id = p.assay_id""", con)
params.to_parquet(f"{OUT}/assay_params.parquet", index=False)
print(f"assay_params: {len(params):,} rows for {params.assay_id.nunique():,} assays")

props = pd.read_sql("""SELECT ap.* FROM activity_properties ap JOIN activities a ON a.activity_id = ap.activity_id
                       JOIN cand_assay c ON c.assay_id = a.assay_id""", con)
props.to_parquet(f"{OUT}/activity_props.parquet", index=False)
print(f"activity_props: {len(props):,} rows for {props.activity_id.nunique():,} activities")

mols = pd.read_sql("""
SELECT m.molregno, md.chembl_id AS mol_chembl_id, md.pref_name, md.molecule_type, md.structure_type,
       md.inorganic_flag, md.polymer_flag, md.max_phase, md.natural_product,
       cp.full_mwt AS tested_full_mwt,
       h.parent_molregno, pmd.chembl_id AS parent_chembl_id,
       ps.canonical_smiles AS parent_smiles, ps.standard_inchi_key AS parent_inchikey,
       pp.mw_freebase AS parent_mw_freebase, pp.full_mwt AS parent_full_mwt, pp.heavy_atoms AS parent_heavy_atoms,
       ts.canonical_smiles AS tested_smiles
FROM cand_mol m
JOIN molecule_dictionary md ON md.molregno = m.molregno
LEFT JOIN compound_properties cp ON cp.molregno = m.molregno
LEFT JOIN compound_structures ts ON ts.molregno = m.molregno
LEFT JOIN molecule_hierarchy h ON h.molregno = m.molregno
LEFT JOIN molecule_dictionary pmd ON pmd.molregno = h.parent_molregno
LEFT JOIN compound_structures ps ON ps.molregno = h.parent_molregno
LEFT JOIN compound_properties pp ON pp.molregno = h.parent_molregno
""", con)
mols.to_parquet(f"{OUT}/molecules.parquet", index=False)
print(f"molecules: {len(mols):,} tested forms, {mols.parent_molregno.nunique():,} parents, "
      f"{mols.parent_smiles.isna().sum():,} without a parent structure")
print(pd.read_sql("select name, creation_date from version where name like 'ChEMBL%'", con).to_string(index=False))
