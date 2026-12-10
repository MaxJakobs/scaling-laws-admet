#!/bin/bash
# Reproduce the blog post from public data: download, curate, train, plot.
#
# Usage:  ./reproduce.sh [data_dir] [results_dir]        (defaults: data, rerun)
#   results/ holds the results the post used; a new run goes to rerun/ so it does not mix with them
#   (run_multitask.py skips every run already listed in the results folder).
#   Set STEPS to run part of it, e.g. STEPS="data tables" (no training) or STEPS="figures".
#   Steps: download data tables train figures
#
# Training (step "train") runs 27 Chemprop models (9 sizes x 3 seeds). On one NVIDIA GPU this took about an hour
# (about $0.15 of rented GPU time). On a laptop CPU it takes many hours; see README.md for running it on a GPU machine.
set -euo pipefail
cd "$(dirname "$0")"
D="${1:-data}"
R="${2:-rerun}"
STEPS="${STEPS:-download data tables train figures}"
PY="${PY:-python}"
has() { [[ " $STEPS " == *" $1 "* ]]; }
mkdir -p "$D" "$R"

if has download; then
  # OpenADMET test sets, pinned to Hugging Face commits
  bash scripts/download_openadmet.sh "$D/openadmet"
  # Biogen ADME release (Fang et al., J. Chem. Inf. Model. 2023)
  [ -s "$D/biogen_adme.csv" ] || curl -sSfL -o "$D/biogen_adme.csv" \
    https://raw.githubusercontent.com/molecularinformatics/Computational-ADME/main/ADME_public_set_3521.csv
  echo "2cfabc2667740c224487876c33b23124159ef43294e0f9e4d926cb6276c95a3b  $D/biogen_adme.csv" | shasum -a 256 -c
  # ChEMBL 37 (SQLite, about 5 GB download, 30 GB unpacked)
  if [ ! -s "$D/chembl_37/chembl_37.db" ]; then
    curl -sSfL -o "$D/chembl_37_sqlite.tar.gz" https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/chembl_37_sqlite.tar.gz
    mkdir -p "$D/chembl_37"
    tar -xzf "$D/chembl_37_sqlite.tar.gz" -C "$D/chembl_37" --strip-components=2
    rm "$D/chembl_37_sqlite.tar.gz"
  fi
fi

if has data; then
  P="$D/processed"
  "$PY" -I scripts/build_test_sets.py "$D/openadmet" "$P/test"                                 # OpenADMET -> test sets
  "$PY" -I scripts/collect_openadmet_molecules.py "$D/openadmet" "$P/test/_openadmet_all_molecules.csv"
  "$PY" -I scripts/chembl_extract.py "$D/chembl_37/chembl_37.db" "$D/chembl_37/extract"     # broad pull of candidate records
  "$PY" -I scripts/chembl_curate.py "$D/chembl_37/extract" "$P/test/_openadmet_all_molecules.csv" "$P"
  "$PY" -I scripts/scope_endpoints.py "$P"                                                  # endpoints with 1,000+ curated compounds
  "$PY" -I scripts/build_extra_biogen.py "$D/biogen_adme.csv" "$P/test/_openadmet_all_molecules.csv" "$P"
fi

if has tables; then
  "$PY" -I scripts/run_multitask.py "$D/processed" "$R" --tables-only                     # training pool and held-out sets
fi

if has train; then
  "$PY" -I scripts/run_multitask.py "$D/processed" "$R"
fi

if has figures; then
  "$PY" -I scripts/heldout_similarity.py "$D/processed" "$R"
  "$PY" -I scripts/morgan_distances.py "$R"
  "$PY" -I scripts/fig1_scaling_by_endpoint.py "$R"
  "$PY" -I scripts/fig2_rate_vs_similarity.py "$R"
  "$PY" -I scripts/fig3_data_needed.py "$R"
fi
echo "done"
