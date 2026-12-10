#!/bin/bash
# Recreate figures 1-3 of the post from the results of its model runs in results/. Writes PNG and CSV files into results/.
# Figure 2 reads the CSV that figure 1 writes, so the order matters.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-python}"
"$PY" -I scripts/fig1_scaling_by_endpoint.py results
"$PY" -I scripts/fig2_rate_vs_similarity.py results
"$PY" -I scripts/fig3_data_needed.py results
