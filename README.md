# Figures for "Why the lab will never go away: scaling laws for drug discovery"

This repository recreates figures 1-3 of the post from the saved results of the model runs. It does not train
anything.

## Run

```
python -m venv .venv && .venv/bin/pip install -r requirements.txt
PY=.venv/bin/python ./make_figures.sh
```

Takes under a minute. The figures and their numbers are written into `results/`:

| File | Figure |
|---|---|
| `fig1_scaling_by_endpoint.png`, `.csv` | 1. Ranking error against training-set size, per endpoint and test set |
| `fig2_rate_vs_similarity.png`, `fig2_bins.csv` | 2. How fast the error falls with more data, against similarity to the training data |
| `fig3_data_needed.png`, `.csv` | 3. How much data it would take to rank compounds well |

## What is in `results/`

The output of the model runs (multitask Chemprop on 52,052 curated ChEMBL 37 compounds first published before
2023; nine training-set sizes from 250 compounds to the full pool; three seeds):

- `runs_shard_q*.csv`: one row per run, endpoint and test set (Spearman, root-mean-square error, ...).
- `preds_held/mt__all__n<size>__s<seed>.parquet`: predictions for the held-out compounds, rows in the order of
  `heldout_compounds.parquet`.
- `heldout_compounds.parquet`: the held-out compounds and their measured values: ChEMBL compounds first published in
  2023 or later, a random 10% of the earlier ChEMBL compounds, and the Biogen ADME set.
- `distances.parquet`: Tanimoto distance (Morgan fingerprints, radius 2, 2048 bits) from each held-out compound to its
  nearest training compound.
- `heldout_similarity.csv`: median similarity of each test set to the training data, per endpoint.

## How the numbers are computed

- **Ranking error**: 1 - Spearman rank correlation (0 = perfect ranking, 1 = no better than random order).
- **Change per 10x data**: slope of log(ranking error) against log(training compounds), fitted per seed from 2,000
  compounds to the full pool, averaged over seeds.
- **Figure 3**: held-out compounds with similarity above 0.5 to the training data: straight line of
  log(1 - Spearman) against log(training compounds) from 2,000 compounds on, extrapolated to Spearman 0.8 and 0.9.
  Read the result as an order of magnitude.

## Data sources

- ChEMBL 37, EMBL-EBI (CC BY-SA 3.0): https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/
- OpenADMET datasets on Hugging Face (licences in each dataset's README): https://huggingface.co/openadmet
- Biogen ADME data, Fang et al. 2023: https://github.com/molecularinformatics/Computational-ADME
