# Scaling laws for ADMET prediction on public data

Code and results behind the deepmirror post *Why the lab will never go away: scaling laws for drug discovery*.

One multitask Chemprop model is trained on curated ChEMBL 37 data for 13 ADMET endpoints, at nine training-set sizes
from 250 to 52,052 compounds, three seeds each. How well it ranks compounds is measured on compounds it has never seen:

| Test set | What it is |
|---|---|
| ChEMBL, random | 10% of ChEMBL compounds first published before 2023, held out at random |
| ChEMBL 2023+ | every ChEMBL compound first published in 2023 or later |
| Biogen | the Biogen ADME release (Fang et al., *J. Chem. Inf. Model.* 2023): HLM, RLM, solubility |
| ExpansionRx, ASAP, OpenADMET CYP set, Octant | OpenADMET releases (Hugging Face) |

Every compound of every test set is removed from the training data (OpenADMET and Biogen by structure without
stereochemistry).

## Two ways to use this repository

**1. Recreate the figures from the post's results** (under a minute, no training):

```bash
python -m venv .venv && .venv/bin/pip install -r requirements-figures.txt
PY=.venv/bin/python ./make_figures.sh
```

The figures and their numbers are written into `results/`, next to the results of the model runs the post used.

**2. Rerun everything from public data**: download, curate, train, plot.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt     # Python 3.12
./reproduce.sh                                                         # writes into rerun/
```

| Step | What it does | Time |
|---|---|---|
| `download` | OpenADMET (pinned commits), Biogen (checksum checked), ChEMBL 37 SQLite (about 5 GB, 30 GB unpacked) | depends on connection |
| `data` | OpenADMET test sets; ChEMBL extraction and curation; Biogen conversion | about an hour on a laptop |
| `tables` | training pool (52,052 compounds) and held-out sets | a minute |
| `train` | 27 Chemprop models (9 sizes x 3 seeds) | about an hour on one NVIDIA GPU; many hours on CPU |
| `figures` | similarity to the training data, figures 1-3 | about 10 minutes |

Steps can be run on their own with `STEPS`, e.g. `STEPS="download data tables" ./reproduce.sh` (no training).
`PY=/path/to/python` chooses the interpreter. The held-out ChEMBL compounds are fixed in `data/heldout_chembl.csv`
(InChIKey, set), so every run tests on the same compounds.

On a Linux machine with an NVIDIA GPU, after the `data` and `tables` steps, training can run as several workers
sharing one queue (the post used a rented GPU; about $0.15):

```bash
OUT=rerun scripts/run_multitask_pod.sh 2 1      # 3 workers; 24 GB of memory is enough
```

## Figures

| Figure | Script | Shows |
|---|---|---|
| 1 | `scripts/fig1_scaling_by_endpoint.py` | ranking error against training-set size, one panel per endpoint, one line per test set |
| 2 | `scripts/fig2_rate_vs_similarity.py` | how fast the ranking error falls with more data, against similarity to the training data |
| 3 | `scripts/fig3_data_needed.py` | Spearman against training-set size, extrapolated to 0.8 and 0.9 |

## How the numbers are computed

- **Ranking error**: 1 - Spearman rank correlation between predicted and measured values (0 = perfect ranking,
  1 = no better than random order).
- **Change per 10x data**: slope of log(ranking error) against log(training compounds), fitted per seed from 2,000
  compounds to the full pool, averaged over seeds.
- **Similarity**: Tanimoto similarity (Morgan fingerprints, radius 2, 2048 bits) to the nearest training compound.
- **Figure 3**: held-out compounds with similarity above 0.5: straight line of log(1 - Spearman) against
  log(training compounds) from 2,000 compounds on, extrapolated to Spearman 0.8 and 0.9. Read the result as an order
  of magnitude.

The figure scripts can also show the error instead of the ranking error (`--metric error`: root-mean-square error
divided by the error of predicting the training-set mean).

## What is in `results/`

The output of the model runs the post used:

- `runs_shard_q*.csv`: one row per run, endpoint and test set (Spearman, root-mean-square error, ...).
- `preds_held/mt__all__n<size>__s<seed>.parquet`: predictions for the held-out compounds, rows in the order of
  `heldout_compounds.parquet`.
- `heldout_compounds.parquet`: the held-out ChEMBL and Biogen compounds and their measured values.
- `distances.parquet`: Tanimoto distance from each held-out compound to its nearest training compound.
- `heldout_similarity.csv`: median similarity of each test set to the training data, per endpoint.

## Layout

```
make_figures.sh            figures 1-3 from results/
reproduce.sh               all steps from public data
data/heldout_chembl.csv    the held-out ChEMBL compounds
results/                   results of the post's model runs
scripts/
  download_openadmet.sh, build_test_sets.py, collect_openadmet_molecules.py   OpenADMET test sets
  chembl_extract.py, chembl_curate.py, rules.py, scope_endpoints.py           ChEMBL training data
  build_extra_biogen.py                                                        Biogen test set
  chem.py, endpoints.py                                                        structure standardisation, endpoint list
  run_multitask.py, run_multitask_pod.sh                                       training
  heldout_similarity.py, morgan_distances.py, fig1-3_*.py                     figures
```

`chembl_curate.py` also writes an uncurated version of each training set; it is not used here.

## Licence and data sources

The code is under the MIT licence (`LICENSE`). The data in `data/` and `results/` comes from the sources below and
stays under their licences:

- ChEMBL 37, EMBL-EBI (CC BY-SA 3.0): https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/
- OpenADMET datasets on Hugging Face (licences in each dataset's README): https://huggingface.co/openadmet
- Biogen ADME data, Fang et al. 2023: https://github.com/molecularinformatics/Computational-ADME
