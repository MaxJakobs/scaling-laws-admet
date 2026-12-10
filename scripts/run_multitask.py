#!/usr/bin/env python
"""One multitask Chemprop model for 13 ADMET endpoints: learning curve over curated ChEMBL.

Usage:
  python -I scripts/run_multitask.py <processed_dir> <out_dir> [--seeds 0,1,2] [--sizes 250,...] [--shard i/k]
         [--queue small|big] [--device auto|cpu|cuda] [--threads n] [--tables-only]

Training pool: the curated ChEMBL set of every endpoint (tier 1 + tier 2 assays, mean value per compound), joined per
compound into one table with one column per endpoint and missing values where a compound was not measured. No
OpenADMET compound of any endpoint is in this table (removed in chembl_curate.py).

Held out, never trained or validated on:
  chembl_later   ChEMBL compounds first published in 2023 or later   } listed in data/heldout_chembl.csv
  chembl_random  a fixed random 10% of the earlier compounds          }
  biogen         the Biogen ADME release (Fang et al. 2023): exact values for HLM, RLM and solubility; every Biogen
                 compound is removed from the training pool for all endpoints
  OpenADMET test sets (ExpansionRx, ASAP, CYP set, Octant): data/processed/test/<endpoint>.csv

Design
  - sizes 250 .. 32k compounds plus the full pool; one random permutation of the compounds per seed, sizes are its
    prefixes (nested); 90/10 train/validation split of each subset
  - Chemprop defaults, one output per endpoint, loss only on measured values (Chemprop masks missing labels),
    targets standardised per endpoint; epochs = max(50, enough for 2,000 steps), capped at 500;
    weights of the epoch with the lowest validation loss

Outputs in <out_dir>
  training_pool.parquet, heldout_compounds.parquet   the tables used (written first; --tables-only stops there)
  runs_shard*.csv   one row per (run, endpoint, test set): rmse, rmse of predicting the training mean, spearman, ...
  preds/mt__all__n<n>__s<seed>.parquet        OpenADMET test predictions (endpoint, row in test/<endpoint>.csv, pred)
  preds_held/mt__all__n<n>__s<seed>.parquet   held-out predictions (row order of heldout_compounds.parquet)
"""
import argparse
import ctypes
import gc
import glob
import math
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import pandas as pd

GRID = [250, 500, 1000, 2000, 4000, 8000, 16000, 32000, 64000]
VAL_FRAC, BATCH, BASE_EPOCHS, MIN_STEPS, MAX_EPOCHS = 0.1, 64, 50, 2000, 500

ap = argparse.ArgumentParser()
ap.add_argument("processed")
ap.add_argument("out")
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--sizes", default="")
ap.add_argument("--shard", default="0/1")
ap.add_argument("--queue", default="", choices=["", "small", "big"])
ap.add_argument("--device", default="auto")
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--holdout", default=os.path.join(HERE, "..", "data", "heldout_chembl.csv"))
ap.add_argument("--tables-only", action="store_true")
args = ap.parse_args()
P, OUT = args.processed, args.out
SHARD, NSHARD = map(int, args.shard.split("/"))
os.makedirs(f"{OUT}/preds", exist_ok=True)

from endpoints import ORDER  # noqa: E402
from rules import RULES  # noqa: E402

scope = pd.read_csv(f"{P}/endpoint_scope.csv")
EPS = [e for e in ORDER if e in set(scope.loc[scope.in_scope, "endpoint"])]


def pool(ep):
    """curated training set of one endpoint: one row per compound (InChIKey), mean value, first publication year."""
    d = pd.read_csv(f"{P}/train_curated/{ep}.csv", usecols=["smiles_std", "inchikey", "y", "year_min"]).rename(columns={"year_min": "year"})
    d = d.groupby("inchikey").agg(smiles_std=("smiles_std", "first"), y=("y", "mean"), year=("year", "min")).dropna(subset=["smiles_std", "y"])
    return d[np.isfinite(d.y)]


parts = {ep: pool(ep) for ep in EPS}
smi = pd.concat([d.smiles_std for d in parts.values()]).groupby(level=0).first()
Y = pd.concat([d.y.rename(ep) for ep, d in parts.items()], axis=1).reindex(smi.index)
year = pd.concat([d.year.rename(ep) for ep, d in parts.items()], axis=1).min(axis=1).reindex(smi.index)   # first publication over all endpoints
full = pd.DataFrame({"smiles_std": smi, "year": year}).join(Y).sort_index().reset_index()      # fixed order: by InChIKey
hf = pd.read_csv(args.holdout)                           # fixed list, so every run holds out the same compounds
late = full.inchikey.isin(set(hf.inchikey[hf.held_set == "chembl_later"])).to_numpy()
rand = full.inchikey.isin(set(hf.inchikey[hf.held_set == "chembl_random"])).to_numpy()
HELD_SETS = ("chembl_later", "chembl_random")
held = full[late | rand].assign(held_set=np.where(late[late | rand], *HELD_SETS)).reset_index(drop=True)
full = full[~(late | rand)].reset_index(drop=True)                              # the training pool
# Biogen as a test set: exact values only (values at the assay limit are "less than" results), inside each endpoint's
# range; solubility included although its pH (6.8) keeps it out of the curated training sets. Every Biogen compound
# leaves the training pool for all endpoints, as OpenADMET compounds do.
bg = []
for ep in EPS:
    f = f"{P}/train_extra/biogen/{ep}.csv"
    if os.path.exists(f):
        x = pd.read_csv(f)
        x = x[x.exact & x.value.between(RULES[ep]["lo"], RULES[ep]["hi"])]
        bg.append(x.groupby("inchikey").agg(smiles_std=("smiles_std", "first"), y=("y", "mean")).y.rename(ep).to_frame()
                  .join(x.groupby("inchikey").smiles_std.first()))
bg = pd.concat(bg).groupby(level=0).first().reset_index()
allbg = set(pd.concat([pd.read_csv(f, usecols=["inchikey"]) for f in glob.glob(f"{P}/train_extra/biogen/*.csv")]).inchikey)
print(f"Biogen: {len(bg)} test compounds; removed from training: {int(full.inchikey.isin(allbg).sum())} of {len(full)}", flush=True)
full = full[~full.inchikey.isin(allbg)].reset_index(drop=True)
held = pd.concat([held, bg.assign(held_set="biogen", year=np.nan)], ignore_index=True)[held.columns]
HELD_SETS = HELD_SETS + ("biogen",)
YA, HA = full[EPS].to_numpy(float), held[EPS].to_numpy(float)
N = len(full)

sizes = [n for n in (list(map(int, args.sizes.split(","))) if args.sizes else GRID) if n <= N]
if N > 1.1 * sizes[-1]:
    sizes.append(N)
runs = [(seed, n) for seed in map(int, args.seeds.split(",")) for n in sizes]


def n_epochs(n_train):
    return int(min(max(BASE_EPOCHS, math.ceil(MIN_STEPS / math.ceil(n_train / BATCH))), MAX_EPOCHS))


cost = lambda rs: sum(n * n_epochs(int(round(n * (1 - VAL_FRAC)))) for _, n in rs) / 1e6   # noqa: E731
if args.queue:
    mine = sorted(runs, key=lambda r: (r[0], -cost([r]) if args.queue == "big" else cost([r])))
    os.makedirs(f"{OUT}/claims", exist_ok=True)
else:
    mine = [r for i, r in enumerate(runs) if i % NSHARD == SHARD]
done = set()
for f in glob.glob(f"{OUT}/runs_shard*.csv"):
    if os.path.getsize(f) > 0:
        d = pd.read_csv(f)
        done |= set(zip(d.seed, d.n))
todo = [r for r in mine if r not in done]
print(f"pool: {N} compounds, {int(np.isfinite(YA).sum())} measurements over {len(EPS)} endpoints; sizes {sizes}; "
      f"{len(runs)} runs ({cost(runs):.1f}M molecule-epochs), this worker: {len(todo)} to do ({cost(todo):.1f}M)", flush=True)
for hs in HELD_SETS if len(held) else ():
    m_ = (held.held_set == hs).to_numpy()
    print(f"held out {hs}: {int(m_.sum())} compounds; with a value: "
          + ", ".join(f"{ep} {int(np.isfinite(HA[m_, j]).sum())}" for j, ep in enumerate(EPS)), flush=True)
full.to_parquet(f"{OUT}/training_pool.parquet", index=False)
held.to_parquet(f"{OUT}/heldout_compounds.parquet", index=False)
if args.tables_only:
    sys.exit()
import torch  # noqa: E402
from lightning import pytorch as pl  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from chemprop import data, featurizers, models, nn  # noqa: E402
import logging  # noqa: E402

for name in ("lightning.pytorch", "lightning", "lightning.fabric", "chemprop"):
    logging.getLogger(name).setLevel(logging.ERROR)
if args.threads:
    torch.set_num_threads(args.threads)
DEVICE = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
ACCEL = {"cuda": "gpu"}.get(DEVICE, DEVICE)
FEAT = featurizers.SimpleMoleculeMolGraphFeaturizer()

tests = {ep: pd.read_csv(f"{P}/test/{ep}.csv", usecols=["test_set", "smiles_std", "y", "usable"]) for ep in EPS}
test_smiles = sorted({s for t in tests.values() for s in t.smiles_std.dropna()})


class KeepBest(pl.Callback):
    def __init__(self):
        self.best, self.epoch, self.state = math.inf, -1, None

    def on_validation_epoch_end(self, trainer, module):
        v = trainer.callback_metrics.get("val_loss")
        if v is not None and float(v) < self.best:
            self.best, self.epoch = float(v), trainer.current_epoch
            self.state = {k: t.detach().cpu().clone() for k, t in module.state_dict().items()}


def dataset(smiles, y=None):
    pts = [data.MoleculeDatapoint.from_smi(s, None if y is None else row) for s, row in zip(smiles, y if y is not None else [None] * len(smiles))]
    return data.MoleculeDataset(pts, FEAT)


def metrics(y, p, y_train_mean):
    r = p - y
    return dict(n_test=len(y), mae=float(np.abs(r).mean()), rmse=float(np.sqrt((r ** 2).mean())),
                spearman=float(spearmanr(y, p).statistic) if np.ptp(p) > 0 else np.nan, bias=float(r.mean()),
                mae_const=float(np.abs(y_train_mean - y).mean()), rmse_const=float(np.sqrt(((y_train_mean - y) ** 2).mean())))


held_ds = None
if len(held):
    held_ds = dataset(held.smiles_std)
    held_ds.cache = True
    os.makedirs(f"{OUT}/preds_held", exist_ok=True)

def fit_predict(seed, tr, va):
    """Train one model, predict the test and the held-out compounds. Everything large (the cached training set, the
    model, the trainer) is local to this function, so it is released before the next run builds its own data.
    Without that a worker holds two training sets for a moment; on a 25 GB pod that got one killed."""
    pl.seed_everything(seed, workers=True, verbose=False)
    dtr, dva = dataset(full.smiles_std.iloc[tr], YA[tr]), dataset(full.smiles_std.iloc[va], YA[va])
    scaler = dtr.normalize_targets()
    dva.normalize_targets(scaler)
    dtr.cache = dva.cache = True
    ltr = data.build_dataloader(dtr, batch_size=BATCH, num_workers=0, seed=seed)
    lva = data.build_dataloader(dva, batch_size=256, num_workers=0, shuffle=False)
    model = models.MPNN(nn.BondMessagePassing(), nn.NormAggregation(),
                        nn.RegressionFFN(n_tasks=len(EPS), output_transform=nn.UnscaleTransform.from_standard_scaler(scaler)))
    keep = KeepBest()
    epochs = n_epochs(len(tr))
    trainer = pl.Trainer(accelerator=ACCEL, devices=1, max_epochs=epochs, callbacks=[keep], logger=False,
                         enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False, num_sanity_val_steps=0)
    trainer.fit(model, ltr, lva)
    if keep.state is not None:
        model.load_state_dict(keep.state)
    test_loader = data.build_dataloader(dataset(test_smiles), batch_size=256, num_workers=0, shuffle=False)
    pred = torch.cat(trainer.predict(model, test_loader)).float().cpu().numpy().reshape(len(test_smiles), len(EPS))
    hp = None
    if held_ds is not None:
        held_loader = data.build_dataloader(held_ds, batch_size=256, num_workers=0, shuffle=False)
        hp = torch.cat(trainer.predict(model, held_loader)).float().cpu().numpy().reshape(len(held), len(EPS))
    return pred, hp, keep.epoch + 1, keep.best, epochs


t_start = time.time()
for k, (seed, n) in enumerate(todo):
    tag = f"mt__all__n{n}__s{seed}"
    if args.queue:
        try:
            os.close(os.open(f"{OUT}/claims/{tag}", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass
    perm = np.random.RandomState(1000 + seed).permutation(N)[:n]
    n_val = max(int(round(VAL_FRAC * n)), 20)
    va, tr = perm[:n_val], perm[n_val:]
    t0 = time.time()
    try:
        pred, hp, best_epoch, best_loss, epochs = fit_predict(seed, tr, va)
    except Exception as e:
        print(f"[{k + 1}/{len(todo)}] {tag} FAILED: {type(e).__name__}: {e}", flush=True)
        if args.queue:
            os.remove(f"{OUT}/claims/{tag}")
        continue
    secs = time.time() - t0
    lookup = pd.DataFrame(pred, index=test_smiles, columns=EPS)
    rows, saved, commons = [], [], {}
    n_meas = int(np.isfinite(YA[tr]).sum())
    for j, ep in enumerate(EPS):
        t = tests[ep].assign(pred=tests[ep].smiles_std.map(lookup[ep]))
        saved.append(pd.DataFrame({"endpoint": ep, "row": np.arange(len(t)), "pred": t.pred.astype("float32")}))
        ytr = YA[tr, j][np.isfinite(YA[tr, j])]
        common = dict(endpoint=ep, arm="multitask", seed=seed, n=n, n_fit=len(tr), n_val=len(va), n_meas=n_meas, n_labels_ep=len(ytr),
                      epochs=epochs, best_epoch=best_epoch, val_loss=best_loss, seconds=round(secs, 1), device=DEVICE,
                      y_train_mean=float(ytr.mean()) if len(ytr) else np.nan)
        commons[ep] = common
        u = t[t.usable & t.pred.notna()]
        for ts, g in list(u.groupby("test_set")) + [("pooled", u)]:
            rows.append(dict(common, test_set=ts, **metrics(g.y.to_numpy(float), g.pred.to_numpy(float), common["y_train_mean"])))
    if hp is not None:
        for hs in HELD_SETS:
            for j, ep in enumerate(EPS):
                ok = (held.held_set == hs).to_numpy() & np.isfinite(HA[:, j])
                if ok.sum() >= 20:
                    rows.append(dict(commons[ep], test_set=hs, **metrics(HA[ok, j], hp[ok, j].astype(float), commons[ep]["y_train_mean"])))
        pd.DataFrame(hp.astype("float32"), columns=EPS).to_parquet(f"{OUT}/preds_held/{tag}.parquet", index=False)
    pd.concat(saved).to_parquet(f"{OUT}/preds/{tag}.parquet", index=False)
    out_csv = f"{OUT}/runs_shard_q{SHARD}.csv" if args.queue else f"{OUT}/runs_shard{SHARD}of{NSHARD}.csv"
    pd.DataFrame(rows).to_csv(out_csv, mode="a", header=not os.path.exists(out_csv) or os.path.getsize(out_csv) == 0, index=False)
    mean_rho = lambda ts: np.nanmean([r["spearman"] for r in rows if r["test_set"] == ts] or [np.nan])   # noqa: E731
    print(f"[{k + 1}/{len(todo)}] {tag:22s} {secs:7.1f}s ep {best_epoch}/{epochs}  mean rho {mean_rho('pooled'):.3f}"
          + "".join(f"  {hs} {mean_rho(hs):.3f}" for hs in HELD_SETS if hp is not None)
          + f"  | elapsed {(time.time() - t_start) / 60:.0f} min", flush=True)
print("shard finished", flush=True)
sys.stdout.flush()
os._exit(0)          # on macOS the process can hang at exit in torch/Lightning thread teardown
