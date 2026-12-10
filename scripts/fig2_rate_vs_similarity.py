#!/usr/bin/env python
"""Post figure 2: how fast the error falls with more data, against similarity to the training data.

Usage: python -I scripts/fig2_rate_vs_similarity.py <results> [--from 2000] [--min 100]
  <results> = the run of fig1_scaling_by_endpoint.py; needs fig1_scaling_by_endpoint.csv, heldout_similarity.csv
  (heldout_similarity.py) and distances.parquet (morgan_distances.py), all made from that run's training pool.
Left: one point per test set and endpoint; x = median over the test compounds of the Tanimoto similarity (Morgan
  radius 2, 2048 bits) to the nearest training compound with a value for that endpoint; y = change per 10x (figure 1).
Right: held-out ChEMBL compounds (random and 2023+ pooled) grouped per endpoint in similarity bins of 0.1 (nearest
  training compound of any endpoint); bins need --min compounds; in each bin the error (RMSE / RMSE of the training
  mean) is fitted against training-set size per seed; median over endpoints, bins where 5+ endpoints qualify.
  Bins at 0.9 and above are left out: those are near-duplicates of training compounds (e.g. stereoisomers).
Writes fig2_rate_vs_similarity.png and fig2_bins.csv into <results>.
"""
import argparse
import glob
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from endpoints import ORDER  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("res")
ap.add_argument("--from", dest="lo", type=int, default=2000)
ap.add_argument("--min", dest="minc", type=int, default=100)
ap.add_argument("--metric", choices=["rank", "error"], default="rank", help="rank: 1 - Spearman (default); error: RMSE / RMSE of the training mean")
ap.add_argument("--title", action="store_true", help="draw title and subtitle inside the figure (default: leave them to the caption)")
args = ap.parse_args()
R = args.res
RANK = args.metric == "rank"
SUF, RATE = ("" if RANK else "_error"), "pct_per_10x"
SETS = {"chembl_random": ("ChEMBL before 2023, held out at random", "#a3a39c", "s"),
        "chembl_later": ("ChEMBL 2023+", "#1baf7a", "D"),
        "biogen": ("Biogen", "#2a78d6", "X"),
        "expansionrx": ("ExpansionRx", "#eb6834", "o"),
        "asap_polaris": ("ASAP", "#6250d6", "^"),
        "openadmet_cyp": ("OpenADMET CYP set", "#c2185b", "v"),
        "octant_cyp3a4_preinc": ("Octant (CYP3A4)", "#8d6e00", "P")}
SHORT = {"logd": "LogD", "rlm_clint": "RLM"}
INK, MUTED, GRID, SURF, BIN = "#1d1d1b", "#6b6b66", "#e4e4e0", "#fcfcfb", "#1d1d1b"

# ---------- left: one point per test set and endpoint ----------
rate = pd.read_csv(f"{R}/fig1_scaling_by_endpoint{SUF}.csv").rename(columns={RATE: "rate"})
sim = pd.read_csv(f"{R}/heldout_similarity.csv")[["endpoint", "test_set", "nn_endpoint"]]
pts = rate.merge(sim, on=["endpoint", "test_set"], how="left")
assert pts.nn_endpoint.notna().all(), pts[pts.nn_endpoint.isna()]
print(pts.groupby("test_set")[["nn_endpoint", "rate"]].median().round(3).to_string())

# ---------- right: held-out ChEMBL compounds in similarity bins ----------
runs = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/runs_shard*.csv")]).drop_duplicates(["endpoint", "test_set", "n", "seed"])
ytm = runs.drop_duplicates(["endpoint", "n", "seed"]).set_index(["endpoint", "n", "seed"]).y_train_mean
n_fit = runs.drop_duplicates(["n", "seed"]).set_index(["n", "seed"]).n_fit
held = pd.read_parquet(f"{R}/heldout_compounds.parquet")
EPS = [e for e in ORDER if e in held.columns]
tags = sorted({re.search(r"(mt__all__n\d+__s\d+)", f).group(1) for f in glob.glob(f"{R}/preds_held/*.parquet")})
ns = {t: tuple(map(int, re.search(r"__n(\d+)__s(\d+)", t).groups())) for t in tags}
tags = [t for t in tags if ns[t][0] >= args.lo]
preds = {t: pd.read_parquet(f"{R}/preds_held/{t}.parquet") for t in tags}
held["sim"] = held.smiles_std.map(pd.read_parquet(f"{R}/distances.parquet").set_index("smiles").morgan.rsub(1))
EDGES = np.round(np.arange(.1, 1.01, .1), 1)
chembl = held.held_set.isin(["chembl_random", "chembl_later"]).to_numpy()
out = []
for ep in EPS:
    ok = chembl & held[ep].notna().to_numpy()
    y, s = held[ep].to_numpy()[ok], held.sim.to_numpy()[ok]
    later = (held.held_set.to_numpy()[ok] == "chembl_later")
    b = np.clip(np.digitize(s, EDGES) - 1, 0, len(EDGES) - 2)
    for k in np.unique(b):
        sel = b == k
        if sel.sum() < args.minc:
            continue
        per = {}
        for t in tags:
            n, sd = ns[t]
            p = preds[t][ep].to_numpy()[ok][sel]
            if RANK:
                m = 1 - pd.Series(p).corr(pd.Series(y[sel]), method="spearman")
            else:
                m = np.sqrt(((p - y[sel]) ** 2).mean() / ((ytm[(ep, n, sd)] - y[sel]) ** 2).mean())
            per.setdefault(sd, []).append((n_fit[(n, sd)], m))
        sl = [np.polyfit(np.log10([q[0] for q in sorted(v)]), np.log10([q[1] for q in sorted(v)]), 1)[0] for v in per.values()]
        r = 100 * (10 ** np.mean(sl) - 1)
        out.append(dict(endpoint=ep, bin_lo=EDGES[k], compounds=int(sel.sum()), share_later=float(later[sel].mean()), rate=r))
bins = pd.DataFrame(out)
bins.rename(columns={"rate": RATE}).round(4).to_csv(f"{R}/fig2_bins{SUF}.csv", index=False)
summ = bins.groupby("bin_lo").agg(endpoints=("endpoint", "nunique"), compounds=("compounds", "sum"), median=("rate", "median"),
                                  q25=("rate", lambda v: v.quantile(.25)), q75=("rate", lambda v: v.quantile(.75)),
                                  share_later=("share_later", "median")).reset_index()
print(summ.round(3).to_string(index=False))
summ = summ[(summ.endpoints >= 5) & (summ.bin_lo < .9)]

# ---------- figure ----------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6.6), sharey=True, gridspec_kw=dict(wspace=.06))
fig.patch.set_facecolor(SURF)
for ax in (a1, a2):
    ax.set_facecolor(SURF)
    ax.axhline(0, color=MUTED, lw=.8, ls="--")
    ax.set_xlim(.18, .92)
    ax.grid(color=GRID, lw=.8)
    ax.tick_params(colors=MUTED, length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
for key, (label, col, mk) in SETS.items():
    g = pts[pts.test_set == key]
    a1.scatter(g.nn_endpoint, g.rate, s=62, color=col, marker=mk, edgecolor=SURF, linewidth=1.2, label=label, zorder=3)
for _, r in pts[pts.endpoint.isin(SHORT)].iterrows():
    a1.annotate(SHORT[r.endpoint], (r.nn_endpoint, r.rate), xytext=(5, 3), textcoords="offset points", fontsize=8.5, color=MUTED)
a1.set_xlabel("similarity of the test set to the training data\n(median nearest-neighbour Tanimoto, Morgan fingerprints)", color=MUTED)
a1.set_ylabel(("change in ranking error (1 − Spearman)" if RANK else "change in error") + " per 10x training data, %\n(below 0 = more data helps)", color=MUTED)
a1.set_title("One point per test set and endpoint", loc="left", fontsize=11.5, color=INK, fontweight="bold")
a1.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=INK, ncol=1)
for ep, g in bins[bins.bin_lo < .9].groupby("endpoint"):
    g = g.sort_values("bin_lo")
    a2.plot(g.bin_lo + .05, g.rate, color=MUTED, lw=.8, alpha=.35, marker="o", ms=3, zorder=1)
a2.fill_between(summ.bin_lo + .05, summ.q25, summ.q75, color=BIN, alpha=.08, lw=0, zorder=2)
a2.plot(summ.bin_lo + .05, summ["median"], color=BIN, lw=2.6, marker="o", ms=7, mec=SURF, mew=1.4, zorder=3,
        label="median over endpoints (band: middle half)")
a2.plot([], [], color=MUTED, lw=.8, marker="o", ms=3, alpha=.5, label="one endpoint")
for _, r in summ.iterrows():
    a2.annotate(f"{int(r.endpoints)} ep", (r.bin_lo + .05, r["median"]), xytext=(0, -13), textcoords="offset points", ha="center",
                fontsize=7.5, color=MUTED)
a2.set_xlabel("similarity of a held-out ChEMBL compound to its nearest training compound\n(Tanimoto, Morgan fingerprints; bins of 0.1)", color=MUTED)
a2.set_title("Held-out ChEMBL compounds, grouped by similarity", loc="left", fontsize=11.5, color=INK, fontweight="bold")
a2.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=INK)
if args.title:
    fig.suptitle("How fast more data helps" + " depends on how close the test compounds are to the training data",
                 x=.012, ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.text(.012, .925, "Multitask Chemprop on curated ChEMBL before 2023, 3 seeds; " + ""
             + f"change per 10x fitted from {args.lo:,} training compounds on.\n"
             f"Right: random and 2023+ held-out compounds pooled, {args.minc}+ compounds per bin and endpoint; "
             "bins shown where 5+ endpoints qualify; similarity 0.9 and above left out (near-duplicates).", fontsize=9, color=MUTED, va="top")
fig.subplots_adjust(left=.075, right=.99, top=.82 if args.title else .93, bottom=.14, wspace=.06)
fig.savefig(f"{R}/fig2_rate_vs_similarity{SUF}.png", dpi=150, facecolor=SURF)
print("wrote", f"{R}/fig2_rate_vs_similarity{SUF}.png")
