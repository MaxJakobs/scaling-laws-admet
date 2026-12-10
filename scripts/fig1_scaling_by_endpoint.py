#!/usr/bin/env python
"""Figure 1: ranking error (1 - Spearman) against training-set size, one panel per endpoint, one line per test set.

Usage: python -I scripts/fig1_scaling_by_endpoint.py <results> [--from 2000]
  <results> = output folder of run_multitask.py
Model: multitask Chemprop on curated ChEMBL compounds first published before 2023 (Biogen left out), 3 seeds.
Test sets: ChEMBL 2023+, Biogen (HLM, RLM, solubility), ExpansionRx, ASAP, OpenADMET CYP set, Octant (CYP3A4);
ChEMBL held out at random as a grey reference line (near the training data).
Default metric: ranking error = 1 - Spearman rank correlation (0 = perfect ranking, 1 = no better than random order).
With --metric error: root-mean-square error / error of predicting the training average.
Both axes logarithmic; mean of 3 seeds. Change per 10x fitted per seed (log-log) from --from compounds to the full pool.
Writes fig1_scaling_by_endpoint.png and .csv into <results>.
"""
import argparse
import glob
import os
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
ap.add_argument("--metric", choices=["rank", "error"], default="rank")
ap.add_argument("--title", action="store_true", help="draw title and subtitle inside the figure (default: leave them to the caption)")
args = ap.parse_args()
R = args.res
NAMES = {"logd": "LogD", "ksol": "Solubility", "hlm_clint": "HLM CLint", "mlm_clint": "MLM CLint", "rlm_clint": "RLM CLint",
         "caco2_papp_ab": "Caco-2 permeability", "caco2_efflux": "Caco-2 efflux", "mdr1_mdck_papp_ab": "MDR1-MDCK permeability",
         "mppb_fu": "Plasma protein binding", "cyp1a2_pic50": "CYP1A2", "cyp2c9_pic50": "CYP2C9", "cyp2d6_pic50": "CYP2D6",
         "cyp3a4_pic50": "CYP3A4"}
# key: label, colour, marker, line width, line style
SETS = {"chembl_random": ("ChEMBL before 2023, held out at random (reference)", "#a3a39c", "s", 1.4, "--"),
        "chembl_later": ("ChEMBL 2023+", "#1baf7a", "D", 1.9, "-"),
        "biogen": ("Biogen", "#2a78d6", "X", 1.9, "-"),
        "expansionrx": ("ExpansionRx", "#eb6834", "o", 1.9, "-"),
        "asap_polaris": ("ASAP", "#6250d6", "^", 1.9, "-"),
        "openadmet_cyp": ("OpenADMET CYP set", "#c2185b", "v", 1.9, "-"),
        "octant_cyp3a4_preinc": ("Octant (CYP3A4)", "#8d6e00", "P", 1.9, "-")}
INK, MUTED, GRID, SURF = "#1d1d1b", "#6b6b66", "#e4e4e0", "#fcfcfb"

runs = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/runs_shard*.csv")]).drop_duplicates(["endpoint", "test_set", "n", "seed"])
runs = runs[runs.test_set.isin(SETS)].copy()
RANK = args.metric == "rank"
runs["rel"] = (1 - runs.spearman) if RANK else runs.rmse / runs.rmse_const      # the plotted quantity
eps = [e for e in ORDER if e in set(runs.endpoint)]
NMAX = int(runs.n.max())

out = []
for (ep, ts), d in runs.groupby(["endpoint", "test_set"]):
    f = d[d.n >= args.lo]
    pct = [100 * (10 ** np.polyfit(np.log10(g.n_fit), np.log10(g.rel), 1)[0] - 1) for _, g in f.groupby("seed")]
    full = d[d.n == d.n.max()]
    out.append(dict(endpoint=ep, test_set=ts, label=SETS[ts][0], n_test=int(d.n_test.iloc[0]), pct_per_10x=np.mean(pct),
                    pct_lo=min(pct), pct_hi=max(pct), rel_at_full=full.rel.mean(), spearman_at_full=full.spearman.mean()))
t = pd.DataFrame(out)
SUF = "" if RANK else "_error"
t.round(4).to_csv(f"{R}/fig1_scaling_by_endpoint{SUF}.csv", index=False)
pd.set_option("display.width", 220)
print(t.groupby("label").agg(endpoints=("endpoint", "nunique"), median_pct=("pct_per_10x", "median"), median_rel=("rel_at_full", "median"),
                                    median_spearman=("spearman_at_full", "median"))
      .reindex([v[0] for v in SETS.values()]).round(2).to_string())
print(t.pivot_table(index="endpoint", columns="test_set", values="pct_per_10x").reindex(eps)[[k for k in SETS if k in set(t.test_set)]].round(1).to_string())
pct = t.set_index(["endpoint", "test_set"]).pct_per_10x

fig, axes = plt.subplots(4, 4, figsize=(15, 14.5), sharey=True)
fig.patch.set_facecolor(SURF)
for ax, ep in zip(axes.flat, eps):
    ax.set_facecolor(SURF)
    ax.axhline(1, color=MUTED, lw=.8, ls=":")
    for ts, (label, col, mk, lw, ls) in SETS.items():
        d = runs[(runs.endpoint == ep) & (runs.test_set == ts)]
        if d.empty:
            continue
        g = d.groupby("n").agg(x=("n_fit", "mean"), rel=("rel", "mean")).sort_index()
        ax.plot(g.x, g.rel, color=col, lw=lw, ls=ls, marker=mk, ms=4.5, mec=SURF, mew=1, zorder=2 if ts == "chembl_random" else 3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(150, 8e4)
    ax.set_ylim(*((.08, 1.35) if RANK else (.32, 1.65)))
    nmax = runs.n_fit[runs.n == runs.n.max()].mean()  # largest training set, fitting part (90%)
    ax.set_xticks([1e2, 1e3, 1e4, nmax])
    ax.set_xticklabels(["100", "1k", "10k", f"{nmax / 1e3:.1f}k"], color=MUTED, fontsize=9)
    yt = [.1, .2, .3, .5, .7, 1] if RANK else [.4, .5, .6, .8, 1, 1.25, 1.5]
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{v:g}" for v in yt])
    ax.minorticks_off()
    ax.grid(color=GRID, lw=.8)
    ax.get_xgridlines()[-1].set_visible(False)  # label the largest size, no gridline
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(NAMES[ep], loc="left", fontsize=11, color=INK, fontweight="bold")
for i, ax in enumerate(axes.flat):
    if i >= len(eps):
        ax.axis("off")
for ax in axes[:, 0]:
    ax.set_ylabel("ranking error (1 − Spearman)" if RANK else "error / error of guessing the average", color=MUTED, fontsize=9.5)
leg = axes.flat[len(eps)]
for ts, (label, col, mk, lw, ls) in SETS.items():
    leg.plot([], [], color=col, lw=lw, ls=ls, marker=mk, label=label)
leg.plot([], [], color=MUTED, lw=.8, ls=":", label="1.0 = no better than random order" if RANK else "1.0 = no better than guessing")
lg = leg.legend(loc="center left", frameon=False, fontsize=10, labelcolor=INK, title="Test compounds", title_fontsize=11, alignment="left",
                bbox_to_anchor=(-.05, .5))
lg.set_in_layout(False)                     # a wide legend must not squeeze the panels
if args.title:
    fig.suptitle(("Ranking error" if RANK else "Error") + " against training-set size, by endpoint and test set", x=.012, ha="left", fontsize=15, fontweight="bold", color=INK)
    fig.text(.012, .963, f"One multitask Chemprop model on curated ChEMBL compounds first published before 2023 (250 to {NMAX:,} compounds, 3 seeds), "
             "the same models for every line.\n"
             f"Both axes logarithmic.",
             fontsize=9.5, color=MUTED, va="top")
fig.tight_layout(rect=(0, 0, 1, .94 if args.title else 1), h_pad=1.5)
fig.savefig(f"{R}/fig1_scaling_by_endpoint{SUF}.png", dpi=150, facecolor=SURF)
print("wrote", f"{R}/fig1_scaling_by_endpoint{SUF}.png")
