#!/usr/bin/env python
"""Post closing figure: how much training data would rank compounds well, if they resemble the training data.

Usage: python -I scripts/fig3_data_needed.py <results> [--from 2000]
  <results> = the run of fig1/fig2 (needs runs_shard*.csv, preds_held/, heldout_compounds.parquet, distances.parquet).
Held-out ChEMBL compounds (random and 2023+ pooled), split by Tanimoto similarity (Morgan r2, 2048 bits) to the nearest
training compound: > 0.5 and <= 0.5. Per endpoint and training size: Spearman rank correlation, mean of 3 seeds.
Similarity > 0.5: straight line of log10(1 - Spearman) against log10(training compounds), fitted from --from on,
  extrapolated; solved for Spearman 0.8 and 0.9. Median over endpoints of the fitted curves drawn bold.
Similarity <= 0.5: measured median only (these curves bend toward a ceiling that cannot be pinned down; no extrapolation).
Writes fig3_data_needed.png and fig3_data_needed.csv into <results>.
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
ap.add_argument("--title", action="store_true", help="draw title and subtitle inside the figure (default: leave them to the caption)")
args = ap.parse_args()
R = args.res
INK, MUTED, GRID, SURF = "#1d1d1b", "#6b6b66", "#e4e4e0", "#fcfcfb"
NEAR, FAR = "#2a78d6", "#eb6834"
NAMES = {"logd": "LogD", "ksol": "Solubility", "hlm_clint": "HLM", "mlm_clint": "MLM", "rlm_clint": "RLM", "caco2_papp_ab": "Caco-2",
         "caco2_efflux": "Caco-2 efflux", "mdr1_mdck_papp_ab": "MDR1-MDCK", "mppb_fu": "PPB", "cyp1a2_pic50": "CYP1A2",
         "cyp2c9_pic50": "CYP2C9", "cyp2d6_pic50": "CYP2D6", "cyp3a4_pic50": "CYP3A4"}

runs = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/runs_shard*.csv")]).drop_duplicates(["endpoint", "test_set", "n", "seed"])
n_fit = runs.drop_duplicates(["n", "seed"]).set_index(["n", "seed"]).n_fit
held = pd.read_parquet(f"{R}/heldout_compounds.parquet")
held["sim"] = 1 - held.smiles_std.map(pd.read_parquet(f"{R}/distances.parquet").set_index("smiles").morgan)
EPS = [e for e in ORDER if e in held.columns]
tags = sorted({re.search(r"(mt__all__n\d+__s\d+)", f).group(1) for f in glob.glob(f"{R}/preds_held/*.parquet")})
ns = {t: tuple(map(int, re.search(r"__n(\d+)__s(\d+)", t).groups())) for t in tags}
preds = {t: pd.read_parquet(f"{R}/preds_held/{t}.parquet") for t in tags}
chembl = held.held_set.isin(["chembl_random", "chembl_later"]).to_numpy()


def curve(ep, mask):
    """Spearman per training size (mean over seeds) for the held-out compounds in mask."""
    ok = chembl & held[ep].notna().to_numpy() & mask
    y = pd.Series(held[ep].to_numpy()[ok])
    pts = {}
    for t in tags:
        n, sd = ns[t]
        pts.setdefault(n, []).append((n_fit[(n, sd)], pd.Series(preds[t][ep].to_numpy()[ok]).corr(y, method="spearman")))
    c = pd.DataFrame([dict(n=n, x=np.mean([a for a, _ in v]), rho=np.mean([b for _, b in v])) for n, v in pts.items()]).sort_values("x")
    return c, int(ok.sum())


near = (held.sim > .5).to_numpy()
out, curves = [], {}
for ep in EPS:
    c, k = curve(ep, near)
    f = c[c.n >= args.lo]
    b, a = np.polyfit(np.log10(f.x), np.log10(1 - f.rho), 1)
    need = lambda target: 10 ** ((np.log10(1 - target) - a) / b)       # noqa: E731
    far, kf = curve(ep, ~near)
    curves[ep] = (c, a, b, far)
    out.append(dict(endpoint=ep, compounds_near=k, compounds_far=kf, rho_now_near=c.rho.iloc[-1], rho_now_far=far.rho.iloc[-1],
                    slope=b, n_for_08=need(.8), n_for_09=need(.9)))
t = pd.DataFrame(out)
t.to_csv(f"{R}/fig3_data_needed.csv", index=False)
pd.set_option("display.width", 200)
print(t.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
NOW = runs.n_fit.max()
print(f"median: Spearman now {t.rho_now_near.median():.2f} (far {t.rho_now_far.median():.2f})")

# ---------- figure ----------
X = np.logspace(np.log10(200), 9, 300)
fig, ax = plt.subplots(figsize=(11, 6.8))
fig.patch.set_facecolor(SURF)
ax.set_facecolor(SURF)
for ep, (c, a, b, far) in curves.items():
    xx = X[X >= NOW]
    ax.plot(xx, 1 - 10 ** (a + b * np.log10(xx)), color=NEAR, lw=.8, ls="--", alpha=.3, zorder=1)
    ax.plot(c.x, c.rho, color=NEAR, lw=.8, alpha=.3, zorder=1)
near_meas = pd.concat([c.assign(ep=ep) for ep, (c, *_r) in curves.items()]).groupby("n").agg(x=("x", "mean"), rho=("rho", "median"))
# bold dashed line: the same fit applied to the median curve (a median of 13 fitted curves has kinks where the median endpoint switches)
fm = near_meas[near_meas.index >= args.lo]
bm, am = np.polyfit(np.log10(fm.x), np.log10(1 - fm.rho), 1)
xx = X[X >= NOW]
ax.plot(xx, 1 - 10 ** (am + bm * np.log10(xx)), color=NEAR, lw=2.6, ls="--", zorder=3)
med80, med90 = (10 ** ((np.log10(1 - v) - am) / bm) for v in (.8, .9))
print(f"median curve: 0.8 at {med80:.3g}; 0.9 at {med90:.3g} (per-endpoint medians {t.n_for_08.median():.3g}, {t.n_for_09.median():.3g})")
ax.plot(near_meas.x, near_meas.rho, color=NEAR, lw=2.6, marker="o", ms=6, mec=SURF, mew=1.2, zorder=4,
        label="similarity above 0.5")
far_meas = pd.concat([v[3].assign(ep=ep) for ep, v in curves.items()]).groupby("n").agg(x=("x", "mean"), rho=("rho", "median"))
ax.plot(far_meas.x, far_meas.rho, color=FAR, lw=2.6, marker="o", ms=6, mec=SURF, mew=1.2, zorder=4,
        label="similarity 0.5 or below")
# the same kind of fit on the median curve of the distant compounds, but on its last five sizes only: this curve
# flattens as data grows, so a fit from 2,000 compounds would start above the last points and overstate the slope
ff = far_meas.iloc[-5:]
bf, af = np.polyfit(np.log10(ff.x), np.log10(1 - ff.rho), 1)
far_at = lambda n: 1 - 10 ** (af + bf * np.log10(n))      # noqa: E731
far80, far90 = (10 ** ((np.log10(1 - v) - af) / bf) for v in (.8, .9))
print(f"distant compounds: 0.8 at {far80:.3g}; 0.9 at {far90:.3g}; Spearman at 1e9 {far_at(1e9):.2f}")
ax.plot(xx, far_at(xx), color=FAR, lw=2.6, ls="--", zorder=3)
ax.annotate(f"0.8: ~{far80 / 1e9:,.0f}B", (8e8, far_at(1e9) - .06), ha="right", va="top", fontsize=10, color=FAR, fontweight="bold")
# reference: Spearman of today's best ADMET models on new chemistry (OpenADMET-ExpansionRx challenge), from the previous post
ax.axhline(.5, color=FAR, lw=1, ls=(0, (4, 3)), alpha=.8, zorder=1)
ax.text(8e8, .5 - .012, "today's best models", ha="right", va="top", fontsize=9, color=FAR)
for lvl, n_need in ((.8, med80), (.9, med90)):
    ax.axhline(lvl, color=MUTED, lw=.8, ls=":")
    ax.plot([n_need], [lvl], marker="o", ms=9, color=NEAR, mec=SURF, mew=1.5, zorder=5)
    ax.annotate(f"{lvl}: ~{n_need / 1e6:.1f}M" if n_need < 1e7 else f"{lvl}: ~{n_need / 1e6:.0f}M",
                (n_need, lvl), xytext=(10, -16), textcoords="offset points", fontsize=10, color=INK, fontweight="bold")
ax.axvline(NOW, color=MUTED, lw=1, zorder=0)
ax.annotate("today", (NOW, .985), xytext=(-6, 0), textcoords="offset points", ha="right", fontsize=9, color=MUTED)
ax.set_xscale("log")
ax.set_xlim(200, 1e9)
ax.set_ylim(0, 1)
ax.set_xticks([1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9])
ax.set_xticklabels(["1k", "10k", "100k", "1M", "10M", "100M", "1B"])
ax.minorticks_off()
ax.grid(color=GRID, lw=.8)
ax.tick_params(colors=MUTED, length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xlabel("training compounds", color=MUTED)
ax.set_ylabel("Spearman rank correlation", color=MUTED)
ax.legend(loc="lower right", frameon=False, fontsize=10, labelcolor=INK)
if args.title:
    fig.suptitle("How much data would it take to rank compounds well?", x=.012, ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.text(.012, .925, "Multitask Chemprop on curated ChEMBL before 2023; held-out ChEMBL compounds grouped by similarity to the nearest "
             "training compound\n(Tanimoto, Morgan fingerprints). Bold lines: median over 13 endpoints. Extrapolation: straight line of "
             f"log(1 - Spearman) against log(compounds),\nfitted from {args.lo:,} compounds on.\nRead it as an order of magnitude, not a forecast.",
             fontsize=9, color=MUTED, va="top")
fig.subplots_adjust(left=.07, right=.98, top=.81 if args.title else .97, bottom=.1)
fig.savefig(f"{R}/fig3_data_needed.png", dpi=150, facecolor=SURF)
print("wrote", f"{R}/fig3_data_needed.png")
