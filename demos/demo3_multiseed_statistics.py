#!/usr/bin/env python3
"""
DEMO 3 -- Multi-seed statistical validation (Section 5.10, Table 5).

Reproduces the inferential procedure behind Conclusion 5 at reduced scale.

For every dataset-family pair, the paired run is repeated under several seeds
at the FROZEN selected configuration (eta*, alpha*, M*). The data partitions
stay fixed, so the seed varies only the initialization and the minibatch
shuffling -- the standard robustness-to-initialization design. Per-dataset
observations are means over seeds; accuracy is read on the VALIDATION
partition (the one selection already operates on) and volume is summarized by
the per-unit geometric mean, a statistic that stays well defined at every
dimensionality.

The three families and three metrics then yield nine two-sided Wilcoxon
signed-rank tests, corrected with Holm across all nine (Demsar, 2006).

With few datasets the Wilcoxon test has almost no power: the point of this
demo is to reproduce the PROCEDURE and to show the sign and magnitude of the
effects, not to re-derive the paper's p-values, which need all 27 benchmarks.

Usage
-----
    python demos/demo3_multiseed_statistics.py                 # ~15 min
    python demos/demo3_multiseed_statistics.py --seeds 5 --epochs 500 \
        --datasets IRIS WINE WDBC DIGITS                       # closer to the paper

Outputs results/demo3_multiseed.csv.
"""
import argparse
import csv
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

from _common import banner, get_splits, paired_run, fmt_row

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paper_configs import CONFIGS, PAPER_TABLE5, FAMILIES

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def holm(pvals):
    """Holm-Bonferroni step-down correction over a list of p-values."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["IRIS", "WINE"])
    ap.add_argument("--families", nargs="+", default=FAMILIES, choices=FAMILIES)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=120)
    args = ap.parse_args()
    seeds = list(range(args.seeds))

    banner(f"DEMO 3 -- Multi-seed statistical validation | "
           f"{len(args.datasets)} datasets x {len(args.families)} families x "
           f"{len(seeds)} seeds | {args.epochs} epochs")
    print(f"{len(args.datasets)*len(args.families)*len(seeds)} paired runs "
          f"({2*len(args.datasets)*len(args.families)*len(seeds)} trainings)\n")

    rows = []
    w = (8, 9, 6, 11, 11, 13, 13)
    print(fmt_row(["dataset", "family", "seed", "val base", "val frac",
                   "gmean vol b", "gmean vol f"], w))
    print("-" * 84)
    for ds in args.datasets:
        loader_name, cfg = CONFIGS[ds]
        split = get_splits(loader_name)
        for fam in args.families:
            lr, alpha, M = cfg[fam]
            for s in seeds:
                r = paired_run(split, fam, lr, alpha, M, args.epochs, seed=s)
                b, f = r["base"], r["frac"]
                rows.append(dict(dataset=ds, family=fam, seed=s, lr=lr, alpha=alpha, M=M,
                                 base_val_acc=b["val_acc"], frac_val_acc=f["val_acc"],
                                 base_gap=b["gap"], frac_gap=f["gap"],
                                 base_vol_geomean=b["vol_geomean"],
                                 frac_vol_geomean=f["vol_geomean"]))
                print(fmt_row([ds, fam, str(s), f"{b['val_acc']:.4f}", f"{f['val_acc']:.4f}",
                               f"{b['vol_geomean']:.3e}", f"{f['vol_geomean']:.3e}"], w))

    # ---- per-dataset observations = means over seeds ------------------------
    obs = {}
    for ds in args.datasets:
        for fam in args.families:
            sel = [r for r in rows if r["dataset"] == ds and r["family"] == fam]
            def m(k): return float(np.mean([r[k] for r in sel]))
            bv, fv = m("base_vol_geomean"), m("frac_vol_geomean")
            obs[(ds, fam)] = dict(
                d_val_acc=m("frac_val_acc") - m("base_val_acc"),
                d_gap=m("frac_gap") - m("base_gap"),
                d_log10V=(np.log10(fv) - np.log10(bv)) if (bv > 0 and fv > 0) else np.nan,
            )

    # ---- nine Wilcoxon tests, Holm-corrected across all nine -----------------
    metrics = ["d_val_acc", "d_log10V", "d_gap"]
    raw_p, cells = [], []
    for fam in args.families:
        for met in metrics:
            d = [obs[(ds, fam)][met] for ds in args.datasets]
            d = [x for x in d if not np.isnan(x)]
            d_nz = [x for x in d if x != 0.0]  # Wilcoxon: ties excluded
            if len(d_nz) < 1:
                p = 1.0
            else:
                try:
                    p = float(wilcoxon(d_nz, alternative="two-sided").pvalue)
                except ValueError:
                    p = 1.0
            raw_p.append(p)
            cells.append((fam, met, float(np.median(d)) if d else np.nan, len(d_nz)))
    adj = holm(raw_p)

    print("\n" + "-" * 84)
    print("TABLE 5 (reduced) -- median paired difference (fractional - baseline), "
          "Holm-corrected Wilcoxon")
    print("-" * 84)
    w2 = (10, 12, 14, 14, 8)
    print(fmt_row(["family", "metric", "median diff", "p (Holm)", "n"], w2))
    label = {"d_val_acc": "val-acc", "d_log10V": "log10 V", "d_gap": "gap"}
    for (fam, met, med, n), p in zip(cells, adj):
        print(fmt_row([fam, label[met],
                       "n/a" if np.isnan(med) else f"{med:+.4f}",
                       f"{p:.2e} {stars(p)}", str(n)], w2))

    print("\n" + "-" * 84)
    print("PUBLISHED (Table 5, 27 benchmarks x 5 seeds, TensorFlow 2.10.1)")
    print("-" * 84)
    print(fmt_row(["family", "metric", "median diff", "p (Holm)", "n"], w2))
    for fam in args.families:
        pv = PAPER_TABLE5[fam]
        print(fmt_row([fam, "val-acc", f"{pv['d_val_acc']:+.4f}",
                       f"{pv['p_acc']:.2e} {stars(pv['p_acc'])}", "27"], w2))
        print(fmt_row([fam, "log10 V", f"{pv['d_log10V']:+.4f}",
                       f"{pv['p_vol']:.2e} {stars(pv['p_vol'])}", "27"], w2))

    print("\nExpected pattern: the log10 V differences are NEGATIVE for the three")
    print("families (compression) and largest in magnitude for adam; the val-acc")
    print("differences sit at or near zero for adam and rmsprop. With only")
    print(f"{len(args.datasets)} datasets the p-values here carry little weight -- the")
    print("procedure is what this demo reproduces.")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_csv = os.path.join(RESULTS_DIR, "demo3_multiseed.csv")
    with open(out_csv, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    print(f"\nWrote {out_csv}")


if __name__ == "__main__":
    main()
