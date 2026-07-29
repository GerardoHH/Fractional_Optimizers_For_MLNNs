#!/usr/bin/env python3
"""
DEMO 2 -- Implicit geometric regularization (Sections 5.4-5.6, Tables 3-4, Fig. 5).

Reproduces the central empirical claim of the paper: at the configurations
already selected by the two-pass protocol, the fractional variants

  * track the tuned baseline in accuracy (adaptive families are
    accuracy-neutral; FSGD pays a small cost),
  * COMPRESS the mean hyperbox volume of the morphological layer, and
  * REDUCE the train-validation optimization gap in most configurations,

with the family ordering predicted by the filtering analysis of Section 4.4:
FAdam compresses most, then FRMSProp, then FSGD -- because the adaptive
normalization preserves the directional anti-persistence induced by the GL
filter, whereas FSGD inherits only the magnitude damping of property (P3).

Hyperparameters are NOT searched here: they are frozen to the (eta*, alpha*, M*)
selected in the paper (paper_configs.CONFIGS), so this demo isolates the effect
of the single substitution g_t -> g_t^(alpha,M).

Usage
-----
    python demos/demo2_geometric_regularization.py                    # ~12 min
    python demos/demo2_geometric_regularization.py --datasets WINE
    python demos/demo2_geometric_regularization.py --full             # 500 epochs
    python demos/demo2_geometric_regularization.py --plot             # lollipop figure

Outputs results/demo2_results.csv and, with --plot, results/demo2_compression.pdf.
"""
import argparse
import csv
import os
import sys

import numpy as np

from _common import banner, get_splits, paired_run, fmt_row

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paper_configs import CONFIGS, PAPER_TABLE3, PAPER_TABLE4, FAMILIES, OFFLINE_DATASETS

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["IRIS", "WINE", "WDBC"],
                    help=f"paper aliases; offline ones are {OFFLINE_DATASETS}")
    ap.add_argument("--families", nargs="+", default=FAMILIES, choices=FAMILIES)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--full", action="store_true", help="paper setting: 500 epochs")
    ap.add_argument("--plot", action="store_true", help="write a compression lollipop figure")
    args = ap.parse_args()
    epochs = 500 if args.full else args.epochs

    banner(f"DEMO 2 -- Implicit geometric regularization | {epochs} epochs | "
           f"frozen (eta*, alpha*, M*) from the paper")

    w = (8, 9, 16, 9, 9, 8, 12, 12, 8)
    print(fmt_row(["dataset", "family", "(eta*,a*,M*)", "acc base", "acc frac",
                   "d acc", "vol base", "vol frac", "orders"], w))
    print("-" * 110)

    rows = []
    for ds in args.datasets:
        loader_name, cfg = CONFIGS[ds]
        split = get_splits(loader_name)
        for fam in args.families:
            lr, alpha, M = cfg[fam]
            r = paired_run(split, fam, lr, alpha, M, epochs, seed=args.seed)
            b, f = r["base"], r["frac"]
            rows.append(dict(
                dataset=ds, family=fam, lr=lr, alpha=alpha, M=M, epochs=epochs,
                base_test_acc=b["test_acc"], frac_test_acc=f["test_acc"],
                base_val_acc=b["val_acc"], frac_val_acc=f["val_acc"],
                base_gap=b["gap"], frac_gap=f["gap"],
                base_vol_mean=b["vol_mean"], frac_vol_mean=f["vol_mean"],
                base_n_ovf=b["n_ovf"], frac_n_ovf=f["n_ovf"],
                compression_orders=r["compression_orders"],
                base_wall_s=b["wall_s"], frac_wall_s=f["wall_s"],
            ))
            ords = r["compression_orders"]
            print(fmt_row([ds, fam, f"({lr:g},{alpha:g},{M})",
                           f"{b['test_acc']:.4f}", f"{f['test_acc']:.4f}",
                           f"{f['test_acc']-b['test_acc']:+.4f}",
                           f"{b['vol_mean']:.2e}", f"{f['vol_mean']:.2e}",
                           "n/a" if np.isnan(ords) else f"{ords:+.2f}"], w))

    # ---------------- Aggregate: the family ordering of Section 5.5 ----------
    print("\n" + "-" * 110)
    print("AGGREGATE -- geometric-mean compression per family "
          "(paper, full 27-benchmark suite: FAdam 12.7x, FRMSProp 3.1x, FSGD 1.4x)")
    print("-" * 110)
    for fam in args.families:
        o = [r["compression_orders"] for r in rows
             if r["family"] == fam and not np.isnan(r["compression_orders"])]
        if not o:
            print(f"  {fam:8}  no finite-volume pairs"); continue
        gm = 10 ** float(np.mean(o))
        n_comp = sum(1 for x in o if x > 0)
        print(f"  {fam:8}  geometric mean {gm:6.2f}x   "
              f"compressed in {n_comp}/{len(o)} pairs")

    gaps = [(r["base_gap"], r["frac_gap"]) for r in rows]
    n_red = sum(1 for b, f in gaps if f < b)
    print(f"\n  optimization gap reduced in {n_red}/{len(gaps)} pairs "
          f"(paper: 56/81; mean 0.070 -> 0.055)")

    # ---------------- Published values, for reference ------------------------
    print("\n" + "-" * 110)
    print("PUBLISHED VALUES (Tables 3-4, TensorFlow 2.10.1) -- for comparison, not assertion")
    print("-" * 110)
    w2 = (8, 9, 11, 11, 12, 12)
    print(fmt_row(["dataset", "family", "acc base", "acc frac", "vol base", "vol frac"], w2))
    for ds in args.datasets:
        if ds not in PAPER_TABLE3:
            continue
        for fam in args.families:
            a = PAPER_TABLE3[ds][fam]; v = PAPER_TABLE4[ds][fam]
            print(fmt_row([ds, fam, f"{a[0]:.4f}", f"{a[1]:.4f}",
                           f"{v[0]:.2e}", f"{v[1]:.2e}"], w2))

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_csv = os.path.join(RESULTS_DIR, "demo2_results.csv")
    with open(out_csv, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    print(f"\nWrote {out_csv}")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(args.families), figsize=(4 * len(args.families), 3.2),
                                 sharex=True)
        axes = np.atleast_1d(axes)
        for ax, fam in zip(axes, args.families):
            sel = [r for r in rows if r["family"] == fam
                   and not np.isnan(r["compression_orders"])]
            sel.sort(key=lambda r: r["compression_orders"])
            y = np.arange(len(sel))
            v = [r["compression_orders"] for r in sel]
            ax.hlines(y, 0, v, color=["tab:red" if x < 0 else "tab:blue" for x in v])
            ax.plot(v, y, "o", ms=4,
                    color="tab:blue", markerfacecolor="none")
            ax.set_yticks(y); ax.set_yticklabels([r["dataset"] for r in sel], fontsize=8)
            ax.axvline(0, color="0.5", lw=.8)
            ax.set_title(fam.upper(), fontsize=10)
            ax.set_xlabel(r"$\log_{10}(V_{base}/V_{frac})$", fontsize=9)
        fig.tight_layout()
        out_pdf = os.path.join(RESULTS_DIR, "demo2_compression.pdf")
        fig.savefig(out_pdf); print(f"Wrote {out_pdf}")


if __name__ == "__main__":
    main()
