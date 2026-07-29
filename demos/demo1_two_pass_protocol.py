#!/usr/bin/env python3
"""
DEMO 1 -- The two-pass, hyperparameter-fair evaluation protocol (Algorithm 2).

Reproduces the methodological contribution of Section 5.2 on one benchmark.

    Pass 1  The INTEGER-ORDER BASELINE gets its own learning-rate sweep over
            five values spanning two orders of magnitude. The winner eta* is
            selected on validation accuracy.
    Pass 2  The fractional optimizer is evaluated over the (alpha, M) grid AT
            THAT SAME eta*, from identical initial weights. (alpha*, M*) is
            selected on validation accuracy.
    Then    The held-out test partition is touched exactly ONCE per arm,
            after all selection decisions have been made.

The point of the protocol is that the asymmetry criticized in part of the
fractional-optimization literature is reversed in favour of the baseline: the
fractional arm inherits eta* rather than tuning its own step size, so it can
never win by having a better-tuned learning rate.

Usage
-----
    python demos/demo1_two_pass_protocol.py                 # ~4 min, IRIS
    python demos/demo1_two_pass_protocol.py --dataset WINE
    python demos/demo1_two_pass_protocol.py --full          # paper settings

The production implementation of both passes lives in
model/fair_comparison.py (run_baseline_lr_sweep, run_alpha_memory_grid);
it is spelled out inline here so the algorithm is readable in one screen.
"""
import argparse
import contextlib
import io as _io

import numpy as np

from _common import banner, get_splits, hyperbox_volume_stats, fmt_row
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.fair_comparison import FairComparisonRunner, set_all_seeds
from paper_configs import CONFIGS

# Paper: five LRs spanning two orders of magnitude around the framework default.
LR_GRID = [0.0001, 0.001, 0.005, 0.01, 0.1]
# Paper: alpha in {0.1,...,0.9,0.95} x M in {2,3,5,7,8,10,15,30} (80 cells).
FULL_ALPHA, FULL_M = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95], [2, 3, 5, 7, 8, 10, 15, 30]
QUICK_ALPHA, QUICK_M = [0.1, 0.3, 0.7], [2, 15]


def train_eval(runner, split, arm, family, lr, epochs, batch_size, seed,
               alpha=None, M=None):
    set_all_seeds(seed)
    if arm == "base":
        model = runner.create_baseline_model(optimizer_type=family, learning_rate=lr)
    else:
        model = runner.create_fractional_model(optimizer_type=family, learning_rate=lr,
                                               alpha=alpha, memory_length=M)
    model.fit(split["X_train"], split["y_train"],
              validation_data=(split["X_val"], split["y_val"]),
              epochs=epochs, batch_size=batch_size, verbose=0)
    tr = model.evaluate(split["X_train"], split["y_train"], verbose=0)[1]
    va = model.evaluate(split["X_val"], split["y_val"], verbose=0)[1]
    return model, float(tr), float(va)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="IRIS", choices=["IRIS", "WINE", "WDBC", "DIGITS"])
    ap.add_argument("--family", default="adam", choices=["sgd", "adam", "rmsprop"])
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--full", action="store_true",
                    help="paper settings: 500 epochs and the complete 10x8 grid")
    args = ap.parse_args()

    epochs = 500 if args.full else args.epochs
    alphas, Ms = (FULL_ALPHA, FULL_M) if args.full else (QUICK_ALPHA, QUICK_M)

    banner(f"DEMO 1 -- Two-pass protocol (Algorithm 2) | {args.dataset} | "
           f"{args.family.upper()} | {epochs} epochs")

    loader_name = CONFIGS[args.dataset][0]
    split = get_splits(loader_name)
    print(f"Dataset {args.dataset}: train {split['X_train'].shape}, "
          f"val {split['X_val'].shape}, test {split['X_test'].shape}, "
          f"{split['n_classes']} classes")
    print(f"Grid: {len(LR_GRID)} learning rates (Pass 1) + "
          f"{len(alphas)}x{len(Ms)} = {len(alphas)*len(Ms)} cells (Pass 2)\n")

    runner = FairComparisonRunner(morphological_units=20,
                                  num_classes=split["n_classes"], seed=args.seed)
    with contextlib.redirect_stdout(_io.StringIO()):
        runner.prepare(split["X_train"])
    print("Paired initialization stored: both arms start from the same weights.\n")

    # ---------------- Pass 1: the BASELINE gets its own LR sweep -------------
    print("-" * 78)
    print("PASS 1 -- baseline learning-rate sweep (selection on validation accuracy)")
    print("-" * 78)
    w = (12, 12, 12)
    print(fmt_row(["learning rate", "train acc", "val acc"], w))
    pass1 = []
    for lr in LR_GRID:
        model, tr, va = train_eval(runner, split, "base", args.family, lr,
                                   epochs, args.batch_size, args.seed)
        pass1.append((lr, tr, va))
        print(fmt_row([f"{lr:g}", f"{tr:.4f}", f"{va:.4f}"], w))
        del model
    best_lr, base_tr, base_va = max(pass1, key=lambda r: r[2])
    print(f"\n  eta* = {best_lr:g}  (val acc {base_va:.4f})")
    print("  This eta* is now inherited by the fractional arm; it is NOT re-tuned.\n")

    # ---------------- Pass 2: fractional grid AT eta* ------------------------
    print("-" * 78)
    print(f"PASS 2 -- fractional (alpha, M) grid at eta* = {best_lr:g}")
    print("-" * 78)
    print(fmt_row(["alpha", "M", "train acc", "val acc"], (8, 6, 12, 12)))
    pass2 = []
    for a in alphas:
        for M in Ms:
            model, tr, va = train_eval(runner, split, "frac", args.family, best_lr,
                                       epochs, args.batch_size, args.seed, alpha=a, M=M)
            pass2.append((a, M, tr, va))
            print(fmt_row([f"{a:g}", str(M), f"{tr:.4f}", f"{va:.4f}"], (8, 6, 12, 12)))
            del model
    a_star, M_star, frac_tr, frac_va = max(pass2, key=lambda r: r[3])
    print(f"\n  (alpha*, M*) = ({a_star:g}, {M_star})  (val acc {frac_va:.4f})\n")

    # ---------------- Final: touch the test set exactly once ----------------
    print("-" * 78)
    print("FINAL -- held-out test evaluated ONCE per arm, after all selection")
    print("-" * 78)
    results = {}
    for arm, kw in (("base", {}), ("frac", {"alpha": a_star, "M": M_star})):
        model, tr, va = train_eval(runner, split, arm, args.family, best_lr,
                                   epochs, args.batch_size, args.seed, **kw)
        te = float(model.evaluate(split["X_test"], split["y_test"], verbose=0)[1])
        vol = hyperbox_volume_stats(model)
        results[arm] = dict(train=tr, val=va, test=te, gap=tr - va, vol=vol)
        del model

    w = (26, 11, 11, 11, 9, 13)
    print(fmt_row(["arm", "train", "val", "test", "gap", "mean vol"], w))
    print(fmt_row([f"baseline {args.family.upper()} (eta*)",
                   f"{results['base']['train']:.4f}", f"{results['base']['val']:.4f}",
                   f"{results['base']['test']:.4f}", f"{results['base']['gap']:.4f}",
                   f"{results['base']['vol']['mean']:.3e}"], w))
    print(fmt_row([f"fractional (a*={a_star:g}, M*={M_star})",
                   f"{results['frac']['train']:.4f}", f"{results['frac']['val']:.4f}",
                   f"{results['frac']['test']:.4f}", f"{results['frac']['gap']:.4f}",
                   f"{results['frac']['vol']['mean']:.3e}"], w))

    vb, vf = results["base"]["vol"]["mean"], results["frac"]["vol"]["mean"]
    print()
    if vb > 0 and vf > 0:
        r = vb / vf
        print(f"Volume compression V_base / V_frac = {r:.2f}x  "
              f"({np.log10(r):+.2f} orders of magnitude)")
    print(f"Optimization gap  {results['base']['gap']:+.4f} -> {results['frac']['gap']:+.4f} "
          f"(delta {results['frac']['gap'] - results['base']['gap']:+.4f})")
    print(f"Test accuracy     {results['base']['test']:.4f} -> {results['frac']['test']:.4f} "
          f"(delta {results['frac']['test'] - results['base']['test']:+.4f})")
    print("\nSelection used the validation partition only; the test column above was")
    print("computed after (alpha*, M*) was fixed, which is what Algorithm 2 requires.")


if __name__ == "__main__":
    main()
