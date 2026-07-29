#!/usr/bin/env python3
"""
Structural properties of the Grunwald-Letnikov coefficients (Section 4.2).

These are the three properties the paper's whole argument rests on. They are
pure numerics -- no training, no TensorFlow graph -- so this file runs in
under a second and is the fastest way to check that an installation is sane.

    (P1) Sign structure.  c_0 = 1 > 0 and c_k < 0 for every k >= 1, with
         c_1 = -alpha exactly. The fractional gradient therefore SUBTRACTS a
         weighted average of past gradients (Eq. 20) -- the opposite of
         classical momentum.

    (P2) Limiting cases.  alpha -> 0+ gives c_0 = 1, c_k -> 0, so every
         fractional optimizer degenerates continuously into its integer-order
         baseline. alpha = 1 gives c = (1, -1, 0, 0, ...), a pure
         gradient-difference update.

    (P3) Vanishing total mass.  sum_k c_k = 0 in the limit, and the truncated
         mass S_M^(alpha) = Gamma(M-alpha)/(Gamma(M) Gamma(1-alpha)) is
         positive for alpha in (0,1), strictly decreasing in M and (for
         M >= 2) in alpha, and decays like M^(-alpha).

Run:  python tests/test_gl_properties.py
"""
import os
import sys

import numpy as np
from scipy.special import gamma

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.fractional.FactionalCalculus import FractionalCalculus  # noqa: E402

ALPHAS = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95]
MS = [2, 3, 5, 7, 8, 10, 15, 30]
failures = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not cond:
        failures.append(name)


print("(P1) Sign structure: c_0 = 1, c_1 = -alpha, c_k < 0 for k >= 1")
for a in ALPHAS:
    c = FractionalCalculus.compute_gl_weights(a, 30)
    check(f"alpha={a}", c[0] == 1.0 and np.isclose(c[1], -a, atol=1e-6)
          and bool(np.all(c[1:] < 0)), f"c_1={c[1]:+.4f}")

print("\n(P2) Limiting cases")
c0 = FractionalCalculus.compute_gl_weights(1e-8, 10)
check("alpha -> 0+ recovers the baseline", c0[0] == 1.0 and np.all(np.abs(c0[1:]) < 1e-7),
      f"max|c_k|={np.max(np.abs(c0[1:])):.2e}")
c1 = FractionalCalculus.compute_gl_weights(1.0, 10)
check("alpha = 1 gives the gradient difference",
      c1[0] == 1.0 and np.isclose(c1[1], -1.0) and np.all(np.abs(c1[2:]) < 1e-12))

print("\n(P3) Truncated mass S_M = Gamma(M-alpha)/(Gamma(M) Gamma(1-alpha))")
for a in [0.1, 0.5, 0.9]:
    S = [float(FractionalCalculus.compute_gl_weights(a, M).sum()) for M in MS]
    closed = [gamma(M - a) / (gamma(M) * gamma(1 - a)) for M in MS]
    check(f"alpha={a}: matches the closed form",
          bool(np.allclose(S, closed, rtol=2e-3)), f"S_30={S[-1]:.5f}")
    check(f"alpha={a}: positive and strictly decreasing in M",
          all(x > 0 for x in S) and all(S[i] > S[i + 1] for i in range(len(S) - 1)))
S_by_alpha = [float(FractionalCalculus.compute_gl_weights(a, 10).sum()) for a in ALPHAS]
check("S_M strictly decreasing in alpha (M=10)",
      all(S_by_alpha[i] > S_by_alpha[i + 1] for i in range(len(S_by_alpha) - 1)))
check("S_M -> 0 as M grows (alpha=0.5)",
      float(FractionalCalculus.compute_gl_weights(0.5, 200).sum()) < 0.06)

print("\nRecursion c_k = (1 - (alpha+1)/k) c_{k-1} equals the binomial closed form")
from math import comb  # noqa: E402
for a in [0.3, 0.7]:
    c = FractionalCalculus.compute_gl_weights(a, 12)
    direct = [(-1) ** k * gamma(a + 1) / (gamma(k + 1) * gamma(a - k + 1)) for k in range(12)]
    check(f"alpha={a}", bool(np.allclose(c, direct, rtol=1e-4, atol=1e-8)))

print("\n" + ("ALL CHECKS PASSED" if not failures else f"FAILURES: {failures}"))
sys.exit(1 if failures else 0)
