#!/usr/bin/env python3
"""
Numerical verification that the shipped optimizers implement Eqs. (16) and (22).

The test drives a single scalar-valued variable with a KNOWN gradient sequence
and compares the resulting parameter trajectory against a NumPy reference that
applies the paper's equations literally:

    g_t^(alpha,M) = sum_{k=0}^{M-1} c_k g_{t-k},   g_k = 0 for k < 0   (Eq. 16)
    theta_{t+1}   = theta_t - eta * g_t^(alpha,M)                       (Eq. 22)

Two things are checked, and they are the two that could silently go wrong:

  1. The zero-padded WARM-UP. During the first M-1 iterations only the
     available history enters the sum, so the very first update must coincide
     exactly with the integer-order one.

  2. The buffer holds RAW past gradients, not filtered ones. If the filter fed
     on its own output the trajectory would diverge from the reference after a
     few steps, which is exactly what this comparison would catch.

Whichever backend is active (TF 2.10 or Keras 3) is the one tested.

Run:  python tests/test_optimizer_update_rule.py
"""
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import tensorflow as tf

from model.fractional.FactionalCalculus import FractionalCalculus
from model.fractional.FractionalOptimizers import FractionalSGD, ACTIVE_BACKEND

failures = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not cond:
        failures.append(name)


def reference_trajectory(grads, alpha, M, eta, theta0=0.0):
    """Eqs. (16) + (22) applied literally, in float64 NumPy."""
    c = FractionalCalculus.compute_gl_weights(alpha, M).astype(np.float64)
    theta, hist, out = float(theta0), [], []
    for g in grads:
        hist.insert(0, float(g))            # hist[k] = g_{t-k}
        hist = hist[:M]
        fg = sum(c[k] * hist[k] for k in range(len(hist)))
        theta -= eta * fg
        out.append(theta)
    return np.array(out)


def optimizer_trajectory(grads, alpha, M, eta, theta0=0.0):
    v = tf.Variable([theta0], dtype=tf.float32)
    opt = FractionalSGD(learning_rate=eta, alpha=alpha, memory_length=M)
    out = []
    for g in grads:
        opt.apply_gradients([(tf.constant([g], dtype=tf.float32), v)])
        out.append(float(v.numpy()[0]))
    return np.array(out)


print(f"Active fractional backend: {ACTIVE_BACKEND}")
print(f"TensorFlow {tf.__version__}\n")

rng = np.random.default_rng(0)
CASES = [
    ("persistent gradient (constant sign)", np.full(40, 0.5)),
    ("decorrelated gradient (white noise)", rng.normal(0, 0.5, 40)),
    ("alternating gradient", 0.5 * (-1.0) ** np.arange(40)),
]

print("Trajectory equals the literal Eqs. (16)+(22) reference")
for label, grads in CASES:
    for alpha, M in [(0.1, 2), (0.5, 5), (0.9, 15)]:
        ref = reference_trajectory(grads, alpha, M, eta=0.01)
        got = optimizer_trajectory(grads, alpha, M, eta=0.01)
        err = float(np.max(np.abs(ref - got)))
        check(f"{label}, alpha={alpha}, M={M}", err < 2e-6, f"max|err|={err:.2e}")

print("\nWarm-up: first update coincides with the integer-order step")
for alpha, M in [(0.5, 5), (0.9, 30)]:
    g0 = 0.7
    got = optimizer_trajectory([g0], alpha, M, eta=0.01)[0]
    check(f"alpha={alpha}, M={M}", abs(got - (-0.01 * g0)) < 1e-7,
          f"theta_1={got:+.6f}")

print("\nProperty (P3) in action: on a constant gradient the stationary update "
      "is scaled by S_M")
for alpha, M in [(0.3, 10), (0.7, 15)]:
    S = float(FractionalCalculus.compute_gl_weights(alpha, M).sum())
    grads = np.full(200, 1.0)
    traj = optimizer_trajectory(grads, alpha, M, eta=0.01)
    step = traj[-1] - traj[-2]          # asymptotic per-step displacement
    check(f"alpha={alpha}, M={M}", abs(step - (-0.01 * S)) < 1e-6,
          f"step={step:+.6f} vs -eta*S_M={-0.01 * S:+.6f}")

print("\nDegenerate limit: alpha -> 0+ reproduces plain SGD")
grads = rng.normal(0, 0.5, 30)
sgd_ref = np.cumsum(-0.01 * grads)
got = optimizer_trajectory(grads, 1e-8, 10, eta=0.01)
check("alpha=1e-8, M=10", float(np.max(np.abs(sgd_ref - got))) < 1e-6)

print("\n" + ("ALL CHECKS PASSED" if not failures else f"FAILURES: {failures}"))
sys.exit(1 if failures else 0)
