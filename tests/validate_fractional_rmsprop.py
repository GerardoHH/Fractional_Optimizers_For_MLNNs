import os
import sys

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import tensorflow as tf
from tensorflow import keras

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, PROJECT_ROOT)

from model.fractional.FractionalOptimizers import FractionalRMSProp, ACTIVE_BACKEND
from model.fractional.FactionalCalculus import FractionalCalculus


def section(title):
    print("\n" + "=" * 64)
    print(f"  {title}")
    print("=" * 64)


def rms_denominator(v, eps):
    if ACTIVE_BACKEND == 'tf210':
        return tf.sqrt(v) + eps
    return tf.sqrt(v + eps)


print("=" * 64)
print("  FractionalRMSProp validation")
print("=" * 64)
print(f"  TensorFlow {tf.__version__} | backend: {ACTIVE_BACKEND}")
if ACTIVE_BACKEND == 'tf210':
    print("  epsilon convention: g / (sqrt(v) + eps)   [paper implementation]")
else:
    print("  epsilon convention: g / sqrt(v + eps)     [stock Keras]")
    print("  The two differ by O(eps) = O(1e-7). This is exactly the")
    print("  asymmetry described in footnote 1 of the paper; the closed-form")
    print("  checks below are evaluated against the active convention.")

section("Test 1 - Construction sanity")
for bad_alpha in [0.0, -0.1, 1.5]:
    try:
        FractionalRMSProp(alpha=bad_alpha)
        print(f"  FAIL: alpha={bad_alpha} should have raised")
    except ValueError:
        print(f"  PASS: alpha={bad_alpha} rejected")

for bad_rho in [-0.1, 1.0, 1.5]:
    try:
        FractionalRMSProp(rho=bad_rho)
        print(f"  FAIL: rho={bad_rho} should have raised")
    except ValueError:
        print(f"  PASS: rho={bad_rho} rejected")

opt = FractionalRMSProp(learning_rate=0.001, alpha=0.5, rho=0.9, memory_length=5)
print(f"  Default construction OK -- alpha={opt.alpha}, M={opt.memory_length}")

section("Test 2 - GL weights match FractionalCalculus")
for alpha in [0.1, 0.3, 0.5, 0.9, 1.0]:
    opt = FractionalRMSProp(alpha=alpha, memory_length=8)
    expected = FractionalCalculus.compute_gl_weights(alpha, 8)
    assert np.allclose(opt.omega, expected), f"Mismatch at alpha={alpha}"
    print(f"  PASS: alpha={alpha}, w_1={opt.omega[1]:+.4f} (expected -alpha={-alpha:+.4f})")

opt = FractionalRMSProp(alpha=0.3, memory_length=5)
opt.update_alpha(0.7)
assert np.allclose(opt.omega, FractionalCalculus.compute_gl_weights(0.7, 5))
print("  PASS: update_alpha recomputes omega correctly")

lr, rho, eps = 0.01, 0.9, 1e-7

section("Test 3 - alpha=1, M=2: closed-form single step")
tf.random.set_seed(0)
var = tf.Variable([1.0, 2.0, 3.0])
grad_0 = tf.constant([0.1, -0.2, 0.3])

opt = FractionalRMSProp(learning_rate=lr, alpha=1.0, rho=rho,
                        epsilon=eps, memory_length=2)
opt.apply_gradients([(grad_0, var)])

expected_v = (1.0 - rho) * tf.square(grad_0)
expected_update = lr * grad_0 / rms_denominator(expected_v, eps)
expected_var = tf.constant([1.0, 2.0, 3.0]) - expected_update

diff = float(tf.reduce_max(tf.abs(var - expected_var)))
print(f"  var after step 1: {var.numpy()}")
print(f"  expected:         {expected_var.numpy()}")
print(f"  max abs diff = {diff:.2e}")
assert diff < 1e-6, f"diff={diff}"
print("  PASS")

section("Test 4 - alpha=1, M=2: memory active on step 2")
tf.random.set_seed(0)
var = tf.Variable([1.0, 2.0, 3.0])
grad_0 = tf.constant([0.1, -0.2, 0.3])
grad_1 = tf.constant([0.4, 0.1, -0.1])

opt = FractionalRMSProp(learning_rate=lr, alpha=1.0, rho=rho,
                        epsilon=eps, memory_length=2)
opt.apply_gradients([(grad_0, var)])
opt.apply_gradients([(grad_1, var)])

frac_g1 = grad_1 - grad_0
v_step1 = (1.0 - rho) * tf.square(grad_0)
v_step2 = rho * v_step1 + (1.0 - rho) * tf.square(frac_g1)
update_step1 = lr * grad_0 / rms_denominator(v_step1, eps)
update_step2 = lr * frac_g1 / rms_denominator(v_step2, eps)
expected_var = tf.constant([1.0, 2.0, 3.0]) - update_step1 - update_step2

diff = float(tf.reduce_max(tf.abs(var - expected_var)))
print(f"  var after step 2: {var.numpy()}")
print(f"  expected:         {expected_var.numpy()}")
print(f"  max abs diff = {diff:.2e}")
assert diff < 1e-6, f"diff={diff}"
print("  PASS: fractional memory + RMSProp normalization both correct")

section("Test 5 - Parity with Keras RMSProp at alpha=1, M=1")
var_frac = tf.Variable([1.0, 2.0, 3.0])
var_keras = tf.Variable([1.0, 2.0, 3.0])

opt_frac = FractionalRMSProp(learning_rate=0.001, alpha=1.0, rho=0.9,
                             epsilon=1e-7, memory_length=1)
opt_keras = keras.optimizers.RMSprop(learning_rate=0.001, rho=0.9,
                                     momentum=0.0, epsilon=1e-7, centered=False)

np.random.seed(1)
for step in range(20):
    g = tf.constant(np.random.randn(3).astype(np.float32))
    opt_frac.apply_gradients([(g, var_frac)])
    opt_keras.apply_gradients([(g, var_keras)])

diff = float(tf.reduce_max(tf.abs(var_frac - var_keras)))
print(f"  FractionalRMSProp(alpha=1, M=1) final: {var_frac.numpy()}")
print(f"  Keras RMSProp                final:   {var_keras.numpy()}")
print(f"  max abs diff over 20 steps = {diff:.2e}")
assert diff < 1e-5, f"Parity broken: diff={diff}"
print("  PASS: matches Keras RMSProp within float32 tolerance")

section("Test 6 - get_config is well-formed")
opt = FractionalRMSProp(learning_rate=0.001, alpha=0.5, rho=0.95,
                        epsilon=1e-8, memory_length=7)
cfg = opt.get_config()
for key in ['learning_rate', 'alpha', 'rho', 'epsilon', 'memory_length']:
    assert key in cfg, f"Missing key {key} in config"
print(f"  config keys: {sorted(cfg.keys())}")
print(f"  alpha={cfg['alpha']}, memory_length={cfg['memory_length']}, rho={cfg['rho']}")
print("  PASS")

print("\n" + "=" * 64)
print("  ALL FractionalRMSProp TESTS PASSED")
print("=" * 64)
