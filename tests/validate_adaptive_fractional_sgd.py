import os
import sys

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import tensorflow as tf
from tensorflow import keras

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

from model.fractional.FractionalOptimizers import (
    FractionalSGD,
    AdaptiveFractionalSGD,
    ACTIVE_BACKEND,
)
from model.fractional.FactionalCalculus import FractionalCalculus
from model.fair_comparison import AlphaAdapterCallback


print("=" * 64)
print("  AdaptiveFractionalSGD validation")
print("=" * 64)
print(f"  TensorFlow {tf.__version__} | backend: {ACTIVE_BACKEND}")


def section(title):
    print("\n" + "=" * 64)
    print(f"  {title}")
    print("=" * 64)


section("Test 1 - Construction sanity")
for bad_alpha in [0.0, -0.1, 1.5]:
    try:
        AdaptiveFractionalSGD(initial_alpha=bad_alpha)
        print(f"  FAIL: initial_alpha={bad_alpha} should have raised")
    except ValueError:
        print(f"  PASS: initial_alpha={bad_alpha} rejected (via parent)")

opt = AdaptiveFractionalSGD(
    learning_rate=0.01,
    initial_alpha=0.95,
    min_alpha=0.5,
    adaptation_strategy='decay',
    memory_length=10,
)
print(f"  Default construction OK -- alpha={opt.alpha}, M={opt.memory_length}, "
      f"strategy='{opt._adaptation_strategy}'")
assert opt.alpha == 0.95
assert opt._min_alpha == 0.5
assert opt._adaptation_strategy == 'decay'
print("  PASS: defaults stored correctly")


section("Test 2 - GL weights match FractionalCalculus")
for alpha in [0.1, 0.3, 0.5, 0.9, 1.0]:
    opt = AdaptiveFractionalSGD(initial_alpha=alpha, memory_length=8,
                                adaptation_strategy='none')
    expected = FractionalCalculus.compute_gl_weights(alpha, 8)
    assert np.allclose(opt.omega, expected), f"Mismatch at alpha={alpha}"
    print(f"  PASS: alpha={alpha}, w_1={opt.omega[1]:+.4f}")


section("Test 3 - adaptation_strategy='none' freezes alpha")
opt = AdaptiveFractionalSGD(initial_alpha=0.9, min_alpha=0.5,
                            adaptation_strategy='none', memory_length=5)
initial_alpha = opt.alpha
for epoch in range(200):
    opt.adapt_alpha(epoch=epoch, current_loss=0.1)
assert opt.alpha == initial_alpha, \
    f"alpha drifted: {initial_alpha} -> {opt.alpha}"
print(f"  PASS: alpha stayed at {opt.alpha} for 200 epochs")


section("Test 4 - adaptation_strategy='decay' linear interpolation")
opt = AdaptiveFractionalSGD(initial_alpha=0.95, min_alpha=0.5,
                            adaptation_strategy='decay', memory_length=5)

sampled = []
for epoch in [0, 25, 50, 75, 100, 150]:
    opt.adapt_alpha(epoch=epoch)
    sampled.append((epoch, opt.alpha))
    progress = min(epoch / 100.0, 1.0)
    expected = 0.95 - progress * (0.95 - 0.5)
    expected = max(expected, 0.5)
    print(f"  epoch={epoch:3d}  alpha={opt.alpha:.4f}  expected={expected:.4f}")
    assert abs(opt.alpha - expected) < 1e-6, \
        f"Linear schedule violated at epoch {epoch}"

print("  PASS: linear decay 0.95 -> 0.5 verified")


section("Test 5 - alpha hits min_alpha at epoch=100 and stays")
opt = AdaptiveFractionalSGD(initial_alpha=0.9, min_alpha=0.3,
                            adaptation_strategy='decay', memory_length=5)
for epoch in [99, 100, 150, 500]:
    opt.adapt_alpha(epoch=epoch)
    print(f"  epoch={epoch:3d}  alpha={opt.alpha:.4f}")
assert abs(opt.alpha - 0.3) < 1e-6
print("  PASS: alpha clamped at min_alpha for large epoch")


section("Test 6 - AlphaAdapterCallback drives alpha during fit")

model = keras.Sequential([
    keras.layers.Dense(1, input_shape=(2,), activation='sigmoid')
])
opt = AdaptiveFractionalSGD(learning_rate=0.001,
                            initial_alpha=0.95, min_alpha=0.5,
                            adaptation_strategy='decay', memory_length=3)
model.compile(optimizer=opt, loss='binary_crossentropy')

np.random.seed(0)
X = np.random.randn(32, 2).astype(np.float32)
y = (X.sum(axis=1) > 0).astype(np.float32).reshape(-1, 1)

cb = AlphaAdapterCallback(opt)
history = model.fit(X, y, epochs=10, batch_size=8, verbose=0, callbacks=[cb])

expected_trajectory = [
    max(0.5, 0.95 - (e / 100.0) * (0.95 - 0.5)) for e in range(10)
]
print(f"  cb.alpha_history: {[round(a,4) for a in cb.alpha_history]}")
print(f"  expected:         {[round(a,4) for a in expected_trajectory]}")
for got, exp in zip(cb.alpha_history, expected_trajectory):
    assert abs(got - exp) < 1e-4, f"Mismatch: got={got}, expected={exp}"
print("  PASS: callback fired adapt_alpha each epoch and schedule matched")


section("Test 7 - Parity with FractionalSGD when strategy='none'")
var_adapt = tf.Variable([1.0, 2.0, 3.0])
var_frac = tf.Variable([1.0, 2.0, 3.0])

opt_adapt = AdaptiveFractionalSGD(learning_rate=0.01, initial_alpha=0.5,
                                  adaptation_strategy='none', memory_length=4)
opt_frac = FractionalSGD(learning_rate=0.01, alpha=0.5, memory_length=4)

np.random.seed(7)
for step in range(30):
    g = tf.constant(np.random.randn(3).astype(np.float32))
    opt_adapt.apply_gradients([(g, var_adapt)])
    opt_frac.apply_gradients([(g, var_frac)])

diff = float(tf.reduce_max(tf.abs(var_adapt - var_frac)))
print(f"  AdaptiveFractionalSGD(strategy=none) final: {var_adapt.numpy()}")
print(f"  FractionalSGD                       final: {var_frac.numpy()}")
print(f"  max abs diff over 30 steps = {diff:.2e}")
assert diff < 1e-6, f"Parity broken: diff={diff}"
print("  PASS: behaves identically to FractionalSGD when no adaptation")


print("\n" + "=" * 64)
print("  ALL AdaptiveFractionalSGD TESTS PASSED")
print("=" * 64)
