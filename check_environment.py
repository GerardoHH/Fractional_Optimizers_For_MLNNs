import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

REQUIRED = ["numpy", "scipy", "sklearn", "tensorflow"]
OPTIONAL = {"matplotlib": "figures (demo2 --plot, experiments/plot_*.py)",
            "ucimlrepo": "the 23 benchmarks not bundled with scikit-learn"}
problems = []


def line(label, value, ok=True):
    print(f"  {'OK  ' if ok else 'MISS'}  {label:22} {value}")


print("=" * 70)
print("Fractional Optimizers for MLNNs -- environment check")
print("=" * 70)
print(f"\nPython {sys.version.split()[0]}  ({sys.executable})")
print(f"Conda env: {os.environ.get('CONDA_DEFAULT_ENV', '(not a conda env)')}\n")

print("Required packages")
for mod in REQUIRED:
    try:
        m = __import__(mod)
        line(mod, getattr(m, "__version__", "?"))
    except ImportError:
        line(mod, "NOT INSTALLED", ok=False)
        problems.append(mod)

print("\nOptional packages")
for mod, why in OPTIONAL.items():
    try:
        m = __import__(mod)
        line(mod, getattr(m, "__version__", "?"))
    except ImportError:
        line(mod, f"absent -- needed for {why}", ok=False)

if problems:
    print(f"\nMissing required packages: {', '.join(problems)}")
    print("Install with:  conda env create -f environment-paper.yml   (paper stack)")
    print("           or: conda env create -f environment.yml         (modern stack)")
    sys.exit(1)

import tensorflow as tf

from model._compat import keras_version
from model.fractional.FractionalOptimizers import ACTIVE_BACKEND

print("\nTensorFlow")
line("version", tf.__version__)
line("keras", keras_version())
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    line("GPU", f"{len(gpus)} device(s): {[g.name for g in gpus]}")
    line("built with CUDA", str(tf.test.is_built_with_cuda()))
else:
    line("GPU", "none detected -- running on CPU (the three demos are CPU-friendly)")

print("\nFractional optimizer backend")
line("ACTIVE_BACKEND", ACTIVE_BACKEND)
if ACTIVE_BACKEND == "tf210":
    print("        This is the stack the paper's numbers were produced with.")
else:
    print("        Qualitative findings reproduce; exact values of Tables 3-5 do not.")
    print("        Use environment-paper.yml for bit-level reproduction.")

print("\nProject imports")
try:
    from Datasource.DatasetsLoader import load_dataset
    from model.fair_comparison import FairComparisonRunner
    from model.fractional.FactionalCalculus import FractionalCalculus
    import paper_configs
    line("library", "importable")
    line("paper_configs", f"{len(paper_configs.CONFIGS)} benchmark configurations")
    w = FractionalCalculus.compute_gl_weights(0.7, 5)
    ok = abs(float(w[0]) - 1.0) < 1e-9 and abs(float(w[1]) + 0.7) < 1e-6
    line("GL coefficients", f"c0={w[0]:.1f} c1={w[1]:+.4f}  (P1 holds: {ok})", ok)
    if not ok:
        problems.append("GL")
except Exception as exc:
    line("library", f"FAILED: {exc}", ok=False)
    problems.append("imports")

print("\nOffline datasets (bundled with scikit-learn, used by the three demos)")
try:
    from Datasource.DatasetsLoader import load_dataset
    for alias, name in [("IRIS", "iris"), ("WINE", "wine"),
                        ("WDBC", "breast_cancer"), ("DIGITS", "digits")]:
        d = load_dataset(name)
        line(alias, f"train {d['X_train'].shape}  {d['info']['n_classes']} classes")
except Exception as exc:
    line("datasets", f"FAILED: {exc}", ok=False)
    problems.append("datasets")

print()
print("=" * 70)
if problems:
    print("ENVIRONMENT INCOMPLETE -- see the lines marked MISS above")
    sys.exit(1)
print("ENVIRONMENT OK")
print("Next:  python tests/test_gl_properties.py")
print("       python demos/demo1_two_pass_protocol.py")
print("=" * 70)
