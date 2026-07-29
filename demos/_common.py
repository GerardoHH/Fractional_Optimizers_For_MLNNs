import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from Datasource.DatasetsLoader import load_dataset
from model.fair_comparison import FairComparisonRunner, set_all_seeds
from model.fractional.FractionalOptimizers import ACTIVE_BACKEND


def banner(title: str) -> None:
    import tensorflow as tf
    from model._compat import keras_version

    print("=" * 78)
    print(title)
    print("=" * 78)
    print(f"TensorFlow {tf.__version__} | Keras {keras_version()} | "
          f"fractional backend: {ACTIVE_BACKEND}")
    if ACTIVE_BACKEND != "tf210":
        print("NOTE: the paper's numbers were produced on TensorFlow 2.10.1 / Keras 2.10.0.")
        print("      On this stack the QUALITATIVE findings reproduce (volume compression,")
        print("      accuracy preservation for the adaptive families); the exact values of")
        print("      Tables 3-5 do not, because RNG and reduction order differ.")
    print()


def hyperbox_volume_stats(model) -> dict:
    W_min, W_max = model.get_hyperbox_bounds()
    edges = (W_max - W_min).astype(np.float32)
    V = np.prod(edges, axis=1, dtype=np.float32)
    finite = np.isfinite(V) & (V > 0)
    n_ovf = int((~finite).sum())
    Vf = V[finite].astype(np.float64)
    if Vf.size == 0:
        return {"mean": 0.0, "median": 0.0, "geomean": 0.0,
                "n_ovf": n_ovf, "n_finite": 0}
    return {
        "mean": float(np.mean(Vf)),
        "median": float(np.median(Vf)),
        "geomean": float(np.exp(np.mean(np.log(Vf)))),
        "n_ovf": n_ovf,
        "n_finite": int(Vf.size),
    }


def compression_orders(v_base: float, v_frac: float) -> float:
    if v_base <= 0 or v_frac <= 0:
        return float("nan")
    return float(np.log10(v_base / v_frac))


def get_splits(dataset_name: str):
    d = load_dataset(dataset_name)
    C = int(d["info"]["n_classes"])
    X = lambda a: np.asarray(a, dtype=np.float32)
    Y = lambda a: np.asarray(a, dtype=np.float32 if C == 2 else np.int64)
    split = {
        "X_train": X(d["X_train"]), "y_train": Y(d["y_train"]),
        "X_val":   X(d["X_val"]),   "y_val":   Y(d["y_val"]),
        "X_test":  X(d["X_test"]),  "y_test":  Y(d["y_test"]),
        "n_classes": C,
        "info": d["info"],
    }
    for part in ("train", "val", "test"):
        y = split["y_" + part]
        expected = 2 if C == 2 else 1
        if y.ndim != expected:
            raise ValueError(
                f"{dataset_name}: y_{part} has ndim {y.ndim}, expected {expected} "
                f"for a {C}-class problem. The binary head is Dense(1), so binary "
                f"labels must keep shape (n, 1); Keras 2.10 rejects (n,)."
            )
    return split


def paired_run(split, family, lr, alpha, M, epochs, seed=42,
               units=20, batch_size=32, verbose=False):
    runner = FairComparisonRunner(morphological_units=units,
                                  num_classes=split["n_classes"], seed=seed)
    import contextlib, io as _io
    with contextlib.redirect_stdout(_io.StringIO()):
        runner.prepare(split["X_train"])

    out = {}
    for arm in ("base", "frac"):
        set_all_seeds(seed)
        if arm == "base":
            model = runner.create_baseline_model(optimizer_type=family,
                                                 learning_rate=lr)
        else:
            model = runner.create_fractional_model(optimizer_type=family,
                                                   learning_rate=lr,
                                                   alpha=alpha, memory_length=M)
        t0 = time.time()
        model.fit(split["X_train"], split["y_train"],
                  validation_data=(split["X_val"], split["y_val"]),
                  epochs=epochs, batch_size=batch_size, verbose=0)
        wall = time.time() - t0

        tr = model.evaluate(split["X_train"], split["y_train"], verbose=0)
        va = model.evaluate(split["X_val"], split["y_val"], verbose=0)
        te = model.evaluate(split["X_test"], split["y_test"], verbose=0)
        vol = hyperbox_volume_stats(model)
        out[arm] = {
            "train_acc": float(tr[1]), "val_acc": float(va[1]),
            "test_acc": float(te[1]), "gap": float(tr[1] - va[1]),
            "vol_mean": vol["mean"], "vol_geomean": vol["geomean"],
            "n_ovf": vol["n_ovf"], "wall_s": wall,
        }
        del model
    out["compression_orders"] = compression_orders(out["base"]["vol_mean"],
                                                   out["frac"]["vol_mean"])
    out["gap_delta"] = out["frac"]["gap"] - out["base"]["gap"]
    return out


def fmt_row(cells, widths):
    return "  ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w)
                     for i, (c, w) in enumerate(zip(cells, widths)))
