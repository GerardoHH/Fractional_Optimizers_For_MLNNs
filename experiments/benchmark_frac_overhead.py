import argparse
import csv
import gc
import json
import os
import statistics
import time
from datetime import datetime

import numpy as np
import tensorflow as tf
from tensorflow import keras

GLOBAL_SEED = 0


def set_seeds(seed: int = GLOBAL_SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


PAPER_DATASETS = {
    "breast_cancer": (569, 30, 2),
    "sonar": (208, 60, 2),
    "australian": (690, 14, 2),
    "ionosphere": (351, 34, 2),
}


def load_dataset(name: str):
    n, d, c = PAPER_DATASETS[name]
    rng = np.random.default_rng(GLOBAL_SEED)
    X = rng.standard_normal((n, d)).astype(np.float32)
    y = rng.integers(0, c, size=(n,))
    split = int(0.7 * n)
    y_cat = keras.utils.to_categorical(y, c) if c > 2 else y.astype(np.float32)
    return X[:split], y_cat[:split], X[split:], y_cat[split:], c


class FractionalSGD(keras.optimizers.Optimizer):

    def __init__(self, learning_rate=0.01, alpha=0.5, memory=10,
                 name="FractionalSGD", **kwargs):
        super().__init__(name, **kwargs)
        self._set_hyper("learning_rate", kwargs.get("lr", learning_rate))
        self.alpha = float(alpha)
        self.M = int(memory)
        w = np.zeros(self.M, dtype=np.float32)
        w[0] = 1.0
        for j in range(1, self.M):
            w[j] = (1.0 - (self.alpha + 1.0) / j) * w[j - 1]
        self._gl_coeffs_np = w

    def _create_slots(self, var_list):
        for var in var_list:
            self.add_slot(var, "gbuf", initializer="zeros",
                          shape=(self.M,) + tuple(var.shape))

    def _resource_apply_dense(self, grad, var, apply_state=None):
        var_dtype = var.dtype.base_dtype
        lr_t = self._decayed_lr(var_dtype)
        buf = self.get_slot(var, "gbuf")

        t = tf.cast(self.iterations, tf.int32)
        pos = tf.math.mod(t, self.M)

        write_op = buf.scatter_nd_update(
            indices=tf.reshape(pos, [1, 1]),
            updates=tf.expand_dims(tf.cast(grad, var_dtype), 0),
        )

        with tf.control_dependencies([write_op]):
            idx = tf.math.mod(pos - tf.range(self.M), self.M)
            grads_hist = tf.gather(buf, idx)

            w = tf.cast(tf.constant(self._gl_coeffs_np), var_dtype)
            w = tf.reshape(w, [self.M] + [1] * len(var.shape))
            frac_grad = tf.reduce_sum(w * grads_hist, axis=0)

            return var.assign_sub(lr_t * frac_grad,
                                  use_locking=self._use_locking,
                                  read_value=False)

    def _resource_apply_sparse(self, grad, var, indices, apply_state=None):
        raise NotImplementedError(
            "FractionalSGD does not support sparse gradients; "
            "MLNN layers produce dense gradients only.")

    def get_config(self):
        config = super().get_config()
        config.update({
            "learning_rate": self._serialize_hyperparameter("learning_rate"),
            "alpha": self.alpha,
            "memory": self.M,
        })
        return config


class MorphologicalLayer(keras.layers.Layer):

    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.units = units

    def build(self, input_shape):
        d = int(input_shape[-1])
        self.w_min = self.add_weight(
            name="w_min", shape=(self.units, d),
            initializer=keras.initializers.RandomUniform(-1.0, 0.0),
            trainable=True)
        self.w_max = self.add_weight(
            name="w_max", shape=(self.units, d),
            initializer=keras.initializers.RandomUniform(0.0, 1.0),
            trainable=True)

    def call(self, x):
        x_e = tf.expand_dims(x, 1)
        lower = x_e - self.w_min
        upper = self.w_max - x_e
        inner = tf.minimum(lower, upper)
        outer = tf.reduce_min(inner, axis=-1)
        return tf.tanh(outer)


def build_mlnn(input_dim: int, n_classes: int, k_neurons: int = 500) -> keras.Model:
    inputs = keras.Input(shape=(input_dim,))
    h = MorphologicalLayer(k_neurons)(inputs)
    if n_classes == 2:
        outputs = keras.layers.Dense(1, activation="sigmoid")(h)
    else:
        outputs = keras.layers.Dense(n_classes, activation="softmax")(h)
    return keras.Model(inputs, outputs)


class EpochTimer(keras.callbacks.Callback):

    def __init__(self):
        super().__init__()
        self.epoch_times = []

    def on_epoch_begin(self, epoch, logs=None):
        self._t0 = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.epoch_times.append(time.perf_counter() - self._t0)


def gpu_available() -> bool:
    return len(tf.config.list_physical_devices("GPU")) > 0


def reset_gpu_peak() -> None:
    if gpu_available():
        try:
            tf.config.experimental.reset_memory_stats("GPU:0")
        except Exception:
            pass


def gpu_peak_mb() -> float:
    if not gpu_available():
        return -1.0
    try:
        info = tf.config.experimental.get_memory_info("GPU:0")
        return info["peak"] / (1024.0 ** 2)
    except Exception:
        return -1.0


def run_one(dataset: str, optimizer_kind: str, alpha: float, memory: int,
            epochs: int, batch_size: int, lr: float, k_neurons: int,
            warmup_epochs: int = 5) -> dict:
    tf.keras.backend.clear_session()
    gc.collect()
    set_seeds(GLOBAL_SEED)

    X_train, y_train, X_test, y_test, n_classes = load_dataset(dataset)
    model = build_mlnn(X_train.shape[1], n_classes, k_neurons)

    if optimizer_kind == "sgd":
        opt = keras.optimizers.SGD(learning_rate=lr)
    elif optimizer_kind == "frac":
        opt = FractionalSGD(learning_rate=lr, alpha=alpha, memory=memory)
    else:
        raise ValueError(optimizer_kind)

    loss = "binary_crossentropy" if n_classes == 2 else "categorical_crossentropy"
    model.compile(optimizer=opt, loss=loss, metrics=["accuracy"])

    timer = EpochTimer()
    reset_gpu_peak()
    t_total0 = time.perf_counter()
    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size,
              verbose=0, callbacks=[timer], shuffle=True)
    total_time = time.perf_counter() - t_total0
    peak_mb = gpu_peak_mb()

    steady = timer.epoch_times[warmup_epochs:] if len(timer.epoch_times) > warmup_epochs \
        else timer.epoch_times
    _, test_acc = model.evaluate(X_test, y_test, verbose=0)

    return {
        "dataset": dataset,
        "optimizer": optimizer_kind,
        "alpha": alpha if optimizer_kind == "frac" else None,
        "M": memory if optimizer_kind == "frac" else None,
        "epochs": epochs,
        "total_time_s": round(total_time, 3),
        "epoch_time_mean_s": round(statistics.mean(steady), 5),
        "epoch_time_std_s": round(statistics.stdev(steady), 5) if len(steady) > 1 else 0.0,
        "epoch_time_median_s": round(statistics.median(steady), 5),
        "gpu_peak_mb": round(peak_mb, 1),
        "test_acc": round(float(test_acc), 4),
    }


BENCH_CONFIGS = [
    {"dataset": "breast_cancer", "alpha": 0.2, "M": 30},
    {"dataset": "sonar",         "alpha": 0.1, "M": 5},
    {"dataset": "australian",    "alpha": 0.3, "M": 30},
    {"dataset": "ionosphere",    "alpha": 0.2, "M": 7},
]


def main():
    parser = argparse.ArgumentParser(description="SGD vs Fractional optimizer overhead benchmark")
    parser.add_argument("--epochs", type=int, default=500, help="epochs per run (paper: 500)")
    parser.add_argument("--repeats", type=int, default=3, help="repetitions per config (median reported)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--k-neurons", type=int, default=500, help="morphological neurons (paper: 500)")
    parser.add_argument("--smoke", action="store_true", help="quick sanity check (20 epochs, 1 repeat, 2 configs)")
    parser.add_argument("--outdir", type=str, default="benchmark_results")
    args = parser.parse_args()

    if args.smoke:
        args.epochs, args.repeats = 20, 1
        configs = BENCH_CONFIGS[:2]
    else:
        configs = BENCH_CONFIGS

    os.makedirs(args.outdir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 78)
    print(f"Fractional overhead benchmark | TF {tf.__version__} | "
          f"GPU: {gpu_available()} | epochs={args.epochs} | repeats={args.repeats}")
    print("=" * 78)

    all_rows = []
    summary = []

    for cfg in configs:
        ds, alpha, M = cfg["dataset"], cfg["alpha"], cfg["M"]
        results = {"sgd": [], "frac": []}

        for kind in ("sgd", "frac"):
            for r in range(args.repeats):
                tag = "(a=%.1f, M=%d)" % (alpha, M) if kind == "frac" else ""
                print(f"[{ds}] {kind.upper():4s} {tag:14s} "
                      f"run {r + 1}/{args.repeats} ...", end=" ", flush=True)
                row = run_one(ds, kind, alpha, M, args.epochs,
                              args.batch_size, args.lr, args.k_neurons)
                row["repeat"] = r
                results[kind].append(row)
                all_rows.append(row)
                print(f"epoch={row['epoch_time_mean_s']:.4f}s  "
                      f"total={row['total_time_s']:.1f}s  "
                      f"peak={row['gpu_peak_mb']:.0f}MB  "
                      f"acc={row['test_acc']:.4f}")

        def med(k, key):
            return statistics.median(r[key] for r in results[k])

        t_sgd, t_frac = med("sgd", "epoch_time_mean_s"), med("frac", "epoch_time_mean_s")
        m_sgd, m_frac = med("sgd", "gpu_peak_mb"), med("frac", "gpu_peak_mb")
        time_ovh = 100.0 * (t_frac - t_sgd) / t_sgd
        mem_ovh = 100.0 * (m_frac - m_sgd) / m_sgd if m_sgd > 0 else float("nan")

        summary.append({
            "dataset": ds, "alpha": alpha, "M": M,
            "epoch_time_sgd_s": round(t_sgd, 5),
            "epoch_time_frac_s": round(t_frac, 5),
            "time_overhead_pct": round(time_ovh, 2),
            "gpu_peak_sgd_mb": round(m_sgd, 1),
            "gpu_peak_frac_mb": round(m_frac, 1),
            "mem_overhead_pct": round(mem_ovh, 2) if m_sgd > 0 else None,
        })

    print("\n" + "=" * 78)
    print("SUMMARY (median over repeats, warm-up epochs excluded)")
    print("=" * 78)
    hdr = f"{'Dataset':<14}{'(a, M)':<12}{'t/epoch SGD':<13}{'t/epoch Frac':<14}{'Time ovh':<10}{'Mem ovh':<9}"
    print(hdr)
    print("-" * len(hdr))
    for s in summary:
        mem = f"{s['mem_overhead_pct']:.1f}%" if s["mem_overhead_pct"] is not None else "n/a"
        print(f"{s['dataset']:<14}({s['alpha']}, {s['M']:<3})   "
              f"{s['epoch_time_sgd_s']:<13.4f}{s['epoch_time_frac_s']:<14.4f}"
              f"{s['time_overhead_pct']:>6.1f}%   {mem:>7}")

    by_M = sorted(summary, key=lambda s: s["M"])
    print("\nResponse-letter placeholders:")
    print(f"  [X] (small M = {by_M[0]['M']}, {by_M[0]['dataset']}): "
          f"{by_M[0]['time_overhead_pct']:.1f}% time overhead")
    print(f"  [Y] (large M = {by_M[-1]['M']}, {by_M[-1]['dataset']}): "
          f"{by_M[-1]['time_overhead_pct']:.1f}% time overhead")

    csv_path = os.path.join(args.outdir, f"runs_{stamp}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    json_path = os.path.join(args.outdir, f"summary_{stamp}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"config": vars(args), "tf_version": tf.__version__,
                   "gpu": gpu_available(), "summary": summary}, f, indent=2)

    print(f"\nSaved: {csv_path}\nSaved: {json_path}")


if __name__ == "__main__":
    main()
