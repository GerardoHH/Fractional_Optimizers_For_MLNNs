import tensorflow as tf

__all__ = ["KERAS_MAJOR", "HAS_LEGACY_OPTIMIZER_API", "reset_metric", "keras_version"]


def keras_version() -> str:
    try:
        import keras
        return keras.__version__
    except Exception:
        return tf.keras.__version__


KERAS_MAJOR = int(keras_version().split(".")[0])

HAS_LEGACY_OPTIMIZER_API = hasattr(tf.keras.optimizers.Optimizer, "_resource_apply_dense")


def reset_metric(metric) -> None:
    if hasattr(metric, "reset_state"):
        metric.reset_state()
    else:
        metric.reset_states()
