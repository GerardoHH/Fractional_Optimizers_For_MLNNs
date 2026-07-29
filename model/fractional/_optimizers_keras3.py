import numpy as np
import tensorflow as tf
from tensorflow import keras

from model.fractional.FactionalCalculus import FractionalCalculus


class _FractionalMixin:

    def _init_fractional(self, alpha, memory_length):
        if not 0 < alpha <= 1:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        if memory_length < 1:
            raise ValueError(f"memory_length must be >= 1, got {memory_length}")
        self._alpha = float(alpha)
        self._M = int(memory_length)
        self._omega = FractionalCalculus.compute_gl_weights(self._alpha, self._M)
        self._coef = tf.constant(self._omega)
        self._gbuffers = {}

    def _frac_grad(self, grad, var):
        key = var.name
        if key not in self._gbuffers:
            safe = key.replace(":", "_").replace("/", "_")
            self._gbuffers[key] = [
                tf.Variable(tf.zeros_like(var), trainable=False,
                            name=f"gl_hist_{k}_{safe}")
                for k in range(self._M)
            ]
        bufs = self._gbuffers[key]
        for k in range(self._M - 1, 0, -1):
            bufs[k].assign(bufs[k - 1])
        bufs[0].assign(grad)
        fg = self._coef[0] * bufs[0]
        for k in range(1, self._M):
            fg = fg + self._coef[k] * bufs[k]
        return fg

    def update_alpha(self, new_alpha):
        if not 0 < new_alpha <= 1:
            raise ValueError(f"alpha must be in (0, 1], got {new_alpha}")
        self._alpha = float(new_alpha)
        self._omega = FractionalCalculus.compute_gl_weights(self._alpha, self._M)
        self._coef = tf.constant(self._omega)

    @property
    def alpha(self):
        return self._alpha

    @property
    def memory_length(self):
        return self._M

    @property
    def omega(self):
        return self._omega


class FractionalSGD(_FractionalMixin, keras.optimizers.SGD):

    def __init__(self, learning_rate=0.01, alpha=0.9, memory_length=10, **kw):
        super().__init__(learning_rate=learning_rate, **kw)
        self._init_fractional(alpha, memory_length)

    def update_step(self, gradient, variable, learning_rate=None):
        fg = self._frac_grad(gradient, variable)
        try:
            return super().update_step(fg, variable, learning_rate)
        except TypeError:
            return super().update_step(fg, variable)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"alpha": self._alpha, "memory_length": self._M})
        return cfg


class FractionalAdam(_FractionalMixin, keras.optimizers.Adam):

    def __init__(self, learning_rate=0.001, alpha=0.9, memory_length=10, **kw):
        super().__init__(learning_rate=learning_rate, **kw)
        self._init_fractional(alpha, memory_length)

    def update_step(self, gradient, variable, learning_rate=None):
        fg = self._frac_grad(gradient, variable)
        try:
            return super().update_step(fg, variable, learning_rate)
        except TypeError:
            return super().update_step(fg, variable)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"alpha": self._alpha, "memory_length": self._M})
        return cfg


class FractionalRMSProp(_FractionalMixin, keras.optimizers.RMSprop):

    def __init__(self, learning_rate=0.001, alpha=0.9, rho=0.9,
                 memory_length=10, **kw):
        if not 0 <= rho < 1:
            raise ValueError(f"rho must be in [0, 1), got {rho}")
        super().__init__(learning_rate=learning_rate, rho=rho, **kw)
        self._init_fractional(alpha, memory_length)

    def update_step(self, gradient, variable, learning_rate=None):
        fg = self._frac_grad(gradient, variable)
        try:
            return super().update_step(fg, variable, learning_rate)
        except TypeError:
            return super().update_step(fg, variable)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"alpha": self._alpha, "memory_length": self._M})
        return cfg


class AdaptiveFractionalSGD(FractionalSGD):

    def __init__(self, learning_rate=0.01, initial_alpha=0.95, min_alpha=0.5,
                 alpha_decay=0.95, adaptation_strategy="none",
                 memory_length=10, **kw):
        super().__init__(learning_rate=learning_rate, alpha=initial_alpha,
                         memory_length=memory_length, **kw)
        self._initial_alpha = initial_alpha
        self._min_alpha = min_alpha
        self._alpha_decay = alpha_decay
        self._adaptation_strategy = adaptation_strategy
        self._best_loss = float("inf")
        self._wait = 0
        self._patience = 5

    def adapt_alpha(self, current_loss=None, epoch=None):
        if self._adaptation_strategy == "none":
            return
        if self._adaptation_strategy == "decay" and epoch is not None:
            progress = min(epoch / 100, 1.0)
            new_alpha = self._initial_alpha - progress * (self._initial_alpha - self._min_alpha)
            self.update_alpha(max(new_alpha, self._min_alpha))
        elif self._adaptation_strategy == "loss_based" and current_loss is not None:
            if current_loss < self._best_loss:
                self._best_loss = current_loss
                self._wait = 0
            else:
                self._wait += 1
                if self._wait >= self._patience:
                    self.update_alpha(max(self._min_alpha, self._alpha * self._alpha_decay))
                    self._wait = 0


def create_fractional_optimizer(optimizer_type="sgd", learning_rate=0.01,
                                alpha=0.9, memory_length=10, **kwargs):
    opt = optimizer_type.lower()
    if opt == "sgd":
        return FractionalSGD(learning_rate=learning_rate, alpha=alpha,
                             memory_length=memory_length, **kwargs)
    if opt == "adam":
        return FractionalAdam(learning_rate=learning_rate, alpha=alpha,
                              memory_length=memory_length, **kwargs)
    if opt == "rmsprop":
        return FractionalRMSProp(learning_rate=learning_rate, alpha=alpha,
                                 memory_length=memory_length, **kwargs)
    if opt == "adaptive_sgd":
        return AdaptiveFractionalSGD(learning_rate=learning_rate,
                                     initial_alpha=alpha,
                                     memory_length=memory_length, **kwargs)
    raise ValueError(
        f"Unknown optimizer type: '{optimizer_type}'. "
        f"Supported: 'sgd', 'adam', 'rmsprop', 'adaptive_sgd'."
    )
