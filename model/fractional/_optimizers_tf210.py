import numpy as np
import tensorflow as tf
from tensorflow.keras.optimizers import Optimizer
from typing import Optional

from model.fractional.FactionalCalculus import FractionalCalculus


class FractionalSGD(Optimizer):
    
    def __init__(
        self,
        learning_rate: float = 0.01,
        alpha: float = 0.9,
        memory_length: int = 10,
        momentum: float = 0.0,
        nesterov: bool = False,
        name: str = "FractionalSGD",
        **kwargs
    ):
        super(FractionalSGD, self).__init__(name=name, **kwargs)
        
        if not 0 < alpha <= 1:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        
        self._set_hyper('learning_rate', learning_rate)
        
        self._alpha = alpha
        self._memory_length = memory_length
        self._momentum_value = momentum
        self._nesterov = nesterov
        
        self._omega = FractionalCalculus.compute_gl_weights(alpha, memory_length)
    
    def _create_slots(self, var_list):
        for i in range(self._memory_length):
            for var in var_list:
                self.add_slot(var, f'grad_hist_{i}')
        
        for var in var_list:
            self.add_slot(var, 'hist_count', initializer='zeros')
        
        if self._momentum_value > 0:
            for var in var_list:
                self.add_slot(var, 'momentum')
    
    def _resource_apply_dense(self, grad, var, apply_state=None):
        lr = self._decayed_lr(var.dtype)
        
        hist_count_var = self.get_slot(var, 'hist_count')
        hist_count = hist_count_var
        
        frac_grad = tf.cast(self._omega[0], var.dtype) * grad
        
        for j in range(1, self._memory_length):
            hist_slot = self.get_slot(var, f'grad_hist_{j-1}')
            omega_j = tf.cast(self._omega[j], var.dtype)
            should_add = tf.cast(hist_count >= j, var.dtype)
            frac_grad = frac_grad + should_add * omega_j * hist_slot
        
        for j in range(self._memory_length - 1, 0, -1):
            older_slot = self.get_slot(var, f'grad_hist_{j-1}')
            newer_slot = self.get_slot(var, f'grad_hist_{j}')
            newer_slot.assign(older_slot)
        
        hist_0 = self.get_slot(var, 'grad_hist_0')
        hist_0.assign(grad)
        
        new_count = tf.minimum(hist_count + 1, self._memory_length)
        hist_count_var.assign(tf.cast(new_count, hist_count_var.dtype))
        
        if self._momentum_value > 0:
            momentum_var = self.get_slot(var, 'momentum')
            momentum = tf.cast(self._momentum_value, var.dtype)
            new_momentum = momentum * momentum_var + frac_grad
            momentum_var.assign(new_momentum)
            
            if self._nesterov:
                update = momentum * new_momentum + frac_grad
            else:
                update = new_momentum
        else:
            update = frac_grad
        
        return var.assign_sub(lr * update)
    
    def _resource_apply_sparse(self, grad, var, indices, apply_state=None):
        raise NotImplementedError("Sparse gradients not supported")
    
    def update_alpha(self, new_alpha: float) -> None:
        if not 0 < new_alpha <= 1:
            raise ValueError(f"alpha must be in (0, 1], got {new_alpha}")
        self._alpha = new_alpha
        self._omega = FractionalCalculus.compute_gl_weights(new_alpha, self._memory_length)
    
    @property
    def alpha(self) -> float:
        return self._alpha
    
    @property
    def memory_length(self) -> int:
        return self._memory_length
    
    @property
    def omega(self) -> np.ndarray:
        return self._omega
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'learning_rate': self._serialize_hyperparameter('learning_rate'),
            'alpha': self._alpha,
            'memory_length': self._memory_length,
            'momentum': self._momentum_value,
            'nesterov': self._nesterov
        })
        return config


class FractionalAdam(Optimizer):
    
    def __init__(
        self,
        learning_rate: float = 0.001,
        alpha: float = 0.9,
        beta_1: float = 0.9,
        beta_2: float = 0.999,
        epsilon: float = 1e-7,
        memory_length: int = 10,
        amsgrad: bool = False,
        name: str = "FractionalAdam",
        **kwargs
    ):
        super(FractionalAdam, self).__init__(name=name, **kwargs)
        
        if not 0 < alpha <= 1:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        
        self._set_hyper('learning_rate', learning_rate)
        self._set_hyper('beta_1', beta_1)
        self._set_hyper('beta_2', beta_2)
        self._set_hyper('epsilon', epsilon)
        
        self._alpha = alpha
        self._memory_length = memory_length
        self._amsgrad = amsgrad
        
        self._omega = FractionalCalculus.compute_gl_weights(alpha, memory_length)
    
    def _create_slots(self, var_list):
        for var in var_list:
            self.add_slot(var, 'm')
            self.add_slot(var, 'v')
            if self._amsgrad:
                self.add_slot(var, 'vhat')
        
        for i in range(self._memory_length):
            for var in var_list:
                self.add_slot(var, f'grad_hist_{i}')
        
        for var in var_list:
            self.add_slot(var, 'hist_count', initializer='zeros')
    
    def _resource_apply_dense(self, grad, var, apply_state=None):
        lr = self._decayed_lr(var.dtype)
        beta_1 = self._get_hyper('beta_1', var.dtype)
        beta_2 = self._get_hyper('beta_2', var.dtype)
        epsilon = self._get_hyper('epsilon', var.dtype)
        
        hist_count_var = self.get_slot(var, 'hist_count')
        hist_count = hist_count_var
        
        frac_grad = tf.cast(self._omega[0], var.dtype) * grad
        
        for j in range(1, self._memory_length):
            hist_slot = self.get_slot(var, f'grad_hist_{j-1}')
            omega_j = tf.cast(self._omega[j], var.dtype)
            should_add = tf.cast(hist_count >= j, var.dtype)
            frac_grad = frac_grad + should_add * omega_j * hist_slot
        
        for j in range(self._memory_length - 1, 0, -1):
            older_slot = self.get_slot(var, f'grad_hist_{j-1}')
            newer_slot = self.get_slot(var, f'grad_hist_{j}')
            newer_slot.assign(older_slot)
        
        hist_0 = self.get_slot(var, 'grad_hist_0')
        hist_0.assign(grad)
        
        new_count = tf.minimum(hist_count + 1, self._memory_length)
        hist_count_var.assign(tf.cast(new_count, hist_count_var.dtype))
        
        m = self.get_slot(var, 'm')
        v = self.get_slot(var, 'v')
        
        local_step = tf.cast(self.iterations + 1, var.dtype)
        
        m_new = beta_1 * m + (1.0 - beta_1) * frac_grad
        v_new = beta_2 * v + (1.0 - beta_2) * tf.square(frac_grad)
        
        m_hat = m_new / (1.0 - tf.pow(beta_1, local_step))
        v_hat = v_new / (1.0 - tf.pow(beta_2, local_step))
        
        if self._amsgrad:
            vhat_slot = self.get_slot(var, 'vhat')
            v_hat = tf.maximum(vhat_slot, v_hat)
            vhat_slot.assign(v_hat)
        
        m.assign(m_new)
        v.assign(v_new)
        
        var_update = lr * m_hat / (tf.sqrt(v_hat) + epsilon)
        return var.assign_sub(var_update)
    
    def _resource_apply_sparse(self, grad, var, indices, apply_state=None):
        raise NotImplementedError("Sparse gradients not supported")
    
    def update_alpha(self, new_alpha: float) -> None:
        if not 0 < new_alpha <= 1:
            raise ValueError(f"alpha must be in (0, 1], got {new_alpha}")
        self._alpha = new_alpha
        self._omega = FractionalCalculus.compute_gl_weights(new_alpha, self._memory_length)
    
    @property
    def alpha(self) -> float:
        return self._alpha
    
    @property
    def memory_length(self) -> int:
        return self._memory_length
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'learning_rate': self._serialize_hyperparameter('learning_rate'),
            'alpha': self._alpha,
            'beta_1': self._serialize_hyperparameter('beta_1'),
            'beta_2': self._serialize_hyperparameter('beta_2'),
            'epsilon': self._serialize_hyperparameter('epsilon'),
            'memory_length': self._memory_length,
            'amsgrad': self._amsgrad
        })
        return config


class FractionalRMSProp(Optimizer):

    def __init__(
        self,
        learning_rate: float = 0.001,
        alpha: float = 0.9,
        rho: float = 0.9,
        epsilon: float = 1e-7,
        memory_length: int = 10,
        name: str = "FractionalRMSProp",
        **kwargs
    ):
        super(FractionalRMSProp, self).__init__(name=name, **kwargs)

        if not 0 < alpha <= 1:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        if not 0 <= rho < 1:
            raise ValueError(f"rho must be in [0, 1), got {rho}")

        self._set_hyper('learning_rate', learning_rate)
        self._set_hyper('rho', rho)
        self._set_hyper('epsilon', epsilon)

        self._alpha = alpha
        self._memory_length = memory_length

        self._omega = FractionalCalculus.compute_gl_weights(alpha, memory_length)

    def _create_slots(self, var_list):
        for var in var_list:
            self.add_slot(var, 'v')

        for i in range(self._memory_length):
            for var in var_list:
                self.add_slot(var, f'grad_hist_{i}')

        for var in var_list:
            self.add_slot(var, 'hist_count', initializer='zeros')

    def _resource_apply_dense(self, grad, var, apply_state=None):
        lr = self._decayed_lr(var.dtype)
        rho = self._get_hyper('rho', var.dtype)
        epsilon = self._get_hyper('epsilon', var.dtype)

        hist_count_var = self.get_slot(var, 'hist_count')
        hist_count = hist_count_var

        frac_grad = tf.cast(self._omega[0], var.dtype) * grad

        for j in range(1, self._memory_length):
            hist_slot = self.get_slot(var, f'grad_hist_{j-1}')
            omega_j = tf.cast(self._omega[j], var.dtype)
            should_add = tf.cast(hist_count >= j, var.dtype)
            frac_grad = frac_grad + should_add * omega_j * hist_slot

        for j in range(self._memory_length - 1, 0, -1):
            older_slot = self.get_slot(var, f'grad_hist_{j-1}')
            newer_slot = self.get_slot(var, f'grad_hist_{j}')
            newer_slot.assign(older_slot)

        hist_0 = self.get_slot(var, 'grad_hist_0')
        hist_0.assign(grad)

        new_count = tf.minimum(hist_count + 1, self._memory_length)
        hist_count_var.assign(tf.cast(new_count, hist_count_var.dtype))

        v = self.get_slot(var, 'v')
        v_new = rho * v + (1.0 - rho) * tf.square(frac_grad)
        v.assign(v_new)

        update = lr * frac_grad / (tf.sqrt(v_new) + epsilon)
        return var.assign_sub(update)

    def _resource_apply_sparse(self, grad, var, indices, apply_state=None):
        raise NotImplementedError("Sparse gradients not supported")

    def update_alpha(self, new_alpha: float) -> None:
        if not 0 < new_alpha <= 1:
            raise ValueError(f"alpha must be in (0, 1], got {new_alpha}")
        self._alpha = new_alpha
        self._omega = FractionalCalculus.compute_gl_weights(new_alpha, self._memory_length)

    @property
    def alpha(self) -> float:
        return self._alpha

    @property
    def memory_length(self) -> int:
        return self._memory_length

    @property
    def omega(self) -> np.ndarray:
        return self._omega

    def get_config(self):
        config = super().get_config()
        config.update({
            'learning_rate': self._serialize_hyperparameter('learning_rate'),
            'alpha': self._alpha,
            'rho': self._serialize_hyperparameter('rho'),
            'epsilon': self._serialize_hyperparameter('epsilon'),
            'memory_length': self._memory_length
        })
        return config


class AdaptiveFractionalSGD(FractionalSGD):
    
    def __init__(
        self,
        learning_rate: float = 0.01,
        initial_alpha: float = 0.95,
        min_alpha: float = 0.5,
        alpha_decay: float = 0.95,
        adaptation_strategy: str = 'none',
        memory_length: int = 10,
        name: str = "AdaptiveFractionalSGD",
        **kwargs
    ):
        super(AdaptiveFractionalSGD, self).__init__(
            learning_rate=learning_rate,
            alpha=initial_alpha,
            memory_length=memory_length,
            name=name,
            **kwargs
        )
        self._initial_alpha = initial_alpha
        self._min_alpha = min_alpha
        self._alpha_decay = alpha_decay
        self._adaptation_strategy = adaptation_strategy
        self._best_loss = float('inf')
        self._wait = 0
        self._patience = 5
    
    def adapt_alpha(self, current_loss=None, epoch=None):
        if self._adaptation_strategy == 'none':
            return
        elif self._adaptation_strategy == 'decay' and epoch is not None:
            progress = min(epoch / 100, 1.0)
            new_alpha = self._initial_alpha - progress * (self._initial_alpha - self._min_alpha)
            self.update_alpha(max(new_alpha, self._min_alpha))
        elif self._adaptation_strategy == 'loss_based' and current_loss is not None:
            if current_loss < self._best_loss:
                self._best_loss = current_loss
                self._wait = 0
            else:
                self._wait += 1
                if self._wait >= self._patience:
                    self.update_alpha(max(self._min_alpha, self._alpha * self._alpha_decay))
                    self._wait = 0


def create_fractional_optimizer(
    optimizer_type: str = 'sgd',
    learning_rate: float = 0.01,
    alpha: float = 0.9,
    memory_length: int = 10,
    **kwargs
):
    opt = optimizer_type.lower()
    if opt == 'sgd':
        return FractionalSGD(learning_rate=learning_rate, alpha=alpha,
                            memory_length=memory_length, **kwargs)
    elif opt == 'adam':
        return FractionalAdam(learning_rate=learning_rate, alpha=alpha,
                             memory_length=memory_length, **kwargs)
    elif opt == 'rmsprop':
        return FractionalRMSProp(learning_rate=learning_rate, alpha=alpha,
                                 memory_length=memory_length, **kwargs)
    elif opt == 'adaptive_sgd':
        return AdaptiveFractionalSGD(learning_rate=learning_rate, initial_alpha=alpha,
                                     memory_length=memory_length, **kwargs)
    else:
        raise ValueError(
            f"Unknown optimizer type: '{optimizer_type}'. "
            f"Supported: 'sgd', 'adam', 'rmsprop', 'adaptive_sgd'."
        )
