import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from typing import Optional, Tuple, Dict, Union

from model.dendral.DendralLayer import MorphologicalDendrite
from model._compat import reset_metric
from model.fractional.FractionalOptimizers import (
    FractionalSGD,
    FractionalAdam,
    FractionalRMSProp,
    AdaptiveFractionalSGD,
)


class FractionalMLNN(Model):
    
    def __init__(
        self,
        morphological_units: int = 20,
        num_classes: int = 2,
        morphological_activation: str = 'tanh',
        **kwargs
    ):
        super(FractionalMLNN, self).__init__(**kwargs)
        
        self.morphological_units = morphological_units
        self.num_classes = num_classes
        
        self.morphological_layer = MorphologicalDendrite(
            units=morphological_units,
            activation=morphological_activation,
            use_softplus_offset=True
        )
        
        if num_classes == 2:
            self.output_layer = layers.Dense(1, activation='sigmoid')
        else:
            self.output_layer = layers.Dense(num_classes, activation='softmax')
        
        self.loss_tracker = keras.metrics.Mean(name='loss')
        if num_classes == 2:
            self.accuracy_tracker = keras.metrics.BinaryAccuracy(name='accuracy')
        else:
            self.accuracy_tracker = keras.metrics.SparseCategoricalAccuracy(name='accuracy')
    
    def call(self, inputs, training=None):
        x = self.morphological_layer(inputs, training=training)
        return self.output_layer(x)
    
    def compute_loss(self, y_true, y_pred):
        if self.num_classes == 2:
            loss = keras.losses.binary_crossentropy(y_true, y_pred)
        else:
            y_true_oh = tf.one_hot(
                tf.cast(tf.reshape(y_true, [-1]), tf.int32),
                depth=self.num_classes
            )
            loss = keras.losses.categorical_crossentropy(y_true_oh, y_pred)
        return tf.reduce_mean(loss)
    
    def train_step(self, data):
        x, y = data
        
        with tf.GradientTape() as tape:
            y_pred = self(x, training=True)
            loss = self.compute_loss(y, y_pred)
        
        gradients = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))
        
        self.loss_tracker.update_state(loss)
        self.accuracy_tracker.update_state(y, y_pred)
        
        return {
            'loss': self.loss_tracker.result(),
            'accuracy': self.accuracy_tracker.result()
        }
    
    def test_step(self, data):
        x, y = data
        
        y_pred = self(x, training=False)
        loss = self.compute_loss(y, y_pred)
        
        self.loss_tracker.update_state(loss)
        self.accuracy_tracker.update_state(y, y_pred)
        
        return {
            'loss': self.loss_tracker.result(),
            'accuracy': self.accuracy_tracker.result()
        }
    
    @property
    def metrics(self):
        return [self.loss_tracker, self.accuracy_tracker]
    
    def reset_metrics(self):
        for metric in self.metrics:
            reset_metric(metric)
    
    def get_hyperbox_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.morphological_layer.get_hyperbox_bounds()
    
    def get_hyperbox_statistics(self) -> Dict:
        W_min, W_max = self.get_hyperbox_bounds()
        volumes = np.prod(W_max - W_min, axis=1)
        
        return {
            'num_boxes': len(W_min),
            'mean_volume': float(np.mean(volumes)),
            'std_volume': float(np.std(volumes)),
            'min_volume': float(np.min(volumes)),
            'max_volume': float(np.max(volumes))
        }
    
    def get_config(self):
        return {
            'morphological_units': self.morphological_units,
            'num_classes': self.num_classes
        }


class FractionalOrderCallback(keras.callbacks.Callback):
    
    def __init__(
        self,
        optimizer,
        strategy: str = 'warmup',
        initial_alpha: float = 0.95,
        final_alpha: float = 0.7,
        warmup_epochs: int = 20,
        patience: int = 5,
        verbose: int = 1
    ):
        super(FractionalOrderCallback, self).__init__()
        
        self.optimizer = optimizer
        self.strategy = strategy
        self.initial_alpha = initial_alpha
        self.final_alpha = final_alpha
        self.warmup_epochs = warmup_epochs
        self.patience = patience
        self.verbose = verbose
        
        self.best_loss = float('inf')
        self.wait = 0
        self.alpha_history = []
        self.total_epochs = None
    
    def on_epoch_begin(self, epoch, logs=None):
        if self.strategy == 'warmup':
            if epoch < self.warmup_epochs:
                progress = epoch / self.warmup_epochs
                new_alpha = self.initial_alpha - progress * (self.initial_alpha - self.final_alpha)
                self.optimizer.update_alpha(new_alpha)
        
        elif self.strategy == 'cooldown':
            if self.total_epochs is not None:
                cooldown_start = int(0.8 * self.total_epochs)
                if epoch >= cooldown_start:
                    progress = (epoch - cooldown_start) / (self.total_epochs - cooldown_start)
                    new_alpha = self.optimizer.alpha + progress * (1.0 - self.optimizer.alpha)
                    self.optimizer.update_alpha(min(new_alpha, 1.0))
        
        self.alpha_history.append(self.optimizer.alpha)
        
        if self.verbose >= 2:
            print(f"  α = {self.optimizer.alpha:.4f}")
    
    def on_epoch_end(self, epoch, logs=None):
        if self.strategy == 'loss_based' and logs is not None:
            current_loss = logs.get('loss', logs.get('val_loss'))
            if current_loss is not None:
                if current_loss < self.best_loss:
                    self.best_loss = current_loss
                    self.wait = 0
                else:
                    self.wait += 1
                    if self.wait >= self.patience:
                        new_alpha = max(self.final_alpha, self.optimizer.alpha * 0.95)
                        self.optimizer.update_alpha(new_alpha)
                        self.wait = 0
                        if self.verbose >= 1:
                            print(f"\n  α reduced to {new_alpha:.4f}")


def build_fractional_mlnn(
    morphological_units: int = 20,
    num_classes: int = 2,
    alpha: float = 0.9,
    learning_rate: float = 0.01,
    optimizer_type: str = 'sgd',
    memory_length: int = 10,
    **kwargs
) -> Tuple[FractionalMLNN, Union[FractionalSGD, FractionalAdam, FractionalRMSProp, AdaptiveFractionalSGD]]:
    model = FractionalMLNN(
        morphological_units=morphological_units,
        num_classes=num_classes,
        **kwargs
    )

    opt = optimizer_type.lower()
    if opt == 'sgd':
        optimizer = FractionalSGD(
            learning_rate=learning_rate,
            alpha=alpha,
            memory_length=memory_length
        )
    elif opt == 'adam':
        optimizer = FractionalAdam(
            learning_rate=learning_rate,
            alpha=alpha,
            memory_length=memory_length
        )
    elif opt == 'rmsprop':
        optimizer = FractionalRMSProp(
            learning_rate=learning_rate,
            alpha=alpha,
            memory_length=memory_length
        )
    elif opt == 'adaptive_sgd':
        try:
            from tensorflow.keras.optimizers.schedules import ExponentialDecay
        except ImportError:
            from tensorflow.keras.optimizers.legacy.schedules import ExponentialDecay
        lr_schedule = ExponentialDecay(
            initial_learning_rate=learning_rate,
            decay_steps=100,
            decay_rate=0.96,
            staircase=False
        )
        optimizer = AdaptiveFractionalSGD(
            learning_rate=lr_schedule,
            initial_alpha=alpha,
            min_alpha=0.5,
            adaptation_strategy='decay',
            memory_length=memory_length
        )
    else:
        raise ValueError(
            f"Unknown optimizer_type='{optimizer_type}'. "
            f"Supported: 'sgd', 'adam', 'rmsprop', 'adaptive_sgd'."
        )

    model.compile(optimizer=optimizer)

    return model, optimizer


def train_fractional_mlnn(
    model: FractionalMLNN,
    optimizer,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    epochs: int = 100,
    batch_size: int = 32,
    alpha_strategy: str = 'none',
    verbose: int = 1
) -> keras.callbacks.History:
    callbacks = []
    
    if alpha_strategy != 'none':
        alpha_callback = FractionalOrderCallback(
            optimizer=optimizer,
            strategy=alpha_strategy,
            verbose=verbose
        )
        alpha_callback.total_epochs = epochs
        callbacks.append(alpha_callback)
    
    validation_data = None
    if X_val is not None and y_val is not None:
        validation_data = (X_val, y_val)
    
    history = model.fit(
        X_train, y_train,
        validation_data=validation_data,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=verbose
    )
    
    return history
