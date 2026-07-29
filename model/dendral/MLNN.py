import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from typing import Optional, Tuple, Dict, List

from model.dendral.DendralLayer import MorphologicalDendrite
from model._compat import reset_metric


class BaselineMLNN(Model):
    
    def __init__(
        self,
        morphological_units: int = 20,
        num_classes: int = 2,
        morphological_activation: str = 'tanh',
        **kwargs
    ):
        super(BaselineMLNN, self).__init__(**kwargs)
        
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


def create_baseline_model(
    morphological_units: int = 20,
    num_classes: int = 2,
    optimizer_type: str = 'sgd',
    learning_rate: float = 0.01,
    momentum: float = 0.0,
    **kwargs
) -> Tuple[BaselineMLNN, keras.optimizers.Optimizer]:
    model = BaselineMLNN(
        morphological_units=morphological_units,
        num_classes=num_classes,
        **kwargs
    )
    
    if optimizer_type == 'sgd':
        optimizer = keras.optimizers.SGD(learning_rate=learning_rate)
    elif optimizer_type == 'sgd_momentum':
        optimizer = keras.optimizers.SGD(learning_rate=learning_rate, momentum=momentum)
    elif optimizer_type == 'adam':
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    elif optimizer_type == 'rmsprop':
        optimizer = keras.optimizers.RMSprop(learning_rate=learning_rate)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_type}")
    
    model.compile(optimizer=optimizer)
    
    return model, optimizer


BASELINE_OPTIMIZERS = {
    'SGD': {
        'type': 'sgd',
        'learning_rate': 0.01,
        'momentum': 0.0
    },
    'SGD_Momentum': {
        'type': 'sgd_momentum',
        'learning_rate': 0.01,
        'momentum': 0.9
    },
    'Adam': {
        'type': 'adam',
        'learning_rate': 0.001
    },
    'RMSprop': {
        'type': 'rmsprop',
        'learning_rate': 0.001
    }
}
