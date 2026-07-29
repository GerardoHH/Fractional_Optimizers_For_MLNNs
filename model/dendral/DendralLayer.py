import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, initializers
from typing import Optional, Tuple


class HyperboxInitializer(initializers.Initializer):
    
    def __init__(self, bound_type: str = 'min', scale: float = 1.0):
        self.bound_type = bound_type
        self.scale = scale
    
    def __call__(self, shape, dtype=None):
        if dtype is None:
            dtype = tf.float32
        
        if self.bound_type == 'min':
            return tf.random.uniform(shape, -self.scale, 0, dtype=dtype)
        else:
            return tf.random.uniform(shape, 0, self.scale, dtype=dtype)
    
    def get_config(self):
        return {'bound_type': self.bound_type, 'scale': self.scale}


class MorphologicalDendrite(layers.Layer):
    
    def __init__(
        self,
        units: int,
        activation: Optional[str] = 'tanh',
        use_softplus_offset: bool = True,
        min_box_size: float = 0.01,
        kernel_regularizer=None,
        **kwargs
    ):
        super(MorphologicalDendrite, self).__init__(**kwargs)
        
        self.units = units
        self.activation_name = activation
        self.use_softplus_offset = use_softplus_offset
        self.min_box_size = min_box_size
        self.kernel_regularizer = keras.regularizers.get(kernel_regularizer)
        
        if activation is not None:
            self.activation_fn = keras.activations.get(activation)
        else:
            self.activation_fn = None
    
    def build(self, input_shape):
        input_dim = input_shape[-1]
        
        self.W_min = self.add_weight(
            name='W_min',
            shape=(self.units, input_dim),
            initializer=HyperboxInitializer('min', scale=1.0),
            regularizer=self.kernel_regularizer,
            trainable=True
        )
        
        if self.use_softplus_offset:
            self.W_max_offset = self.add_weight(
                name='W_max_offset',
                shape=(self.units, input_dim),
                initializer=initializers.Zeros(),
                regularizer=self.kernel_regularizer,
                trainable=True
            )
        else:
            self.W_max = self.add_weight(
                name='W_max',
                shape=(self.units, input_dim),
                initializer=HyperboxInitializer('max', scale=1.0),
                regularizer=self.kernel_regularizer,
                trainable=True
            )
        
        super(MorphologicalDendrite, self).build(input_shape)
    
    def get_W_max(self):
        if self.use_softplus_offset:
            return self.W_min + tf.nn.softplus(self.W_max_offset) + self.min_box_size
        else:
            return self.W_max
    
    def call(self, inputs, training=None):
        W_max = self.get_W_max()
        
        x = tf.expand_dims(inputs, axis=1)
        
        W_min_expanded = tf.expand_dims(self.W_min, axis=0)
        W_max_expanded = tf.expand_dims(W_max, axis=0)
        
        dist_to_min = x - W_min_expanded
        dist_to_max = W_max_expanded - x
        
        min_dist_per_dim = tf.minimum(dist_to_min, dist_to_max)
        
        h = tf.reduce_min(min_dist_per_dim, axis=-1)
        
        if self.activation_fn is not None:
            h = self.activation_fn(h)
        
        return h
    
    def get_hyperbox_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        W_max = self.get_W_max()
        return self.W_min.numpy(), W_max.numpy()
    
    def get_config(self):
        config = super(MorphologicalDendrite, self).get_config()
        config.update({
            'units': self.units,
            'activation': self.activation_name,
            'use_softplus_offset': self.use_softplus_offset,
            'min_box_size': self.min_box_size,
            'kernel_regularizer': keras.regularizers.serialize(self.kernel_regularizer)
        })
        return config
