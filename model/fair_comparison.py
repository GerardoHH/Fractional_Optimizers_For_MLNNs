import numpy as np
import tensorflow as tf
from tensorflow import keras
from typing import Dict, List, Tuple, Optional
import copy

from model.dendral.MLNN import BaselineMLNN
from model.fractional.FractionalMLNN import FractionalMLNN
from model.fractional.FractionalOptimizers import (
    FractionalSGD,
    FractionalAdam,
    FractionalRMSProp,
    AdaptiveFractionalSGD,
)


class AlphaAdapterCallback(keras.callbacks.Callback):

    def __init__(self, optimizer):
        super().__init__()
        self._opt = optimizer
        self.alpha_history = []

    def on_epoch_begin(self, epoch, logs=None):
        self._opt.adapt_alpha(epoch=epoch)
        self.alpha_history.append(float(self._opt.alpha))

    def on_epoch_end(self, epoch, logs=None):
        if logs is not None and 'loss' in logs:
            self._opt.adapt_alpha(current_loss=float(logs['loss']))


def set_all_seeds(seed: int = 42):
    np.random.seed(seed)
    tf.random.set_seed(seed)
    import os
    os.environ['PYTHONHASHSEED'] = str(seed)


def build_early_stopping(patience=30, monitor='val_loss', restore_best=True):
    if patience is None:
        return None
    return keras.callbacks.EarlyStopping(
        monitor=monitor,
        patience=int(patience),
        restore_best_weights=bool(restore_best),
        verbose=0,
    )


def get_model_weights(model: keras.Model) -> List[np.ndarray]:
    return [w.numpy().copy() for w in model.trainable_weights]


def set_model_weights(model: keras.Model, weights: List[np.ndarray]):
    for model_w, w in zip(model.trainable_weights, weights):
        model_w.assign(w)


def create_paired_models(
    morphological_units: int = 20,
    num_classes: int = 2,
    input_shape: Tuple[int, ...] = None,
    seed: int = 42
) -> Tuple[BaselineMLNN, FractionalMLNN, List[np.ndarray]]:
    set_all_seeds(seed)
    
    baseline_model = BaselineMLNN(
        morphological_units=morphological_units,
        num_classes=num_classes
    )
    
    if input_shape is not None:
        dummy_input = tf.zeros((1,) + input_shape)
        _ = baseline_model(dummy_input)
    
    initial_weights = get_model_weights(baseline_model)
    
    set_all_seeds(seed)
    
    fractional_model = FractionalMLNN(
        morphological_units=morphological_units,
        num_classes=num_classes
    )
    
    if input_shape is not None:
        _ = fractional_model(dummy_input)
    
    set_model_weights(fractional_model, initial_weights)
    
    baseline_weights = get_model_weights(baseline_model)
    fractional_weights = get_model_weights(fractional_model)
    
    for i, (bw, fw) in enumerate(zip(baseline_weights, fractional_weights)):
        if not np.allclose(bw, fw):
            raise RuntimeError(f"Weight mismatch at layer {i}!")
    
    print(f"✓ Models created with identical weights (seed={seed})")
    print(f"  - Morphological units: {morphological_units}")
    print(f"  - Number of weight tensors: {len(initial_weights)}")
    
    return baseline_model, fractional_model, initial_weights


def create_model_from_weights(
    model_type: str,
    weights: List[np.ndarray],
    morphological_units: int = 20,
    num_classes: int = 2,
    input_shape: Tuple[int, ...] = None
) -> keras.Model:
    if model_type == 'baseline':
        model = BaselineMLNN(
            morphological_units=morphological_units,
            num_classes=num_classes
        )
    else:
        model = FractionalMLNN(
            morphological_units=morphological_units,
            num_classes=num_classes
        )
    
    if input_shape is not None:
        dummy_input = tf.zeros((1,) + input_shape)
        _ = model(dummy_input)
    
    set_model_weights(model, weights)
    
    return model


class FairComparisonRunner:
    
    def __init__(
        self,
        morphological_units: int = 20,
        num_classes: int = 2,
        seed: int = 42
    ):
        self.morphological_units = morphological_units
        self.num_classes = num_classes
        self.seed = seed
        self.initial_weights = None
        self.input_shape = None
        
    def prepare(self, X_sample: np.ndarray):
        self.input_shape = (X_sample.shape[1],)
        
        set_all_seeds(self.seed)
        
        ref_model = BaselineMLNN(
            morphological_units=self.morphological_units,
            num_classes=self.num_classes
        )
        
        dummy_input = tf.zeros((1,) + self.input_shape)
        _ = ref_model(dummy_input)
        
        self.initial_weights = get_model_weights(ref_model)
        
        print(f"✓ FairComparisonRunner prepared")
        print(f"  - Input shape: {self.input_shape}")
        print(f"  - Morphological units: {self.morphological_units}")
        print(f"  - Initial weights stored: {len(self.initial_weights)} tensors")
    
    def create_baseline_model(
        self,
        optimizer_type: str = 'sgd',
        learning_rate: float = 0.01,
        momentum: float = 0.0
    ) -> BaselineMLNN:
        if self.initial_weights is None:
            raise RuntimeError("Call prepare() first!")
        
        model = create_model_from_weights(
            'baseline',
            self.initial_weights,
            self.morphological_units,
            self.num_classes,
            self.input_shape
        )
        
        if optimizer_type == 'sgd':
            optimizer = keras.optimizers.SGD(learning_rate=learning_rate)
        elif optimizer_type == 'sgd_momentum':
            optimizer = keras.optimizers.SGD(learning_rate=learning_rate, momentum=momentum)
        elif optimizer_type == 'adam':
            optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        elif optimizer_type == 'rmsprop':
            optimizer = keras.optimizers.RMSprop(learning_rate=learning_rate, rho=0.9)
        elif optimizer_type == 'adaptive_sgd':
            lr_schedule = keras.optimizers.schedules.ExponentialDecay(
                initial_learning_rate=learning_rate,
                decay_steps=100,
                decay_rate=0.96,
                staircase=False
            )
            optimizer = keras.optimizers.SGD(learning_rate=lr_schedule)
        else:
            raise ValueError(
                f"Unknown optimizer: '{optimizer_type}'. "
                f"Supported: 'sgd', 'sgd_momentum', 'adam', 'rmsprop', 'adaptive_sgd'."
            )
        
        model.compile(optimizer=optimizer)
        
        return model
    
    def create_fractional_model(
        self,
        optimizer_type: str = 'sgd',
        learning_rate: float = 0.01,
        alpha: float = 0.85,
        memory_length: int = 10,
        momentum: float = 0.0
    ) -> FractionalMLNN:
        if self.initial_weights is None:
            raise RuntimeError("Call prepare() first!")
        
        model = create_model_from_weights(
            'fractional',
            self.initial_weights,
            self.morphological_units,
            self.num_classes,
            self.input_shape
        )
        
        if optimizer_type == 'sgd':
            optimizer = FractionalSGD(
                learning_rate=learning_rate,
                alpha=alpha,
                memory_length=memory_length,
                momentum=momentum
            )
        elif optimizer_type == 'adam':
            optimizer = FractionalAdam(
                learning_rate=learning_rate,
                alpha=alpha,
                memory_length=memory_length
            )
        elif optimizer_type == 'rmsprop':
            optimizer = FractionalRMSProp(
                learning_rate=learning_rate,
                alpha=alpha,
                memory_length=memory_length
            )
        elif optimizer_type == 'adaptive_sgd':
            lr_schedule = keras.optimizers.schedules.ExponentialDecay(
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
                f"Unknown optimizer: '{optimizer_type}'. "
                f"Supported: 'sgd', 'adam', 'rmsprop', 'adaptive_sgd'."
            )
        
        model.compile(optimizer=optimizer)
        
        return model
    
    def run_comparison(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        epochs: int = 100,
        batch_size: int = 32,
        baseline_lr: float = 0.01,
        fractional_lr: float = 0.01,
        alpha: float = 0.85,
        memory_length: int = 10,
        verbose: int = 1
    ) -> Dict:
        if self.initial_weights is None:
            self.prepare(X_train)
        
        results = {}
        
        print("\n" + "="*50)
        print("Training: Baseline MLNN + SGD")
        print("="*50)
        
        set_all_seeds(self.seed)
        
        baseline_model = self.create_baseline_model(
            optimizer_type='sgd',
            learning_rate=baseline_lr
        )
        
        baseline_history = baseline_model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose
        )
        
        results['baseline'] = {
            'history': baseline_history.history,
            'final_train_acc': baseline_history.history['accuracy'][-1],
            'final_val_acc': baseline_history.history['val_accuracy'][-1],
            'final_train_loss': baseline_history.history['loss'][-1],
            'final_val_loss': baseline_history.history['val_loss'][-1]
        }
        
        print("\n" + "="*50)
        print(f"Training: Fractional MLNN + FractionalSGD (α={alpha})")
        print("="*50)
        
        set_all_seeds(self.seed)
        
        fractional_model = self.create_fractional_model(
            optimizer_type='sgd',
            learning_rate=fractional_lr,
            alpha=alpha,
            memory_length=memory_length
        )
        
        fractional_history = fractional_model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose
        )
        
        results['fractional'] = {
            'history': fractional_history.history,
            'final_train_acc': fractional_history.history['accuracy'][-1],
            'final_val_acc': fractional_history.history['val_accuracy'][-1],
            'final_train_loss': fractional_history.history['loss'][-1],
            'final_val_loss': fractional_history.history['val_loss'][-1],
            'alpha': alpha,
            'memory_length': memory_length
        }
        
        print("\n" + "="*50)
        print("COMPARISON RESULTS")
        print("="*50)
        print(f"{'Metric':<25} {'Baseline':<15} {'Fractional':<15} {'Diff':<10}")
        print("-"*65)
        
        for metric in ['final_train_acc', 'final_val_acc', 'final_train_loss', 'final_val_loss']:
            base_val = results['baseline'][metric]
            frac_val = results['fractional'][metric]
            diff = frac_val - base_val
            sign = '+' if diff > 0 else ''
            print(f"{metric:<25} {base_val:<15.4f} {frac_val:<15.4f} {sign}{diff:<10.4f}")
        
        results['baseline']['model'] = baseline_model
        results['fractional']['model'] = fractional_model
        
        return results
    
    def run_multiple_alphas(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        alpha_values: List[float] = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0],
        epochs: int = 100,
        batch_size: int = 32,
        learning_rate: float = 0.01,
        memory_length: int = 10,
        verbose: int = 0
    ) -> Dict:
        if self.initial_weights is None:
            self.prepare(X_train)
        
        results = {}
        
        print("\n" + "="*60)
        print("MULTI-ALPHA COMPARISON (Fair - Same Initial Weights)")
        print("="*60)
        
        for alpha in alpha_values:
            set_all_seeds(self.seed)
            
            if alpha == 1.0:
                model = self.create_baseline_model('sgd', learning_rate)
                label = 'SGD (α=1.0)'
            else:
                model = self.create_fractional_model('sgd', learning_rate, alpha, memory_length)
                label = f'Frac (α={alpha})'
            
            history = model.fit(
                X_train, y_train,
                validation_data=(X_test, y_test),
                epochs=epochs,
                batch_size=batch_size,
                verbose=verbose
            )
            
            results[f'alpha_{alpha}'] = {
                'alpha': alpha,
                'history': history.history,
                'final_val_acc': history.history['val_accuracy'][-1],
                'final_val_loss': history.history['val_loss'][-1]
            }
            
            print(f"  {label:<20} Val Acc: {history.history['val_accuracy'][-1]:.4f}")
        
        best_alpha = max(results.keys(), key=lambda k: results[k]['final_val_acc'])
        print(f"\n  Best: {best_alpha} with accuracy {results[best_alpha]['final_val_acc']:.4f}")
        
        return results
    
    def run_multiple_memory_lengths(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        memory_lengths: List[int] = [5, 10, 20, 50, 100],
        alpha: float = 0.85,
        epochs: int = 100,
        batch_size: int = 32,
        learning_rate: float = 0.01,
        verbose: int = 0
    ) -> Dict:
        if self.initial_weights is None:
            self.prepare(X_train)
        
        results = {}
        
        print("\n" + "="*60)
        print(f"MULTI-MEMORY LENGTH COMPARISON (α={alpha}, Same Initial Weights)")
        print("="*60)
        
        set_all_seeds(self.seed)
        baseline_model = self.create_baseline_model('sgd', learning_rate)
        baseline_history = baseline_model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose
        )
        
        results['baseline'] = {
            'memory_length': 0,
            'history': baseline_history.history,
            'final_val_acc': baseline_history.history['val_accuracy'][-1],
            'final_val_loss': baseline_history.history['val_loss'][-1],
            'final_train_acc': baseline_history.history['accuracy'][-1],
            'final_train_loss': baseline_history.history['loss'][-1]
        }
        print(f"  {'Baseline (M=0)':<20} Val Acc: {results['baseline']['final_val_acc']:.4f}")
        
        for M in memory_lengths:
            set_all_seeds(self.seed)
            
            model = self.create_fractional_model(
                optimizer_type='sgd',
                learning_rate=learning_rate,
                alpha=alpha,
                memory_length=M
            )
            
            history = model.fit(
                X_train, y_train,
                validation_data=(X_test, y_test),
                epochs=epochs,
                batch_size=batch_size,
                verbose=verbose
            )
            
            results[f'M_{M}'] = {
                'memory_length': M,
                'alpha': alpha,
                'history': history.history,
                'final_val_acc': history.history['val_accuracy'][-1],
                'final_val_loss': history.history['val_loss'][-1],
                'final_train_acc': history.history['accuracy'][-1],
                'final_train_loss': history.history['loss'][-1]
            }
            
            print(f"  {f'Frac (M={M})':<20} Val Acc: {history.history['val_accuracy'][-1]:.4f}")
        
        fractional_keys = [k for k in results.keys() if k.startswith('M_')]
        if fractional_keys:
            best_M = max(fractional_keys, key=lambda k: results[k]['final_val_acc'])
            print(f"\n  Best Fractional: {best_M} with accuracy {results[best_M]['final_val_acc']:.4f}")
            print(f"  Baseline accuracy: {results['baseline']['final_val_acc']:.4f}")
            
            diff = results[best_M]['final_val_acc'] - results['baseline']['final_val_acc']
            print(f"  Improvement over baseline: {'+' if diff >= 0 else ''}{diff:.4f}")
        
        return results
    
    def run_baseline_lr_sweep(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        lr_grid: List[float],
        optimizer_type: str = 'sgd',
        epochs: int = 100,
        batch_size: int = 32,
        verbose: int = 0,
        early_stopping_patience: Optional[int] = 30,
        checkpoint_dir: Optional[str] = None,
    ) -> Dict:
        if self.initial_weights is None:
            self.prepare(X_train)

        print("\n" + "=" * 60)
        print(f"BASELINE LR SWEEP for {optimizer_type.upper()}")
        print(f"  Candidate LRs: {lr_grid}")
        if checkpoint_dir:
            print(f"  Checkpointing to: {checkpoint_dir}")
        if early_stopping_patience:
            print(f"  EarlyStopping(patience={early_stopping_patience})")
        print("=" * 60)

        import os as _os
        import pickle as _pickle
        if checkpoint_dir:
            _os.makedirs(checkpoint_dir, exist_ok=True)

        def _path(name):
            return None if checkpoint_dir is None else _os.path.join(checkpoint_dir, name)

        def _save(path, obj):
            if path is None:
                return
            try:
                tmp = path + '.tmp'
                with open(tmp, 'wb') as f:
                    _pickle.dump(obj, f)
                _os.replace(tmp, path)
            except Exception as e:
                print(f"  (warning: could not write {path}: {e})")

        def _load(path):
            if path is None or not _os.path.exists(path):
                return None
            try:
                with open(path, 'rb') as f:
                    return _pickle.load(f)
            except Exception as e:
                print(f"  (warning: corrupt checkpoint {path}: {e})")
                return None

        lr_results = []
        best_val = -1.0
        best_lr = None
        best_test = None

        es_cb = build_early_stopping(early_stopping_patience)
        fit_callbacks = [es_cb] if es_cb is not None else []

        for lr in lr_grid:
            cached = _load(_path(f'lrsweep_lr{lr}.pkl'))
            if cached is not None:
                lr_results.append(cached)
                val_acc = cached['val_acc']
                test_acc = cached['test_acc']
                print(f"  lr={lr:<8}  val_acc={val_acc:.4f}  test_acc={test_acc:.4f}  [from checkpoint]")
            else:
                set_all_seeds(self.seed)
                model = self.create_baseline_model(optimizer_type, lr)
                history = model.fit(
                    X_train, y_train,
                    validation_data=(X_val, y_val),
                    epochs=epochs,
                    batch_size=batch_size,
                    callbacks=fit_callbacks,
                    verbose=verbose
                )
                val_acc = history.history['val_accuracy'][-1]
                test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
                rec = {
                    'lr':         lr,
                    'val_acc':    val_acc,
                    'val_loss':   history.history['val_loss'][-1],
                    'test_acc':   test_acc,
                    'test_loss':  test_loss,
                    'epochs_run': len(history.history['loss']),
                }
                lr_results.append(rec)
                _save(_path(f'lrsweep_lr{lr}.pkl'), rec)
                stop_note = ''
                if early_stopping_patience and len(history.history['loss']) < epochs:
                    stop_note = f"  (early stopped @ epoch {len(history.history['loss'])})"
                print(f"  lr={lr:<8}  val_acc={val_acc:.4f}  test_acc={test_acc:.4f}{stop_note}")

            if val_acc > best_val:
                best_val = val_acc
                best_lr = lr
                best_test = test_acc

        print(f"\n  Best baseline LR (selected on VAL): {best_lr}")
        print(f"     val_acc={best_val:.4f}   test_acc={best_test:.4f}")

        result = {
            'lr_grid':    lr_grid,
            'lr_results': lr_results,
            'best_lr':    best_lr,
            'best_val':   best_val,
            'best_test':  best_test,
        }
        _save(_path('lrsweep_summary.pkl'), result)
        return result

    def run_alpha_memory_grid(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        alpha_values: List[float] = [0.7, 0.8, 0.9, 0.95],
        memory_lengths: List[int] = [5, 10, 20, 50],
        epochs: int = 100,
        batch_size: int = 32,
        learning_rate: float = 0.01,
        verbose: int = 0,
        optimizer_type: str = 'sgd',
        early_stopping_patience: Optional[int] = 30,
        checkpoint_dir: Optional[str] = None,
    ) -> Dict:
        if self.initial_weights is None:
            self.prepare(X_train)

        import os as _os
        import pickle as _pickle
        if checkpoint_dir:
            _os.makedirs(checkpoint_dir, exist_ok=True)

        def _path(name):
            return None if checkpoint_dir is None else _os.path.join(checkpoint_dir, name)

        def _save(path, obj):
            if path is None: return
            try:
                tmp = path + '.tmp'
                with open(tmp, 'wb') as f:
                    _pickle.dump(obj, f)
                _os.replace(tmp, path)
            except Exception as e:
                print(f"  (warning: could not write {path}: {e})")

        def _load(path):
            if path is None or not _os.path.exists(path): return None
            try:
                with open(path, 'rb') as f:
                    return _pickle.load(f)
            except Exception as e:
                print(f"  (warning: corrupt checkpoint {path}: {e})")
                return None

        results = {
            'grid': {},
            'best': None,
            'baseline': None
        }
        es_cb = build_early_stopping(early_stopping_patience)

        print("\n" + "=" * 60)
        print("ALPHA x MEMORY GRID SEARCH (Same Initial Weights)")
        print("  - Selection on VALIDATION, final report on TEST")
        if checkpoint_dir:
            print(f"  - Checkpoint dir: {checkpoint_dir}")
        if early_stopping_patience:
            print(f"  - EarlyStopping(patience={early_stopping_patience})")
        print("=" * 60)

        baseline_ckpt = _load(_path('lr_baseline.pkl'))
        baseline_model = None

        if baseline_ckpt is not None:
            w_cached = _load(_path('baseline_model.weights'))
            if w_cached is not None:
                print(f"\n[resume] Baseline ({optimizer_type.upper()}) loaded from checkpoint")
                baseline_model = self.create_baseline_model(optimizer_type, learning_rate)
                for var, val in zip(baseline_model.trainable_weights, w_cached):
                    var.assign(val)
                results['baseline'] = dict(baseline_ckpt)
            else:
                baseline_ckpt = None

        if baseline_ckpt is None:
            set_all_seeds(self.seed)
            baseline_model = self.create_baseline_model(optimizer_type, learning_rate)
            baseline_cbs = [es_cb] if es_cb is not None else []
            baseline_history = baseline_model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=epochs,
                batch_size=batch_size,
                callbacks=baseline_cbs,
                verbose=verbose
            )
            baseline_test_loss, baseline_test_acc = baseline_model.evaluate(
                X_test, y_test, verbose=0
            )
            results['baseline'] = {
                'final_val_acc':   baseline_history.history['val_accuracy'][-1],
                'final_val_loss':  baseline_history.history['val_loss'][-1],
                'final_test_acc':  baseline_test_acc,
                'final_test_loss': baseline_test_loss,
                'history':         baseline_history.history,
                'epochs_run':      len(baseline_history.history['loss']),
            }
            _save(_path('lr_baseline.pkl'), results['baseline'])
            _save(_path('baseline_model.weights'),
                  [w.numpy().copy() for w in baseline_model.trainable_weights])

        results['baseline']['model'] = baseline_model
        print(f"\nBaseline ({optimizer_type.upper()}): "
              f"Val Acc = {results['baseline']['final_val_acc']:.4f}  "
              f"Test Acc = {results['baseline']['final_test_acc']:.4f}")

        header = 'α \\ M'
        print(f"\n{header:<8}", end='')
        for M in memory_lengths:
            m_label = 'M=' + str(M)
            print(f"{m_label:<12}", end='')
        print()
        print("-" * (8 + 12 * len(memory_lengths)))

        best_val_acc = -1.0
        best_config = None
        best_history = None
        best_model = None

        for alpha in alpha_values:
            print(f"{alpha:<8}", end='')

            for M in memory_lengths:
                cell_name = f'grid_a{alpha}_M{M}.pkl'
                cell = _load(_path(cell_name))

                if cell is not None:
                    val_acc = cell['final_val_acc']
                    results['grid'][(alpha, M)] = dict(cell)
                    print(f"{val_acc:<11.4f}*", end='')
                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        best_config = (alpha, M)
                        best_history = cell['history']
                else:
                    set_all_seeds(self.seed)
                    model = self.create_fractional_model(
                        optimizer_type=optimizer_type,
                        learning_rate=learning_rate,
                        alpha=alpha,
                        memory_length=M
                    )

                    fit_callbacks = []
                    if optimizer_type == 'adaptive_sgd':
                        fit_callbacks.append(AlphaAdapterCallback(model.optimizer))
                    if es_cb is not None:
                        fit_callbacks.append(es_cb)

                    history = model.fit(
                        X_train, y_train,
                        validation_data=(X_val, y_val),
                        epochs=epochs,
                        batch_size=batch_size,
                        callbacks=fit_callbacks,
                        verbose=verbose
                    )

                    val_acc = history.history['val_accuracy'][-1]
                    cell_data = {
                        'alpha':          alpha,
                        'memory_length':  M,
                        'final_val_acc':  val_acc,
                        'final_val_loss': history.history['val_loss'][-1],
                        'history':        history.history,
                        'epochs_run':     len(history.history['loss']),
                    }
                    results['grid'][(alpha, M)] = dict(cell_data)
                    _save(_path(cell_name), cell_data)
                    print(f"{val_acc:<12.4f}", end='')

                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        best_config = (alpha, M)
                        best_history = history.history
                        best_model = model
                        _save(_path('best_model.weights'),
                              [w.numpy().copy() for w in model.trainable_weights])
                        _save(_path('best_config.pkl'),
                              {'alpha': alpha, 'memory_length': M,
                               'final_val_acc': val_acc})
                    results['grid'][(alpha, M)]['model'] = model

            print()

        if best_model is None and best_config is not None:
            print("\n[resume] Rebuilding best model from cached weights...")
            set_all_seeds(self.seed)
            best_model = self.create_fractional_model(
                optimizer_type=optimizer_type,
                learning_rate=learning_rate,
                alpha=best_config[0],
                memory_length=best_config[1]
            )
            w_cached = _load(_path('best_model.weights'))
            if w_cached is not None:
                for var, val in zip(best_model.trainable_weights, w_cached):
                    var.assign(val)
            else:
                print("  (no best_model.weights cache; retraining winner)")
                fit_callbacks = []
                if optimizer_type == 'adaptive_sgd':
                    fit_callbacks.append(AlphaAdapterCallback(best_model.optimizer))
                if es_cb is not None:
                    fit_callbacks.append(es_cb)
                best_model.fit(
                    X_train, y_train,
                    validation_data=(X_val, y_val),
                    epochs=epochs, batch_size=batch_size,
                    callbacks=fit_callbacks, verbose=verbose
                )

        best_test_loss, best_test_acc = best_model.evaluate(
            X_test, y_test, verbose=0
        )

        results['best'] = {
            'alpha':           best_config[0],
            'memory_length':   best_config[1],
            'final_val_acc':   best_val_acc,
            'final_test_acc':  best_test_acc,
            'final_test_loss': best_test_loss,
            'history':         best_history,
            'model':           best_model
        }
        results['grid'][best_config]['final_test_acc']  = best_test_acc
        results['grid'][best_config]['final_test_loss'] = best_test_loss

        print("-" * (8 + 12 * len(memory_lengths)))
        print(f"\nBest configuration: α={best_config[0]}, M={best_config[1]}")
        print(f"  Val  Accuracy: {best_val_acc:.4f}")
        print(f"  Test Accuracy: {best_test_acc:.4f}")
        baseline_test_acc = results['baseline']['final_test_acc']
        delta = best_test_acc - baseline_test_acc
        sign = '+' if delta >= 0 else ''
        print(f"  Test improvement over baseline: {sign}{delta:.4f}")

        best_alpha = best_config[0]
        best_memory = best_config[1]

        return (results, best_alpha, best_memory,
                baseline_model, results['baseline']['history'],
                best_model, best_history)


def verify_weight_equality(model1: keras.Model, model2: keras.Model) -> bool:
    weights1 = get_model_weights(model1)
    weights2 = get_model_weights(model2)
    
    if len(weights1) != len(weights2):
        return False
    
    for w1, w2 in zip(weights1, weights2):
        if not np.allclose(w1, w2):
            return False
    
    return True


def fair_compare(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    morphological_units: int = 20,
    alpha: float = 0.85,
    epochs: int = 100,
    seed: int = 42,
    verbose: int = 1
) -> Dict:
    runner = FairComparisonRunner(
        morphological_units=morphological_units,
        seed=seed
    )
    
    return runner.run_comparison(
        X_train, y_train, X_test, y_test,
        epochs=epochs,
        alpha=alpha,
        verbose=verbose
    )
