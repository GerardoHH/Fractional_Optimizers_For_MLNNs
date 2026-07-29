import numpy as np
import tensorflow as tf
from typing import List, Dict, Optional


class FractionalCalculus:
    
    @staticmethod
    def compute_gl_weights(alpha: float, M: int) -> np.ndarray:
        if not 0 < alpha <= 1:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        if M < 1:
            raise ValueError(f"M must be >= 1, got {M}")
        
        omega = np.zeros(M, dtype=np.float64)
        omega[0] = 1.0
        
        for j in range(1, M):
            omega[j] = (1.0 - (alpha + 1.0) / j) * omega[j - 1]
        
        return omega.astype(np.float32)
    
    @staticmethod
    def compute_stability_bound(omega: np.ndarray, lipschitz_const: float = 1.0) -> float:
        S_M = np.sum(np.abs(omega))
        return 2.0 / (lipschitz_const * S_M)
    
    @staticmethod
    def fractional_gradient(
        current_grad: tf.Tensor,
        history: List[tf.Tensor],
        omega: np.ndarray
    ) -> tf.Tensor:
        M = min(len(history) + 1, len(omega))
        frac_grad = omega[0] * current_grad
        
        for j in range(1, M):
            hist_idx = len(history) - j
            if hist_idx >= 0:
                frac_grad = frac_grad + omega[j] * history[hist_idx]
        
        return frac_grad
    
    @staticmethod
    def verify_coefficient_properties(
        omega: np.ndarray,
        alpha: float,
        verbose: bool = True
    ) -> Dict[str, bool]:
        results = {}
        
        results['omega_0_is_1'] = np.isclose(omega[0], 1.0, rtol=1e-5)
        
        if len(omega) > 1:
            results['omega_1_is_neg_alpha'] = np.isclose(omega[1], -alpha, rtol=1e-5)
        
        total_sum = np.sum(omega)
        results['sum_is_small'] = np.abs(total_sum) < 0.5
        
        if len(omega) > 10:
            late_mags = np.abs(omega[-10:])
            early_mags = np.abs(omega[2:12])
            results['magnitudes_decay'] = np.mean(late_mags) < np.mean(early_mags)
        else:
            results['magnitudes_decay'] = True
        
        if verbose:
            print("GL Coefficient Verification:")
            print(f"  α = {alpha}, M = {len(omega)}")
            for prop, passed in results.items():
                status = "✓" if passed else "✗"
                print(f"  {status} {prop}")
            print(f"  ω₀ = {omega[0]:.6f}")
            print(f"  ω₁ = {omega[1]:.6f}")
            print(f"  Σωⱼ = {total_sum:.6f}")
        
        return results


class GradientHistoryManager:
    
    def __init__(self, memory_length: int = 50):
        self.memory_length = memory_length
        self._histories: Dict[int, List[tf.Tensor]] = {}
    
    def get_history(self, var_id: int) -> List[tf.Tensor]:
        if var_id not in self._histories:
            self._histories[var_id] = []
        return self._histories[var_id]
    
    def add_gradient(self, var_id: int, gradient: tf.Tensor) -> None:
        history = self.get_history(var_id)
        history.append(tf.identity(gradient))
        if len(history) > self.memory_length:
            history.pop(0)
    
    def clear(self, var_id: Optional[int] = None) -> None:
        if var_id is not None:
            if var_id in self._histories:
                self._histories[var_id] = []
        else:
            self._histories = {}


def gl_weights(alpha: float, M: int) -> np.ndarray:
    return FractionalCalculus.compute_gl_weights(alpha, M)


def frac_grad(grad: tf.Tensor, history: List[tf.Tensor], omega: np.ndarray) -> tf.Tensor:
    return FractionalCalculus.fractional_gradient(grad, history, omega)
