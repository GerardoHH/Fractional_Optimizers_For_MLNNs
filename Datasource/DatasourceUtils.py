import numpy as np

def generate_two_moons(n_samples=500, noise=0.1, seed=42):
    np.random.seed(seed)
    n_half = n_samples // 2
    
    theta1 = np.linspace(0, np.pi, n_half)
    X1 = np.column_stack([np.cos(theta1), np.sin(theta1)])
    
    theta2 = np.linspace(0, np.pi, n_half)
    X2 = np.column_stack([1 - np.cos(theta2), 0.5 - np.sin(theta2)])
    
    X = np.vstack([X1, X2]) + np.random.randn(n_samples, 2) * noise
    y = np.hstack([np.zeros(n_half), np.ones(n_half)])
    
    idx = np.random.permutation(len(X))
    X, y = X[idx], y[idx]
    
    split = int(0.8 * len(X))
    return (X[:split].astype(np.float32), y[:split].reshape(-1, 1).astype(np.float32),
            X[split:].astype(np.float32), y[split:].reshape(-1, 1).astype(np.float32))
