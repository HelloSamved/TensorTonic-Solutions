import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    # Write code here
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    n= X.shape[0]
    w= np.zeros(X.shape[1])
    b=0.0

    for _ in range(steps):
        #Applying linear regression on input layer (X Array), and storing it in Z
        z = X @ w + b
        p = _sigmoid(z)#Passing Z through sigmoid function
        #Error in prediction compared to final value in our array Y
        error = p - y
        #calculate gradients
        dw = (X.T @ error) / n
        db = np.mean(error)
        #new weights and biases
        w = w - lr * dw
        b = b - lr * db

    # Return trained parameters
    return w, b